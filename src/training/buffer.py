from typing import Any

import numpy as np

from training.ncc import Ascent, entropy, project_simplex

# a `LevelBuffer`'s arrays with one entry per level, besides `levels`
PER_LEVEL = (
    "level_ids",
    "parent_ids",
    "scores",
    "last_seen",
    "roughness",
    "last_return",
    "novelty",
    "colearn",
    "y",
    "y_m",
    "y_v",
)


def rank_weights(values: np.ndarray, temperature: float) -> np.ndarray:
    """Rank prioritization: (1 / rank)^(1 / temperature), summing to 1."""
    ranks = np.empty(len(values), dtype=int)
    ranks[np.argsort(-values)] = np.arange(1, len(values) + 1)
    weights = (1.0 / ranks) ** (1.0 / temperature)
    return weights / weights.sum()


def with_staleness(
    score_p: np.ndarray, last_seen: np.ndarray, now: int, staleness: float
) -> np.ndarray:
    """Replay distribution: `score_p` mixed with staleness (iterations
    since each level's latest visit) at `staleness`."""
    stale = now - last_seen + 1e-6
    return (1 - staleness) * score_p + staleness * stale / stale.sum()


class LevelBuffer:
    """Highest-scoring levels, sampled rank-prioritized with staleness.
    `novelty_coef` > 0 (CENIE) mixes a novelty ranking into the score's;
    `colearn_coef` > 0 (TRACED) adds Co-Learnability to the ranked score.
    A `teacher` (NCC) replaces the rank and staleness sampling by its
    distribution y over the buffer."""

    def __init__(
        self,
        capacity: int,
        temperature: float = 0.3,
        staleness: float = 0.3,
        novelty_coef: float = 0.0,
        colearn_coef: float = 0.0,
        teacher: Ascent | None = None,
    ) -> None:
        self.capacity = capacity
        self.temperature = temperature
        self.staleness = staleness
        self.novelty_coef = novelty_coef
        self.colearn_coef = colearn_coef
        self.teacher = teacher
        self.levels: list[np.ndarray] = []
        self.level_ids = np.empty(0, dtype=np.int64)
        self.parent_ids = np.empty(0, dtype=np.int64)
        self.next_id = 0
        self.scores = np.zeros(0)
        self.last_seen = np.zeros(0)
        self.roughness = np.zeros(0)
        # each level's mean episodic return on its latest visit (`lp` score)
        self.last_return = np.zeros(0)
        # each level's CENIE novelty on its latest visit (`novelty_coef`)
        self.novelty = np.zeros(0)
        # each level's TRACED Co-Learnability, credited by the replay after
        # its latest one (`colearn_coef`)
        self.colearn = np.zeros(0)
        # IDs of the levels the latest replay trained on (`colearn_coef`)
        self.replayed = np.empty(0, dtype=np.int64)
        # NCC: each level's probability under y and its TiAda-Adam moments,
        # and the moment decays' running powers (`teacher`)
        self.y = np.zeros(0)
        self.y_m = np.zeros(0)
        self.y_v = np.zeros(0)
        self.y_powers = (1.0, 1.0)

    def __len__(self) -> int:
        return len(self.levels)

    def __setstate__(self, state: dict[str, Any]) -> None:
        size = len(state["levels"])
        # a training state saved before CENIE: no novelty, unmixed replay
        state.setdefault("novelty_coef", 0.0)
        state.setdefault("novelty", np.zeros(size))
        # one saved before TRACED: no Co-Learnability
        state.setdefault("colearn_coef", 0.0)
        state.setdefault("colearn", np.zeros(size))
        state.setdefault("replayed", np.empty(0, dtype=np.int64))
        # one saved before NCC: rank and staleness replay
        state.setdefault("teacher", None)
        state.setdefault("y", np.full(size, 1.0 / max(size, 1)))
        state.setdefault("y_m", np.zeros(size))
        state.setdefault("y_v", np.zeros(size))
        state.setdefault("y_powers", (1.0, 1.0))
        self.__dict__.update(state)

    def new_ids(self, n: int) -> np.ndarray:
        """`n` run-unique level IDs, never handed out before."""
        ids = np.arange(self.next_id, self.next_id + n, dtype=np.int64)
        self.next_id += n
        return ids

    def add(
        self,
        levels: np.ndarray,
        scores: np.ndarray,
        now: int,
        roughness: np.ndarray,
        returns: np.ndarray,
        parent_ids: np.ndarray | None = None,
        *,
        novelty: np.ndarray | None = None,
        ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the new levels' run-unique IDs, including any evicted:
        `ids` when given (from `new_ids`), else fresh ones."""
        if ids is None:
            ids = self.new_ids(len(levels))
        if parent_ids is None:
            parent_ids = np.full_like(ids, -1)
        if novelty is None:
            novelty = np.zeros(len(scores))
        self.level_ids = np.concatenate([self.level_ids, ids])
        self.parent_ids = np.concatenate([self.parent_ids, parent_ids])
        self.levels.extend(levels)
        self.scores = np.concatenate([self.scores, scores])
        seen = np.full(len(scores), now)
        self.last_seen = np.concatenate([self.last_seen, seen])
        self.roughness = np.concatenate([self.roughness, roughness])
        self.last_return = np.concatenate([self.last_return, returns])
        self.novelty = np.concatenate([self.novelty, novelty])
        zeros = np.zeros(len(scores))
        self.colearn = np.concatenate([self.colearn, zeros])
        # NCC: a new level enters at 1 / capacity, its moments at 0
        self.y = np.concatenate([self.y, zeros + 1.0 / self.capacity])
        self.y_m = np.concatenate([self.y_m, zeros])
        self.y_v = np.concatenate([self.y_v, zeros])
        if len(self.levels) > self.capacity:
            self.keep(np.argsort(self.priority())[-self.capacity :])
        if self.teacher is not None:
            self.y = project_simplex(self.y, self.teacher.floor)
        return ids

    def keep(self, idx: np.ndarray) -> None:
        """Evict every level but those at `idx`."""
        self.levels = [self.levels[i] for i in idx]
        for name in PER_LEVEL:
            setattr(self, name, getattr(self, name)[idx])

    def ranked(self) -> np.ndarray:
        """What replay ranks: the score, under TRACED plus `colearn_coef` x
        the Co-Learnability (Cho et al. 2026, Eq. 7)."""
        if not self.colearn_coef:
            return self.scores
        return self.scores + self.colearn_coef * self.colearn

    def score_weights(self) -> np.ndarray:
        """Replay weights before staleness: the ranked score's rank weights,
        under CENIE mixed with the novelty's (Teoh et al. 2024, Eq. 5)."""
        weights = rank_weights(self.ranked(), self.temperature)
        if not self.novelty_coef:
            return weights
        novelty = rank_weights(self.novelty, self.temperature)
        coef = self.novelty_coef
        return (1 - coef) * weights + coef * novelty

    def priority(self) -> np.ndarray:
        """What eviction keeps the highest of: the ranked score, under CENIE
        its replay weight (a level stays if it would be replayed more)."""
        return self.score_weights() if self.novelty_coef else self.ranked()

    def sample(self, rng: np.random.Generator, n: int, now: int) -> np.ndarray:
        """`n` buffer indices, with replacement: from rank and staleness, or
        under NCC from y."""
        if self.teacher is not None:
            return rng.choice(len(self), size=n, p=self.y / self.y.sum())
        p = with_staleness(
            self.score_weights(), self.last_seen, now, self.staleness
        )
        return rng.choice(len(self), size=n, p=p)

    def update(
        self,
        idx: np.ndarray,
        scores: np.ndarray,
        now: int,
        returns: np.ndarray,
        novelty: np.ndarray | None = None,
    ) -> float | None:
        """A replay's visits. Under TRACED returns the replay's
        Co-Learnability; otherwise None."""
        replayed = np.unique(idx)
        before = self.scores[replayed]
        self.scores[idx] = scores
        self.last_seen[idx] = now
        self.last_return[idx] = returns
        if novelty is not None:
            self.novelty[idx] = novelty
        return self.credit(replayed, before) if self.colearn_coef else None

    def credit(self, replayed: np.ndarray, before: np.ndarray) -> float:
        """TRACED's Co-Learnability (Cho et al. 2026, Eq. 6): the mean drop
        in difficulty (the stored score) of the levels this replay trained
        on, credited to the levels the previous replay trained on that are
        still buffered. A replayed level's own credit restarts at 0, as
        TRACED's re-scored seed loses its bonus."""
        drop = float(np.mean(before - self.scores[replayed]))
        self.colearn[replayed] = 0.0
        self.colearn[np.isin(self.level_ids, self.replayed)] = drop
        self.replayed = self.level_ids[replayed]
        return drop

    def teach(self) -> dict[str, float]:
        """NCC's step on y, ascending the stored scores; its logs."""
        if self.teacher is None:
            raise ValueError("teach needs a teacher (mode.ncc_lr > 0)")
        self.y, self.y_m, self.y_v, self.y_powers = self.teacher.step(
            self.y, self.y_m, self.y_v, self.y_powers, self.scores
        )
        return {
            "ncc_entropy": entropy(self.y),
            "ncc_max_prob": float(self.y.max()),
        }

    def probability(self, level_ids: np.ndarray) -> np.ndarray:
        """Each level's y, NaN for one not buffered."""
        at = {int(i): k for k, i in enumerate(self.level_ids)}
        y = [self.y[at[int(i)]] if int(i) in at else np.nan for i in level_ids]
        return np.array(y, dtype=np.float64)

    def stats(self) -> dict[str, float]:
        if len(self) < 2:
            return {}
        rough = self.roughness
        score_ranks = np.argsort(np.argsort(self.scores))
        rough_ranks = np.argsort(np.argsort(rough))
        corr = np.corrcoef(score_ranks, rough_ranks)[0, 1]
        return {
            "buffer_roughness_mean": float(rough.mean()),
            "buffer_roughness_p90": float(np.percentile(rough, 90)),
            "buffer_score_roughness_spearman": float(corr)
            if np.isfinite(corr)
            else 0.0,
        }
