from typing import Any

import numpy as np


def rank_weights(values: np.ndarray, temperature: float) -> np.ndarray:
    """Rank prioritization: (1 / rank)^(1 / temperature), summing to 1."""
    ranks = np.empty(len(values), dtype=int)
    ranks[np.argsort(-values)] = np.arange(1, len(values) + 1)
    weights = (1.0 / ranks) ** (1.0 / temperature)
    return weights / weights.sum()


class LevelBuffer:
    """Highest-scoring levels, sampled rank-prioritized with staleness.
    `novelty_coef` > 0 (CENIE) mixes a novelty ranking into the score's."""

    def __init__(
        self,
        capacity: int,
        temperature: float = 0.3,
        staleness: float = 0.3,
        novelty_coef: float = 0.0,
    ) -> None:
        self.capacity = capacity
        self.temperature = temperature
        self.staleness = staleness
        self.novelty_coef = novelty_coef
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

    def __len__(self) -> int:
        return len(self.levels)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # a training state saved before CENIE: no novelty, unmixed replay
        state.setdefault("novelty_coef", 0.0)
        state.setdefault("novelty", np.zeros(len(state["levels"])))
        self.__dict__.update(state)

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
    ) -> np.ndarray:
        """Return the new levels' run-unique IDs, including any evicted."""
        ids = np.arange(
            self.next_id, self.next_id + len(levels), dtype=np.int64
        )
        self.next_id += len(levels)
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
        if len(self.levels) > self.capacity:
            keep = np.argsort(self.priority())[-self.capacity :]
            self.levels = [self.levels[i] for i in keep]
            self.level_ids = self.level_ids[keep]
            self.parent_ids = self.parent_ids[keep]
            self.scores = self.scores[keep]
            self.last_seen = self.last_seen[keep]
            self.roughness = self.roughness[keep]
            self.last_return = self.last_return[keep]
            self.novelty = self.novelty[keep]
        return ids

    def score_weights(self) -> np.ndarray:
        """Replay weights before staleness: the score's rank weights, under
        CENIE mixed with the novelty's (Teoh et al. 2024, Eq. 5)."""
        weights = rank_weights(self.scores, self.temperature)
        if not self.novelty_coef:
            return weights
        novelty = rank_weights(self.novelty, self.temperature)
        coef = self.novelty_coef
        return (1 - coef) * weights + coef * novelty

    def priority(self) -> np.ndarray:
        """What eviction keeps the highest of: the score, under CENIE its
        replay weight (a level stays if it would be replayed more)."""
        return self.score_weights() if self.novelty_coef else self.scores

    def sample(self, rng: np.random.Generator, n: int, now: int) -> np.ndarray:
        score_p = self.score_weights()
        stale = now - self.last_seen + 1e-6
        stale_p = stale / stale.sum()
        p = (1 - self.staleness) * score_p + self.staleness * stale_p
        return rng.choice(len(self), size=n, p=p)

    def update(
        self,
        idx: np.ndarray,
        scores: np.ndarray,
        now: int,
        returns: np.ndarray,
        novelty: np.ndarray | None = None,
    ) -> None:
        self.scores[idx] = scores
        self.last_seen[idx] = now
        self.last_return[idx] = returns
        if novelty is not None:
            self.novelty[idx] = novelty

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
