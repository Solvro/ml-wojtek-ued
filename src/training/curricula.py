from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from config.schema import (
    BUFFERED,
    Curriculum,
    Generator,
    Mutation,
    Score,
    Success,
)
from hfield.level_space import AXES, ParamSpace, mean_abs_height
from training.archive import (
    BACKGROUND,
    Archive,
    crossover,
    stepping_stone,
    uniform_crossover,
)
from training.buffer import LevelBuffer
from training.context import TrainContext
from training.controls import CONTROLS
from training.descriptor import STONE_CANDIDATES
from training.iteration import run_levels
from training.paired import bc_coefs, paired_regret
from training.path import PathHeads, easiest, switch_iteration
from training.progress import learning_progress, unvisited
from training.rsdr import MIXTURE, to_box
from training.terrain_cl import LaneOutcome, row_stats


def easy_levels(ctx: TrainContext, n: int) -> np.ndarray:
    return ctx.space.easy(ctx.rng, n, ctx.cfg.mode.generator_scale)


def dr_levels(ctx: TrainContext, curriculum: Curriculum) -> np.ndarray:
    n, rng, space = ctx.cfg.num_lanes, ctx.rng, ctx.space
    if curriculum == Curriculum.dr_easy:
        return easy_levels(ctx, n)
    if curriculum == Curriculum.dr_mixed:
        # a per-level difficulty in [0, 1]: covers the easy levels too
        return np.concatenate(
            [space.scaled(rng, 1, d) for d in rng.uniform(0.0, 1.0, n)]
        )
    return space.uniform(rng, n)


def mutate(ctx: TrainContext, level: np.ndarray) -> np.ndarray:
    mode = ctx.cfg.mode
    # symmetric local edits smooth as often as they roughen; "grow" also
    # scales the whole genome away from flat so each generation has a direction
    grow_max = mode.grow_max if mode.mutation == Mutation.grow else None
    return ctx.space.mutate(level, ctx.rng, grow_max)


def forward(ctx: TrainContext, level: np.ndarray) -> np.ndarray:
    """PATH's forward edit (`ParamSpace.forward`)."""
    space = ctx.space
    if not isinstance(space, ParamSpace):
        raise TypeError("PATH's forward edits need level_space=param")
    return space.forward(level, ctx.rng, ctx.cfg.mode.path_edits)


def run_pair(
    ctx: TrainContext, levels: np.ndarray, train: bool, it: int
) -> dict[str, Any]:
    """Both PAIRED students on `levels`; score = PAIRED regret per level.
    The antagonist runs second, so BiBC distils it from the protagonist this
    iteration's updates produced."""
    prot, antag = ctx.student, ctx.antagonist
    prot_coef, antag_coef = bc_coefs(ctx.cfg.mode, it)
    out = run_levels(ctx, levels, train, teacher=antag, bc_coef=prot_coef)
    antagonist = run_levels(
        ctx, levels, train, student=antag, teacher=prot, bc_coef=antag_coef
    )
    prot_returns = out["lane_returns"]
    antag_returns = antagonist["lane_returns"]
    regret = paired_regret(prot_returns, antag_returns)
    prot_bc_kl = out.pop("bc_kl")
    return {
        **out,
        **{
            f"antag_{key}": value
            for key, value in antagonist.items()
            if key.startswith("ppo/")
        },
        "score": regret,
        "lane_prot_mean_return": prot_returns.mean(axis=1),
        "lane_antag_max_return": antag_returns.max(axis=1),
        "lane_antag_success": antagonist["lane_success"],
        "lane_antag_travel": antagonist["lane_travel"],
        "paired_regret_mean": float(regret.mean()),
        "prot_return": float(prot_returns.mean()),
        "antag_return": float(antag_returns.mean()),
        "antag_forward_vel": antagonist["forward_vel"],
        "prot_bc_kl": prot_bc_kl,
        "antag_bc_kl": antagonist["bc_kl"],
        "bc_coef": prot_coef if train and prot_coef is not None else 0.0,
    }


def coverage_novelty(
    ctx: TrainContext, pairs: jax.Array, train: bool
) -> dict[str, Any]:
    """CENIE's novelty of the lanes' levels, and the coverage GMM's fit."""
    coverage = ctx.coverage
    if coverage is None:
        raise ValueError("coverage_novelty needs mode.novelty_coef > 0")
    novelty = coverage.score(pairs, train, ctx.next_key())
    return {
        "lane_novelty": novelty,
        "novelty_mean": float(novelty.mean()),
        **coverage.stats(),
    }


def score_levels(
    ctx: TrainContext,
    levels: np.ndarray,
    train: bool,
    it: int,
    prior: np.ndarray,
) -> dict[str, Any]:
    """`prior`: each level's mean episodic return on its previous visit
    (NaN: none), what the `lp` score compares this visit's against. Under
    CENIE (`mode.novelty_coef`) also each level's `lane_novelty`. Under
    TRACED (`mode.transition_coef`) the score is the positive value loss
    plus `transition_coef` x the level's `lane_atpl` (Cho et al. 2026,
    Eq. 4)."""
    mode = ctx.cfg.mode
    if mode.curriculum == Curriculum.paired_evo:
        out = run_pair(ctx, levels, train, it)
    else:
        out = run_levels(ctx, levels, train)
    if mode.score == Score.lp:
        out["score"] = learning_progress(prior, out["lane_episode_return"])
    if mode.novelty_coef:
        out.update(coverage_novelty(ctx, out.pop("lane_pairs"), train))
    if mode.transition_coef:
        atpl = out["lane_atpl"]
        out["score"] = out["score"] + mode.transition_coef * atpl
        out["atpl_mean"] = float(atpl.mean())
    return out


def explore_levels(ctx: TrainContext, fresh: int) -> np.ndarray:
    mode = ctx.cfg.mode
    if mode.curriculum == Curriculum.plr:
        return ctx.space.uniform(ctx.rng, fresh)
    if mode.generator == Generator.easy:
        return easy_levels(ctx, fresh)
    return dr_levels(ctx, Curriculum.dr_mixed)[:fresh]


def path_children(
    ctx: TrainContext,
    levels: np.ndarray,
    level_ids: np.ndarray,
    out: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """PATH:Active's edits of a replay: forward children of its easiest
    mastered levels, by mean episodic return minus PVL (the authors'
    return minus value loss); none when no lane is mastered."""
    mastered = out["lane_tracked"] >= ctx.cfg.mode.path_mastery
    bases = easiest(mastered, out["lane_episode_return"] - out["score"])
    if not len(bases):
        return np.zeros((0, *ctx.space.shape)), np.empty(0, dtype=np.int64)
    children = np.stack([forward(ctx, levels[i]) for i in bases])
    return children, level_ids[bases]


def queue_children(
    ctx: TrainContext,
    levels: np.ndarray,
    level_ids: np.ndarray,
    out: dict[str, Any],
) -> None:
    """A replay's mutations, scored on the next explore iteration: every
    level's under ACCEL and PAIRED+Evo, PATH's forward children of its
    mastered ones, none under PLR."""
    curriculum = ctx.cfg.mode.curriculum
    if curriculum == Curriculum.path:
        ctx.children, ctx.child_parent_ids = path_children(
            ctx, levels, level_ids, out
        )
    elif curriculum in (Curriculum.accel, Curriculum.paired_evo):
        ctx.children = np.stack([mutate(ctx, level) for level in levels])
        ctx.child_parent_ids = level_ids


def teach(buffer: LevelBuffer, level_ids: np.ndarray) -> dict[str, Any]:
    """Under NCC the teacher's step after this iteration's buffer change,
    and the lanes' levels' y after it (NaN: evicted)."""
    if buffer.teacher is None:
        return {}
    return {**buffer.teach(), "lane_ncc_prob": buffer.probability(level_ids)}


def accel_iteration(
    ctx: TrainContext, buffer: LevelBuffer, it: int
) -> dict[str, Any]:
    """Replay (train on buffer levels, queue their mutations) or explore
    (score the queued children plus fresh levels, no training)."""
    cfg, rng = ctx.cfg, ctx.rng
    full = len(buffer) >= cfg.num_lanes
    if full and rng.random() < cfg.mode.replay_prob:
        idx = buffer.sample(rng, cfg.num_lanes, it)
        levels = np.stack([buffer.levels[i] for i in idx])
        out = score_levels(ctx, levels, True, it, buffer.last_return[idx])
        returns = out["lane_episode_return"]
        novelty = out.get("lane_novelty")
        colearn = buffer.update(idx, out["score"], it, returns, novelty)
        if colearn is not None:
            out["colearnability"] = colearn
        level_ids = buffer.level_ids[idx]
        queue_children(ctx, levels, level_ids, out)
        return {
            **out,
            "replay": 1,
            "lane_level_id": level_ids,
            "lane_parent_id": buffer.parent_ids[idx],
            "lane_origin": np.ones(len(levels), dtype=np.uint8),
            **buffer.stats(),
            **teach(buffer, level_ids),
        }
    new = explore_levels(ctx, cfg.num_lanes - len(ctx.children))
    queued = len(ctx.children)
    levels = np.concatenate([ctx.children, new]) if queued else new
    parents = np.concatenate(
        [ctx.child_parent_ids, np.full(len(new), -1, np.int64)]
    )
    ctx.children = np.zeros((0, *ctx.space.shape))
    ctx.child_parent_ids = np.empty(0, dtype=np.int64)
    out = score_levels(ctx, levels, False, it, unvisited(len(levels)))
    returns = out["lane_episode_return"]
    roughness, novelty = out["lane_roughness"], out.get("lane_novelty")
    level_ids = buffer.add(
        levels, out["score"], it, roughness, returns, parents, novelty=novelty
    )
    return {
        **out,
        "replay": 0,
        "lane_level_id": level_ids,
        "lane_parent_id": parents,
        "lane_origin": np.where(parents == -1, 0, 2).astype(np.uint8),
        **buffer.stats(),
        **teach(buffer, level_ids),
    }


def lineage(
    level_ids: np.ndarray, parent_ids: np.ndarray, origin: int
) -> dict[str, np.ndarray]:
    return {
        "lane_level_id": level_ids,
        "lane_parent_id": parent_ids,
        "lane_origin": np.full(len(level_ids), origin, dtype=np.uint8),
    }


def path_fill(
    ctx: TrainContext, heads: PathHeads, buffer: LevelBuffer
) -> dict[str, Any]:
    """Stage 1 until the heads fill their FIFO: fresh easy sources, run
    without training (the authors discard these rollouts' gradients)."""
    n = ctx.cfg.num_lanes
    levels = easy_levels(ctx, n)
    out = run_levels(ctx, levels, train=False)
    ids, parents = buffer.new_ids(n), np.full(n, -1, dtype=np.int64)
    depth = np.zeros(n, dtype=np.int64)
    heads.push(levels, ids, parents, depth, out["lane_episode_return"])
    return {**out, "replay": 0, **lineage(ids, parents, 0)}


def path_advance(
    ctx: TrainContext, heads: PathHeads, buffer: LevelBuffer
) -> dict[str, Any]:
    """A stage-1 replay on distinct heads drawn uniformly: a mastered head
    gives way to its forward child, one stuck for `mode.path_patience`
    replays to a fresh easy source."""
    mode, lanes = ctx.cfg.mode, ctx.cfg.num_lanes
    idx = ctx.rng.choice(len(heads), size=lanes, replace=False)
    levels = heads.levels[idx]
    out = run_levels(ctx, levels, train=True)
    ids, parents = heads.level_ids[idx], heads.parent_ids[idx]
    done = out["lane_tracked"] >= mode.path_mastery
    returns = out["lane_episode_return"]
    stuck = heads.record(idx, returns, done, mode.path_patience)
    depth = heads.depth[idx][done] + 1
    heads.drop(idx[done | stuck])
    if done.any():
        children = np.stack([forward(ctx, level) for level in levels[done]])
        heads.push(children, buffer.new_ids(len(children)), ids[done], depth)
    k = int(stuck.sum())
    if k:
        heads.push(
            easy_levels(ctx, k),
            buffer.new_ids(k),
            np.full(k, -1, dtype=np.int64),
            np.zeros(k, dtype=np.int64),
        )
    return {
        **out,
        "replay": 1,
        **lineage(ids, parents, 1),
        "path_mastered": int(done.sum()),
        "path_stuck": k,
    }


def path_transfer(
    ctx: TrainContext, heads: PathHeads, buffer: LevelBuffer, it: int
) -> None:
    """Stage 2's start: the heads join the level buffer, scored 0 and seen
    now (the authors' `_transfer_level_sampler_es_to_accel`)."""
    if not len(heads):
        return
    levels = heads.levels
    roughness = mean_abs_height(ctx.space.config, ctx.space.render(levels))
    buffer.add(
        levels,
        np.zeros(len(heads)),
        it,
        roughness,
        heads.last_return,
        heads.parent_ids,
        ids=heads.level_ids,
    )
    heads.drop(np.arange(len(heads)))


def path_iteration(
    ctx: TrainContext, buffer: LevelBuffer, it: int
) -> dict[str, Any]:
    """PATH: stage 1 on the path heads (filling them first) until
    `switch_iteration`, then ACCEL on them."""
    heads = ctx.path
    if heads is None:
        raise ValueError("path_iteration needs mode.curriculum=path")
    if it >= switch_iteration(ctx.cfg):
        path_transfer(ctx, heads, buffer, it)
        return {**accel_iteration(ctx, buffer, it), "path_stage": 2}
    step = path_fill if len(heads) < heads.capacity else path_advance
    return {**step(ctx, heads, buffer), **heads.stats(), "path_stage": 1}


def terrain_iteration(ctx: TrainContext) -> dict[str, Any]:
    lanes = ctx.terrain
    if lanes is None:
        raise ValueError("terrain_iteration needs mode.curriculum=terrain_cl")
    rows = lanes.rows
    out = run_levels(ctx, lanes.levels(), train=True)
    outcome = LaneOutcome(
        out["lane_success"], out["lane_travel"], out["lane_cmd_distance"]
    )
    stats, moves = lanes.advance(outcome, ctx.rng)
    return {
        **out,
        **stats,
        "replay": 1,
        "lane_row": rows,
        "lane_promote": moves.promote,
        "lane_demote": moves.demote,
        "lane_top_reset": moves.top_reset,
    }


def control_iteration(ctx: TrainContext, it: int) -> dict[str, Any]:
    """Terrain-CL's lanes at rows the control picks; trains every
    iteration, as Terrain-CL, but where a yoked donor did not."""
    lanes = ctx.control
    if lanes is None:
        raise ValueError("control_iteration needs a cl_* mode.curriculum")
    levels, rows = lanes.iteration(it, ctx.rng)
    train = lanes.trains(it)
    out = {**run_levels(ctx, levels, train=train), "replay": int(train)}
    if rows is None:
        return out
    return {**out, **row_stats(rows), "lane_row": rows}


def doraemon_iteration(ctx: TrainContext) -> dict[str, Any]:
    """Train on levels from DORAEMON's Beta (a fresh noise seed each), then
    update it on their command-tracking success (`lane_tracked`); the
    trace keeps the Beta they came from (`doraemon_a`, `doraemon_b`)."""
    teacher = ctx.doraemon
    if teacher is None:
        raise ValueError("doraemon_iteration needs mode.curriculum=doraemon")
    a, b, _ = teacher.state()
    genomes = teacher.sample(ctx.rng, ctx.cfg.num_lanes)
    out = run_levels(ctx, ctx.space.from_generated(genomes, ctx.rng), True)
    stats = teacher.update(genomes, out["lane_tracked"])
    return {**out, **stats, "replay": 1, "doraemon_a": a, "doraemon_b": b}


def rsdr_iteration(ctx: TrainContext) -> dict[str, Any]:
    """Train on levels from RSDR's mixture (a fresh noise seed each), then
    update it on their command-tracking success (`lane_tracked`); the
    trace keeps the mixture they came from (`RSDR_MIXTURE`)."""
    sampler = ctx.rsdr
    if sampler is None:
        raise ValueError("rsdr_iteration needs mode.curriculum=rsdr")
    before = sampler.state()
    z, comps = sampler.sample(ctx.rng, ctx.cfg.num_lanes)
    out = run_levels(ctx, ctx.space.from_generated(to_box(z), ctx.rng), True)
    stats = sampler.update(z, comps, out["lane_tracked"])
    mixture = {f"rsdr_{key}": before[key] for key in MIXTURE}
    return {**out, **stats, "replay": 1, **mixture}


def paired_iteration(ctx: TrainContext, it: int) -> dict[str, Any]:
    adversary = ctx.adversary
    if adversary is None:
        raise ValueError("paired_iteration needs mode.curriculum=paired")
    lanes = ctx.cfg.num_lanes
    z = jax.random.normal(ctx.next_key(), (lanes, adversary.latent_dim))
    keys = jax.random.split(ctx.next_key(), lanes)
    theta, log_prob = adversary.sample(adversary.generator, z, keys)
    levels = ctx.space.from_generated(np.asarray(theta), ctx.rng)
    out = run_pair(ctx, levels, True, it)
    regret = jnp.asarray(out["score"])
    gen_loss = adversary.update(z, theta, log_prob, regret)
    return {**out, "replay": 1, "gen_loss": gen_loss}


def qd_archive(ctx: TrainContext) -> Archive:
    if ctx.qd is None:
        raise ValueError("qd_iteration needs mode.curriculum=qd")
    if not isinstance(ctx.space, ParamSpace):
        raise TypeError("QD's capability axes need level_space=param")
    return ctx.qd


def qd_success(ctx: TrainContext, out: dict[str, Any]) -> np.ndarray:
    """What QD's fitness and mastery read: command tracking, or the
    `min_travel` success (`qd_travel`)."""
    if ctx.cfg.mode.qd_success == Success.travel:
        return out["lane_success"]
    return out["lane_tracked"]


def learned_stone(
    ctx: TrainContext, archive: Archive, parent: int
) -> np.ndarray:
    """Of `STONE_CANDIDATES` ACCEL mutations of the `parent` slot's level
    the first whose cell is in its slot one magnitude bin up, else the one
    in its slot with the highest bin, else the first."""
    cell = archive.cells(np.array([parent]))[0]
    slot, magnitude = cell // (archive.bins * BACKGROUND), cell // BACKGROUND
    candidates = np.stack(
        [mutate(ctx, archive.levels[parent]) for _ in range(STONE_CANDIDATES)]
    )
    cells = archive.describe(candidates)
    same = cells // (archive.bins * BACKGROUND) == slot
    up = np.flatnonzero(same & (cells // BACKGROUND == magnitude + 1))
    if len(up):
        return candidates[up[0]]
    if same.any():
        return candidates[same][np.argmax(cells[same])]
    return candidates[0]


def qd_stone(
    ctx: TrainContext, archive: Archive, parent: int, axis: int
) -> np.ndarray:
    space = ctx.space
    assert isinstance(space, ParamSpace)
    if archive.descriptor is None:
        level = archive.levels[parent]
        return stepping_stone(space, level, axis, archive.bins, ctx.rng)
    return learned_stone(ctx, archive, parent)


def qd_cross(
    ctx: TrainContext, archive: Archive, pair: tuple[int, int]
) -> np.ndarray:
    a, b = archive.levels[pair[0]], archive.levels[pair[1]]
    if archive.descriptor is None:
        return crossover(a, b, ctx.rng)
    return uniform_crossover(a, b, ctx.rng)


def qd_children(
    ctx: TrainContext, archive: Archive, n: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """`n` children, lane j on axis j mod len(AXES): the last
    `round(qd_cross_frac x n)` lanes, and with `qd_cross_frac` > 0 the
    stepping-stone lanes of an axis whose every bin is mastered, are
    crossovers of two mastered levels of different axes; else (or without
    such a pair) a stepping stone of a random level from the bin below the
    axis' frontier, else (no mastered bin below it, or `qd_stepping` off)
    the ACCEL mutation of a random level of the axis (of the archive when
    the axis is empty). Returns the children, their (first) parents' IDs
    and how many are stepping stones and crossovers."""
    mode, rng = ctx.cfg.mode, ctx.rng
    frontier = archive.frontier(mode.qd_mastery)
    filled = np.flatnonzero(archive.filled)
    cross = round(mode.qd_cross_frac * n)
    children, parents, stones, crosses = [], [], 0, 0
    for j in range(n):
        axis = j % len(AXES)
        below = frontier[axis] - 1
        topped = mode.qd_stepping and frontier[axis] == archive.bins
        pair = None
        if j >= n - cross or (mode.qd_cross_frac > 0 and topped):
            pair = archive.cross_parents(mode.qd_mastery, rng)
        if mode.qd_stepping and 0 <= below < archive.bins - 1:
            slots = archive.bin_slots(axis, below)
        else:
            slots = filled[:0]
        if pair is not None:
            slot = pair[0]
            child = qd_cross(ctx, archive, pair)
            crosses += 1
        elif len(slots):
            slot = rng.choice(slots)
            child = qd_stone(ctx, archive, slot, axis)
            stones += 1
        else:
            own = filled[archive.axes(filled) == axis]
            slot = rng.choice(own if len(own) else filled)
            child = mutate(ctx, archive.levels[slot])
        children.append(child)
        parents.append(archive.level_ids[slot])
    shape = (0, *ctx.space.shape)
    out = np.stack(children) if children else np.zeros(shape)
    return out, np.array(parents, dtype=np.int64), stones, crosses


def qd_explore(
    ctx: TrainContext, archive: Archive, buffer: LevelBuffer, it: int
) -> dict[str, Any]:
    """Score children plus `qd_fresh_frac` of the lanes fresh easy levels
    (all fresh while the archive is empty), no training, and insert them."""
    mode, lanes = ctx.cfg.mode, ctx.cfg.num_lanes
    fresh = round(mode.qd_fresh_frac * lanes) if len(archive) else lanes
    children, parents, stones, crosses = qd_children(
        ctx, archive, lanes - fresh
    )
    levels = np.concatenate([children, easy_levels(ctx, fresh)])
    parents = np.concatenate([parents, np.full(fresh, -1, np.int64)])
    out = run_levels(ctx, levels, train=False)
    success = qd_success(ctx, out)
    ids = buffer.new_ids(lanes)
    fit = qd_pretrain(ctx, archive, levels, it)
    inserted = archive.add(levels, success, ids, parents, it)
    origin = np.where(parents == -1, 0, 2).astype(np.uint8)
    return {
        **out,
        "score": success * (1 - success),
        "replay": 0,
        "lane_level_id": ids,
        "lane_parent_id": parents,
        "lane_origin": origin,
        "lane_qd_cell": archive.describe(levels),
        "qd/inserted": float(inserted),
        "qd/stepping": float(stones),
        "qd/cross": float(crosses),
        "qd/fill": float(lanes - fresh - stones - crosses),
        "qd/fresh": float(fresh),
        **fit,
    }


def qd_pretrain(
    ctx: TrainContext, archive: Archive, levels: np.ndarray, it: int
) -> dict[str, float]:
    """A learned descriptor remembers the scored levels and, before the
    first insert, fits on them and its uniform prior."""
    descriptor = archive.descriptor
    if descriptor is None:
        return {}
    descriptor.remember(levels)
    if descriptor.fitted_at >= 0:
        return {}
    return descriptor.fit(archive.levels[archive.filled], ctx.rng, it)


def qd_retrain(
    ctx: TrainContext, archive: Archive, it: int
) -> dict[str, float]:
    """Every `RETRAIN_EVERY` iterations: refit the learned descriptor on
    its prior, the recent and the archived levels, rebuild the archive
    and log the latents' rank correlations with the hand axes."""
    descriptor = archive.descriptor
    if descriptor is None or not descriptor.due(it):
        return {}
    stats = descriptor.fit(archive.levels[archive.filled], ctx.rng, it)
    archive.rebuild()
    levels = archive.levels[archive.filled]
    return {**stats, **descriptor.correlations(levels)}


def qd_iteration(
    ctx: TrainContext, buffer: LevelBuffer, it: int
) -> dict[str, Any]:
    """QD: replay (train on archive levels, axis-balanced unless
    `qd_balance` is off, and refresh their success) or explore
    (`qd_explore`); IDs from the level buffer, which stays empty."""
    archive, mode, rng = qd_archive(ctx), ctx.cfg.mode, ctx.rng
    fit = qd_retrain(ctx, archive, it)
    if not len(archive) or rng.random() >= mode.replay_prob:
        out = qd_explore(ctx, archive, buffer, it)
        return {**out, **fit, **archive.stats(mode.qd_mastery)}
    lanes = ctx.cfg.num_lanes
    slots = archive.sample(
        rng,
        lanes,
        it,
        mode.replay_temperature,
        mode.replay_staleness,
        mode.qd_balance,
    )
    out = run_levels(ctx, archive.levels[slots], train=True)
    success = qd_success(ctx, out)
    archive.update(slots, success, it)
    axes = archive.axes(slots)
    share = {
        f"qd/replay_share/{name}": float(np.mean(axes == a))
        for a, (name, _, _) in enumerate(AXES)
    }
    ids, parents = archive.level_ids[slots], archive.parent_ids[slots]
    return {
        **out,
        "score": success * (1 - success),
        "replay": 1,
        **lineage(ids, parents, 1),
        "lane_qd_cell": archive.cells(slots),
        "qd/replay_background": float(
            np.mean(archive.cells(slots) % BACKGROUND)
        ),
        **share,
        **fit,
        **archive.stats(mode.qd_mastery),
    }


# curricula with their own iteration over the level buffer's IDs
OWN_BUFFER = {Curriculum.path: path_iteration, Curriculum.qd: qd_iteration}


def run_iteration(
    ctx: TrainContext, buffer: LevelBuffer, it: int
) -> dict[str, Any]:
    curriculum = ctx.cfg.mode.curriculum
    if curriculum in OWN_BUFFER:
        return OWN_BUFFER[curriculum](ctx, buffer, it)
    if curriculum in BUFFERED:
        return accel_iteration(ctx, buffer, it)
    if curriculum == Curriculum.paired:
        return paired_iteration(ctx, it)
    if curriculum == Curriculum.terrain_cl:
        return terrain_iteration(ctx)
    if curriculum == Curriculum.doraemon:
        return doraemon_iteration(ctx)
    if curriculum == Curriculum.rsdr:
        return rsdr_iteration(ctx)
    if curriculum in CONTROLS:
        return control_iteration(ctx, it)
    levels = dr_levels(ctx, curriculum)
    return {**run_levels(ctx, levels, train=True), "replay": 1}
