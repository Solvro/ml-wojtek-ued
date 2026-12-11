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
)
from training.buffer import LevelBuffer
from training.context import TrainContext
from training.controls import CONTROLS
from training.iteration import run_levels
from training.paired import bc_coefs, paired_regret
from training.progress import learning_progress, unvisited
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
        mutates = (Curriculum.accel, Curriculum.paired_evo)
        if cfg.mode.curriculum in mutates:
            ctx.children = np.stack([mutate(ctx, level) for level in levels])
            ctx.child_parent_ids = level_ids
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


def run_iteration(
    ctx: TrainContext, buffer: LevelBuffer, it: int
) -> dict[str, Any]:
    curriculum = ctx.cfg.mode.curriculum
    if curriculum in BUFFERED:
        return accel_iteration(ctx, buffer, it)
    if curriculum == Curriculum.paired:
        return paired_iteration(ctx, it)
    if curriculum == Curriculum.terrain_cl:
        return terrain_iteration(ctx)
    if curriculum == Curriculum.doraemon:
        return doraemon_iteration(ctx)
    if curriculum in CONTROLS:
        return control_iteration(ctx, it)
    levels = dr_levels(ctx, curriculum)
    return {**run_levels(ctx, levels, train=True), "replay": 1}
