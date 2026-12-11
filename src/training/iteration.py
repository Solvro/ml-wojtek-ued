import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from brax.training import types

from config.schema import Score
from hfield.level_space import mean_abs_height
from robots.scale import level_steps, min_travel
from training.context import TrainContext
from training.novelty import sample_pairs
from training.student import Student
from training.terrain_cl import DEMOTE_TRAVEL
from training.transition import PredictionErrors


@jax.jit
def commanded_motion(
    heading: jax.Array, displacement: jax.Array, command: jax.Array, dt: float
) -> tuple[jax.Array, jax.Array]:
    """Heading (rad) and planar displacement (m) of a robot that tracks
    `command` (env, step, (vx, vy, wz) in its body frame) exactly."""
    wz = command[..., 2]
    turned = heading[:, None] + dt * jnp.cumsum(wz, axis=1)
    yaw = turned - dt * wz
    vx, vy = command[..., 0], command[..., 1]
    cos, sin = jnp.cos(yaw), jnp.sin(yaw)
    velocity = jnp.stack([cos * vx - sin * vy, sin * vx + cos * vy], axis=-1)
    return turned[:, -1], displacement + dt * velocity.sum(axis=1)


class LaneTotals:
    """Per-env sums over one iteration's unrolls."""

    def __init__(self, n: int, dt: float) -> None:
        self.dt = dt
        self.regret = jnp.zeros(n)
        self.episode_return = jnp.zeros(n)
        self.first_return = jnp.zeros(n)
        self.alive = jnp.ones(n)
        self.fell_any = jnp.zeros(n)
        self.leaked = jnp.zeros(n, bool)
        self.cmd_heading = jnp.zeros(n)
        self.cmd_displacement = jnp.zeros((n, 2))
        self.bc_kl = jnp.zeros(())
        self.logs: list[dict[str, jax.Array]] = []

    def add(
        self,
        data: types.Transition,
        leaked: jax.Array,
        regret: jax.Array,
        bc_kl: jax.Array | None,
    ) -> None:
        log = data.extras["log"]
        self.regret = self.regret + regret
        if bc_kl is not None:
            self.bc_kl = self.bc_kl + bc_kl
        self.episode_return = self.episode_return + data.reward.sum(axis=1)
        # a terminated env restarts at its spawn on the same tile; only its
        # first episode counts, through the terminating step
        alive = self.alive[:, None] * jnp.cumprod(data.discount, axis=1)
        counted = jnp.concatenate([self.alive[:, None], alive[:, :-1]], axis=1)
        lived = (counted * data.reward).sum(axis=1)
        self.first_return = self.first_return + lived
        self.alive = alive[:, -1]
        self.fell_any = jnp.maximum(self.fell_any, log["fell"].max(axis=1))
        self.leaked = self.leaked | leaked.any(axis=1)
        self.cmd_heading, self.cmd_displacement = commanded_motion(
            self.cmd_heading, self.cmd_displacement, log["command"], self.dt
        )
        self.logs.append(jax.tree.map(jnp.mean, log))


def run_levels(
    ctx: TrainContext,
    levels: np.ndarray,
    train: bool,
    *,
    student: Student | None = None,
    teacher: Student | None = None,
    bc_coef: float | None = None,
) -> dict[str, Any]:
    """One outer iteration, level i on tile i (one lane each); a PPO update
    after every unroll when training. With a `teacher` (PAIRED), `bc_kl` =
    mean KL(teacher || student) over the observations; a `bc_coef` (0 on
    off-iterations) also adds `bc_coef` x that KL to every update. Under
    CENIE, `lane_pairs` = `novelty_pairs` state-action pairs per lane, an
    equal share from every unroll. Under TRACED, `lane_atpl` = each lane's
    transition prediction loss: the transition model's mean error over the
    lane's steps, each unroll's taken before the model's update on it."""
    env, cfg = ctx.env, ctx.cfg
    student = student or ctx.student
    ref = teacher.as_teacher() if teacher else None
    loss_ref = None if bc_coef is None else ref
    key = ctx.next_key()
    rendered = ctx.space.render(levels)
    hfield = ctx.assemble(jnp.asarray(rendered))
    tile_xy = ctx.layout.tile_xy(cfg.num_lanes, cfg.envs_per_lane)
    n = cfg.num_lanes * cfg.envs_per_lane
    dr_model, _ = env.sample_dr(ctx.next_key(), n)
    _, state = ctx.reset(jax.random.split(key, n), hfield, dr_model, tile_xy)
    start_xy = state.data.qpos[:, :2]
    totals = LaneTotals(n, env.travel.dt)
    updates: list[types.Metrics] = []
    unrolls = level_steps(cfg.robot, cfg.level_steps) // cfg.ppo.unroll_length
    pairs = [] if ctx.coverage is not None else None
    errors = prediction_errors(ctx, student, n)
    for _ in range(unrolls):
        state, data = ctx.unroll(
            student.inference_params(),
            state,
            ctx.next_key(),
            hfield,
            dr_model,
            deterministic=False,
            length=cfg.ppo.unroll_length,
        )
        if pairs is not None:
            pairs.append(
                sample_pairs(
                    ctx.next_key(),
                    student.normalizer,
                    data,
                    lanes=cfg.num_lanes,
                    per_lane=math.ceil(cfg.mode.novelty_pairs / unrolls),
                )
            )
        if errors is not None:
            errors.add(student.normalizer, data)
        if train:
            updates.append(
                student.train_step(data, ctx.next_key(), loss_ref, bc_coef)
            )
        bc_kl = None
        if ref is not None:
            bc_kl = student.bc_kl(
                student.params.policy,
                student.normalizer,
                ref,
                data.observation,
            )
        regret = student.regret(student.params, student.normalizer, data)
        xy = data.extras["log"]["xy"]
        leaked = ctx.layout.leaked(xy, tile_xy[:, None], env.travel.sensing)
        totals.add(data, leaked, regret, bc_kl)
    travel = jnp.linalg.norm(state.data.qpos[:, :2] - start_xy, axis=-1)
    out = summarize_lanes(ctx, totals, travel, unrolls)
    out.update(ppo_metrics(updates))
    out["lane_roughness"] = mean_abs_height(ctx.space.config, rendered)
    out["levels"] = levels
    if ref is not None:
        out["bc_kl"] = float(totals.bc_kl) / unrolls
    if pairs is not None:
        kept = jnp.concatenate(pairs, axis=1)
        out["lane_pairs"] = kept[:, : cfg.mode.novelty_pairs]
    out.update(lane_atpl(errors, cfg.num_lanes))
    return out


def prediction_errors(
    ctx: TrainContext, student: Student, envs: int
) -> PredictionErrors | None:
    """TRACED's transition model over this iteration; it follows the
    primary student only."""
    if ctx.transition is None or student is not ctx.student:
        return None
    return PredictionErrors(ctx.transition, envs)


def lane_atpl(
    errors: PredictionErrors | None, lanes: int
) -> dict[str, np.ndarray]:
    return {} if errors is None else {"lane_atpl": errors.lanes(lanes)}


def summarize_lanes(
    ctx: TrainContext, totals: LaneTotals, travel: jax.Array, unrolls: int
) -> dict[str, Any]:
    cfg = ctx.cfg
    lanes = cfg.num_lanes
    lane_regret = np.asarray(totals.regret.reshape(lanes, -1).mean(axis=1))
    lane_returns = np.asarray(totals.episode_return.reshape(lanes, -1))
    threshold = min_travel(cfg.robot, cfg.min_travel)
    success = np.asarray(
        (totals.fell_any == 0) & (travel >= threshold), dtype=float
    )
    lane_success = success.reshape(lanes, -1).mean(axis=1)
    # how far the commands asked to go (Terrain-CL demotion): travel is a
    # displacement too, so commanded turns shorten it as they shorten travel
    cmd_distance = jnp.linalg.norm(totals.cmd_displacement, axis=-1)
    # DORAEMON's success: no fall and at least legged_gym's share of the
    # commanded distance. The fixed threshold caps a perfect tracker on
    # flat ground below 0.5 on most Playground robots (slow and turning
    # commands never reach it)
    tracked = np.asarray(
        (totals.fell_any == 0) & (travel >= DEMOTE_TRAVEL * cmd_distance),
        dtype=float,
    )
    lane_regret = lane_regret / unrolls
    # SFL learnability: highest where the student sometimes succeeds
    learnability = lane_success * (1.0 - lane_success)
    log = jax.tree.map(lambda *x: float(np.mean(x)), *totals.logs)
    use_learnability = cfg.mode.score == Score.learnability
    return {
        "regret": lane_regret,
        "score": learnability if use_learnability else lane_regret,
        "lane_returns": lane_returns,
        # undiscounted return of each env's first episode on the level
        "lane_episode_return": lane_mean(totals.first_return, lanes),
        "lane_success": lane_success,
        "lane_tracked": tracked.reshape(lanes, -1).mean(axis=1),
        "lane_fall_rate": lane_mean(totals.fell_any, lanes),
        "lane_travel": lane_mean(travel, lanes),
        "lane_cmd_distance": lane_mean(cmd_distance, lanes),
        "train_success": float(success.mean()),
        "learnability_mean": float(learnability.mean()),
        "falls_per_step": log["fell"],
        "diverged_per_step": log["diverged"],
        "reward_per_step": log["reward"],
        "cmd_vx": log["cmd_vx"],
        "forward_vel": log["forward_vel"],
        "travel": float(travel.mean()),
        # envs whose feet or height scan reached another lane's level
        "tile_leak_frac": float(totals.leaked.mean()),
    }


def lane_mean(per_env: jax.Array, lanes: int) -> np.ndarray:
    return np.asarray(per_env.reshape(lanes, -1).mean(axis=1))


def ppo_metrics(updates: Sequence[types.Metrics]) -> dict[str, float]:
    """Iteration means of the unrolls' minibatch-averaged PPO metrics."""
    if not updates:
        return {}
    host = jax.device_get(updates)
    return {
        f"ppo/{key}": float(np.mean([update[key] for update in host]))
        for key in host[0]
    }
