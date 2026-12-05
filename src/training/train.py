import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import wandb

from config.schema import PAIRED, TrainConfig, as_dict
from training.budget import iteration_steps
from training.buffer import LevelBuffer
from training.build import build, check_config
from training.context import TrainContext
from training.curricula import run_iteration
from training.evaluate import EvalBatch, evaluate
from training.metrics import level_composition
from training.provenance import run_provenance
from training.snapshots import (
    save_policy,
    save_snapshot,
    snapshot_directory,
    snapshot_schedule,
)
from training.summary import SummaryWindow, TrainingSummary, write_summary
from training.trace import TraceRecorder, trace_path

EVAL_SEED = 1234


class StepCounter:
    def __init__(self, cfg: TrainConfig) -> None:
        self.per_iteration = iteration_steps(cfg)
        # the PAIRED antagonist simulates (and trains on) the same levels
        self.sims_per_iteration = 2 if cfg.mode.curriculum in PAIRED else 1
        self.env_steps = 0
        self.sim_steps = 0
        self.student_train_steps = 0

    def add(self, replay: int) -> None:
        self.env_steps += self.per_iteration
        self.sim_steps += self.sims_per_iteration * self.per_iteration
        # replay == 1 exactly when the student's PPO updated on this data
        self.student_train_steps += replay * self.per_iteration


def iteration_log(
    ctx: TrainContext, out: dict[str, Any], buffer: LevelBuffer
) -> dict[str, Any]:
    """The iteration's wandb row, minus the step and timing counters."""
    regret = np.asarray(out.pop("regret"))
    out["level_roughness_m"] = float(np.mean(out.pop("lane_roughness")))
    out.update(level_composition(ctx.space, out.pop("levels")))
    # per-lane arrays stay out of the row (the curriculum trace keeps them)
    for key in [k for k in out if k.startswith("lane_")] + ["score"]:
        out.pop(key)
    scores = buffer.scores
    return {
        **out,
        "regret_mean": float(regret.mean()),
        "regret_max": float(regret.max()),
        "buffer_size": len(buffer),
        "buffer_score_mean": float(scores.mean()) if len(buffer) else 0.0,
    }


def make_recorder(
    ctx: TrainContext, config: dict[str, Any]
) -> TraceRecorder | None:
    """The curriculum trace when it will be written beside the checkpoint."""
    cfg = ctx.cfg
    if not (cfg.curriculum_trace and cfg.checkpoint_dir):
        return None
    lanes = ctx.terrain or ctx.control
    columns = None if lanes is None else lanes.columns
    return TraceRecorder(config, columns, ctx.terrain is not None)


def save_checkpoint(
    ctx: TrainContext,
    summary: TrainingSummary | None,
    trace: TraceRecorder | None,
) -> None:
    cfg = ctx.cfg
    if not cfg.checkpoint_dir:
        return
    path = Path(cfg.checkpoint_dir) / f"{cfg.name}.pkl"
    # a replaced checkpoint must not keep the previous run's trace
    trace_path(path).unlink(missing_ok=True)
    save_policy(ctx, path)
    if summary is not None:
        write_summary(path, summary)
    if trace is not None and len(trace):
        try:
            trace.save(trace_path(path))
        except OSError as error:
            logging.getLogger(__name__).warning(
                "Could not save curriculum trace %s: %s",
                trace_path(path),
                error,
            )


def record_eval(
    ctx: TrainContext, it: int, env_steps: int, trace: TraceRecorder | None
) -> dict[str, float]:
    episodes: list[EvalBatch] | None = [] if trace is not None else None
    metrics = evaluate(ctx, np.random.default_rng(EVAL_SEED), episodes)
    if trace is not None:
        trace.add_eval(it, env_steps, metrics, episodes)
    return metrics


def train(cfg: TrainConfig, mode_name: str) -> None:
    check_config(cfg)
    snapshots = snapshot_schedule(cfg)
    directory = snapshot_directory(cfg.name) if snapshots else None
    launch = time.time()
    # its checks (arena, donor) fail before a wandb run exists
    ctx = build(cfg)
    config = as_dict(cfg)
    config["snapshot_dir"] = str(directory) if directory is not None else None
    config["provenance"] = run_provenance(
        ctx.env.base._backend, ctx.student.params.policy
    )
    run = wandb.init(
        entity=cfg.entity or None,
        project=cfg.project,
        name=cfg.name,
        tags=["brax-ued", mode_name, cfg.robot.name, *cfg.tags],
        config=config,
    )
    buffer = LevelBuffer(cfg.mode.buffer_size)
    steps = StepCounter(cfg)
    it, start = 0, time.time()
    window = SummaryWindow()
    trace = make_recorder(ctx, config)
    while steps.env_steps < cfg.num_timesteps:
        out = run_iteration(ctx, buffer, it)
        steps.add(out["replay"])
        if trace is not None:
            trace.add(out, steps.env_steps)
        row = iteration_log(ctx, out, buffer)
        window.add(row)
        log = {
            "env_steps": steps.env_steps,
            "iteration": it,
            **row,
            "steps_per_sec": steps.env_steps / (time.time() - start),
            "sim_steps": steps.sim_steps,
            "student_train_steps": steps.student_train_steps,
            "elapsed_s": time.time() - launch,
        }
        last = steps.env_steps >= cfg.num_timesteps
        if it % cfg.eval_every == 0 or last:
            log.update(record_eval(ctx, it, steps.env_steps, trace))
        if directory is not None and it in snapshots:
            path = save_snapshot(ctx, directory, it)
            if trace is not None and path is not None:
                trace.add_snapshot(it, steps.env_steps, path)
        run.log(log)
        rounded = {
            k: round(v, 3) if isinstance(v, float) else v
            for k, v in log.items()
        }
        print(rounded, flush=True)
        it += 1
    summary = window.summary(steps.env_steps, time.time() - launch)
    save_checkpoint(ctx, summary, trace)
    run.summary["final/elapsed_h"] = (time.time() - launch) / 3600
    run.summary["final/sim_steps"] = steps.sim_steps
    run.summary["final/student_train_steps"] = steps.student_train_steps
    run.finish()
