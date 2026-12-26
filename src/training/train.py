import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import wandb

from config.schema import TrainConfig, as_dict
from training.buffer import LevelBuffer
from training.build import build, check_config
from training.context import TrainContext
from training.curricula import run_iteration
from training.descriptor import descriptor_path
from training.evaluate import EvalBatch, evaluate
from training.metrics import level_composition
from training.provenance import run_provenance
from training.restart import replaces_curriculum
from training.snapshots import (
    save_policy,
    save_snapshot,
    snapshot_directory,
    snapshot_schedule,
)
from training.state import (
    Counters,
    TrainingState,
    mode_buffer,
    save_state,
    state_directory,
    state_schedule,
)
from training.summary import SummaryWindow, TrainingSummary, write_summary
from training.trace import (
    DORAEMON_BETA,
    RSDR_MIXTURE,
    TraceRecorder,
    trace_path,
)

EVAL_SEED = 1234


@dataclass
class Session:
    ctx: TrainContext
    config: dict[str, Any]
    buffer: LevelBuffer
    steps: Counters
    window: SummaryWindow
    trace: TraceRecorder | None
    elapsed: float


def iteration_log(
    ctx: TrainContext, out: dict[str, Any], buffer: LevelBuffer
) -> dict[str, Any]:
    """The iteration's wandb row, minus the step and timing counters."""
    regret = np.asarray(out.pop("regret"))
    out["level_roughness_m"] = float(np.mean(out.pop("lane_roughness")))
    out.update(level_composition(ctx.space, out.pop("levels")))
    # per-lane arrays, DORAEMON's Beta and RSDR's mixture stay out of the
    # row (the curriculum trace keeps them)
    for key in [k for k in out if k.startswith("lane_")] + ["score"]:
        out.pop(key)
    for key in (*DORAEMON_BETA, *RSDR_MIXTURE):
        out.pop(key, None)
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
    descriptor_path(path).unlink(missing_ok=True)
    save_policy(ctx, path)
    descriptor = ctx.qd.descriptor if ctx.qd else None
    if descriptor is not None and descriptor.fitted_at >= 0:
        descriptor.save(descriptor_path(path))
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


def start_session(
    cfg: TrainConfig, directory: Path | None, state: TrainingState | None
) -> Session:
    fork = cfg.fork_from is not None
    replace = (
        state is not None and fork and replaces_curriculum(state.config, cfg)
    )
    ctx = build(
        cfg,
        control_state=state.curriculum.control
        if state and not replace
        else None,
        fork_streams=state.streams if state and replace else None,
    )
    buffer = state.restore(ctx, replace) if state else mode_buffer(cfg)
    config = as_dict(cfg)
    config["snapshot_dir"] = str(directory) if directory is not None else None
    config["provenance"] = run_provenance(
        ctx.env.base._backend, ctx.student.params.policy
    )
    if state is not None:
        provenance = config["provenance"]
        state.check_commit(
            cfg, provenance["git_commit"], provenance["git_dirty"]
        )
    if state is not None and fork:
        config["fork"] = {
            "iteration": state.counters.iteration,
            "state": str(Path(str(cfg.fork_from)).resolve()),
            "parent": state.config["name"],
        }
    elif state is not None and state.trace is not None:
        parent_meta = json.loads(state.trace.meta)
        if "fork" in parent_meta:
            config["fork"] = parent_meta["fork"]
    trace = make_recorder(ctx, config)
    if state is None:
        return Session(
            ctx,
            config,
            buffer,
            Counters(),
            SummaryWindow(),
            trace,
            0.0,
        )
    if trace is not None and state.trace is not None:
        checkpoint = Path(str(cfg.checkpoint_dir)) / f"{cfg.name}.pkl"
        trace = trace.continue_from(
            state.trace,
            state.checkpoint_parent,
            checkpoint.parent.resolve(),
            fork=fork,
        )
    return Session(
        ctx, config, buffer, state.counters, state.window, trace, state.elapsed
    )


def train(cfg: TrainConfig, mode_name: str) -> None:
    state = (
        TrainingState.read(cfg)
        if cfg.resume is not None or cfg.fork_from is not None
        else None
    )
    check_config(cfg)
    saves = state_schedule(cfg)
    states = state_directory(cfg) if saves else None
    snapshots = snapshot_schedule(cfg)
    directory = snapshot_directory(cfg.name) if snapshots else None
    launch = time.time()
    session = start_session(cfg, directory, state)
    del state
    launch -= session.elapsed
    ctx, config = session.ctx, session.config
    run = wandb.init(
        entity=cfg.entity or None,
        project=cfg.project,
        name=cfg.name,
        tags=["brax-ued", mode_name, cfg.robot.name, *cfg.tags],
        config=config,
    )
    buffer, steps = session.buffer, session.steps
    trace, window = session.trace, session.window
    start, initial_steps = time.time(), steps.env_steps
    while steps.env_steps < cfg.num_timesteps:
        it = steps.iteration
        out = run_iteration(ctx, buffer, it)
        steps.add(cfg, out["replay"])
        if trace is not None:
            trace.add(out, steps.env_steps)
        row = iteration_log(ctx, out, buffer)
        window.add(row)
        log = {
            "env_steps": steps.env_steps,
            "iteration": it,
            **row,
            "steps_per_sec": (steps.env_steps - initial_steps)
            / (time.time() - start),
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
        run.log(log, step=it, commit=True)
        rounded = {
            k: round(v, 3) if isinstance(v, float) else v
            for k, v in log.items()
        }
        print(rounded, flush=True)
        if states is not None and steps.iteration in saves:
            save_state(
                states,
                ctx,
                buffer,
                steps,
                time.time() - launch,
                window,
                trace,
                config["provenance"],
            )
    summary = window.summary(steps.env_steps, time.time() - launch)
    save_checkpoint(ctx, summary, trace)
    run.summary["final/elapsed_h"] = (time.time() - launch) / 3600
    run.summary["final/sim_steps"] = steps.sim_steps
    run.summary["final/student_train_steps"] = steps.student_train_steps
    run.finish()
