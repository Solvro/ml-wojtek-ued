"""Eval-ready policy checkpoints at evenly spaced training iterations."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from brax.io import model as brax_model

from config.schema import TrainConfig
from robots.record import record_path, robot_record, write_record
from training.budget import run_iterations
from training.context import TrainContext


def snapshot_schedule(cfg: TrainConfig) -> set[int]:
    """Zero-based iterations that finish each fraction of the run budget."""
    if cfg.num_snapshots < 0:
        raise ValueError(f"num_snapshots={cfg.num_snapshots} must be >= 0")
    if not cfg.checkpoint_dir:
        return set()
    total = run_iterations(cfg)
    count = min(total, cfg.num_snapshots)
    # ceil(j * total / count) completed iterations, counted from one
    return {(j * total - 1) // count for j in range(1, count + 1)}


def snapshot_directory(name: str) -> Path:
    """Relative to the final checkpoint. Even a retry has its own policies."""
    return Path(f"{Path(name).name}.snapshots") / uuid4().hex


def save_policy(ctx: TrainContext, path: Path) -> None:
    """The same inference params and matching robot record for any policy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    brax_model.save_params(str(path), ctx.student.inference_params())
    write_record(path, robot_record(ctx.cfg, ctx.env.base))


def save_snapshot(ctx: TrainContext, directory: Path, iteration: int) -> None:
    cfg = ctx.cfg
    assert cfg.checkpoint_dir is not None
    run = Path(cfg.checkpoint_dir) / cfg.name
    path = run.parent / directory / f"{run.name}_snapshot_{iteration}.snapshot"
    path.parent.mkdir(parents=True, exist_ok=True)
    # A visible policy is complete and its robot record is already in place.
    with TemporaryDirectory(dir=path.parent) as stage:
        staged = Path(stage) / path.name
        save_policy(ctx, staged)
        record_path(staged).replace(record_path(path))
        staged.replace(path)
