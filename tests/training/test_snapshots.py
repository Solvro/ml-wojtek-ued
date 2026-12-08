from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from config.eval_name import check_eval_name
from config.schema import CONF_DIR
from paper.runs import load_runs
from training import snapshots
from training.snapshots import (
    save_snapshot,
    snapshot_directory,
    snapshot_schedule,
)

Compose = Callable[..., Any]


@pytest.mark.parametrize(
    ("count", "eval_every", "expected"),
    [
        (0, 1, set()),
        (1, 4, {6}),
        (3, 1, {2, 4, 6}),
        (3, 4, {4, 6}),
        (10, 4, {0, 4, 6}),
        (7, 10, {0, 6}),
    ],
)
def test_snapshot_schedule(
    compose_cfg: Compose, count: int, eval_every: int, expected: set[int]
) -> None:
    cfg = compose_cfg(
        "train",
        "mode=dr",
        "name=t",
        "num_timesteps=7",
        "num_lanes=1",
        "envs_per_lane=1",
        "level_steps=1",
        f"num_snapshots={count}",
        f"eval_every={eval_every}",
        "checkpoint_dir=policies",
    )
    assert snapshot_schedule(cfg) == expected
    cfg.checkpoint_dir = None
    assert snapshot_schedule(cfg) == set()
    cfg.num_snapshots = -1
    with pytest.raises(ValueError, match="num_snapshots"):
        snapshot_schedule(cfg)


def test_eval_names_keep_snapshots_out_of_final_runs(
    tmp_path: Path, compose_cfg: Compose
) -> None:
    name = "ued_go1_paired_evo_seed23"
    cfg = compose_cfg(
        "train", "mode=paired_evo", f"name={name}", f"checkpoint_dir={tmp_path}"
    )
    final = tmp_path / f"{name}.pkl"
    snapshot = (
        tmp_path / snapshot_directory(cfg.name) / f"{name}_snapshot_7.snapshot"
    )
    for path in (final, snapshot):
        ev = compose_cfg("eval", f"checkpoint={path}", f"out_dir={tmp_path}")
        check_eval_name(ev.checkpoint, ev.name)
        (tmp_path / f"{ev.name}.json").write_text("{}")
        np.savez(tmp_path / f"{ev.name}.npz")
    assert (tmp_path / f"{snapshot.stem}_eval.json").exists()
    assert (tmp_path / f"{name}_final_eval.json").exists()
    runs = load_runs(tmp_path, "go1", "ued_go1")
    assert [(r.method, r.seed) for r in runs] == [("paired_evo", 23)]
    for final_name in (f"{name}_final_eval", "ued_go1_dr_seed٢_final_eval"):
        with pytest.raises(ValueError, match="reserved"):
            check_eval_name(str(snapshot), final_name)


@pytest.mark.parametrize("failure", ["robot_record", "policy_publish"])
def test_rerun_and_interrupted_snapshot(
    failure: str,
    tmp_path: Path,
    compose_cfg: Compose,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = compose_cfg(
        "train", "mode=dr", "name=nested/run", f"checkpoint_dir={tmp_path}"
    )
    ctx: Any = SimpleNamespace(
        cfg=cfg,
        env=SimpleNamespace(base=None),
        student=SimpleNamespace(inference_params=lambda: "first policy"),
    )
    first = snapshot_directory(cfg.name)
    relative = save_snapshot(ctx, first, 3)
    assert relative == first / "run_snapshot_3.snapshot"
    checkpoint_dir = tmp_path / "nested"
    policy = checkpoint_dir / relative
    assert snapshots.brax_model.load_params(str(policy)) == "first policy"
    assert policy.with_suffix(".robot.yaml").is_file()
    second = snapshot_directory(cfg.name)
    assert first != second

    def interrupt(*_: Any) -> None:
        raise OSError("disk full")

    if failure == "robot_record":
        monkeypatch.setattr(snapshots, "write_record", interrupt)
    else:
        replace = Path.replace

        def fail_policy_publish(path: Path, target: Path) -> Path:
            if target.suffix == ".snapshot":
                raise OSError("disk full")
            return replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_policy_publish)
    assert save_snapshot(ctx, second, 3) is None
    assert "Could not save snapshot" in caplog.text
    assert "disk full" in caplog.text
    assert not list((checkpoint_dir / second).iterdir())
    assert snapshots.brax_model.load_params(str(policy)) == "first policy"


@pytest.mark.parametrize(
    ("overrides", "directory"),
    [
        ([], "eval"),
        (
            ["checkpoint=policies/run_snapshot_12.snapshot"],
            "run_snapshot_12_eval",
        ),
        (
            ["checkpoint=policies/run_snapshot_12.pkl"],
            "run_snapshot_12_final_eval",
        ),
        (["checkpoint=policies/run.pkl"], "run_final_eval"),
    ],
)
def test_eval_run_directory_without_explicit_name(
    overrides: list[str], directory: str
) -> None:
    with initialize_config_dir(config_dir=CONF_DIR, version_base="1.3"):
        cfg = compose("eval", overrides=overrides, return_hydra_config=True)
    assert cfg.hydra.run.dir == f"artifacts/hydra/{directory}"
