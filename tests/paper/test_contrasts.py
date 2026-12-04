import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import ttest_ind

from paper.contrasts import add_auc, contrast_table, welch
from paper.labels import method_label
from paper.runs import Run
from paper.stats import stats

D025 = "random/d0.25/success_rate"
EVAL = "eval/d0.25/success_rate"
AUC = f"auc/{EVAL}"


@pytest.mark.parametrize("values", [[0.6, 0.62, 0.66], [0.0, 0.0, 0.0]])
def test_welch_matches_independent_unequal_variance_tests(values) -> None:
    x = np.array(values)
    y = np.array([0.4, 0.6, 0.45, 0.7, 0.5])
    result = welch(x, y, 0.03)
    assert result["degenerate"] is False
    ref = ttest_ind(x, y, equal_var=False)
    assert (result["n_x"], result["n_y"]) == (3, 5)
    assert result["mean_x"] == pytest.approx(x.mean())
    assert result["mean_y"] == pytest.approx(y.mean())
    assert result["diff"] == pytest.approx(x.mean() - y.mean())
    assert result["p"] == pytest.approx(ref.pvalue)
    for level in (90, 95):
        assert result[f"ci{level}"] == pytest.approx(
            ref.confidence_interval(level / 100)
        )
    lower = ttest_ind(x, y - 0.03, equal_var=False, alternative="greater")
    upper = ttest_ind(x, y + 0.03, equal_var=False, alternative="less")
    assert result["tost_p"] == pytest.approx(max(lower.pvalue, upper.pvalue))


@pytest.mark.parametrize(
    "spread,shift,equivalent,different,label",
    [
        (0.001, 0.0, True, False, "equivalent"),
        (0.001, 0.2, False, True, "different"),
        (0.1, 0.0, False, False, "inconclusive"),
        (0.001, 0.01, True, True, "different and equivalent"),
    ],
)
def test_independent_decisions(spread, shift, equivalent, different, label):
    y = 0.5 + spread * np.arange(-2, 3)
    result = welch(y + shift, y, 0.03)
    assert result["equivalent"] is equivalent
    assert result["different"] is different
    row = dict(robot="go1", x="cl_yoked", y="cl_matched", metric=D025, **result)
    assert label in contrast_table([row], 0.03)


def test_single_seed_has_only_descriptive_statistics():
    result = welch(np.array([0.8]), np.array([0.5, 0.7]), 0.03)
    assert result["diff"] == pytest.approx(0.2)
    for key in ("ci95", "ci90", "p", "tost_p", "equivalent", "different"):
        assert result[key] is None


@pytest.mark.parametrize("shift,tost_p", [(0, 0), (0.03, 0.5), (0.1, 1)])
def test_two_constant_groups(shift, tost_p):
    result = welch(np.full(3, shift), np.zeros(5), 0.03)
    assert result["ci95"] == result["ci90"] == [shift, shift]
    assert result["p"] == int(shift == 0)
    assert result["tost_p"] == tost_p
    assert result["degenerate"] is True
    row = dict(robot="go1", x="x", y="y", metric=D025, **result)
    assert "degenerate (zero variance)" in contrast_table([row], 0.03)


def test_auc_uses_common_robot_budget_and_actual_curve_knots():
    x = Run("go1", "x", 0, {}, {})
    y = Run("go1", "y", 1, {}, {})
    z = Run("spot", "x", 0, {}, {})
    history = {
        "exp_x_seed0": {"eval": {"env_steps": [1, 2, 6], EVAL: [0, 1, 0]}},
        "exp_y_seed1": {"eval": {"env_steps": [0, 4], EVAL: [0.2, 0.6]}},
        "other_x_seed0": {"eval": {"env_steps": [0, 8], EVAL: [1, 0]}},
    }
    assert add_auc([x, y], "exp", history, [AUC]) == 4
    assert add_auc([z], "other", history, [AUC]) == 8
    assert x.metrics[AUC] == pytest.approx((0.5 + 1.5) / 4)
    assert y.metrics[AUC] == pytest.approx(0.4)
    assert z.metrics[AUC] == pytest.approx(0.5)


@pytest.mark.parametrize("with_history", [False, True])
def test_stats_writes_contrasts(
    with_history: bool,
    tmp_path: Path,
    compose_cfg: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    runs = [
        Run("go1", method, i, {D025: v, "suite/success_rate": v}, {})
        for method, values in [
            ("cl_yoked", [0.3, 0.4]),
            ("cl_matched", [0.5, 0.7]),
        ]
        for i, v in enumerate(values)
    ]
    monkeypatch.setattr("paper.stats.load_runs", lambda *_: runs)
    path = tmp_path / "history.json"
    if with_history:
        path.write_text(
            json.dumps(
                {
                    f"exp_{r.train_name}": {
                        "eval": {
                            "env_steps": [0, 10],
                            EVAL: [0, r.metrics[D025]],
                        }
                    }
                    for r in runs
                }
            )
        )
    cfg = compose_cfg(
        "paper_stats",
        "eval_dir=synthetic",
        f"out={tmp_path}",
        "prefixes={wojtek:null,go1:exp,go2:null,barkour:null,spot:null}",
        "reps=25",
        "poi_reps=25",
        "pairs=[[cl_yoked,cl_matched]]",
        f"contrast_metrics=[{D025},{AUC}]",
        "contrasts=[[cl_yoked,cl_matched],[terrain_cl,cl_yoked]]",
        f"history={path}" if with_history else "history=null",
    )
    stats(cfg)
    report = json.loads((tmp_path / "contrasts.json").read_text())
    rows = {r["metric"]: r for r in report["contrasts"]}
    assert rows[D025]["diff"] == pytest.approx(-0.25)
    assert report["margin"] == 0.03
    assert any(r["x"] == "terrain_cl" for r in report["skipped"])
    if with_history:
        assert rows[AUC]["diff"] == pytest.approx(-0.125)
        assert report["auc_end_steps"] == {"go1": 10}
    else:
        assert AUC not in rows
        assert "history" in capsys.readouterr().out
    table = (tmp_path / "contrasts.tex").read_text()
    assert r"\begin{tabular}" in table and method_label("cl_yoked") in table


def test_tied_means_write_contrasts_before_aggregate_normalisation(
    compose_cfg: Callable[..., Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = [
        Run("spot", method, seed, {D025: 0.6}, {})
        for method in ("cl_static", "cl_scheduled")
        for seed in range(3)
    ]
    monkeypatch.setattr("paper.stats.load_runs", lambda *_: runs)
    cfg = compose_cfg(
        "paper_stats",
        "eval_dir=synthetic",
        f"out={tmp_path}",
        "prefixes={wojtek:null,go1:null,go2:null,barkour:null,spot:exp}",
        f"contrast_metrics=[{D025}]",
        "margin=0.01",
    )
    with pytest.raises(ValueError, match="normalisation is undefined"):
        stats(cfg)
    report = json.loads((tmp_path / "contrasts.json").read_text())
    (row,) = report["contrasts"]
    assert row["degenerate"] and row["equivalent"] and not row["different"]
    assert "0.01" in (tmp_path / "contrasts.tex").read_text()
