import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import ttest_ind

from paper.contrasts import add_auc, contrast_table, welch, write_contrasts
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
    with pytest.warns(UserWarning, match=r"shared AUC ends at 4 steps"):
        assert add_auc([x, y], "exp", history, [AUC]) == 4
    assert add_auc([z], "other", history, [AUC]) == 8
    assert x.metrics[AUC] == pytest.approx((0.5 + 1.5) / 4)
    assert y.metrics[AUC] == pytest.approx(0.4)
    assert z.metrics[AUC] == pytest.approx(0.5)


@pytest.mark.parametrize("short_end", [200, 999])
def test_auc_warns_when_most_runs_end_early(short_end):
    runs = [
        Run("go1", "x", 0, {}, {}),
        Run("go1", "x", 1, {}, {}),
        Run("go1", "y", 0, {}, {}),
    ]
    ends = [short_end, short_end, 1000]
    history = {
        f"exp_{run.train_name}": {"eval": {"env_steps": [0, end], EVAL: [0, 1]}}
        for run, end in zip(runs, ends, strict=True)
    }
    with pytest.warns(UserWarning) as caught:
        end = add_auc(runs, "exp", history, [AUC], [["x", "y"]])
    assert end == short_end
    assert runs[-1].metrics[AUC] == pytest.approx(short_end / 2000)
    message = str(caught[0].message)
    assert f"shared AUC ends at {short_end} steps" in message
    for run, last in zip(runs, ends, strict=True):
        assert f"exp_{run.train_name} at {last} steps" in message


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
        "prefixes={wojtek:null,go1:exp,go2:null,lite3:null,barkour:null,spot:null}",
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
        "prefixes={wojtek:null,go1:null,go2:null,lite3:null,barkour:null,spot:exp}",
        f"contrast_metrics=[{D025}]",
        "margin=0.01",
    )
    with pytest.raises(ValueError, match="normalisation is undefined"):
        stats(cfg)
    report = json.loads((tmp_path / "contrasts.json").read_text())
    (row,) = report["contrasts"]
    assert row["degenerate"] and row["equivalent"] and not row["different"]
    assert "0.01" in (tmp_path / "contrasts.tex").read_text()


@pytest.mark.parametrize("bad_steps", [None, [100, 50], [100, 100]])
def test_bad_run_history_skips_seed_with_warning(bad_steps):
    x = Run("go1", "x", 0, {AUC: 0.9}, {})
    y = Run("go1", "y", 1, {}, {})
    history = {"exp_y_seed1": {"eval": {"env_steps": [0, 1000], EVAL: [0, 1]}}}
    if bad_steps is not None:
        history["exp_x_seed0"] = {
            "eval": {"env_steps": bad_steps, EVAL: [0, 1]}
        }
    with pytest.warns(UserWarning, match="exp_x_seed0"):
        assert add_auc([x, y], "exp", history, [AUC]) == 1000
    assert AUC not in x.metrics
    assert y.metrics[AUC] == pytest.approx(0.5)


def test_auc_span_uses_only_runs_contributing_to_a_comparison(
    tmp_path, compose_cfg
):
    budgets = [
        ("x", 0, 100),
        ("x", 1, 1000),
        ("y", 0, 1000),
        ("debug", 0, 20),
        ("orphan", 0, 15),
        ("no_curve", 0, 10),
    ]
    runs = [Run("go1", m, s, {}, {}) for m, s, _ in budgets]
    path = tmp_path / "history.json"
    history = {
        f"exp_{m}_seed{s}": {"eval": {"env_steps": [0, n], EVAL: [0, 1]}}
        for m, s, n in budgets
    }
    del history["exp_no_curve_seed0"]["eval"][EVAL]
    path.write_text(json.dumps(history))
    cfg = compose_cfg(
        "paper_stats",
        "eval_dir=synthetic",
        f"history={path}",
        f"contrast_metrics=[{AUC}]",
        "contrasts=[[x,y],[orphan,no_curve]]",
    )
    with pytest.warns(UserWarning) as caught:
        write_contrasts(cfg, {"go1": runs}, {"go1": "exp"}, tmp_path)
    assert any(
        "exp_x_seed0" in str(w.message)
        and "1000" in str(w.message)
        and "100 " in str(w.message)
        for w in caught
    )
    report = json.loads((tmp_path / "contrasts.json").read_text())
    assert report["auc_end_steps"] == {"go1": 100}
    (row,) = report["contrasts"]
    assert row["mean_x"] == pytest.approx((0.5 + 0.05) / 2)
    assert row["mean_y"] == pytest.approx(0.05)
    assert (row["n_x"], row["n_y"]) == (2, 1)


@pytest.mark.parametrize(
    ("contents", "entry"),
    [
        (None, None),
        ("{", None),
        ("[]", None),
        ('{"exp_x_seed0": null}', "exp_x_seed0"),
        ('{"exp_x_seed0": {"eval": []}}', "exp_x_seed0"),
        ('{"exp_x_seed0": {"eval": {"env_steps": ["oops"]}}}', "exp_x_seed0"),
    ],
)
def test_bad_history_file_names_source_and_invalid_entry(
    tmp_path, compose_cfg, contents, entry
):
    path = tmp_path / "histories.json"
    if contents is not None:
        path.write_text(contents)
    cfg = compose_cfg(
        "paper_stats",
        "eval_dir=synthetic",
        f"history={path}",
        f"contrast_metrics=[{AUC}]",
        "contrasts=[[x,y]]",
    )
    runs = [Run("go1", m, 0, {}, {}) for m in ("x", "y")]
    with pytest.raises((TypeError, ValueError, FileNotFoundError)) as error:
        write_contrasts(cfg, {"go1": runs}, {"go1": "exp"}, tmp_path)
    assert str(path) in str(error.value)
    if entry:
        assert entry in str(error.value)
