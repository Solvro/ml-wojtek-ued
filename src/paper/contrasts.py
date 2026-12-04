"""Independent-seed method contrasts and time-averaged training success."""

import json
import math
import warnings
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t

from config.schema import PaperStatsConfig
from paper.labels import ROBOT_LABEL, method_label
from paper.latex import tabular
from paper.runs import Run, collect


def _mean_variance(sample: np.ndarray) -> tuple[float, float]:
    # The floating-point mean of repeated decimals can differ from the value.
    if np.ptp(sample) == 0:
        return float(sample[0]), 0.0
    return float(sample.mean()), float(sample.var(ddof=1))


def welch(x: np.ndarray, y: np.ndarray, margin: float) -> dict[str, Any]:
    """Welch difference and TOST for two nonempty, finite seed samples."""
    nx, ny = len(x), len(y)
    mx, vx = _mean_variance(x)
    my, vy = _mean_variance(y)
    diff = mx - my
    result = {"n_x": nx, "n_y": ny, "mean_x": mx, "mean_y": my, "diff": diff}
    if min(nx, ny) < 2:
        return dict(
            **result,
            ci95=None,
            ci90=None,
            p=None,
            tost_p=None,
            degenerate=False,
            equivalent=None,
            different=None,
        )

    a, b = vx / nx, vy / ny
    se = math.sqrt(a + b)
    if se == 0:
        ci95 = ci90 = [diff, diff]
        p = float(diff == 0)
        # At a TOST boundary the one-sided tail tends to 1/2.
        if math.isclose(abs(diff), margin, rel_tol=1e-14):
            tost_p = 0.5
        else:
            tost_p = float(abs(diff) > margin)
    else:
        df = (a + b) ** 2 / (a**2 / (nx - 1) + b**2 / (ny - 1))
        w95, w90 = se * t.ppf([0.975, 0.95], df)
        ci95 = [diff - w95, diff + w95]
        ci90 = [diff - w90, diff + w90]
        p = float(2 * t.sf(abs(diff) / se, df))
        # The nearer of the two margins gives the larger one-sided p-value.
        tost_p = float(t.sf((margin - abs(diff)) / se, df))
    return dict(
        **result,
        ci95=ci95,
        ci90=ci90,
        p=p,
        tost_p=tost_p,
        degenerate=se == 0,
        equivalent=tost_p < 0.05,
        different=p < 0.05,
    )


def add_auc(
    runs: list[Run], prefix: str, history: dict[str, Any], metrics: list[str]
) -> float | None:
    """Attach AUCs on [0, shortest last eval] across one robot's runs."""
    curves = []
    for run in runs:
        name = f"{prefix}_{run.train_name}"
        series = history.get(name, {}).get("eval", {})
        steps = np.asarray(series.get("env_steps", []), dtype=float)
        if (
            steps.ndim != 1
            or not steps.size
            or not np.isfinite(steps).all()
            or steps[0] < 0
            or steps[-1] <= 0
            or (np.diff(steps) <= 0).any()
        ):
            warnings.warn(f"{name}: missing or invalid eval steps, skipped AUC")
            continue
        curves.append((run, steps, series))
    if not curves:
        return None
    end = float(min(steps[-1] for _, steps, _ in curves))
    for run, steps, series in curves:
        grid = np.r_[0.0, steps[(steps > 0) & (steps < end)], end]
        for metric in metrics:
            key = metric.removeprefix("auc/")
            ys = np.asarray(series.get(key, []), dtype=float)
            if ys.shape != steps.shape or not np.isfinite(ys).all():
                warnings.warn(f"{prefix}_{run.train_name}: missing {key}")
                continue
            values = np.interp(grid, steps, ys)
            run.metrics[metric] = float(np.trapezoid(values, grid) / end)
    return end


def _decision(row: dict[str, Any]) -> str:
    if row["degenerate"]:
        return "degenerate (zero variance)"
    if row["different"] is None:
        return "insufficient seeds"
    if row["different"] and row["equivalent"]:
        return "different and equivalent"
    if row["different"]:
        return "different"
    return "equivalent" if row["equivalent"] else "inconclusive"


def _ci(interval: list[float] | None) -> str:
    return (
        "--" if interval is None else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
    )


def _p(p: float | None) -> str:
    if p is None:
        return "--"
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def _stack(top: str, bottom: str, align: str = "r") -> str:
    return rf"\shortstack[{align}]{{{{{top}}}\\{{{bottom}}}}}"


def contrast_table(rows: list[dict[str, Any]], margin: float) -> str:
    columns = [
        _stack("Method $X$", "Method $Y$", "l"),
        _stack(r"Mean $X$ ($n_X$)", r"Mean $Y$ ($n_Y$)"),
        "$X-Y$",
        _stack(r"95\% CI", r"90\% CI"),
        _stack("$p$", r"$p_{\rm TOST}$"),
        "Result",
    ]
    head = [
        rf"\multicolumn{{6}}{{l}}{{Equivalence margin $\pm{margin:g}$}} \\",
        " & ".join(columns) + r" \\",
    ]
    body = []
    for (metric, robot), group in groupby(
        rows, lambda r: (r["metric"], r["robot"])
    ):
        label = ROBOT_LABEL[robot] + ", " + metric.replace("_", r"\_")
        body.append(rf"\multicolumn{{6}}{{l}}{{{label}}} \\")
        for r in group:
            cells = [
                _stack(method_label(r["x"]), method_label(r["y"]), "l"),
                _stack(
                    f"{r['mean_x']:.3f} ({r['n_x']})",
                    f"{r['mean_y']:.3f} ({r['n_y']})",
                ),
                f"{r['diff']:.3f}",
                _stack(_ci(r["ci95"]), _ci(r["ci90"])),
                _stack(_p(r["p"]), _p(r["tost_p"])),
                _decision(r),
            ]
            body.append(" & ".join(cells) + r" \\")
    return tabular("@{}lrrrrp{5em}@{}", head, body)


def write_contrasts(
    cfg: PaperStatsConfig,
    runs: dict[str, list[Run]],
    prefixes: dict[str, str],
    out: Path,
) -> list[Path]:
    metrics = cfg.contrast_metrics
    auc = [key for key in metrics if key.startswith("auc/")]
    ends = {}
    if auc:
        if cfg.history is None or not Path(cfg.history).is_file():
            print(f"No history file ({cfg.history}), skipping AUC metrics")
            metrics = [key for key in metrics if key not in auc]
        else:
            history = json.loads(Path(cfg.history).read_text())
            ends = {
                r: add_auc(rs, prefixes[r], history, auc)
                for r, rs in runs.items()
            }

    methods = {method for pair in cfg.contrasts for method in pair}
    selected = {
        robot: [run for run in rs if run.method in methods]
        for robot, rs in runs.items()
    }
    rows, skipped = [], []
    for key in metrics:
        for robot, by in collect(selected, key).items():
            for x, y in cfg.contrasts:
                pair = {"metric": key, "robot": robot, "x": x, "y": y}
                if x not in by or y not in by:
                    skipped.append(pair)
                    continue
                xs = np.asarray(list(by[x].values()))
                ys = np.asarray(list(by[y].values()))
                rows.append({**pair, **welch(xs, ys, cfg.margin)})
    report = {
        "margin": cfg.margin,
        "auc_end_steps": ends,
        "contrasts": rows,
        "skipped": skipped,
    }
    data, table = out / "contrasts.json", out / "contrasts.tex"
    data.write_text(json.dumps(report, indent=2, allow_nan=False))
    table.write_text(contrast_table(rows, cfg.margin))
    return [data, table]
