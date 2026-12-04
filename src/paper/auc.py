"""Time-averaged training success from the paper-figures history dump."""

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from paper.runs import Run

Curve = tuple[Run, np.ndarray, dict[str, np.ndarray]]


def load_history(path: Path) -> dict[str, Any]:
    try:
        history = json.loads(path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: invalid history JSON: {error}") from error
    if not isinstance(history, dict):
        raise TypeError(f"{path}: expected an object keyed by run name")
    for name, entry in history.items():
        if not isinstance(entry, dict) or not isinstance(
            entry.get("eval"), dict
        ):
            raise TypeError(f"{path}: {name}: expected an eval object")
        for key, values in entry["eval"].items():
            if not isinstance(values, list) or not all(
                type(v) in (int, float) for v in values
            ):
                raise ValueError(
                    f"{path}: {name}: {key} must be a numeric array"
                )
    return history


def _curve(
    run: Run, prefix: str, history: dict[str, Any], metrics: list[str]
) -> Curve | None:
    for metric in metrics:
        run.metrics.pop(metric, None)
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
        return None
    scores = {}
    for metric in metrics:
        key = metric.removeprefix("auc/")
        ys = np.asarray(series.get(key, []), dtype=float)
        if ys.shape == steps.shape and np.isfinite(ys).all():
            scores[metric] = ys
        else:
            warnings.warn(f"{name}: missing or invalid {key}")
    return (run, steps, scores) if scores else None


def _participating(
    curves: list[Curve], metrics: list[str], contrasts: list[list[str]]
) -> list[Curve]:
    eligible = set()
    for metric in metrics:
        methods = {run.method for run, _, scores in curves if metric in scores}
        for x, y in contrasts:
            if x in methods and y in methods:
                eligible.update(((x, metric), (y, metric)))
    return [
        (run, steps, scores)
        for run, steps, scores in curves
        if any((run.method, key) in eligible for key in scores)
    ]


def add_auc(
    runs: list[Run],
    prefix: str,
    history: dict[str, Any],
    metrics: list[str],
    contrasts: list[list[str]] | None = None,
) -> float | None:
    """Attach AUCs on a shared step budget for one robot."""
    curves = []
    for run in runs:
        curve = _curve(run, prefix, history, metrics)
        if curve is not None:
            curves.append(curve)
    if contrasts is not None:
        curves = _participating(curves, metrics, contrasts)
    if not curves:
        return None
    last_steps = [steps[-1] for _, steps, _ in curves]
    end = float(min(last_steps))
    median = float(np.median(last_steps))
    for run, steps, scores in curves:
        if steps[-1] < 0.95 * median:
            warnings.warn(
                f"{prefix}_{run.train_name}: last eval at {steps[-1]:.15g} "
                f"steps is below 95% of the {run.robot} median "
                f"({median:.15g} steps); shared AUC ends at {end:.15g} steps"
            )
        grid = np.r_[0.0, steps[(steps > 0) & (steps < end)], end]
        for metric, ys in scores.items():
            values = np.interp(grid, steps, ys)
            run.metrics[metric] = float(np.trapezoid(values, grid) / end)
    return end
