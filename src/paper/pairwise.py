"""Every pair of methods per robot and metric: Welch tests over independent
seeds, Holm-corrected within each (robot, metric) family."""

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from paper.contrasts import welch
from paper.labels import ROBOT_LABEL, method_label, method_order
from paper.latex import tabular
from paper.runs import Run, collect

ALPHA = 0.05


def holm(pvalues: list[float | None]) -> list[float | None]:
    """Holm step-down adjusted p-values; None (untestable) stays None and
    does not count towards the family size."""
    tested = sorted((p, i) for i, p in enumerate(pvalues) if p is not None)
    m = len(tested)
    adjusted: list[float | None] = [None] * len(pvalues)
    running = 0.0
    for rank, (p, i) in enumerate(tested):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def hedges_g(x: np.ndarray, y: np.ndarray) -> float | None:
    """Standardized mean difference with the small-sample correction."""
    nx, ny = len(x), len(y)
    if min(nx, ny) < 2:
        return None
    pooled = ((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (
        nx + ny - 2
    )
    if pooled == 0:
        return None
    correction = 1 - 3 / (4 * (nx + ny) - 9)
    return float(correction * (x.mean() - y.mean()) / math.sqrt(pooled))


def family(
    by_method: dict[str, dict[int, float]], margin: float
) -> list[dict[str, Any]]:
    """All unordered method pairs of one (robot, metric), Holm-adjusted."""
    methods = method_order(set(by_method))
    rows: list[dict[str, Any]] = []
    for x, y in itertools.combinations(methods, 2):
        xs = np.asarray(list(by_method[x].values()))
        ys = np.asarray(list(by_method[y].values()))
        rows.append(
            {"x": x, "y": y, **welch(xs, ys, margin), "g": hedges_g(xs, ys)}
        )
    for row, p in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = p
        row["significant"] = None if p is None else p < ALPHA
    return rows


def tally(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per method: Holm-significant wins and losses within the family."""
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        for m in (row["x"], row["y"]):
            out.setdefault(m, {"wins": 0, "losses": 0})
        if not row["significant"]:
            continue
        better, worse = (
            (row["x"], row["y"]) if row["diff"] > 0 else (row["y"], row["x"])
        )
        out[better]["wins"] += 1
        out[worse]["losses"] += 1
    return out


def tally_table(report: dict[str, Any]) -> str:
    """Methods x (robot, metric) cells of `wins/losses`."""
    families = report["families"]
    methods = method_order({m for f in families for m in f["tally"]})
    head = [
        " & ".join(
            ["Method"]
            + [
                rf"\shortstack{{{ROBOT_LABEL[f['robot']]}\\"
                rf"{f['metric'].replace('_', chr(92) + '_')}}}"
                for f in families
            ]
        )
        + r" \\"
    ]
    body = []
    for m in methods:
        cells = [method_label(m)]
        for f in families:
            t = f["tally"].get(m)
            cells.append("--" if t is None else f"{t['wins']}/{t['losses']}")
        body.append(" & ".join(cells) + r" \\")
    return tabular("@{}l" + "r" * len(families) + "@{}", head, body)


def write_pairwise(
    runs: dict[str, list[Run]], metrics: list[str], margin: float, out: Path
) -> list[Path]:
    present = {key for rs in runs.values() for r in rs for key in r.metrics}
    for key in sorted(set(metrics) - present):
        print(f"pairwise: no run has {key}, skipped")
    families = []
    for key in [k for k in metrics if k in present]:
        for robot, by_method in collect(runs, key).items():
            rows = family(by_method, margin)
            families.append(
                {
                    "metric": key,
                    "robot": robot,
                    "pairs": rows,
                    "tested": sum(r["p"] is not None for r in rows),
                    "tally": tally(rows),
                }
            )
    report = {
        "test": "Welch t-test over independent seeds, two-sided",
        "correction": "Holm within each (robot, metric) family",
        "alpha": ALPHA,
        "margin": margin,
        "families": families,
    }
    data, table = out / "pairwise.json", out / "pairwise.tex"
    data.write_text(json.dumps(report, indent=2, allow_nan=False))
    table.write_text(tally_table(report))
    return [data, table]
