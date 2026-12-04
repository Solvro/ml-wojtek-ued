from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paper import figures
from paper.figures import EVAL_KEYS, LEVEL_KEYS, METHODS, ROBOT_LABEL

ROBOTS = list(ROBOT_LABEL)
CONTROLS = [m for m in METHODS if m.startswith("cl_")]
BENCHMARK = [m for m in METHODS if m not in CONTROLS]
PLOTS = [figures.plot_curves, figures.plot_composition]


def history(methods: dict[str, list[str]]) -> dict[str, Any]:
    """One synthetic run per robot and each of its methods."""
    steps = np.linspace(0, 3e8, 50).tolist()
    curve = np.linspace(0.0, 1.0, 50).tolist()
    run = {
        "eval": {"env_steps": steps, **{k: curve for k in EVAL_KEYS}},
        "level": {"env_steps": steps, **{k: curve for k in LEVEL_KEYS}},
    }
    return {
        f"ued_{robot}_{method}_seed0": run
        for robot, ran in methods.items()
        for method in ran
    }


def drawn(
    plot: Any,
    methods: dict[str, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """The figure `plot` saved, drawn."""
    saved: list[Any] = []
    monkeypatch.setattr(figures.plt, "close", saved.append)
    prefixes = {robot: f"ued_{robot}" for robot in methods}
    plot(history(methods), prefixes, tmp_path)
    (fig,) = saved
    fig.canvas.draw()
    return fig


def legend_of(fig: Any, methods: dict[str, list[str]]) -> Any:
    """The figure's one legend: every plotted method once, in order."""
    (legend,) = fig.legends
    plotted = {m for ran in methods.values() for m in ran}
    want = [label for m, label in METHODS.items() if m in plotted]
    assert [t.get_text() for t in legend.get_texts()] == want
    return legend


@pytest.mark.parametrize("plot", PLOTS)
def test_benchmark_legend_keeps_its_layout(
    plot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    methods = {robot: BENCHMARK for robot in ROBOTS}
    fig = drawn(plot, methods, tmp_path, monkeypatch)
    assert legend_of(fig, methods)._ncols == 7


LAYOUTS = {
    "controls on every robot": {r: BENCHMARK + CONTROLS for r in ROBOTS},
    # the first robot without them: their labels come from another panel
    "controls on go1 only": {
        r: BENCHMARK + CONTROLS if r == "go1" else BENCHMARK for r in ROBOTS
    },
    "one robot": {"go1": BENCHMARK + CONTROLS},
}


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("plot", PLOTS)
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_control_legend_lists_every_method_off_the_panels(
    plot: Any,
    layout: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    methods = LAYOUTS[layout]
    fig = drawn(plot, methods, tmp_path, monkeypatch)
    box = legend_of(fig, methods).get_window_extent()
    assert 0 <= box.x0 and box.x1 <= fig.bbox.width
    assert 0 <= box.y0 and box.y1 <= fig.bbox.height
    for ax in fig.axes:
        assert not box.overlaps(ax.get_window_extent())
