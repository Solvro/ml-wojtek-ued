from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paper import figures
from paper.figures import EVAL_KEYS, LEVEL_KEYS, METHODS, ROBOT_LABEL

ROBOTS = list(ROBOT_LABEL)
CONTROLS = [m for m in METHODS if m.startswith("cl_")]
BENCHMARK = [m for m in METHODS if m not in CONTROLS]


def history(methods: list[str]) -> dict[str, Any]:
    """One synthetic run per robot and method."""
    steps = np.linspace(0, 3e8, 50).tolist()
    curve = np.linspace(0.0, 1.0, 50).tolist()
    run = {
        "eval": {"env_steps": steps, **{k: curve for k in EVAL_KEYS}},
        "level": {"env_steps": steps, **{k: curve for k in LEVEL_KEYS}},
    }
    return {f"ued_{r}_{m}_seed0": run for r in ROBOTS for m in methods}


def drawn(
    plot: Any, methods: list[str], tmp_path: Path, monkeypatch: Any
) -> Any:
    """The figure `plot` saved, drawn."""
    saved: list[Any] = []
    monkeypatch.setattr(figures.plt, "close", saved.append)
    plot(history(methods), {r: f"ued_{r}" for r in ROBOTS}, tmp_path)
    (fig,) = saved
    fig.canvas.draw()
    return fig


@pytest.mark.parametrize(
    "plot", [figures.plot_curves, figures.plot_composition]
)
@pytest.mark.parametrize("controls", [False, True])
def test_legend_fits_the_methods_present(
    plot: Any, controls: bool, tmp_path: Path, monkeypatch: Any
) -> None:
    methods = BENCHMARK + CONTROLS if controls else BENCHMARK
    fig = drawn(plot, methods, tmp_path, monkeypatch)
    (legend,) = fig.legends
    assert len(legend.get_texts()) == len(methods)
    box = legend.get_window_extent()
    axes_bottom = min(ax.get_window_extent().y0 for ax in fig.axes)
    if not controls:
        # the benchmark's layout, unchanged
        assert legend._ncols == 7
        return
    assert 0 <= box.x0 and box.x1 <= fig.bbox.width
    assert 0 <= box.y0 and box.y1 <= axes_bottom
