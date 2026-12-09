from collections.abc import Callable
from typing import Any

import pytest

from training.build import check_config

Compose = Callable[..., Any]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (("mode=accel", "mode.bc=uni"), "two students"),
        (("mode=dr", "mode.bc=bi"), "two students"),
        (("mode=paired_uni", "mode.bc_every=0"), "bc_every"),
        (("mode=paired_evo", "mode.score=learnability"), "PAIRED regret"),
        (("mode=paired", "level_steps=30"), "multiple"),
        (("mode=dr", "num_timesteps=0"), "no iteration"),
        (("mode=dr", "mode.novelty_coef=0.5"), "no buffer"),
        (("mode=paired", "mode.novelty_coef=0.5"), "no buffer"),
        (("mode=accel_cenie", "mode.novelty_coef=1.5"), r"in \[0, 1\]"),
        (("mode=accel_cenie", "mode.novelty_components=[1,4]"), "two"),
        (("mode=accel_cenie", "mode.novelty_components=[8,6]"), "two"),
        (("mode=accel_cenie", "mode.novelty_components=[6]"), "two"),
        (("mode=accel_cenie", "mode.novelty_pairs=0"), ">= 1"),
    ],
)
def test_check_config_rejects(
    compose_cfg: Compose, overrides: tuple[str, ...], match: str
) -> None:
    cfg = compose_cfg("train", "name=t", *overrides)
    with pytest.raises(ValueError, match=match):
        check_config(cfg)


@pytest.mark.parametrize(
    "overrides",
    [
        ("mode=accel_cenie",),
        ("mode=plr", "mode.novelty_coef=0.5"),
        ("mode=paired_evo", "mode.novelty_coef=0.5"),
        ("mode=accel_cenie", "mode.novelty_components=[6,6]"),
    ],
)
def test_novelty_on_a_buffered_curriculum_passes(
    compose_cfg: Compose, overrides: tuple[str, ...]
) -> None:
    check_config(compose_cfg("train", "name=t", *overrides))
