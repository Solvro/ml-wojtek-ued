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
        (("mode=traced", "mode.transition_coef=-1"), ">= 0"),
        (("mode=traced", "mode.colearn_coef=-0.5"), ">= 0"),
        (("mode=dr", "mode.transition_coef=1"), "no such score"),
        (("mode=terrain_cl", "mode.colearn_coef=1"), "no such score"),
        (("mode=paired_evo", "mode.transition_coef=1"), "no such score"),
        (("mode=traced", "mode.score=learnability"), "replaces it"),
        (("mode=accel_lp", "mode.colearn_coef=1"), "replaces it"),
        (("mode=traced", "mode.novelty_coef=0.5"), "separately"),
        (("mode=ncc", "mode.ncc_lr=-0.1"), ">= 0"),
        (("mode=ncc", "mode.ncc_entropy_coef=-1"), ">= 0"),
        (("mode=dr", "mode.ncc_lr=0.1"), "no buffer"),
        (("mode=terrain_cl", "mode.ncc_lr=0.1"), "no buffer"),
        (("mode=paired", "mode.ncc_lr=0.1"), "no buffer"),
        (("mode=ncc", "mode.ncc_floor=0"), "ncc_floor"),
        (("mode=ncc", "mode.ncc_floor=2.5e-4"), "ncc_floor"),
        (("mode=ncc", "mode.novelty_coef=0.5"), "separately"),
        (("mode=traced", "mode.ncc_lr=0.1"), "separately"),
        (("mode=doraemon", "level_space=grid"), "level_space=param"),
        (("mode=doraemon", "mode.doraemon_kl_bound=0"), "> 0"),
        (("mode=doraemon", "mode.doraemon_init=-1"), "> 0"),
        (("mode=doraemon", "mode.doraemon_success=1"), r"\(0, 1\)"),
        (("mode=doraemon", "mode.doraemon_success=0"), r"\(0, 1\)"),
        (("mode=accel", "mode.replay_temperature=0"), "> 0"),
        (("mode=plr", "mode.replay_staleness=1.5"), r"\[0, 1\]"),
        (("mode=path", "level_space=grid"), "level_space=param"),
        (("mode=path", "mode.mutation=grow"), "forward edits"),
        (("mode=path", "mode.generator=mixed"), "forward edits"),
        (("mode=path", "mode.score=lp"), "forward edits"),
        (("mode=path", "mode.novelty_coef=0.5"), "forward edits"),
        (("mode=path", "mode.ncc_lr=0.1"), "forward edits"),
        (("mode=path", "mode.transition_coef=1"), "no such score"),
        (("mode=path", "mode.path_mastery=0"), r"\(0, 1\]"),
        (("mode=path", "mode.path_switch=1.5"), r"\[0, 1\]"),
        (("mode=path", "mode.path_patience=0"), ">= 1"),
        (("mode=path", "mode.path_edits=0"), ">= 1"),
        (("mode=path", "mode.path_fifo=255"), "num_lanes=256"),
        (("mode=path", "mode.path_fifo=1001"), "buffer_size=1000"),
        (("mode=rsdr", "level_space=grid"), "level_space=param"),
        (("mode=rsdr", "mode.rsdr_beta=nan"), "finite"),
        (("mode=rsdr", "mode.rsdr_beta=-inf"), "finite"),
        (("mode=qd", "level_space=grid"), "level_space=param"),
        (("mode=qd", "mode.qd_bins=0"), ">= 1"),
        (("mode=qd", "mode.qd_mastery=0"), r"\(0, 1\]"),
        (("mode=qd", "mode.qd_fresh_frac=1.5"), r"\[0, 1\]"),
        (("mode=qd_cross", "mode.qd_cross_frac=-1"), r"\[0, 1\]"),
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


@pytest.mark.parametrize(
    "overrides",
    [
        ("mode=traced",),
        ("mode=plr", "mode.transition_coef=1.5", "mode.colearn_coef=0.6"),
        # the paper's ablations: either term alone
        ("mode=traced", "mode.colearn_coef=0"),
        ("mode=traced", "mode.transition_coef=0"),
    ],
)
def test_traced_on_accel_or_plr_passes(
    compose_cfg: Compose, overrides: tuple[str, ...]
) -> None:
    check_config(compose_cfg("train", "name=t", *overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        ("mode=ncc",),
        ("mode=accel", "mode.ncc_lr=0.1"),
        ("mode=paired_evo", "mode.ncc_lr=0.1"),
        # the teacher on TRACED's score, without its Co-Learnability
        ("mode=traced", "mode.colearn_coef=0", "mode.ncc_lr=0.1"),
        ("mode=ncc", "mode.ncc_entropy_coef=0"),
        # a floor is only checked with the teacher on
        ("mode=sfl", "mode.ncc_floor=0"),
    ],
)
def test_ncc_on_a_buffered_curriculum_passes(
    compose_cfg: Compose, overrides: tuple[str, ...]
) -> None:
    check_config(compose_cfg("train", "name=t", *overrides))


def test_rsdr_on_the_param_space_passes(compose_cfg: Compose) -> None:
    # any finite beta: < 0 risk-averse, 0 uniform, > 0 risk-seeking
    for beta in ("-30", "0", "5"):
        check_config(
            compose_cfg(
                "train", "name=t", "mode=rsdr", f"mode.rsdr_beta={beta}"
            )
        )
    # its setting is only checked on RSDR
    check_config(
        compose_cfg("train", "name=t", "mode=dr", "mode.rsdr_beta=nan")
    )


@pytest.mark.parametrize(
    "overrides",
    [
        ("mode=doraemon",),
        ("mode=doraemon", "mode.doraemon_kl_bound=0.1"),
        # its settings are only checked on DORAEMON
        ("mode=dr", "mode.doraemon_success=0", "level_space=grid"),
    ],
)
def test_doraemon_on_the_param_space_passes(
    compose_cfg: Compose, overrides: tuple[str, ...]
) -> None:
    check_config(compose_cfg("train", "name=t", *overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        ("mode=path",),
        # PATH:Active and PATH:Random alone
        ("mode=path", "mode.path_switch=0"),
        ("mode=path", "mode.path_switch=1"),
        ("mode=path", "mode.path_fifo=1000"),
        # its settings are only checked on PATH
        ("mode=accel", "mode.path_fifo=1", "mode.path_mastery=0"),
    ],
)
def test_path_on_the_param_space_passes(
    compose_cfg: Compose, overrides: tuple[str, ...]
) -> None:
    check_config(compose_cfg("train", "name=t", *overrides))
