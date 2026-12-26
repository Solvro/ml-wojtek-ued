"""Compatibility of an explicit restart or counterfactual fork."""

import os
import re
from collections.abc import Iterator
from typing import Any

from config.schema import BUFFERED, PAIRED, Curriculum, TrainConfig, as_dict
from training.controls import DONOR


def differences(
    old: dict[str, Any], new: dict[str, Any], prefix: str = ""
) -> Iterator[tuple[str, Any, Any]]:
    for key in sorted(old.keys() | new.keys()):
        path = prefix + key
        a, b = old.get(key, "<missing>"), new.get(key, "<missing>")
        if isinstance(a, dict) and isinstance(b, dict):
            yield from differences(a, b, path + ".")
        elif a != b:
            yield path, a, b


def check_request(parent: dict[str, Any], cfg: TrainConfig) -> None:
    changes = differences(parent, as_dict(cfg))
    if cfg.fork_from is None:
        locations = {"checkpoint_dir", "export_dir", "resume", "fork_from"}
        refused = [d for d in changes if d[0] not in locations]
        intent = f"resume={cfg.resume}"
    else:
        intent = f"fork_from={cfg.fork_from}"
        if re.search(r"_seed\d+\Z", cfg.name):
            raise ValueError(
                f"{intent}: name={cfg.name!r} is reserved for an independent "
                "run. Name the fork <parent>_fork_<intervention>, e.g. "
                f"{parent['name']}_fork_lower_lr"
            )
        if os.path.normpath(cfg.name) == os.path.normpath(parent["name"]):
            raise ValueError(
                f"{intent}: choose a name distinct from the parent"
            )
        fixed = {
            "seed",
            "robot",
            "network",
            "arena",
            "num_lanes",
            "envs_per_lane",
            "level_steps",
        }
        refused = [
            d
            for d in changes
            if d[0].split(".")[0] in fixed or d[0] == "level_space.kind"
        ]
        if (
            cfg.mode.curriculum in PAIRED
            and parent["mode"]["curriculum"] not in PAIRED
        ):
            raise ValueError(
                f"{intent}: single-student state has no PAIRED antagonist"
            )
    if refused:
        details = ", ".join(f"{key}: {a!r} -> {b!r}" for key, a, b in refused)
        raise ValueError(f"{intent}: incompatible settings ({details})")


def replaces_curriculum(parent: dict[str, Any], cfg: TrainConfig) -> bool:
    """Compare the active curriculum's recipe. PPO and BC train students."""
    mode = cfg.mode
    curriculum = mode.curriculum
    if curriculum != parent["mode"]["curriculum"]:
        return True
    keys = set()
    if curriculum in BUFFERED:
        keys.update(
            (
                "replay_prob",
                "buffer_size",
                "replay_temperature",
                "replay_staleness",
                "score",
                "novelty_coef",
                "transition_coef",
                "colearn_coef",
                "ncc_lr",
            )
        )
        if mode.novelty_coef:
            keys.update(
                ("novelty_window", "novelty_pairs", "novelty_components")
            )
        if mode.ncc_lr:
            keys.update(("ncc_entropy_coef", "ncc_floor"))
    if edits_changed(parent, cfg):
        return True
    if curriculum in (Curriculum.accel, Curriculum.paired_evo):
        keys.update(mutation_and_exploration(cfg))
    keys.update(
        {
            Curriculum.dr_easy: ("generator_scale",),
            Curriculum.paired: (
                "latent_dim",
                "gen_learning_rate",
                "gen_entropy_coef",
            ),
            Curriculum.cl_scheduled: ("schedule_start", "schedule_end"),
            Curriculum.doraemon: (
                "doraemon_init",
                "doraemon_kl_bound",
                "doraemon_success",
            ),
            Curriculum.path: (
                "generator_scale",
                "path_mastery",
                "path_patience",
                "path_switch",
                "path_fifo",
                "path_edits",
            ),
            Curriculum.rsdr: ("rsdr_beta",),
            Curriculum.qd: (
                "replay_prob",
                "replay_temperature",
                "replay_staleness",
                "generator_scale",
                "mutation",
                "grow_max",
                "qd_bins",
                "qd_cell_size",
                "qd_mastery",
                "qd_fresh_frac",
                "qd_balance",
                "qd_stepping",
                "qd_success",
                "qd_cross_frac",
                "qd_descriptor",
            ),
        }.get(curriculum, ())
    )
    if curriculum in DONOR:
        keys.add("donor")
    # a parent saved before CENIE, TRACED, NCC, QD's crossover or learned
    # descriptors has no settings for them: it ran without; one saved
    # before the replay settings ran at 0.3
    old = {
        "replay_temperature": 0.3,
        "replay_staleness": 0.3,
        "novelty_coef": 0.0,
        "transition_coef": 0.0,
        "colearn_coef": 0.0,
        "ncc_lr": 0.0,
        "qd_cross_frac": 0.0,
        "qd_descriptor": "hand",
        **parent["mode"],
    }
    return any(getattr(mode, k) != old.get(k) for k in keys)


def edits_changed(parent: dict[str, Any], cfg: TrainConfig) -> bool:
    """Whether the level-space edits the curriculum mutates by differ:
    ACCEL's, PAIRED+Evo's and QD's `n_edits` and `edit_scale`, PATH's
    `edit_scale` (its edit count is `mode.path_edits`)."""
    names = {
        Curriculum.accel: ("n_edits", "edit_scale"),
        Curriculum.paired_evo: ("n_edits", "edit_scale"),
        Curriculum.path: ("edit_scale",),
        Curriculum.qd: ("n_edits", "edit_scale"),
    }.get(cfg.mode.curriculum, ())
    return any(
        getattr(cfg.level_space, k) != parent["level_space"][k] for k in names
    )


def mutation_and_exploration(cfg: TrainConfig) -> set[str]:
    keys = {"mutation", "generator"}
    if cfg.mode.mutation == "grow":
        keys.add("grow_max")
    if cfg.mode.generator == "easy":
        keys.add("generator_scale")
    return keys
