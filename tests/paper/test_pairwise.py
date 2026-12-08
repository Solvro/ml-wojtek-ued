import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ttest_ind

from paper.pairwise import family, hedges_g, holm, tally, write_pairwise
from paper.runs import Run

D05 = "random/d0.5/success_rate"


def test_holm_matches_hand_computed_step_down() -> None:
    adjusted = holm([0.01, 0.04, 0.03, 0.005])
    # sorted 0.005 x4, 0.01 x3, 0.03 x2, 0.04 x1 -> running max
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_skips_untestable_pairs() -> None:
    adjusted = holm([0.6, None, 0.5])
    assert adjusted[1] is None
    # family of two: 0.5 x2 = 1.0, then max(1.0, 0.6) = 1.0
    assert adjusted[0] == pytest.approx(1.0)
    assert adjusted[2] == pytest.approx(1.0)


def test_holm_of_an_empty_family_is_empty() -> None:
    assert holm([]) == []


def test_hedges_g_matches_formula_and_refuses_zero_variance() -> None:
    x, y = np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0])
    assert hedges_g(x, y) == pytest.approx((1 - 3 / 15) * 1.0)
    assert hedges_g(np.ones(3), np.ones(3)) is None
    assert hedges_g(np.ones(1), y) is None


def test_family_tests_every_pair_and_tallies_holm_wins() -> None:
    rng = np.random.default_rng(0)
    by_method = {
        m: dict(enumerate(mean + 0.01 * rng.standard_normal(13)))
        for m, mean in [("dr", 0.5), ("accel", 0.8), ("plr", 0.5)]
    }
    rows = family(by_method, 0.03)
    assert len(rows) == 3
    plain = ttest_ind(
        list(by_method["dr"].values()),
        list(by_method["plr"].values()),
        equal_var=False,
    )
    dr_plr = next(r for r in rows if {r["x"], r["y"]} == {"dr", "plr"})
    assert dr_plr["p"] == pytest.approx(plain.pvalue)
    assert dr_plr["p_holm"] >= dr_plr["p"]
    counts = tally(rows)
    assert counts["accel"] == {"wins": 2, "losses": 0}
    assert counts["dr"]["losses"] == 1 and counts["plr"]["losses"] == 1


def test_family_with_one_seed_reports_no_test() -> None:
    rows = family({"dr": {0: 0.5}, "accel": {0: 0.7, 1: 0.8}}, 0.03)
    assert rows[0]["p_holm"] is None and rows[0]["significant"] is None
    assert tally(rows)["dr"] == {"wins": 0, "losses": 0}


def test_write_pairwise_reports_one_family_per_robot_and_metric(
    tmp_path: Path,
) -> None:
    runs = {
        robot: [
            Run(robot, m, s, {D05: base + 0.01 * s}, {})
            for m, base in [("dr", 0.2), ("accel", 0.6), ("plr", 0.21)]
            for s in range(5)
        ]
        for robot in ("wojtek", "go1")
    }
    paths = write_pairwise(runs, [D05], 0.03, tmp_path)
    report = json.loads(paths[0].read_text())
    assert [(f["robot"], f["tested"]) for f in report["families"]] == [
        ("wojtek", 3),
        ("go1", 3),
    ]
    assert "2/0" in paths[1].read_text()
