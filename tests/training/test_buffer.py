import pickle

import numpy as np
import pytest

from training.buffer import LevelBuffer, rank_weights


def filled(
    scores: list[float],
    capacity: int = 8,
    novelty: list[float] | None = None,
    novelty_coef: float = 0.0,
) -> LevelBuffer:
    n = len(scores)
    buffer = LevelBuffer(capacity, novelty_coef=novelty_coef)
    levels = np.arange(n, dtype=float)[:, None]
    returns = 10.0 * np.arange(n)
    novel = None if novelty is None else np.array(novelty)
    buffer.add(levels, np.array(scores), 0, np.zeros(n), returns, novelty=novel)
    return buffer


def test_eviction_keeps_each_level_with_its_last_return() -> None:
    buffer = filled([0.5, -2.0, 0.0, 1.0], capacity=3)
    kept = sorted(zip(buffer.scores, np.concatenate(buffer.levels)))
    assert kept == [(0.0, 2.0), (0.5, 0.0), (1.0, 3.0)]
    np.testing.assert_array_equal(
        buffer.last_return, 10.0 * np.concatenate(buffer.levels)
    )


def test_update_overwrites_score_and_last_return() -> None:
    buffer = filled([0.0, 0.0])
    buffer.update(np.array([1]), np.array([-0.3]), 4, np.array([7.0]))
    np.testing.assert_array_equal(buffer.scores, [0.0, -0.3])
    np.testing.assert_array_equal(buffer.last_return, [0.0, 7.0])
    np.testing.assert_array_equal(buffer.last_seen, [0, 4])


def test_negative_scores_are_replayed_least() -> None:
    buffer = filled([-1.0, 0.0, 2.0])
    buffer.staleness = 0.0
    draws = buffer.sample(np.random.default_rng(0), 3000, 1)
    counts = np.bincount(draws, minlength=3)
    assert counts[0] < counts[1] < counts[2]


def test_a_full_buffer_of_fresh_zero_scores_still_samples_every_level() -> None:
    buffer = filled([0.0] * 6, capacity=4)
    assert len(buffer) == 4
    draws = buffer.sample(np.random.default_rng(0), 4000, 1)
    assert set(draws) == {0, 1, 2, 3}


def test_without_novelty_the_replay_weights_are_the_score_ranks() -> None:
    buffer = filled([0.3, -1.0, 2.0], novelty=[5.0, 0.0, -5.0])
    np.testing.assert_array_equal(
        buffer.score_weights(), rank_weights(buffer.scores, 0.3)
    )


def test_cenie_mixes_the_score_and_novelty_ranks() -> None:
    scores, novelty = [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]
    buffer = filled(scores, novelty=novelty, novelty_coef=0.5)
    expected = 0.5 * rank_weights(np.array(scores), 0.3)
    expected += 0.5 * rank_weights(np.array(novelty), 0.3)
    weights = buffer.score_weights()
    np.testing.assert_allclose(weights, expected)
    assert weights[0] == pytest.approx(weights[2])


def test_novelty_alone_drives_replay_at_coef_one() -> None:
    buffer = filled([2.0, 0.0, -1.0], novelty=[-1.0, 0.0, 2.0], novelty_coef=1)
    buffer.staleness = 0.0
    draws = buffer.sample(np.random.default_rng(0), 3000, 1)
    counts = np.bincount(draws, minlength=3)
    assert counts[0] < counts[1] < counts[2]


def test_cenie_eviction_keeps_a_novel_low_score_level() -> None:
    buffer = filled(
        [3.0, 2.0, 1.0, 0.0],
        capacity=3,
        novelty=[0.0, 0.1, 0.2, 5.0],
        novelty_coef=0.5,
    )
    kept = np.concatenate(buffer.levels)
    assert len(kept) == 3
    assert {0.0, 3.0} <= set(kept)
    novelty = dict(zip(kept, buffer.novelty, strict=True))
    assert (novelty[0.0], novelty[3.0]) == (0.0, 5.0)


def test_update_overwrites_novelty_only_when_given() -> None:
    buffer = filled([0.0, 0.0], novelty=[1.0, 2.0], novelty_coef=0.5)
    buffer.update(np.array([0]), np.array([0.1]), 3, np.array([0.0]))
    np.testing.assert_array_equal(buffer.novelty, [1.0, 2.0])
    buffer.update(
        np.array([1]), np.array([0.1]), 4, np.array([0.0]), np.array([-3.0])
    )
    np.testing.assert_array_equal(buffer.novelty, [1.0, -3.0])


def test_cenie_eviction_keeps_ids_with_their_levels() -> None:
    novelty = [0.0, 0.1, 0.2, 5.0]
    buffer = filled([3.0, 2.0, 1.0, 0.0], 3, novelty, novelty_coef=0.5)
    kept = np.concatenate(buffer.levels).astype(int)
    np.testing.assert_array_equal(buffer.level_ids, kept)
    np.testing.assert_array_equal(buffer.novelty, np.take(novelty, kept))
    assert buffer.next_id == 4


def test_a_buffer_saved_before_cenie_restores_without_novelty() -> None:
    buffer = filled([2.0, 0.0, 1.0])
    del buffer.novelty, buffer.novelty_coef
    restored = pickle.loads(pickle.dumps(buffer))
    assert restored.novelty_coef == 0.0
    np.testing.assert_array_equal(restored.novelty, np.zeros(3))
    np.testing.assert_array_equal(
        restored.score_weights(), rank_weights(restored.scores, 0.3)
    )
