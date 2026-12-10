import pickle

import numpy as np
import pytest

from training.buffer import PER_LEVEL, LevelBuffer, rank_weights
from training.ncc import Ascent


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


def traced(scores: list[float], capacity: int = 8) -> LevelBuffer:
    buffer = LevelBuffer(capacity, colearn_coef=0.5)
    n = len(scores)
    levels = np.arange(n, dtype=float)[:, None]
    buffer.add(levels, np.array(scores), 0, np.zeros(n), np.zeros(n))
    return buffer


def replay(
    buffer: LevelBuffer, idx: list[int], scores: list[float]
) -> float | None:
    n = len(idx)
    return buffer.update(np.array(idx), np.array(scores), 1, np.zeros(n))


def test_without_colearn_a_replay_credits_nothing() -> None:
    buffer = filled([2.0, 1.0, 0.0])
    assert replay(buffer, [0, 1], [1.0, 0.5]) is None
    assert replay(buffer, [2], [0.0]) is None
    np.testing.assert_array_equal(buffer.colearn, np.zeros(3))
    np.testing.assert_array_equal(buffer.ranked(), buffer.scores)


def test_colearnability_credits_the_previous_replay() -> None:
    buffer = traced([2.0, 1.0, 4.0, 0.0])
    # the first replay has no previous one to credit
    assert replay(buffer, [0, 1], [1.0, 0.5]) == pytest.approx(0.75)
    np.testing.assert_array_equal(buffer.colearn, np.zeros(4))
    # level 2's difficulty fell 4 -> 1: its drop goes to levels 0 and 1
    assert replay(buffer, [2], [1.0]) == pytest.approx(3.0)
    np.testing.assert_array_equal(buffer.colearn, [3.0, 3.0, 0.0, 0.0])
    np.testing.assert_allclose(buffer.ranked(), [2.5, 2.0, 1.0, 0.0])
    np.testing.assert_array_equal(
        buffer.score_weights(), rank_weights(buffer.ranked(), 0.3)
    )


def test_a_replayed_level_trades_its_credit_for_the_next() -> None:
    buffer = traced([2.0, 1.0, 4.0])
    replay(buffer, [0], [1.0])
    replay(buffer, [1], [0.0])  # credits level 0 with 1.0
    np.testing.assert_array_equal(buffer.colearn, [1.0, 0.0, 0.0])
    # level 0 replayed again: its old credit goes, the replay before it
    # (level 1) and level 0 itself, replayed then too, are credited
    assert replay(buffer, [0, 0, 1], [0.5, 0.5, 2.0]) == pytest.approx(-0.75)
    np.testing.assert_array_equal(buffer.colearn, [0.0, -0.75, 0.0])


def test_duplicate_draws_count_a_level_once() -> None:
    buffer = traced([2.0, 4.0])
    assert replay(buffer, [0, 0, 1], [1.0, 1.0, 1.0]) == pytest.approx(2.0)


def test_credit_follows_level_ids_through_eviction() -> None:
    buffer = traced([0.0, 5.0, 6.0], capacity=3)
    replay(buffer, [0, 1], [0.0, 5.0])
    ids = buffer.level_ids.copy()
    # the lowest-ranked level, 0, leaves: only level 1 can be credited
    buffer.add(np.array([[9.0]]), np.array([3.0]), 2, np.zeros(1), np.zeros(1))
    assert ids[0] not in buffer.level_ids
    position = {i: k for k, i in enumerate(buffer.level_ids)}
    replay(buffer, [position[ids[2]]], [4.0])
    assert buffer.colearn[position[ids[1]]] == pytest.approx(2.0)
    assert buffer.colearn.sum() == pytest.approx(2.0)


def test_eviction_ranks_the_score_with_its_credit() -> None:
    buffer = traced([1.0, 2.0, 3.0], capacity=3)
    replay(buffer, [0], [1.0])
    replay(buffer, [2], [1.0])  # credits level 0 with 2.0: ranked 2.0
    buffer.add(np.array([[9.0]]), np.array([1.5]), 2, np.zeros(1), np.zeros(1))
    kept = sorted(np.concatenate(buffer.levels))
    assert kept == [0.0, 1.0, 9.0]


def test_a_buffer_saved_before_traced_restores_without_credit() -> None:
    buffer = filled([2.0, 0.0, 1.0])
    del buffer.colearn, buffer.colearn_coef, buffer.replayed
    restored = pickle.loads(pickle.dumps(buffer))
    assert restored.colearn_coef == 0.0
    np.testing.assert_array_equal(restored.colearn, np.zeros(3))
    assert restored.replayed.size == 0
    np.testing.assert_array_equal(restored.ranked(), restored.scores)


def test_a_buffer_saved_before_cenie_restores_without_novelty() -> None:
    buffer = filled([2.0, 0.0, 1.0])
    del buffer.novelty, buffer.novelty_coef
    restored = pickle.loads(pickle.dumps(buffer))
    assert restored.novelty_coef == 0.0
    np.testing.assert_array_equal(restored.novelty, np.zeros(3))
    np.testing.assert_array_equal(
        restored.score_weights(), rank_weights(restored.scores, 0.3)
    )


def ncc(scores: list[float], capacity: int = 8) -> LevelBuffer:
    buffer = LevelBuffer(capacity, teacher=Ascent(0.1, 0.05, 1e-5))
    n = len(scores)
    levels = np.arange(n, dtype=float)[:, None]
    buffer.add(levels, np.array(scores), 0, np.zeros(n), np.zeros(n))
    return buffer


def test_ncc_starts_uniform_over_the_buffered_levels() -> None:
    buffer = ncc([0.1, 0.2, 0.0])
    np.testing.assert_allclose(buffer.y, np.full(3, 1 / 3))


def test_ncc_samples_from_y_without_staleness() -> None:
    buffer = ncc([0.0, 0.0, 0.0])
    buffer.y = np.array([0.7, 0.2, 0.1])
    buffer.last_seen = np.array([0.0, -1e6, -1e6])  # 0 would be stalest
    draws = buffer.sample(np.random.default_rng(0), 20000, 1)
    freq = np.bincount(draws, minlength=3) / len(draws)
    np.testing.assert_allclose(freq, buffer.y, atol=0.01)


def test_ncc_teaches_toward_the_stored_scores() -> None:
    buffer = ncc([0.0, 0.25, 0.1])
    for _ in range(99):
        buffer.teach()
    logs = buffer.teach()
    assert buffer.y.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(np.argsort(buffer.y), [0, 2, 1])
    assert logs["ncc_max_prob"] == np.max(buffer.y)
    assert 0 < logs["ncc_entropy"] < np.log(3)


def test_ncc_eviction_takes_each_level_s_mass_with_it() -> None:
    buffer = ncc([0.0, 0.25, 0.1], capacity=3)
    for _ in range(20):
        buffer.teach()
    before = dict(zip(buffer.level_ids, buffer.y, strict=True))
    ids = buffer.add(
        np.array([[9.0]]), np.array([0.2]), 1, np.zeros(1), np.zeros(1)
    )
    assert len(buffer) == 3
    assert all(len(getattr(buffer, name)) == 3 for name in PER_LEVEL)
    assert 0 not in buffer.level_ids  # the lowest score left
    assert buffer.y.sum() == pytest.approx(1.0)
    # the kept levels move by one shift, the projection's
    kept = [i for i in buffer.level_ids if i in before]
    shift = buffer.probability(np.array(kept)) - [before[i] for i in kept]
    np.testing.assert_allclose(shift, shift[0])
    new = buffer.probability(ids)[0]
    assert new == pytest.approx(1 / 3 + shift[0])
    np.testing.assert_array_equal(buffer.y_m[buffer.level_ids == ids[0]], 0)


def test_ncc_probability_is_nan_for_an_evicted_level() -> None:
    buffer = ncc([0.0, 0.25], capacity=2)
    ids = buffer.add(
        np.array([[9.0]]), np.array([-1.0]), 1, np.zeros(1), np.zeros(1)
    )
    assert np.isnan(buffer.probability(ids)).all()
    np.testing.assert_allclose(buffer.probability(buffer.level_ids), [0.5] * 2)


def test_teach_needs_a_teacher() -> None:
    with pytest.raises(ValueError, match="teacher"):
        filled([0.0, 1.0]).teach()


def test_a_buffer_saved_before_ncc_restores_with_rank_replay() -> None:
    buffer = filled([2.0, 0.0, 1.0])
    expected = buffer.sample(np.random.default_rng(3), 50, 4)
    for name in ("teacher", "y", "y_m", "y_v", "y_powers"):
        delattr(buffer, name)
    restored = pickle.loads(pickle.dumps(buffer))
    assert restored.teacher is None
    np.testing.assert_allclose(restored.y, np.full(3, 1 / 3))
    np.testing.assert_array_equal(
        restored.sample(np.random.default_rng(3), 50, 4), expected
    )
    restored.add(np.array([[9.0]]), np.ones(1), 5, np.zeros(1), np.zeros(1))
    assert all(len(getattr(restored, name)) == 4 for name in PER_LEVEL)
