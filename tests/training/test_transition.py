from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from brax.training import types
from brax.training.acme import running_statistics, specs

from training.transition import HIDDEN, PredictionErrors, TransitionModel

ENVS, STEPS, OBS, ACT = 4, 6, 3, 2


def identity_normalizer() -> running_statistics.RunningStatisticsState:
    array = specs.Array((OBS,), jnp.dtype("float32"))
    return running_statistics.init_state(
        {"state": array, "privileged_state": array}
    )


def unroll(key: jax.Array, alive: jax.Array | None = None) -> types.Transition:
    """A linear system: the next observation is fixed in the current one
    and the action."""
    obs_key, act_key = jax.random.split(key)
    a = jnp.array([[0.5, -0.2, 0.1], [0.3, 0.4, -0.6], [0.0, 0.7, 0.2]])
    b = jnp.array([[0.8, 0.0, -0.3], [-0.5, 0.6, 0.0]])
    obs = jax.random.normal(obs_key, (ENVS, STEPS, OBS))
    action = jax.random.uniform(act_key, (ENVS, STEPS, ACT), minval=-1)
    following = obs @ a + action @ b
    alive = jnp.ones((ENVS, STEPS)) if alive is None else alive
    return types.Transition(
        observation={"state": obs, "privileged_state": obs},  # ty: ignore[invalid-argument-type]
        action=action,
        reward=jnp.zeros((ENVS, STEPS)),
        discount=alive,
        next_observation={"state": following, "privileged_state": following},  # ty: ignore[invalid-argument-type]
        extras={},  # ty: ignore[invalid-argument-type]
    )


def errors(
    model: TransitionModel, data: types.Transition, carry: tuple | None = None
) -> tuple[tuple, jax.Array]:
    carry = model.initial_carry(ENVS) if carry is None else carry
    obs, following = data.observation, data.next_observation
    return model.predictor.errors(
        carry,
        obs["state"],
        data.action,
        following["state"],
        data.discount,
    )


def test_fit_learns_the_transitions() -> None:
    model = TransitionModel(OBS, ACT, jax.random.key(0))
    normalizer = identity_normalizer()
    held_out = unroll(jax.random.key(999))
    before = float(errors(model, held_out)[1].mean())
    for i in range(300):
        model.fit(normalizer, unroll(jax.random.key(i)), model.initial_carry(4))
    after = float(errors(model, held_out)[1].mean())
    # TRACED's learning rate, 1e-4, is slow; the drop shows it learns
    assert after < 0.85 * before


def test_fit_scores_with_the_model_before_its_update() -> None:
    model = TransitionModel(OBS, ACT, jax.random.key(0))
    data = unroll(jax.random.key(1))
    _, expected = errors(model, data)
    leaves = jax.tree.leaves(eqx.filter(model.predictor, eqx.is_array))
    total, steps, _ = model.fit(
        identity_normalizer(), data, model.initial_carry(ENVS)
    )
    np.testing.assert_allclose(total, expected.sum(axis=1), rtol=1e-5)
    np.testing.assert_array_equal(steps, np.full(ENVS, STEPS))
    after = jax.tree.leaves(eqx.filter(model.predictor, eqx.is_array))
    assert any(not np.array_equal(x, y) for x, y in zip(leaves, after))


def test_the_observations_are_normalized_as_the_policy_reads_them() -> None:
    model = TransitionModel(OBS, ACT, jax.random.key(0))
    data = unroll(jax.random.key(1))
    normalizer = running_statistics.update(
        identity_normalizer(), data.observation
    )
    scaled = types.Transition(
        observation=running_statistics.normalize(data.observation, normalizer),
        action=data.action,
        reward=data.reward,
        discount=data.discount,
        next_observation=running_statistics.normalize(
            data.next_observation, normalizer
        ),
        extras={},  # ty: ignore[invalid-argument-type]
    )
    _, expected = errors(model, scaled)
    total, _, _ = model.fit(normalizer, data, model.initial_carry(ENVS))
    np.testing.assert_allclose(total, expected.sum(axis=1), rtol=1e-5)


def test_a_done_step_neither_counts_nor_carries_its_state() -> None:
    model = TransitionModel(OBS, ACT, jax.random.key(0))
    alive = jnp.ones((ENVS, STEPS)).at[:, 2].set(0.0)
    data = unroll(jax.random.key(1), alive)
    _, per_step = errors(model, data)
    # the episode after the done step starts as a fresh one
    tail = jax.tree.map(lambda x: x[:, 3:], data)
    _, fresh = errors(model, tail)
    np.testing.assert_allclose(per_step[:, 3:], fresh, rtol=1e-5)
    total, steps, _ = model.fit(
        identity_normalizer(), data, model.initial_carry(ENVS)
    )
    np.testing.assert_array_equal(steps, np.full(ENVS, STEPS - 1))
    counted = per_step.sum(axis=1) - per_step[:, 2]
    np.testing.assert_allclose(total, counted, rtol=1e-5)


def test_the_next_unroll_continues_the_episode() -> None:
    model = TransitionModel(OBS, ACT, jax.random.key(0))
    data = unroll(jax.random.key(1))
    _, whole = errors(model, data)
    carry, first = errors(model, jax.tree.map(lambda x: x[:, :3], data))
    _, second = errors(model, jax.tree.map(lambda x: x[:, 3:], data), carry)
    np.testing.assert_allclose(
        jnp.concatenate([first, second], axis=1), whole, rtol=1e-5
    )


def test_state_round_trip_restores_model_and_optimizer() -> None:
    model = TransitionModel(OBS, ACT, jax.random.key(0))
    normalizer, data = identity_normalizer(), unroll(jax.random.key(1))
    saved = model.state()
    first = model.fit(normalizer, data, model.initial_carry(ENVS))
    model.restore(saved)
    again = model.fit(normalizer, data, model.initial_carry(ENVS))
    np.testing.assert_array_equal(first[0], again[0])
    assert model.state() != saved


class FixedModel:
    """Per-env error totals and step counts fixed per unroll."""

    def __init__(self, totals: list[jax.Array], steps: list[jax.Array]):
        self.calls = list(zip(totals, steps, strict=True))
        self.carries: list[tuple] = []

    def initial_carry(self, envs: int) -> tuple:
        return (jnp.zeros((envs, HIDDEN)),) * 2

    def fit(self, _: object, __: object, carry: tuple) -> tuple:
        self.carries.append(carry)
        total, steps = self.calls.pop(0)
        return total, steps, (carry[0] + 1, carry[1] + 1)


def test_each_lane_averages_its_counted_steps() -> None:
    totals = [jnp.array([1.0, 3.0, 4.0, 0.0]), jnp.array([1.0, 1.0, 2.0, 0.0])]
    steps = [jnp.array([2.0, 2.0, 1.0, 0.0]), jnp.array([2.0, 2.0, 2.0, 1.0])]
    model, unused = FixedModel(totals, steps), None
    lanes = PredictionErrors(cast(Any, model), 4)
    lanes.add(cast(Any, unused), cast(Any, unused))
    lanes.add(cast(Any, unused), cast(Any, unused))
    # lane 0: envs 0-1, 6 error over 8 steps; lane 1: 6 over 4
    np.testing.assert_allclose(lanes.lanes(2), [0.75, 1.5])
    # the second unroll continues from the first one's carry
    np.testing.assert_array_equal(model.carries[1][0], np.ones((4, HIDDEN)))
