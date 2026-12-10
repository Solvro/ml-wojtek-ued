import io

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax.training import types
from brax.training.acme import running_statistics

from training.ppo import Normalizer

# TRACED's code fixes these (Cho-Geonwoo/TRACED, models/common.py and
# level_replay/level_sampler.py): one LSTM layer of 128 units and a linear
# head, AdamW at 1e-4 with weight decay 1e-5, gradients clipped to norm 0.5
HIDDEN = 128
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
MAX_GRAD_NORM = 0.5

# per env: the LSTM's hidden and cell state
Carry = tuple[jax.Array, jax.Array]


class Predictor(eqx.Module):
    """The next actor observation from the current one and the action,
    through an LSTM over the episode."""

    cell: eqx.nn.LSTMCell
    head: eqx.nn.Linear

    def __init__(self, obs_size: int, action_size: int, key: jax.Array):
        cell_key, head_key = jax.random.split(key)
        self.cell = eqx.nn.LSTMCell(
            obs_size + action_size, HIDDEN, key=cell_key
        )
        self.head = eqx.nn.Linear(HIDDEN, obs_size, key=head_key)

    def errors(
        self,
        carry: Carry,
        obs: jax.Array,
        action: jax.Array,
        next_obs: jax.Array,
        alive: jax.Array,
    ) -> tuple[Carry, jax.Array]:
        """Env-major (env, step, ...) inputs. Per env and step: the squared
        prediction error, averaged over the observation (TRACED's
        `mse_loss(...).mean(dim=-1)`); the carry after the last step. A step
        with `alive` 0 ends its episode: the next starts from a zero state,
        as TRACED runs each episode from `hidden=None`."""

        def step(carry: Carry, inputs: tuple[jax.Array, ...]) -> tuple:
            o, a, target, keep = inputs
            h, c = jax.vmap(self.cell)(jnp.concatenate([o, a], -1), carry)
            error = ((jax.vmap(self.head)(h) - target) ** 2).mean(-1)
            return (h * keep[:, None], c * keep[:, None]), error

        time_major = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1), (obs, action, next_obs, alive)
        )
        carry, errors = jax.lax.scan(step, carry, time_major)
        return carry, errors.T


class TransitionModel:
    """TRACED's transition model (Cho et al. 2026, "TRACED: Transition-aware
    Regret Approximation with Co-learnability for Environment Design"):
    predicts the next actor observation, normalized as the policy reads it;
    its error on a level's steps is the level's ATPL (Eq. 3)."""

    def __init__(self, obs_size: int, action_size: int, key: jax.Array):
        self.predictor = Predictor(obs_size, action_size, key)
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(MAX_GRAD_NORM),
            optax.adamw(LEARNING_RATE, weight_decay=WEIGHT_DECAY),
        )
        self.opt_state = self.optimizer.init(
            eqx.filter(self.predictor, eqx.is_array)
        )
        self._fit = eqx.filter_jit(self._fit_step)

    def initial_carry(self, envs: int) -> Carry:
        zeros = jnp.zeros((envs, HIDDEN))
        return zeros, zeros

    def state(self) -> bytes:
        stream = io.BytesIO()
        eqx.tree_serialise_leaves(stream, (self.predictor, self.opt_state))
        return stream.getvalue()

    def restore(self, state: bytes) -> None:
        self.predictor, self.opt_state = eqx.tree_deserialise_leaves(
            io.BytesIO(state), (self.predictor, self.opt_state)
        )

    def fit(
        self, normalizer: Normalizer, data: types.Transition, carry: Carry
    ) -> tuple[jax.Array, jax.Array, Carry]:
        """One unroll (env-major): per env, the summed squared prediction
        error of its steps before this update, and how many steps count; the
        carry for the next unroll of the level. Then one AdamW step on the
        unroll's mean error."""
        self.predictor, self.opt_state, total, steps, carry = self._fit(
            self.predictor, self.opt_state, normalizer, data, carry
        )
        return total, steps, carry

    @staticmethod
    def _loss(
        predictor: Predictor,
        carry: Carry,
        obs: jax.Array,
        action: jax.Array,
        next_obs: jax.Array,
        alive: jax.Array,
    ) -> tuple[jax.Array, tuple[Carry, jax.Array]]:
        carry, errors = predictor.errors(carry, obs, action, next_obs, alive)
        loss = (errors * alive).sum() / jnp.maximum(alive.sum(), 1.0)
        return loss, (carry, errors)

    def _fit_step(
        self,
        predictor: Predictor,
        opt_state: optax.OptState,
        normalizer: Normalizer,
        data: types.Transition,
        carry: Carry,
    ) -> tuple[Predictor, optax.OptState, jax.Array, jax.Array, Carry]:
        def state(observation: types.Observation) -> jax.Array:
            normalized = running_statistics.normalize(
                observation,  # ty: ignore[invalid-argument-type]
                normalizer,
            )
            return normalized["state"]

        # a done step's next observation is the auto-reset's, not a
        # transition: it neither counts nor trains
        alive = data.discount
        grad_fn = eqx.filter_value_and_grad(self._loss, has_aux=True)
        (_, (carry, errors)), grads = grad_fn(
            predictor,
            carry,
            state(data.observation),
            data.action,
            state(data.next_observation),
            alive,
        )
        updates, opt_state = self.optimizer.update(
            grads, opt_state, eqx.filter(predictor, eqx.is_array)
        )
        predictor = eqx.apply_updates(predictor, updates)
        # truncated backpropagation: the next unroll starts from this state
        carry = jax.lax.stop_gradient(carry)
        total = (errors * alive).sum(axis=1)
        return predictor, opt_state, total, alive.sum(axis=1), carry


class PredictionErrors:
    """The transition model over one iteration's unrolls of every env, fit
    on each in turn; per lane, the mean error of its counted steps."""

    def __init__(self, model: TransitionModel, envs: int) -> None:
        self.model = model
        # every env starts an episode on the iteration's level
        self.carry = model.initial_carry(envs)
        self.total = jnp.zeros(envs)
        self.steps = jnp.zeros(envs)

    def add(self, normalizer: Normalizer, data: types.Transition) -> None:
        total, steps, self.carry = self.model.fit(normalizer, data, self.carry)
        self.total = self.total + total
        self.steps = self.steps + steps

    def lanes(self, lanes: int) -> np.ndarray:
        """Each lane's ATPL: its envs' summed errors over their steps."""
        total = self.total.reshape(lanes, -1).sum(axis=1)
        steps = self.steps.reshape(lanes, -1).sum(axis=1)
        return np.asarray(total / jnp.maximum(steps, 1.0))
