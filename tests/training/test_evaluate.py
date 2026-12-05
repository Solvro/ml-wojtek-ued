from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest

from training import evaluate as evaluation
from training.build import train_space
from training.train import EVAL_SEED


@pytest.mark.parametrize("kind", ["grid", "param"])
def test_eval_episodes_follow_each_rendered_level_across_chunks(
    compose_cfg: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    cfg = compose_cfg(
        "train", "mode=dr", "name=t", f"level_space={kind}", "eval_levels=5"
    )
    space = train_space(cfg)
    ctx: Any = SimpleNamespace(
        cfg=cfg, space=space, layout=SimpleNamespace(n_tiles=2)
    )
    chunks = []
    rng = np.random.default_rng(EVAL_SEED)
    for difficulty in evaluation.EVAL_DIFFICULTIES:
        levels = space.scaled(rng, 5, difficulty)
        rendered = space.render(levels)
        for start in range(0, 5, 2):
            end = min(start + 2, 5)
            chunks.append((rendered[start:end], np.arange(2 * start, 2 * end)))
    expected = iter(chunks)

    def rollout(_: Any, rendered: jax.Array) -> tuple[np.ndarray, ...]:
        heights, ids = next(expected)
        np.testing.assert_array_equal(rendered, heights)
        return ids % 3 == 0, ids.astype(np.float32), ids, ids

    monkeypatch.setattr(evaluation, "eval_chunk", rollout)
    batches: list[evaluation.EvalBatch] = []
    evaluation.evaluate(ctx, np.random.default_rng(EVAL_SEED), batches)
    assert next(expected, None) is None
    ids = np.arange(10).reshape(5, 2)
    for batch in batches:
        np.testing.assert_array_equal(batch.fell, ids % 3 == 0)
        np.testing.assert_array_equal(batch.travel, ids)
