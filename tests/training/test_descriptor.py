import numpy as np
import pytest

from config.hfield_config import HFieldConfig
from config.schema import Descriptor
from hfield.level_space import AXES, ParamSpace
from training import descriptor
from training.archive import BACKGROUND
from training.descriptor import LearnedDescriptor

BINS = 10


@pytest.mark.parametrize(
    ("kind", "latents"), [(Descriptor.sae, 7), (Descriptor.aurora, 3)]
)
def test_learned_cells_lie_in_the_hand_layout(
    kind: Descriptor,
    latents: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(descriptor, "PRIOR", 64)
    monkeypatch.setattr(descriptor, "STEPS", 20)
    space = ParamSpace(HFieldConfig(patch_radius=1.0))
    rng = np.random.default_rng(0)
    learned = LearnedDescriptor(kind, space, BINS)
    learned.remember(space.easy(rng, 32, 0.1))
    stats = learned.fit(np.zeros((0, *space.shape)), rng, 0)
    assert np.isfinite(stats["qd/ae_loss"])
    assert not learned.due(19) and learned.due(20)
    cells = learned.describe(space.uniform(rng, 200))
    assert cells.min() >= 0
    assert cells.max() < len(AXES) * BINS * BACKGROUND
    corr = learned.correlations(space.uniform(rng, 50))
    assert len(corr) == latents * len(AXES)
    assert all(-1 <= v <= 1 for v in corr.values())
