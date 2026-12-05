import math

from config.schema import TrainConfig
from robots.scale import level_steps


def iteration_steps(cfg: TrainConfig) -> int:
    """Env steps of one iteration: every env runs one level."""
    steps = level_steps(cfg.robot, cfg.level_steps)
    return cfg.num_lanes * cfg.envs_per_lane * steps


def run_iterations(cfg: TrainConfig) -> int:
    """Iterations `train` runs: until `env_steps` reaches the budget."""
    return math.ceil(cfg.num_timesteps / iteration_steps(cfg))
