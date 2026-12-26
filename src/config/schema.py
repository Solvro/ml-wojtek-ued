from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf
from omegaconf.errors import MissingMandatoryValue

from config.eval_name import eval_name
from config.hfield_config import HFieldConfig

# conf/ sits beside src/, like the assets wojtek_env.paths resolves
CONF_DIR = str(Path(__file__).resolve().parents[2] / "conf")


class Robot(StrEnum):
    wojtek = "wojtek"
    go1 = "go1"
    barkour = "barkour"
    spot = "spot"
    go2 = "go2"
    lite3 = "lite3"
    anymal_c = "anymal_c"
    a1 = "a1"
    a2 = "a2"
    b2 = "b2"


class Backend(StrEnum):
    auto = "auto"
    jax = "jax"
    warp = "warp"


class Curriculum(StrEnum):
    dr = "dr"
    dr_easy = "dr_easy"
    dr_mixed = "dr_mixed"
    terrain_cl = "terrain_cl"
    accel = "accel"
    plr = "plr"
    paired = "paired"
    paired_evo = "paired_evo"
    # DORAEMON's Beta over the param genome (training/doraemon.py)
    doraemon = "doraemon"
    # PATH's difficulty paths, then ACCEL on their levels (training/path.py)
    path = "path"
    # RSDR's risk-tilted Gaussian mixture over the param genome
    # (training/rsdr.py)
    rsdr = "rsdr"
    # QD's capability-axis MAP-Elites archive (training/archive.py)
    qd = "qd"
    # diagnostic controls of terrain_cl (training/controls.py)
    cl_yoked = "cl_yoked"
    cl_matched = "cl_matched"
    cl_static = "cl_static"
    cl_scheduled = "cl_scheduled"


# curricula that train a protagonist and an antagonist
PAIRED = (Curriculum.paired, Curriculum.paired_evo)
# curricula on ACCEL's level buffer (`accel_iteration`; PATH's stage 2)
BUFFERED = (
    Curriculum.accel,
    Curriculum.plr,
    Curriculum.paired_evo,
    Curriculum.path,
)


class Mutation(StrEnum):
    local = "local"
    grow = "grow"


class Score(StrEnum):
    pvl = "pvl"
    learnability = "learnability"
    lp = "lp"


class Generator(StrEnum):
    easy = "easy"
    mixed = "mixed"


class Success(StrEnum):
    # no fall, >= half the commanded distance (`lane_tracked`)
    tracked = "tracked"
    # no fall, >= `min_travel` (`lane_success`)
    travel = "travel"


class Descriptor(StrEnum):
    # QD's cell: the capability axes (`training/archive.py`)
    hand = "hand"
    # a TopK sparse or a dense autoencoder over the heightmap
    # (`training/descriptor.py`)
    sae = "sae"
    aurora = "aurora"
    # `sae` on the heightmap minus its least-squares plane
    sae_detrend = "sae_detrend"


class BC(StrEnum):
    none = "none"
    uni = "uni"
    bi = "bi"


class LevelSpaceKind(StrEnum):
    grid = "grid"
    param = "param"


class Activation(StrEnum):
    elu = "elu"
    relu = "relu"
    tanh = "tanh"
    swish = "swish"


@dataclass
class RobotConfig:
    name: Robot = MISSING
    # Playground robots; None keeps the robot's own value (docs/robots.md)
    kp: float | None = None
    kd: float | None = None
    damping: float | None = None
    scale: float | None = None


@dataclass
class LevelSpaceConfig:
    kind: LevelSpaceKind = MISSING
    n_edits_by_mutation: dict[str, int] = MISSING
    n_edits: int = MISSING
    edit_scale: float = MISSING


@dataclass
class ModeConfig:
    curriculum: Curriculum = MISSING
    replay_prob: float = MISSING
    buffer_size: int = MISSING
    # the level buffer's rank temperature and staleness weight
    replay_temperature: float = MISSING
    replay_staleness: float = MISSING
    generator_scale: float = MISSING
    mutation: Mutation = MISSING
    grow_max: float = MISSING
    score: Score = MISSING
    generator: Generator = MISSING
    latent_dim: int = MISSING
    gen_learning_rate: float = MISSING
    gen_entropy_coef: float = MISSING
    student_entropy_coef: float = MISSING
    bc: BC = MISSING
    bc_coef: float = MISSING
    bc_every: int = MISSING
    # the donor run's `.curriculum.npz` (cl_yoked, cl_matched, cl_static)
    donor: str | None = MISSING
    # cl_scheduled: target difficulty at the start and end of the budget
    schedule_start: float = MISSING
    schedule_end: float = MISSING
    novelty_coef: float = MISSING
    novelty_window: int = MISSING
    novelty_pairs: int = MISSING
    novelty_components: list[int] = MISSING
    # TRACED: weights of the transition prediction loss in the level score
    # and of Co-Learnability in the replay ranking
    transition_coef: float = MISSING
    colearn_coef: float = MISSING
    # NCC: the teacher's step size (0 = off), entropy weight and
    # probability floor
    ncc_lr: float = MISSING
    ncc_entropy_coef: float = MISSING
    ncc_floor: float = MISSING
    # DORAEMON: the starting Beta's concentration (its variance is
    # Beta(init, init)'s), the trust region's KL bound and the success rate
    # the distribution keeps
    doraemon_init: float = MISSING
    doraemon_kl_bound: float = MISSING
    doraemon_success: float = MISSING
    # PATH: the `lane_tracked` at which a level counts as mastered, the
    # replays a stage-1 level gets to reach it, the budget fraction stage 1
    # runs, stage 1's FIFO capacity and the forward edits of a child
    path_mastery: float = MISSING
    path_patience: int = MISSING
    path_switch: float = MISSING
    path_fifo: int = MISSING
    path_edits: int = MISSING
    # RSDR: the risk parameter of its target exp(beta J) (< 0 leans on
    # the levels of low command-tracking success)
    rsdr_beta: float = MISSING
    # QD: magnitude bins per axis, levels per cell, the mean success at
    # which a bin is mastered, the explore lanes kept for fresh easy
    # levels, axis-balanced replay, stepping-stone children, the success
    # its fitness and mastery read and the share of the other explore
    # lanes for crossovers of mastered levels (`qd_cross`), and what bins a
    # level into its cell
    qd_bins: int = MISSING
    qd_cell_size: int = MISSING
    qd_mastery: float = MISSING
    qd_fresh_frac: float = MISSING
    qd_balance: bool = MISSING
    qd_stepping: bool = MISSING
    qd_success: Success = MISSING
    qd_cross_frac: float = MISSING
    qd_descriptor: Descriptor = MISSING


@dataclass
class PPOConfig:
    unroll_length: int = MISSING
    num_minibatches: int = MISSING
    num_updates_per_batch: int = MISSING
    discounting: float = MISSING
    gae_lambda: float = MISSING
    learning_rate: float = MISSING
    clipping_epsilon: float = MISSING
    max_grad_norm: float = MISSING


@dataclass
class NetworkConfig:
    policy_hidden: list[int] = MISSING
    value_hidden: list[int] = MISSING
    activation: Activation = MISSING


@dataclass
class WandbConfig:
    name: str = MISSING
    entity: str = MISSING
    project: str = MISSING


@dataclass
class TrainConfig(WandbConfig):
    robot: RobotConfig = field(default_factory=RobotConfig)
    mode: ModeConfig = field(default_factory=ModeConfig)
    level_space: LevelSpaceConfig = field(default_factory=LevelSpaceConfig)
    arena: HFieldConfig = field(default_factory=HFieldConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    backend: Backend = MISSING
    seed: int = MISSING
    num_timesteps: int = MISSING
    num_lanes: int = MISSING
    envs_per_lane: int = MISSING
    level_steps: int = MISSING
    eval_every: int = MISSING
    eval_levels: int = MISSING
    min_travel: float = MISSING
    checkpoint_dir: str | None = MISSING
    state_fractions: list[float] = MISSING
    resume: str | None = MISSING
    fork_from: str | None = MISSING
    num_snapshots: int = MISSING
    # <checkpoint_dir>/<name>.curriculum.npz (training/trace.py)
    curriculum_trace: bool = MISSING
    export_dir: str = MISSING
    tags: list[str] = MISSING


@dataclass
class EvalConfig(WandbConfig):
    robot: RobotConfig = field(default_factory=RobotConfig)
    level_space: LevelSpaceConfig = field(default_factory=LevelSpaceConfig)
    arena: HFieldConfig = field(default_factory=HFieldConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    backend: Backend = MISSING
    checkpoint: str = MISSING
    out_dir: str = MISSING
    num_levels: int = MISSING
    difficulties: list[float] = MISSING
    episodes: int = MISSING
    suite_instances: int = MISSING
    chunk_envs: int = MISSING
    level_steps: int = MISSING
    min_travel: float = MISSING
    alphas: list[float] = MISSING
    seed: int = MISSING
    tags: list[str] = MISSING


@dataclass
class Sim2SimConfig(WandbConfig):
    robot: RobotConfig = field(default_factory=RobotConfig)
    arena: HFieldConfig = field(default_factory=HFieldConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    checkpoint: str = MISSING
    out_dir: str = MISSING
    num_levels: int = MISSING
    episodes: int = MISSING
    suite_instances: int = MISSING
    chunk_envs: int = MISSING
    level_steps: int = MISSING
    min_travel: float = MISSING
    seed: int = MISSING


@dataclass
class RenderConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    level_space: LevelSpaceConfig = field(default_factory=LevelSpaceConfig)
    arena: HFieldConfig = field(default_factory=HFieldConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    backend: Backend = MISSING
    checkpoint: str = MISSING
    out_dir: str = MISSING
    levels: list[str] = MISSING
    seconds: float = MISSING
    fps: int = MISSING
    width: int = MISSING
    height: int = MISSING
    command: list[float] = MISSING
    seed: int = MISSING


@dataclass
class ExportConfig(TrainConfig):
    checkpoint: str = MISSING
    config: str | None = MISSING


@dataclass
class ArenaBuildConfig:
    arena: HFieldConfig = field(default_factory=HFieldConfig)
    seed: int = MISSING


@dataclass
class CheckHFieldConfig:
    arena: HFieldConfig = field(default_factory=HFieldConfig)
    backend: Backend = MISSING
    pit: float = MISSING
    tiles: int = MISSING
    envs_per_tile: int = MISSING
    steps: int = MISSING
    compare: bool = MISSING
    tol: float = MISSING
    bench_envs: int = MISSING


@dataclass
class PaperTablesConfig:
    prefixes: dict[Robot, str | None] = MISSING
    eval_dir: str | None = MISSING
    out: str = MISSING
    train_summaries: str | None = MISSING
    dump_wandb: str | None = MISSING


@dataclass
class PaperStatsConfig:
    prefixes: dict[Robot, str | None] = MISSING
    eval_dir: str = MISSING
    pairs: list[list[str]] = MISSING
    contrasts: list[list[str]] = MISSING
    contrast_metrics: list[str] = MISSING
    pairwise_metrics: list[str] = MISSING
    margin: float = MISSING
    history: str | None = MISSING
    reps: int = MISSING
    poi_reps: int = MISSING
    seed: int = MISSING
    out: str = MISSING


@dataclass
class PaperFiguresConfig:
    prefixes: dict[Robot, str | None] = MISSING
    arena: HFieldConfig = field(default_factory=HFieldConfig)
    dump_history: str | None = MISSING
    history: str | None = MISSING
    terrains: bool = MISSING
    out: str = MISSING


@dataclass
class DominationConfig:
    prefixes: dict[Robot, str | None] = MISSING
    eval_dir: str = MISSING
    level_set: str = MISSING
    method_a: str = MISSING
    method_b: str = MISSING
    min_travel: float = MISSING
    bins: int = MISSING
    out: str = MISSING


SCHEMAS: dict[str, type] = {
    "train": TrainConfig,
    "eval": EvalConfig,
    "sim2sim": Sim2SimConfig,
    "render": RenderConfig,
    "export": ExportConfig,
    "arena": ArenaBuildConfig,
    "check_hfield": CheckHFieldConfig,
    "paper_tables": PaperTablesConfig,
    "paper_stats": PaperStatsConfig,
    "paper_figures": PaperFiguresConfig,
    "domination": DominationConfig,
}

for _name, _schema in SCHEMAS.items():
    ConfigStore.instance().store(name=f"{_name}_schema", node=_schema)

T = TypeVar("T")


def _run_name(*, _root_: DictConfig) -> str:
    try:
        return str(_root_.name)
    except MissingMandatoryValue:
        raise ValueError(
            "name is required: it names the wandb run and the "
            "artifacts/hydra/<name> directory; pass name=<run name>"
        ) from None


OmegaConf.register_new_resolver("run_name", _run_name, replace=True)
OmegaConf.register_new_resolver("eval_name", eval_name, replace=True)


def to_dataclass(cfg: DictConfig, schema: type[T]) -> T:
    """The composed config as its schema dataclass; fails on an unset `???`."""
    obj: Any = OmegaConf.to_object(cfg)
    if not isinstance(obj, schema):
        raise TypeError(
            f"composed config is {type(obj).__name__}, not {schema}"
        )
    return obj


OPTION_GROUPS = ("robot", "mode", "level_space", "arena", "network")


def check_group_options(cfg: DictConfig, choices: Mapping[str, Any]) -> None:
    """A policy file's values win over the group options, so a CLI choice
    (`robot=go1`) that the file's values do not match would be ignored
    silently: fail on it."""
    clashes = []
    for group in OPTION_GROUPS:
        option = choices.get(group)
        if option is None:
            continue
        probe = OmegaConf.create(
            {g: OmegaConf.to_container(cfg[g]) for g in ("mode", "level_space")}
        )
        probe[group] = OmegaConf.load(Path(CONF_DIR) / group / f"{option}.yaml")
        want = OmegaConf.to_container(probe[group], resolve=True)
        assert isinstance(want, dict)
        clashes += [
            f"{group}={option} sets {group}.{key}={value!r}, the config "
            f"has {getattr(cfg[group][key], 'value', cfg[group][key])!r}"
            for key, value in want.items()
            if cfg[group][key] != value
        ]
    if clashes:
        raise ValueError(
            "; ".join(clashes) + ". The policy file's values win over the "
            "option: change the file's values and its `defaults` together"
        )


def as_dict(cfg: Any) -> dict[str, Any]:
    """A schema dataclass as plain values (enums as strings), for wandb."""
    out: Any = OmegaConf.to_container(
        OmegaConf.structured(cfg), enum_to_str=True
    )
    return out
