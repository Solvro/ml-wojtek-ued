import jax
import numpy as np

from config.schema import (
    BC,
    BUFFERED,
    PAIRED,
    Curriculum,
    Descriptor,
    Generator,
    LevelSpaceKind,
    ModeConfig,
    Mutation,
    Score,
    TrainConfig,
)
from env.factory import check_wojtek_arena, make_env, tile_reset
from hfield.level_space import LevelSpace, ParamSpace, make_level_space
from hfield.tiles import TileLayout
from robots.scale import hfield_config, level_steps, min_travel, robot_scale
from training.adversary import Adversary
from training.archive import Archive
from training.context import KeyStream, Streams, TrainContext
from training.controls import (
    CONTROLS,
    ControlLanes,
    ControlState,
    DonorReference,
    check_controls,
)
from training.descriptor import LearnedDescriptor
from training.doraemon import Doraemon
from training.novelty import Coverage
from training.path import PathHeads
from training.rsdr import Rsdr
from training.student import Student
from training.terrain_cl import TerrainLanes
from training.transition import TransitionModel
from training.unroll import make_unroll


def check_config(cfg: TrainConfig) -> None:
    if cfg.num_timesteps < 1:
        raise ValueError(
            f"num_timesteps={cfg.num_timesteps} runs no iteration: no "
            "policy to checkpoint and no curriculum to trace"
        )
    steps = level_steps(cfg.robot, cfg.level_steps)
    if steps % cfg.ppo.unroll_length:
        raise ValueError(
            f"{steps} steps per level (level_steps={cfg.level_steps}, "
            f"robot={cfg.robot.name}) must be a multiple of "
            f"ppo.unroll_length={cfg.ppo.unroll_length}"
        )
    mode = cfg.mode
    if mode.bc != BC.none and mode.curriculum not in PAIRED:
        raise ValueError(
            f"mode.bc={mode.bc} distils between PAIRED's two students; "
            f"mode.curriculum={mode.curriculum} has one. Use mode=paired_uni, "
            "mode=paired_bi or mode=paired_evo with mode.bc"
        )
    if mode.bc_every < 1:
        raise ValueError(f"mode.bc_every={mode.bc_every} must be >= 1")
    if mode.curriculum == Curriculum.paired_evo and mode.score != Score.pvl:
        raise ValueError(
            f"mode.score={mode.score} does not apply to paired_evo, whose "
            "level score is the PAIRED regret; drop the override"
        )
    check_controls(cfg)
    check_replay(mode)
    check_novelty(mode)
    check_traced(mode)
    check_ncc(mode)
    check_doraemon(cfg)
    check_path(cfg)
    check_rsdr(cfg)
    check_qd(cfg)


def check_replay(mode: ModeConfig) -> None:
    if mode.replay_temperature <= 0 or not 0 <= mode.replay_staleness <= 1:
        raise ValueError(
            f"mode.replay_temperature={mode.replay_temperature} must be > 0 "
            f"and mode.replay_staleness={mode.replay_staleness} in [0, 1]"
        )


def check_novelty(mode: ModeConfig) -> None:
    if not 0.0 <= mode.novelty_coef <= 1.0:
        raise ValueError(
            f"mode.novelty_coef={mode.novelty_coef} must be in [0, 1]"
        )
    if mode.novelty_coef and mode.curriculum not in BUFFERED:
        raise ValueError(
            "mode.novelty_coef mixes CENIE novelty into the level buffer's "
            f"replay; mode.curriculum={mode.curriculum} has no buffer. Use "
            "mode=accel_cenie, or mode.novelty_coef on accel, plr or "
            "paired_evo"
        )
    components = mode.novelty_components
    if len(components) != 2 or not 2 <= components[0] <= components[1]:
        raise ValueError(
            f"mode.novelty_components={components} must be [min, max] with "
            "2 <= min <= max: the silhouette score needs two clusters"
        )
    if min(mode.novelty_window, mode.novelty_pairs) < 1:
        raise ValueError(
            f"mode.novelty_window={mode.novelty_window} and "
            f"mode.novelty_pairs={mode.novelty_pairs} must be >= 1"
        )


def check_traced(mode: ModeConfig) -> None:
    coefs = {
        "mode.transition_coef": mode.transition_coef,
        "mode.colearn_coef": mode.colearn_coef,
    }
    for name, value in coefs.items():
        if value < 0:
            raise ValueError(f"{name}={value} must be >= 0")
    on = [f"{name}={value}" for name, value in coefs.items() if value]
    if not on:
        return
    switches = " and ".join(on)
    if mode.curriculum not in (Curriculum.accel, Curriculum.plr):
        raise ValueError(
            f"{switches} reweights the level buffer's positive value loss "
            f"(TRACED); mode.curriculum={mode.curriculum} has no such score. "
            "Use mode=traced, or the coefficients on accel or plr"
        )
    if mode.score != Score.pvl:
        raise ValueError(
            f"{switches} adds to the positive value loss (TRACED); "
            f"mode.score={mode.score} replaces it. Use mode.score=pvl"
        )
    if mode.novelty_coef:
        raise ValueError(
            f"{switches} (TRACED) and mode.novelty_coef={mode.novelty_coef} "
            "(CENIE) each redefine the replay ranking; run them separately"
        )


def check_ncc(mode: ModeConfig) -> None:
    if mode.ncc_lr < 0 or mode.ncc_entropy_coef < 0:
        raise ValueError(
            f"mode.ncc_lr={mode.ncc_lr} and "
            f"mode.ncc_entropy_coef={mode.ncc_entropy_coef} must be >= 0"
        )
    if not mode.ncc_lr:
        return
    if mode.curriculum not in BUFFERED:
        raise ValueError(
            f"mode.ncc_lr={mode.ncc_lr} samples the level buffer's replay "
            f"from NCC's teacher; mode.curriculum={mode.curriculum} has no "
            "buffer. Use mode=ncc, or mode.ncc_lr on accel, plr or paired_evo"
        )
    # y >= floor keeps the entropy's gradient, log y, finite
    if not 0 < mode.ncc_floor * mode.buffer_size < 1:
        raise ValueError(
            f"mode.ncc_floor={mode.ncc_floor} must be > 0 and below "
            f"1 / mode.buffer_size={mode.buffer_size}: every buffered level "
            "keeps at least that probability"
        )
    others = {
        "mode.novelty_coef": mode.novelty_coef,
        "mode.colearn_coef": mode.colearn_coef,
    }
    for name, value in others.items():
        if value:
            raise ValueError(
                f"mode.ncc_lr={mode.ncc_lr} (NCC) replaces the replay "
                f"distribution {name}={value} reweights; run them separately"
            )


def check_doraemon(cfg: TrainConfig) -> None:
    mode = cfg.mode
    if mode.curriculum != Curriculum.doraemon:
        return
    if cfg.level_space.kind != LevelSpaceKind.param:
        raise ValueError(
            "mode=doraemon randomizes the param space's terrain parameters; "
            f"level_space={cfg.level_space.kind} has none. Use "
            "level_space=param"
        )
    if mode.doraemon_init <= 0 or mode.doraemon_kl_bound <= 0:
        raise ValueError(
            f"mode.doraemon_init={mode.doraemon_init} and "
            f"mode.doraemon_kl_bound={mode.doraemon_kl_bound} must be > 0"
        )
    if not 0 < mode.doraemon_success < 1:
        raise ValueError(
            f"mode.doraemon_success={mode.doraemon_success} must be in (0, 1)"
        )


def check_path(cfg: TrainConfig) -> None:
    mode = cfg.mode
    if mode.curriculum != Curriculum.path:
        return
    if cfg.level_space.kind != LevelSpaceKind.param:
        raise ValueError(
            "mode=path edits the param space's terrain parameters toward "
            f"harder; level_space={cfg.level_space.kind} has no such "
            "direction. Use level_space=param"
        )
    recipe = (
        mode.mutation == Mutation.local
        and mode.generator == Generator.easy
        and mode.score == Score.pvl
    )
    if not recipe or mode.novelty_coef or mode.ncc_lr:
        raise ValueError(
            "mode=path mutates by forward edits, starts paths from the easy "
            "generator and scores by positive value loss; drop the "
            "mode.mutation, mode.generator, mode.score, mode.novelty_coef "
            "and mode.ncc_lr overrides"
        )
    check_path_values(cfg)


def check_path_values(cfg: TrainConfig) -> None:
    mode = cfg.mode
    if not 0 < mode.path_mastery <= 1 or not 0 <= mode.path_switch <= 1:
        raise ValueError(
            f"mode.path_mastery={mode.path_mastery} must be in (0, 1] and "
            f"mode.path_switch={mode.path_switch} in [0, 1]"
        )
    if min(mode.path_patience, mode.path_edits) < 1:
        raise ValueError(
            f"mode.path_patience={mode.path_patience} and "
            f"mode.path_edits={mode.path_edits} must be >= 1"
        )
    if not cfg.num_lanes <= mode.path_fifo <= mode.buffer_size:
        raise ValueError(
            f"mode.path_fifo={mode.path_fifo} must hold an iteration's "
            f"num_lanes={cfg.num_lanes} distinct heads and fit stage 2's "
            f"mode.buffer_size={mode.buffer_size}"
        )


def check_rsdr(cfg: TrainConfig) -> None:
    mode = cfg.mode
    if mode.curriculum != Curriculum.rsdr:
        return
    if cfg.level_space.kind != LevelSpaceKind.param:
        raise ValueError(
            "mode=rsdr samples the param space's terrain parameters; "
            f"level_space={cfg.level_space.kind} has none. Use "
            "level_space=param"
        )
    if not np.isfinite(mode.rsdr_beta):
        raise ValueError(f"mode.rsdr_beta={mode.rsdr_beta} must be finite")


def check_qd(cfg: TrainConfig) -> None:
    mode = cfg.mode
    if mode.curriculum != Curriculum.qd:
        return
    if cfg.level_space.kind != LevelSpaceKind.param:
        raise ValueError(
            "mode=qd bins levels by the param space's capability axes; "
            f"level_space={cfg.level_space.kind} has none. Use "
            "level_space=param"
        )
    if min(mode.qd_bins, mode.qd_cell_size) < 1:
        raise ValueError(
            f"mode.qd_bins={mode.qd_bins} and "
            f"mode.qd_cell_size={mode.qd_cell_size} must be >= 1"
        )
    if not 0 < mode.qd_mastery <= 1 or not 0 <= mode.qd_fresh_frac <= 1:
        raise ValueError(
            f"mode.qd_mastery={mode.qd_mastery} must be in (0, 1] and "
            f"mode.qd_fresh_frac={mode.qd_fresh_frac} in [0, 1]"
        )
    if not 0 <= mode.qd_cross_frac <= 1:
        raise ValueError(
            f"mode.qd_cross_frac={mode.qd_cross_frac} must be in [0, 1]"
        )


def mode_qd(mode: ModeConfig, space: LevelSpace) -> Archive | None:
    """QD's empty archive (with its unfit learned descriptor), None for
    other curricula."""
    if mode.curriculum != Curriculum.qd:
        return None
    if mode.qd_descriptor == Descriptor.hand:
        return Archive(mode.qd_bins, mode.qd_cell_size)
    assert isinstance(space, ParamSpace)
    descriptor = LearnedDescriptor(mode.qd_descriptor, space, mode.qd_bins)
    return Archive(mode.qd_bins, mode.qd_cell_size, descriptor)


def mode_path(cfg: TrainConfig, shape: tuple[int, ...]) -> PathHeads | None:
    """PATH's empty path heads, None for other curricula."""
    if cfg.mode.curriculum != Curriculum.path:
        return None
    return PathHeads(cfg.mode.path_fifo, shape)


def mode_doraemon(mode: ModeConfig) -> Doraemon | None:
    """DORAEMON's starting Beta, None for other curricula."""
    if mode.curriculum != Curriculum.doraemon:
        return None
    return Doraemon(
        mode.doraemon_init, mode.doraemon_kl_bound, mode.doraemon_success
    )


def mode_rsdr(cfg: TrainConfig) -> Rsdr | None:
    """RSDR's starting mixture, drawn from the run's seed; None for other
    curricula."""
    if cfg.mode.curriculum != Curriculum.rsdr:
        return None
    return Rsdr(cfg.mode.rsdr_beta, np.random.default_rng(cfg.seed))


def train_space(cfg: TrainConfig) -> LevelSpace:
    return make_level_space(
        cfg.level_space.kind,
        hfield_config(cfg.robot, cfg.arena),
        n_edits=cfg.level_space.n_edits,
        edit_scale=cfg.level_space.edit_scale,
        robot_scale=robot_scale(cfg.robot),
    )


def build(
    cfg: TrainConfig,
    control_state: ControlState | DonorReference | None = None,
    fork_streams: Streams | None = None,
) -> TrainContext:
    robot, backend = cfg.robot, cfg.backend
    space = train_space(cfg)
    config = space.config
    # a donor that does not fit fails before any env is built
    rng = np.random.default_rng(cfg.seed)
    if fork_streams is not None:
        rng.bit_generator.state = fork_streams.numpy
    control = None
    if cfg.mode.curriculum in CONTROLS:
        control = ControlLanes(cfg, space, rng, control_state)
    check_wojtek_arena(robot.name, config)
    layout = TileLayout(config)
    if cfg.num_lanes > layout.n_tiles:
        raise ValueError(
            f"num_lanes={cfg.num_lanes} exceeds the arena's {layout.n_tiles} "
            "tiles, one level each; rebuild it with a larger arena.tiles"
        )
    num_envs = cfg.num_lanes * cfg.envs_per_lane
    env = make_env(robot, backend, config, num_envs=num_envs, train=True)
    steps = level_steps(robot, cfg.level_steps)
    reach = env.travel.reach(steps, env.travel.sensing)
    layout.check_reach(reach, f"{steps} steps per level")
    eval_envs = 2 * min(cfg.eval_levels, layout.n_tiles)
    eval_env = make_env(
        robot,
        backend,
        config,
        num_envs=eval_envs,
        train=False,
        eval_travel=(min_travel(robot, cfg.min_travel), steps),
    )
    next_key = KeyStream(cfg.seed)
    entropy = cfg.mode.student_entropy_coef
    student = Student(env, next_key(), entropy, cfg.ppo, cfg.network)
    paired = cfg.mode.curriculum in PAIRED
    antagonist = (
        Student(env, next_key(), entropy, cfg.ppo, cfg.network)
        if paired
        else None
    )
    if fork_streams is not None:
        next_key.restore(fork_streams.key)
    adversary = None
    if cfg.mode.curriculum == Curriculum.paired:
        adversary = Adversary(cfg.mode, space.gen_shape, next_key())
    transition = None
    if cfg.mode.transition_coef:
        obs_size = env.observation_size.actor
        transition = TransitionModel(obs_size, env.action_size, next_key())
    _, dr_in_axes = env.sample_dr(jax.random.key(0), num_envs)
    reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None, dr_in_axes, 0)))
    terrain = None
    if cfg.mode.curriculum == Curriculum.terrain_cl:
        terrain = TerrainLanes(space, rng, cfg.num_lanes)
    coverage = Coverage(cfg.mode) if cfg.mode.novelty_coef else None

    return TrainContext(
        cfg=cfg,
        env=env,
        student=student,
        antagonist=antagonist,
        adversary=adversary,
        space=space,
        layout=layout,
        assemble=jax.jit(layout.assemble),
        rng=rng,
        next_key=next_key,
        reset=reset,
        eval_reset=tile_reset(eval_env),
        unroll=make_unroll(env, student.make_policy, dr_in_axes),
        eval_unroll=make_unroll(eval_env, student.make_policy, None),
        children=np.zeros((0, *space.shape)),
        child_parent_ids=np.empty(0, dtype=np.int64),
        terrain=terrain,
        control=control,
        coverage=coverage,
        transition=transition,
        doraemon=mode_doraemon(cfg.mode),
        path=mode_path(cfg, space.shape),
        rsdr=mode_rsdr(cfg),
        qd=mode_qd(cfg.mode, space),
    )
