# Configuration

Every entry point is a `@hydra.main` over a YAML config in `conf/` (repo
root). Arguments are Hydra overrides (`key=value`, `group=option`); there are
no `--flags`.

```bash
python src/scripts/brax_ued.py robot=go1 mode=accel seed=1 name=x
python src/scripts/eval_brax.py checkpoint=<pkl> name=x out_dir=<dir> robot=go1
just build-accel-arena                     # arena=benchmark
just render-video checkpoint=<pkl> 'levels=[0.75:3,1.0:17]'
python src/scripts/brax_ued.py --cfg job mode=dr name=x   # print the composed config
```

- Quote list overrides (`'levels=[...]'`, `'tags=[a,b]'`) in zsh, which globs `[...]`.
- **Typed**: each primary's defaults list starts with its schema, a dataclass in
  `src/config/schema.py` registered in Hydra's ConfigStore
  (`<primary>_schema`). YAML holds every value (schema fields are `???`);
  a misspelled key, a wrong type, or a value outside an enum
  (`backend=cuda`, `mode.score=learnabilty`) fails at startup, before any
  jax work. `???` in YAML = required on the command line.
- **Record**: `hydra.job.chdir: false`; `hydra.run.dir` is
  `artifacts/hydra/${run_name:}` (train / eval / sim2sim; a missing
  training or sim2sim `name=` fails with "name is required ... pass name=<run name>") or
  `artifacts/hydra/<entry point>/<timestamp>`; its `.hydra/config.yaml` is the
  composed config of the run. Checkpoint / eval / video paths are the
  config's own (`checkpoint_dir`, `out_dir`, `out`), relative to the launch
  directory.
- `HYDRA_FULL_ERROR=1` is exported in `slurm/*.sbatch` (full tracebacks in
  job logs).
- `conf/` resolves from `src/..` (`config.schema.CONF_DIR`), like the assets:
  a frozen copy (`SRC` in `slurm/`) needs `conf/` beside `src/`.
- wandb gets the composed config (`config.schema.as_dict`), nested
  (`mode.curriculum`, `robot.name`, ...).

## Entry points

| primary | script | `just` | groups |
|---|---|---|---|
| `train.yaml` | `scripts/brax_ued.py`, `scripts/train_export.py` | `train`, `train-export` | robot, mode, level_space, arena, network, policy (optional) |
| `export.yaml` | `scripts/export_policy.py` | `export` | `train.yaml` + `checkpoint`, `config` |
| `profile.yaml` | `scripts/profile_brax_ued.py` | `profile` | `train.yaml` with `mode: dr`, `name: profile` |
| `eval.yaml` | `scripts/eval_brax.py` | `eval` | robot, level_space, arena, network |
| `sim2sim.yaml` | `scripts/eval_sim2sim.py` | `sim2sim` | robot, arena, network |
| `render.yaml` | `scripts/render_video.py` | `render-video` | robot, level_space, arena, network |
| `arena.yaml` | `python -m hfield.arena` | `build-accel-arena` | arena |
| `check_hfield.yaml` | `scripts/check_hfield_batch.py` | — | arena |
| `paper_tables.yaml` | `scripts/paper_tables.py` | `paper-tables` | — |
| `paper_stats.yaml` | `scripts/paper_stats.py` | `paper-stats` | — |
| `paper_figures.yaml` | `scripts/paper_figures.py` (+ `paper/terrains.py`) | `paper-figures` | arena |
| `domination.yaml` | `scripts/compare_domination.py` | `domination` | — |

## Groups

### `robot/` — `RobotConfig`

| option | `name` |
|---|---|
| `wojtek` (default) | `wojtek` |
| `go1` | `go1` — Playground Go1 ([robots.md](robots.md)) |
| `barkour` | `barkour` — Barkour vB |
| `spot` | `spot` — Spot |
| `go2` | `go2` — Unitree Go2 (Go1's env on the Go2 model) |
| `lite3` | Deep Robotics Lite3 (Go1 joystick) |
| `a2` | Unitree A2 (Go1 joystick) |
| `b2` | Unitree B2 (Go1 joystick) |
| `a1` | Unitree A1 (Go1 joystick) |
| `anymal_c` | ANYbotics ANYmal C (Go1 joystick) |

| field | default | meaning |
|---|---|---|
| `name` | the option | robot |
| `kp` | `null` | actuator position gain, > 0; `null` = the robot's own |
| `kd` | `null` | actuator velocity gain (kv), >= 0; `null` = the robot's own |
| `damping` | `null` | leg joint damping, >= 0; `null` = the robot's own |
| `scale` | `null` | size relative to Wojtek; `null` = the robot's `SCALE` |

The four overrides default to `null` in the schema (the one exception to
`MISSING`), so `conf/robot/<option>.yaml` sets only `name`. They apply to the
Playground robots only (Wojtek refuses them); per-robot values and what
reads them: [robots.md](robots.md#overrides-gains-and-scale).
A scalar `robot.kp`, `robot.kd` or `robot.damping` override sets all twelve
joints, replacing the per-joint defaults on A2 and, for `kd`, on ANYmal C.
The checkpoint record stores uniform gains and damping as scalars and
per-joint values as lists in actuator order.

| robot | `kp` | `kd` | `damping` | `SCALE` | success threshold (m) | steps per level |
|---|---|---|---|---|---|---|
| wojtek | — | — | — | 1.0 | 1.0 | 300 |
| go1 | 35 | 0 | 0.5 | 2.5 | 2.5 | 300 |
| go2 | 100 | 0.707 | 2.828 | 2.7 | 2.7 | 300 |
| lite3 | 100 | 2.5 | 0 | 2.5 | 2.5 | 300 |
| a2 | 100 / 100 / 150 | 4 / 4 / 6 | 0.2 / 0.2 / 1 | 3.4 | 3.4 | 420 |
| b2 | 400 | 8 | 1 | 4.3 | 4.3 | 540 |
| a1 | 35 | 0.5 | 0.01 | 2.5 | 2.5 | 300 |
| anymal_c | 200 | 15 / 15 / 4 | 0 | 3.9 | 3.9 | 480 |
| barkour | 50 | 0.5 | 0.024 | 2.5 | 2.5 | 300 |
| spot | 300 | 20 | 1 | 4.3 | 4.3 | 780 |

The robot's size (`robots.scale.robot_scale`: `robot.scale`, else
`ROBOT_SCALE` = each Playground robot's `SCALE`, `robots/*.py`) scales the
arena and terrain feature lengths. The success threshold is
`robots.scale.min_travel` (`min_travel` x the size) and the steps per level
`robots.scale.level_steps` (`level_steps` x the robot's `EPISODE_SCALE`:
1, A2 1.4, ANYmal C 1.6, B2 1.8, Spot 2.6), both at the defaults `min_travel=1.0`, `level_steps=300`.

### `mode/` — `ModeConfig` (train only, required)

`train.yaml`'s `mode:` block holds the defaults every option starts from;
each `mode/<option>.yaml` sets its switches.

| option | `curriculum` | switches |
|---|---|---|
| `dr` | `dr` | — |
| `dr_easy` | `dr_easy` | — |
| `dr_mixed` | `dr_mixed` | — |
| `terrain_cl` | `terrain_cl` | — |
| `accel` | `accel` | — |
| `accel_grow` | `accel` | `mutation: grow` |
| `accel_sfl` | `accel` | `mutation: grow`, `score: learnability` |
| `accel_lp` | `accel` | `score: lp` |
| `accel_cenie` | `accel` | `novelty_coef: 0.5` |
| `traced` | `accel` | `transition_coef: 1.5`, `colearn_coef: 0.6` |
| `plr` | `plr` | — |
| `sfl` | `plr` | `score: learnability` |
| `ncc` | `plr` | `score: learnability`, `ncc_lr: 0.1` |
| `doraemon` | `doraemon` | — |
| `path` | `path` | `replay_prob: 0.9`, `buffer_size: 1000`, `replay_temperature: 0.1`, `replay_staleness: 0.5` |
| `rsdr` | `rsdr` | — |
| `qd` | `qd` | — |
| `qd_nobalance` | `qd` | `qd_balance: false` |
| `qd_nostep` | `qd` | `qd_stepping: false` |
| `qd_travel` | `qd` | `qd_success: travel` |
| `qd_cross` | `qd` | `qd_cross_frac: 0.5` |
| `qd_sae` | `qd` | `qd_cross_frac: 0.5`, `qd_descriptor: sae` |
| `qd_sae_detrend` | `qd` | `qd_cross_frac: 0.5`, `qd_descriptor: sae_detrend` |
| `qd_aurora` | `qd` | `qd_cross_frac: 0.5`, `qd_descriptor: aurora` |
| `paired` | `paired` | — |
| `paired_uni` | `paired` | `bc: uni` |
| `paired_bi` | `paired` | `bc: bi` |
| `paired_evo` | `paired_evo` | — (`mode.bc=uni\|bi` for BC) |
| `cl_yoked` | `cl_yoked` | — (`mode.donor` required) |
| `cl_matched` | `cl_matched` | — (`mode.donor` required) |
| `cl_static` | `cl_static` | — (`mode.donor` required) |
| `cl_scheduled` | `cl_scheduled` | — (`mode.schedule_start` / `schedule_end`) |

The four `cl_*` options are diagnostic controls of Terrain-CL, not
benchmark methods ([training.md](training.md#terrain-cl-controls)).

| field | default | meaning |
|---|---|---|
| `curriculum` | — | `dr` / `dr_easy` / `dr_mixed` / `terrain_cl` / `accel` / `plr` / `paired` / `paired_evo` / `doraemon` / `path` / `rsdr` / `qd` ([training.md](training.md#trainer)), or a Terrain-CL control `cl_yoked` / `cl_matched` / `cl_static` / `cl_scheduled` ([training.md](training.md#terrain-cl-controls)) |
| `replay_prob` | `0.8` | ACCEL/PLR/PAIRED+Evo/PATH: replay probability once the buffer holds `num_lanes` levels; QD: once its archive holds a level |
| `buffer_size` | `4000` | ACCEL/PLR/PAIRED+Evo/PATH: levels kept (highest score) |
| `replay_temperature` | `0.3` | buffered curricula and QD: rank weight `(1 / rank)^(1 / replay_temperature)` (> 0) |
| `replay_staleness` | `0.3` | buffered curricula and QD: staleness share of the replay distribution, in [0, 1] |
| `generator_scale` | `0.1` | easy generator (`dr_easy`, ACCEL and QD explore): `param` shrinks a uniform level to this difficulty, `grid` keeps control points within this of flat |
| `mutation` | `local` | `local` edits, or `grow`: also scale the level away from flat by `U(1, grow_max)` |
| `grow_max` | `1.3` | upper bound of the `grow` factor |
| `score` | `pvl` | level score: positive value loss, `learnability` `p(1-p)`, or `lp` learning progress: signed change in a level's mean episodic return since its previous visit (first visit, mutated children included: 0); `paired_evo` scores PAIRED regret and requires `pvl` |
| `generator` | `easy` | ACCEL explore levels: `easy` generator or `mixed` (`dr_mixed` draw) |
| `latent_dim` | `16` | PAIRED adversary latent size |
| `gen_learning_rate` | `1e-4` | PAIRED adversary Adam step |
| `gen_entropy_coef` | `0.1` | PAIRED adversary entropy bonus |
| `student_entropy_coef` | `0.01` | every student's PPO entropy bonus (brax `entropy_cost`); raise for PAIRED HiEnt |
| `bc` | `none` | PAIRED / PAIRED+Evo distillation: `none`, `uni` (protagonist <- antagonist), `bi` (also antagonist <- protagonist); other curricula fail on non-`none` |
| `bc_coef` | `0.5` | weight of `KL(pi_teacher \|\| pi_student)` in the student loss |
| `bc_every` | `1` | distil on iterations with `iteration % bc_every == 0` (>= 1) |
| `donor` | `null` | `cl_yoked` / `cl_matched` / `cl_static`: path of the donor run's `<run>.curriculum.npz`, trained with this run's robot and scale, `level_space.kind`, `arena`, `num_lanes`, `envs_per_lane` and `level_steps` ([checks](training.md#terrain-cl-controls)); required there, refused (`null` only) on every other curriculum |
| `schedule_start` | `0.0` | `cl_scheduled`: target difficulty `d` at the start of the budget, in `[0, 1]` |
| `schedule_end` | `1.0` | `cl_scheduled`: `d` the schedule reaches at `num_timesteps`, in `[0, 1]` |
| `novelty_coef` | `0.0` | CENIE: share of the novelty ranking in replay and eviction, in [0, 1]; buffered curricula only (`accel`, `plr`, `paired_evo`), 0 = off ([training.md](training.md#trainer)) |
| `novelty_window` | `256` | CENIE: latest trained-on levels the coverage GMM is fit to (>= 1) |
| `novelty_pairs` | `64` | CENIE: state-action pairs kept per level (>= 1) |
| `novelty_components` | `[6, 15]` | CENIE: GMM sizes `[min, max]` fit, the best silhouette score kept; `2 <= min <= max` |
| `transition_coef` | `0.0` | TRACED: weight of the transition prediction loss added to the positive value loss in the level score (>= 0); `accel` / `plr` with `score: pvl` and `novelty_coef: 0` only, 0 = off ([training.md](training.md#trainer)) |
| `colearn_coef` | `0.0` | TRACED: weight of Co-Learnability added to the score in replay and eviction ranking (>= 0); same restrictions as `transition_coef`, 0 = off |
| `ncc_lr` | `0.0` | NCC: the teacher's step size on its replay distribution y (>= 0); buffered curricula only (`accel`, `plr`, `paired_evo`), with `novelty_coef: 0` and `colearn_coef: 0`, 0 = off ([training.md](training.md#trainer)) |
| `ncc_entropy_coef` | `0.05` | NCC: entropy weight in the teacher's objective (>= 0) |
| `ncc_floor` | `1.0e-5` | NCC: least probability of a buffered level under y; with NCC on, `0 < ncc_floor x buffer_size < 1` |
| `doraemon_init` | `100.0` | DORAEMON: the starting Beta has the variance of Beta(init, init) (> 0) ([training.md](training.md#trainer)) |
| `doraemon_kl_bound` | `0.005` | DORAEMON: KL(current \|\| new) bound of each update of the Beta (> 0) |
| `doraemon_success` | `0.5` | DORAEMON: estimated success rate every update keeps, in (0, 1); success = no fall and >= half the commanded distance |
| `path_mastery` | `0.5` | PATH: a lane's command-tracking success (no fall, >= half the commanded distance) at which its level is mastered, in (0, 1] ([training.md](training.md#trainer)) |
| `path_patience` | `20` | PATH: replays a stage-1 level gets to be mastered before a fresh source replaces it (>= 1) |
| `path_switch` | `0.4` | PATH: share of `num_timesteps` before stage 2, in [0, 1]; 0 = PATH:Active alone, 1 = PATH:Random alone |
| `path_fifo` | `960` | PATH: stage 1's path heads, `num_lanes <= path_fifo <= buffer_size` |
| `path_edits` | `3` | PATH: forward edits of a child (>= 1), in place of `level_space.n_edits` |
| `rsdr_beta` | `-20.0` | RSDR: risk parameter of its target exp(beta J), J = command-tracking success (finite; < 0 leans on failed levels, 0 uniform) ([training.md](training.md#trainer)) |
| `qd_bins` | `10` | QD: magnitude bins per capability axis (>= 1) ([training.md](training.md#trainer)) |
| `qd_cell_size` | `4` | QD: levels kept per archive cell (>= 1) |
| `qd_mastery` | `0.5` | QD: mean success of a magnitude bin's levels at which it is mastered, in (0, 1] |
| `qd_fresh_frac` | `0.25` | QD: share of an explore iteration's lanes for fresh easy levels, in [0, 1] |
| `qd_balance` | `true` | QD: replay axis uniform over the 7 axes, then rank + staleness within it; `false`: rank + staleness over the whole archive |
| `qd_stepping` | `true` | QD: stepping-stone children one bin past each axis' mastered bin; `false`: mutation children only |
| `qd_success` | `tracked` | QD: the success fitness and mastery read: `tracked` (no fall, >= half the commanded distance) or `travel` (no fall, >= `min_travel`) |
| `qd_cross_frac` | `0.0` | QD: share of the non-fresh explore lanes for crossovers of two mastered levels, in [0, 1]; > 0 also sends a fully mastered axis' stepping-stone lanes to crossover (`qd_cross`: 0.5) |
| `qd_descriptor` | `hand` | QD: what bins a level into its cell: `hand` (the capability axes), `sae` (TopK sparse autoencoder over the heightmap, 7 latents), `sae_detrend` (`sae` on the heightmap minus its least-squares plane) or `aurora` (dense autoencoder, 3 latents) ([training.md](training.md#trainer)) |

### `level_space/` — `LevelSpaceConfig`

| option | `kind` | `n_edits` (`local` / `grow`) | `edit_scale` |
|---|---|---|---|
| `param` (default: train, eval, render) | `param` | `2` / `2` | `0.1` |
| `grid` | `grid` | `8` / `16` | `0.15` |

`n_edits` / `edit_scale`: ACCEL (and QD fill) mutation strength, training only (eval and
render read `kind`); PATH's forward edits use `edit_scale` with
`mode.path_edits` edits; the only place they exist (`HFieldConfig` is arena
geometry, so `arena.n_edits=...` fails at startup). `n_edits` picks from
`n_edits_by_mutation` by `mode.mutation`, so `mode=accel_grow` / `accel_sfl`
on `level_space=grid` compose to 16 edits; an explicit
`level_space.n_edits=N` overrides it. Spaces:
[levels.md](levels.md#level-spaces).

### `arena/`

Typed by `HFieldConfig`. `benchmark` (the only option, default everywhere):
`amplitude: 0.3`, `coarse_n: 13`, `pad_radius: 0.55`, `pad_taper: 0.2`; the
rest are `HFieldConfig` defaults. Values are in Wojtek units; training,
eval, sim2sim, render and the paper figures scale every length by the robot
(`hfield_config` in `robots/scale.py`). The arena builder writes the
`arena` it is given, and every Wojtek run checks the built arena against its
own `arena` (`hfield.arena.check_arena`), so an override must go to both:

```bash
just build-accel-arena arena.tiles=8
just train mode=dr name=x arena.tiles=8
```

Plain dataclass (`config/hfield_config.py`); the level genome envelope. See
[levels.md](levels.md#level-representation).

| field | dataclass default | `benchmark` | meaning |
|---|---|---|---|
| `patch_radius` | `3.0` | | m, half-width of the square patch |
| `cell_size` | `0.05` | | m, fine hfield resolution |
| `coarse_n` | `9` | `13` | control points per axis of the `grid` genome, unused by `param` |
| `amplitude` | `0.12` | `0.3` | m, peak height/depth off the neutral plane |
| `difficulty` | `1.0` | | runtime terrain-intensity scale in `[0,1]`; `brax_ued.py` leaves it at `1.0` and scales levels itself (`LevelSpace.scaled`), read by the `grid` space only |
| `base_z` | `1.0` | | m, solid base under the hfield (MJCF needs > 0) |
| `pad_radius` | `0.6` | `0.55` | m, flat spawn disc at the centre |
| `pad_taper` | `0.3` | `0.2` | m, ramp width pad → full terrain |
| `tiles` | `16` | | tiles per side of the shared arena, one level each (256) |
| `reach` | `10.0` | | m from its tile centre a robot can read terrain within a level; the gap between tiles is `reach - patch_radius` ([tiled arena](environment.md#tiled-arena)) |
| `grid_size` | *(property)* | | `round(2·patch_radius/cell_size)+1`, fine node count of one level |

`patch_radius`, `cell_size`, `amplitude`, `base_z`, `pad_radius`, `tiles`,
`reach` set the compile-time arena; changing them needs a fresh
`just build-accel-arena` with the same overrides. `coarse_n` (`grid` only) and the edits
shape the genome and can vary between runs.

- `patch_radius=3.0`: a 300-step (6 s) level takes a robot a few metres
  from spawn, so a larger patch would mostly go unwalked and unscored.
- `level_space.edit_scale` is small (`0.1`-`0.15`): an ACCEL mutation is a
  small nudge from a curated parent, not a fresh `generate()`.

### `network/` — `NetworkConfig`

`default` (the only option; `train`, `export`, `eval`, `sim2sim`, `render`):
the policy / value MLPs of the brax PPO student.

| field | default | meaning |
|---|---|---|
| `policy_hidden` | `[512, 256, 128]` | policy hidden layer sizes; the exported actor |
| `value_hidden` | `[512, 256, 128]` | value (critic) hidden layer sizes |
| `activation` | `elu` | `elu` / `relu` / `tanh` / `swish` |

A checkpoint is only readable with the `network` it was trained with:
eval, sim2sim, render and export build the network from the same fields
(`network.policy_hidden=[...]`, or `policy=<name>` for export).

### `policy/` — optional, `train` and `export`

`conf/policy/<name>.yaml`: a whole policy definition (`# @package _global_`)
selected with `policy=<name>`; `train.yaml` lists the group as `null`, so
benchmark runs never read it. A policy file overrides the `robot`, `mode`
and `level_space` options in its `defaults` and sets any other field in its
body; command-line overrides win. `template.yaml` is the starting point
([export.md](export.md#1-define-the-policy)).

## Primaries

`???` = required. `name` / `entity` / `project` are the wandb run, entity
(`""` = default) and project.

### `train.yaml` — `TrainConfig`

| field | default | meaning |
|---|---|---|
| `name` | `???` | wandb run name; checkpoint `<checkpoint_dir>/<name>.pkl` |
| `entity` / `project` | `""` / `wojtek-benchmark-iclr` | wandb |
| `backend` | `auto` | physics: `auto` (warp on a GPU, jax on CPU; jax for the Playground robots) / `jax` / `warp` (refused for them) |
| `seed` | `0` | |
| `num_timesteps` | `300000000` | env steps (protagonist only for PAIRED); ≥ 1, the run stops at the first iteration that reaches it |
| `num_lanes` | `256` | levels per iteration, ≤ `arena.tiles²` |
| `envs_per_lane` | `32` | envs per level |
| `level_steps` | `300` | Wojtek's steps per iteration (A2 runs 1.4x, ANYmal C 1.6x, B2 1.8x, Spot 2.6x: `robots.scale.level_steps`); the robot's count is a multiple of the 20-step unroll |
| `eval_every` | `10` | iterations between in-training evals, starting at iteration 0. The final iteration also gets an eval |
| `eval_levels` | `512` | uniform levels per eval difficulty |
| `min_travel` | `1.0` | m (Wojtek units) from spawn for a success |
| `checkpoint_dir` | `null` | no checkpoint when null; `train-export` requires it |
| `state_fractions` | `[0.25, 0.5, 0.75]` | save full training states after crossing these fractions of `num_timesteps` in (0, 1]. An empty list disables state saves. Requires `checkpoint_dir` |
| `resume` | `null` | path to a full training state. Restart the same run at its next iteration ([training.md](training.md#training-states)) |
| `fork_from` | `null` | path to a full state for a fork under a new name and the parent seed. Student-side changes preserve the curriculum ([training.md](training.md#training-states)) |
| `num_snapshots` | `10` | number of evenly spaced snapshot targets. Each moves forward to the first evaluated iteration at or after it, with one policy per distinct iteration. Zero disables snapshots |
| `curriculum_trace` | `true` | write `<checkpoint_dir>/<name>.curriculum.npz`, the per-iteration, per-lane curriculum ([training.md](training.md#curriculum-trace)); nothing without a `checkpoint_dir` |
| `export_dir` | `artifacts/export` | `train-export` writes `<export_dir>/<name>/` |
| `tags` | `[]` | extra wandb tags (always: `brax-ued`, curriculum, robot) |
| `ppo.*` | | brax PPO, see below |

`ppo` (`PPOConfig`; mujoco_playground's locomotion recipe, also logged to
wandb as `ppo.*`):

| field | default | meaning |
|---|---|---|
| `unroll_length` | `20` | steps per PPO update; `level_steps` is a multiple |
| `num_minibatches` | `32` | |
| `num_updates_per_batch` | `4` | epochs over one unroll |
| `discounting` | `0.97` | |
| `gae_lambda` | `0.95` | |
| `learning_rate` | `3e-4` | Adam |
| `clipping_epsilon` | `0.2` | |
| `max_grad_norm` | `1.0` | global-norm clip |

A checkpoint (`<checkpoint_dir>/<name>.pkl`) is followed by
`<name>.train.yaml`: means of the training metrics over the run's last 10
iterations (the export README reads it), and `<name>.robot.yaml`: the robot
it trained as (compiled gains, scale, success threshold), which eval and
sim2sim check ([robots.md](robots.md#overrides-gains-and-scale)). With
`curriculum_trace`, also `<name>.curriculum.npz`: the run's curriculum
history ([training.md](training.md#curriculum-trace)).

### `export.yaml` — `ExportConfig`

`train.yaml` plus:

| field | default | meaning |
|---|---|---|
| `checkpoint` | `???` | the final `.pkl` of a run |
| `config` | `null` | a composed config YAML (a run's `.hydra/config.yaml`, an export's `config.yaml`) whose values replace the composed ones, except `checkpoint_dir`, `export_dir`; it holds the mode, so `mode=` is not needed with it |

The training config comes from `policy=<name>`, from `config=`, or from
overrides ([export.md](export.md#3-export-an-existing-checkpoint)).
`hydra.run.dir` is `artifacts/hydra/export`.

### `profile.yaml` — `TrainConfig`

`train.yaml` with `mode: dr`, `name: profile`; set
`backend`, `robot`, `num_lanes`, `envs_per_lane`, `level_steps`,
`eval_levels` as in training (`just profile backend=warp`). The printed
record's `backend` is the config value.

### `eval.yaml` — `EvalConfig`

| field | default | meaning |
|---|---|---|
| `checkpoint` | `???` | final `.pkl` or intermediate `.snapshot` inference params |
| `name` | derived from `checkpoint` | `<stem>_final_eval` for final policies and `<stem>_eval` for snapshots. Used for wandb and `<out_dir>/<name>.{json,npz}` |
| `out_dir` | `???` | |
| `entity` / `project` | `""` / `wojtek-benchmark-iclr` | |
| `backend` | `auto` | score on the backend the run trained on |
| `num_levels` | `2048` | levels per random set |
| `difficulties` | `[0.0, 0.1, …, 1.0]` plus `0.25`, `0.75` | d of the `random/d<d>` sets, all on the same genomes |
| `episodes` | `4` | per level per pass |
| `suite_instances` | `64` | levels per suite cell, flat set, axis step |
| `chunk_envs` | `4096` | envs per batch |
| `level_steps` | `300` | Wojtek's steps; the robot's: `robots.scale.level_steps` |
| `min_travel` | `1.0` | m, Wojtek units |
| `alphas` | `[0.1, 0.25]` | CVaR levels |
| `seed` | `1234` | |
| `tags` | `[]` | extra wandb tags |

### `sim2sim.yaml` — `Sim2SimConfig`

Requires an explicit `name`. As `eval.yaml` minus `backend` (always jax: `CpuPhysics` steps the jax env's
data layout), `level_space` (always `param`), `difficulties`, `alphas` and `tags`;
`num_levels` `256`, `chunk_envs` `1024`.

### `render.yaml` — `RenderConfig`

| field | default | meaning |
|---|---|---|
| `checkpoint` | `???` | |
| `levels` | `???` | `D:SEED` strings, one clip each (`'levels=[0.75:3,1.0:17]'`) |
| `out_dir` | `artifacts/videos` | |
| `seconds` | `20.0` | must fit in one episode |
| `fps` / `width` / `height` | `30` / `1280` / `720` | |
| `command` | `[0.3, 0.0, 0.2]` | held `[VX, VY, WZ]` (m/s, m/s, rad/s) |
| `seed` | `0` | reset key |
| `backend` | `auto` | |

### `arena.yaml` — `ArenaBuildConfig`

`arena` (group, `benchmark`) and `seed` (`0`). Writes the `accel` arena assets.

### `check_hfield.yaml` — `CheckHFieldConfig`

| field | default | meaning |
|---|---|---|
| `backend` | `auto` | |
| `pit` | `0.05` | m below the flat plane |
| `tiles` | `8` | tiles in use |
| `envs_per_tile` | `2` | |
| `steps` | `100` | zero-action steps |
| `compare` | `false` | run jax and warp, fail on disagreement |
| `tol` | `0.005` | m, `compare` pit-depth tolerance |
| `bench_envs` | `0` | > 0: time env steps on that many envs instead |

### `paper_tables.yaml` / `paper_figures.yaml`

| field | default | meaning |
|---|---|---|
| `prefixes.<robot>` (`wojtek`, `go1`, `barkour`, `spot`, `go2`, `lite3`, `anymal_c`, `a1`, `b2`, `a2`) | `ued_<robot>` (`null` for A1, A2, B2, Lite3 and ANYmal C) | run-name prefix per robot; a robot set to `null` is skipped |
| `eval_dir` | `null` | tables: dir of `eval_brax.py` outputs (required unless `dump_wandb`) |
| `train_summaries` | `null` | tables: JSON from `dump_wandb`, for `compute.tex` |
| `dump_wandb` | `null` | tables: write training summaries JSON, exit |
| `dump_history` | `null` | figures: write wandb histories JSON, exit |
| `history` | `null` | figures: JSON from `dump_history` → `curves.pdf`, `composition.pdf` |
| `terrains` | `false` | figures: render `terrains.pdf` / `robots.pdf` on `arena` |
| `out` | `artifacts/paper/tables` / `artifacts/paper/figs` | |

### `paper_stats.yaml` — `PaperStatsConfig`

[results.md](results.md#paper-statistics).

| field | default | meaning |
|---|---|---|
| `prefixes.<robot>` | `ued_<robot>` | run-name prefix per robot, as in `paper_tables`; a robot set to `null` is skipped |
| `eval_dir` | `???` | dir of `eval_brax.py` outputs |
| `pairs` | the paper's `[X, Y]` comparisons | P(X > Y) pairs for `named_pairs` and `poi.pdf`; a pair without runs of both is skipped, one that is not two different methods is refused |
| `contrasts` | scheduled − static, matched − scheduled, yoked − matched, Terrain-CL − yoked, Terrain-CL − DR-easy and − DR-mixed | ordered method IDs `[X, Y]` for per-robot mean differences |
| `contrast_metrics` | success and CVaR25 at d = 0.25 and 0.5, suite success, learning-curve AUC at both difficulties | run metric keys for Welch and equivalence tests |
| `pairwise_metrics` | success at d = 0.25, 0.5, 1.0, CVaR25 and return at d = 0.5, suite and `param/uniform` success | metric keys of the all-pairs Welch + Holm tests, one family per robot and metric |
| `margin` | `0.03` | positive half-width of the equivalence interval, in metric units |
| `history` | `null` | optional JSON from `just paper-figures dump_history=FILE` for the AUC metrics |
| `reps` | `10000` | bootstrap resamples for IQM / mean CIs (rliable's default is 50000; 10000 moves no CI end by more than 0.003) |
| `poi_reps` | `2000` | bootstrap resamples for P(X > Y) CIs (rliable's README value) |
| `seed` | `0` | numpy seed for the bootstraps |
| `out` | `artifacts/paper/stats` | `stats.json`, `stats.tex`, `iqm.pdf`, `poi.pdf`, `contrasts.json`, `contrasts.tex` |

### `domination.yaml` — `DominationConfig`

[results.md](results.md#domination-comparison).

| field | default | meaning |
|---|---|---|
| `prefixes.<robot>` | `ued_<robot>` | run-name prefix per robot, as in `paper_tables`; a robot set to `null` is skipped |
| `eval_dir` | `???` | dir of `eval_brax.py` npz dumps |
| `level_set` | `random_d0.25` | per-level npz set: `random_d<d>` (`random_d1.0`, ...) or `param_uniform` |
| `method_a` / `method_b` | `accel` / `dr` | the heatmap's pair: A on x, B on y |
| `min_travel` | `1.0` | m (Wojtek units, scaled by robot) for a solved episode, as eval_brax |
| `bins` | `10` | heatmap bins per axis |
| `out` | `artifacts/paper/domination` | `domination.json` and figures |
