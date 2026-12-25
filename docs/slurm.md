# SLURM

Job arrays behind the paper grid; the commands in order:
[README](../README.md#reproducing-the-paper).

## Scripts

| script | job | resources (as in the file) |
|---|---|---|
| `build_assets.sbatch` | robot model, `accel` arena, Menagerie, Lite3, B2 and A2 assets for the frozen copy | CPU partition, 4 CPUs, 16 GB, 30 min |
| `brax_ued.sbatch` | one training run per array task (`scripts/brax_ued.py`) | GPU partition, 1 H100, 4 CPUs, 96 GB, 16 h, `--array=0-5` |
| `eval_brax.sbatch` | one final eval per task (`scripts/eval_brax.py`) | as training, 3 h |
| `eval_sim2sim.sbatch` | one sim2sim eval per task (`scripts/eval_sim2sim.py`) | CPU partition, 16 CPUs, 32 GB, 2 h |

## Task layout

- `MODES` = space-separated `conf/mode` options; task =
  mode index x `NSEEDS` + seed offset; seed = `SEED0` + offset. Array size =
  `NSEEDS` x number of modes (`--array=0-99` for 20 modes x 5 seeds).
- Run name `<PREFIX>_<ROBOT>_<mode>_seed<N>`; eval `<run>_final_eval`.
- Donor controls (`cl_yoked`, `cl_matched`, `cl_static`,
  [training.md](training.md#terrain-cl-controls)): `mode.donor` =
  `$PDW/artifacts/brax_ued/<PREFIX>_<ROBOT>_<DONOR_MODE>_seed<D>.curriculum.npz`,
  `D` = `SEED0` + (offset + `DONOR_SHIFT`) mod `NSEEDS`: this task's seed
  shifted cyclically within the array's seeds, so each donor serves one
  student per control and none shares its donor's seed. A shift that is a
  multiple of `NSEEDS` (or `NSEEDS=1`) fails before training. Submit them
  after the donor array finishes (`--dependency=afterok:<job>`): the trace
  is written with the final checkpoint.
- One array per robot (`ROBOT`).

## Job variables

Read by `brax_ued.sbatch`, `eval_brax.sbatch`, `eval_sim2sim.sbatch` and
turned into Hydra overrides.

| variable | default | meaning | scripts |
|---|---|---|---|
| `MODES` | `dr accel` (train); required (evals) | `conf/mode` options; train also takes `<mode>-s<scale>` = `mode.generator_scale=<scale>` | all three |
| `NSEEDS` / `SEED0` | `3` / `0` | seeds per mode / first seed | all three |
| `ROBOT` | `wojtek` | `conf/robot` option | all three |
| `ROBOT_ARGS` | — | `robot.*` overrides, space-separated (`"robot.kp=50 robot.scale=2.0"`, `"robot.terrain_reward=true"`); a run's evals need the same; not part of the run name, so give each set its own `PREFIX` | all three |
| `PREFIX` | `ued` | run-name prefix | all three |
| `SPACE` | `param` | `conf/level_space` option | train, `eval_brax` |
| `BACKEND` | `auto` | `auto` / `jax` / `warp` | train, `eval_brax` |
| `RESUME` | — | full training state of the selected array task | train |
| `NUM_TIMESTEPS` | `300000000` | env steps (`num_timesteps`) | train |
| `DONOR_MODE` | `terrain_cl` | the donor controls' donor run mode | train |
| `DONOR_SHIFT` | `1` | donor seed = this task's seed shifted cyclically by it within the array's seeds; not a multiple of `NSEEDS` | train |
| `TAGS` | — | extra wandb tags, space-separated | train, `eval_brax` |
| `SRC` | `$REPO/src` | `src/` of a frozen copy with built `assets/` and `conf/` beside it | all four |
| `REPO` | `$HOME/workspace/ml-wojtek-ued` | clone with the synced `.venv` | all three |
| `WB_PROJECT` | `wojtek-benchmark-iclr` | wandb project | all three |
| `EVAL_DIR` | `runs/final_eval` | eval output dir under `PDW` | `eval_brax` |
| `PDW` | the WCSS work dir in the script | work dir for checkpoints, evals, donors; logs and `-A` go on the `sbatch` line (`--output`, `--error`, `--account`) | all three |

## Resume a timed-out array task

Training prints the path of each completed state under
`$PDW/artifacts/brax_ued/<run>.states/<invocation>/`. Choose the highest
`iteration-*.state` from the interrupted invocation. Resubmit its array
index with the original environment (including `SRC`, robot, budget,
method list, seed range and donor settings). To resume task 4, pass the
state path to that submission.

```bash
RESUME=/absolute/path/to/iteration-00000062.state \
  sbatch --array=4 --export=ALL slurm/brax_ued.sbatch
```

The task starts a fresh wandb run and continues the saved step counters.
The array index identifies the method and seed, so submit one task for
each selected state file. `RESUME` requests a strict restart. A wrong method
or seed fails at startup. For jobs likely to reach the wall-time limit,
set denser `state_fractions` in the training config before freezing `SRC`
and submitting the initial array.

## Per-robot budgets

| robot | `NUM_TIMESTEPS` | `BACKEND` | why |
|---|---|---|---|
| `wojtek` | `300000000` | `warp` (`auto` resolves to it on a GPU) | the default; 263k env steps/s ([training.md](training.md#throughput)) |
| `go1`, `go2`, `barkour`, `spot` | `1000000000` | `jax` | foot contacts diverge on warp ([robots.md](robots.md)); `backend=warp` is refused |
| `lite3` | `1000000000` | `jax` | provisional budget. Each 20 ms control takes twenty 1 ms steps with three Newton iterations and seven line searches. With 16 environments, CPU time per control measured 5.0× Go1 at zero action and 5.6× at quarter amplitude |
| `a2` | `1000000000` | `jax` | provisional Playground budget. Each 20 ms control takes 10 substeps of 2 ms with 6 Newton iterations and 12 line searches. With 16 environments, CPU time per control measured 4.79× Go1 at zero action and 6.22× at quarter amplitude. GPU throughput is unmeasured |
| `b2` | `1000000000` | `jax` | provisional Playground budget. Ten 2 ms substeps per control. With 16 environments, CPU time per control measured 2.57× Go1 at zero action and 2.99× at quarter amplitude. GPU throughput is unmeasured |
| `a1` | `1000000000` | `jax` | provisional Playground budget. Five 4 ms substeps per control and four Newton iterations. With 16 environments, CPU wall time per control measured 2.28× Go1 at zero action and 2.22× at quarter amplitude. GPU throughput is unmeasured |
| `anymal_c` | `1000000000` | `jax` | provisional Playground budget. Ten 2 ms substeps per action. A batched CPU environment step costs about 2.5× Go1. GPU throughput is unmeasured |

- Lite3 uses 1 ms Euler to preserve the clipped motor response in training
  and native evaluation. GPU throughput with this solver setting is unmeasured.
- Evals use the backend of the training run (`BACKEND` as in training).
- Compare runs only within one backend
  ([training.md](training.md#throughput)).

## Frozen copy

- Jobs run `$SRC/scripts/...` from a copy of `src conf assets` made with
  `git archive HEAD src conf assets`. Git expands the `export-subst` marker
  in `src/training/archive-commit` with that exact revision. The asset
  build verifies the stamp, and training records it with `git_dirty=false`.
  In a checkout training obtains the revision and dirty flag from that
  checkout, including tracked changes and untracked, non-ignored files.
  If training cannot read a revision, it logs a startup warning and
  records null `git_commit` and `git_dirty` in wandb and the trace.
- `conf/` and `assets/` are resolved from `SRC/..`
  ([configuration.md](configuration.md)).
- Assets are built once by `build_assets.sbatch`; the array tasks start
  together and must not rebuild (they depend on the build job).
- `REPO` holds the clone with the synced `.venv` (`uv run --no-sync`).

## Cluster-specific values

Set to WCSS (Lem, H100) at the top of every `slurm/*.sbatch`; another cluster
changes:

| where | value |
|---|---|
| `#SBATCH --account` | compute grant |
| `#SBATCH --partition`, `--gres` | GPU partition / GPU type (`build_assets`, `eval_sim2sim`: a CPU partition) |
| `#SBATCH --output`, `--error` | log directory (SLURM does not create it) |
| `REPO` | clone with the synced `.venv` (default; job variable) |
| `PDW` | work dir: checkpoints `artifacts/brax_ued/` (`<run>.pkl`, `.train.yaml`, `.robot.yaml`, `.curriculum.npz`, `<run>.states/`, and `<run>.snapshots/` with policy and robot-record pairs), evals `runs/final_eval/`, `runs/sim2sim/` |
| `WB_ENTITY`, `WB_PROJECT` | wandb entity / project (`WB_PROJECT` default) (also `ENTITY`, `PROJECT` in `src/paper/runs.py`) |

## Environment the scripts export

- `JAX_PLATFORMS=cuda` on GPU jobs: fail instead of a silent CPU fallback;
  `cpu` on CPU jobs.
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` (warp,
  [environment.md](environment.md#why-the-arena-swap-is-free)).
- `PYTHONPATH=$SRC`, `HYDRA_FULL_ERROR=1`, `PYTHONNOUSERSITE=1`.
