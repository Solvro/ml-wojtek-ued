# Quadruped UED Benchmark

**Is It the Curriculum or Just the Easy Start? Benchmarking Unsupervised
Environment Design on Quadrupeds**

[![arXiv](https://img.shields.io/badge/arXiv-2610.40364-b31b1b.svg)](https://arxiv.org/abs/2610.40364)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](.python-version)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![JAX](https://img.shields.io/badge/JAX-accelerated-A142F4)](https://github.com/jax-ml/jax)
[![MuJoCo MJX](https://img.shields.io/badge/physics-MuJoCo%20MJX-0B5FFF)](https://mujoco.readthedocs.io/en/stable/mjx.html)
[![Brax PPO](https://img.shields.io/badge/RL-Brax%20PPO-F4B400)](https://github.com/google/brax)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](https://github.com/astral-sh/ruff)

Unsupervised Environment Design (UED) and domain-randomization curricula
for legged locomotion, run under one protocol. A brax-PPO student walks on
procedurally generated heightfield levels, and the curriculum decides which
levels it sees. **20 curricula x 10 quadrupeds**, trained, evaluated and
compared with one pipeline on MuJoCo MJX (jax or warp backend).

## What's inside

- **Curricula**: DR baselines, a robotics terrain curriculum, replay
  (PLR⊥, SFL), editing (ACCEL and variants), learned teachers (PAIRED
  family, NCC) and distribution-fitting methods (DORAEMON, RSDR). All drive
  the same PPO student at matched env-step budgets.
- **Robots**: the closed-chain W01-TEK plus nine open-chain MuJoCo
  Playground quadrupeds, with terrain, success threshold and level length
  scaled to each robot's size.
- **Level space**: 8 interpretable terrain parameters (roughness, slope,
  stairs, gaps, blocks) in `[0, 1]`, rendered onto one tile each of a
  shared 16 x 16 heightfield arena, so levels swap without recompiling.
- **Evaluation**: success on random levels and 28 held-out structured
  terrains, CVaR tails, capability envelopes per terrain feature, sim2sim on
  CPU MuJoCo variants.
- **Paper tooling**: LaTeX tables, rliable statistics (IQM, stratified
  bootstrap, probability of improvement), per-robot significance tests,
  level-by-level domination comparison, figures.
- **Export**: train one policy from a YAML and export it to ONNX with a
  generated deployment README ([docs/export.md](docs/export.md)).

## Methods

`mode=<option>` (`conf/mode/`). Details:
[docs/overview.md](docs/overview.md#methods),
[docs/training.md](docs/training.md#trainer).

| `mode=` | method | idea | source | paper |
|---|---|---|---|---|
| `dr` | DR | fresh uniform levels at full difficulty | Tobin et al. 2017 | yes |
| `dr_easy` | DR-easy | DR over the easy generator (near flat) | ablation | yes |
| `dr_mixed` | DR-mixed | uniform levels scaled by a per-level difficulty `U(0, 1)` | ablation | yes |
| `terrain_cl` | Terrain-CL | per-lane difficulty rows, promoted on success, demoted on short travel | Rudin et al. 2022 | yes |
| `plr` | PLR⊥ | rank + staleness replay of high-regret levels | Jiang et al. 2021 | yes |
| `sfl` | SFL | PLR⊥ scored by learnability `p(1-p)` | Rutherford et al. 2024 | yes |
| `accel` | ACCEL | PLR⊥ buffer + mutation of replayed levels | Parker-Holder et al. 2022 | yes |
| `accel_grow` | ACCEL-grow | ACCEL, mutation also scales levels away from flat | ablation | yes |
| `accel_sfl` | ACCEL-SFL | ACCEL-grow scored by learnability | ACCEL + SFL | yes |
| `accel_lp` | ACCEL-LP | ACCEL scored by learning progress | Li et al. 2026 | yes |
| `accel_cenie` | ACCEL-CENIE | ACCEL, replay ranked by regret and state-action novelty | Teoh et al. 2024 | |
| `traced` | TRACED | ACCEL scored by regret + transition prediction error, Co-Learnability ranking | Cho et al. 2026 | |
| `ncc` | NCC | SFL with replay from a gradient-ascent teacher over the buffer | Monette et al. 2025 | |
| `doraemon` | DORAEMON | Beta DR whose entropy grows while success stays >= 50 % | Tiboni et al. 2024 | |
| `path` | PATH | paths of ever harder levels from easy sources, then ACCEL | Liu & Chen 2026 | |
| `rsdr` | RSDR | Gaussian-mixture DR fitted toward the levels the student fails | Jeong & Yang 2026 | |
| `paired` | PAIRED | learned level generator, protagonist + antagonist regret | Dennis et al. 2020 | yes |
| `paired_uni` | PAIRED+UniBC | PAIRED, protagonist distils the antagonist | Mediratta et al. 2023 | yes |
| `paired_bi` | PAIRED+BiBC | PAIRED, distillation in both directions | Mediratta et al. 2023 | yes |
| `paired_evo` | PAIRED+Evo | ACCEL's buffer and mutation scored by PAIRED regret | PAIRED + ACCEL | yes |

- "paper" marks the 14 methods of the preprint.
- Terrain-CL's diagnostic controls (`cl_static`, `cl_scheduled`,
  `cl_matched`, `cl_yoked`, labels Static DR, Scheduled DR,
  Matched-Schedule, Yoked-CL) separate its difficulty mix, pacing and
  feedback. They are not benchmark methods:
  [docs/training.md](docs/training.md#terrain-cl-controls).

## Robots

`robot=<option>` (`conf/robot/`). Details: [docs/robots.md](docs/robots.md).

| `robot=` | robot | maker | notes | paper |
|---|---|---|---|---|
| `wojtek` | W01-TEK | [machinekind](https://github.com/machinekind/w01-tek) | closed-chain legs, scale 1 reference, warp or jax | yes |
| `go1` | Go1 | Unitree | Playground Go1 | yes |
| `go2` | Go2 | Unitree | Go1's env on the Menagerie model | yes |
| `barkour` | Barkour vB | Google | Playground Barkour | yes |
| `spot` | Spot | Boston Dynamics | Playground Spot, 780-step levels | yes |
| `a1` | A1 | Unitree | Go1 joystick on Menagerie's A1, feet-only | |
| `a2` | A2 | Unitree | Go1 joystick on Unitree's MJCF, 420-step levels | |
| `b2` | B2 | Unitree | Go1 joystick on Unitree's MJCF, 540-step levels | |
| `lite3` | Lite3 | Deep Robotics | Go1 joystick on the official MJCF | |
| `anymal_c` | ANYmal C | ANYbotics | Go1 joystick on Menagerie's MJX model, 480-step levels | |

- Playground robots run on the jax backend only.
- Scales, leg lengths, thresholds and budgets:
  [docs/robots.md](docs/robots.md),
  [docs/slurm.md](docs/slurm.md#per-robot-budgets).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).
Python 3.12 is pinned (`.python-version`). macOS and Linux work for tests,
smoke runs and the paper tooling. Training at scale needs Linux x86_64 with
an NVIDIA GPU (CUDA 12).

```bash
git clone https://github.com/Solvro/ml-wojtek-ued.git
cd ml-wojtek-ued
just sync                # uv sync --extra dev
```

Build the generated assets (gitignored, once per checkout):

```bash
just build               # W01-TEK MJX model
just build-accel-arena   # tiled terrain arena
uv run python -c "from mujoco_playground._src.mjx_env import \
ensure_menagerie_exists; ensure_menagerie_exists()"   # Menagerie meshes
just fetch-lite3         # only for robot=lite3
just fetch-b2            # only for robot=b2
just fetch-a2            # only for robot=a2
```

CPU smoke run (a few minutes, no GPU, wandb offline):

```bash
WANDB_MODE=offline JAX_PLATFORMS=cpu just train mode=accel name=smoke \
  backend=jax num_lanes=2 envs_per_lane=16 level_steps=20 eval_levels=2 \
  eval_every=1 num_timesteps=1500 mode.buffer_size=8 \
  checkpoint_dir=artifacts/checkpoints
```

- Print a composed config instead of running it:
  `just train --cfg job mode=paired robot=go1 name=x`
- All recipes: `just --list`. Tests: `uv run pytest -q`.
- One run, eval and video: [docs/setup.md](docs/setup.md#run).

## Reproducing the paper

14 methods x 5 robots (`wojtek`, `go1`, `go2`, `barkour`, `spot`) x seeds
0 to 4 = **350 training runs**, each followed by one final eval, then the
domination comparison, tables and figures.

| robot | env steps (`NUM_TIMESTEPS`) | physics backend (`BACKEND`) |
|---|---|---|
| `wojtek` | 300M | `warp` |
| `go1`, `go2`, `barkour`, `spot` | 1B | `jax` |

- Shared by all runs: 256 levels x 32 envs per iteration, 300-step levels
  (Spot 780), `level_space=param`, `arena=benchmark`.
- PAIRED variants count protagonist steps only, so they simulate about
  twice as many.
- Final eval (`conf/eval.yaml`): 2048 levels per random set, 4 episodes x 2
  passes, 64 levels per suite cell, success = no fall and >= 1 m x robot
  scale, CVaR 10 / 25 %, seed 1234, on the training backend.
- Run names: `ued_<robot>_<mode>_seed<N>`, evals
  `ued_<robot>_<mode>_seed<N>_final_eval`.

### 1. Cluster setup

- Linux x86_64, one NVIDIA GPU per run (H100 used), CUDA 12 driver.
- On the cluster: clone, `uv sync --locked --extra dev`, `wandb login`.
- Edit the cluster values at the top of `slurm/*.sbatch` (account,
  partition, log dir, `REPO`, `PDW`, wandb entity and project):
  [docs/slurm.md](docs/slurm.md#cluster-specific-values).

### 2. Assets and frozen copy

Jobs run from a frozen copy of `src conf assets`, so later edits do not
reach queued jobs. The build job creates every robot model, the arena and
the Menagerie meshes inside it:

```bash
PDW=/path/to/work/dir                  # as PDW in slurm/*.sbatch
COPY="$PDW/copies/$(git rev-parse --short HEAD)"
mkdir -p "$PDW/logs" "$COPY"            # SLURM does not create the log dir
git archive HEAD src conf assets | tar -x -C "$COPY"
BUILD=$(SRC="$COPY/src" sbatch --parsable slurm/build_assets.sbatch)
```

### 3. Train and evaluate (70 tasks per robot)

```bash
export SRC="$COPY/src" NSEEDS=5 TAGS=paper
export MODES="dr dr_easy dr_mixed terrain_cl plr sfl accel accel_grow accel_sfl accel_lp paired paired_uni paired_bi paired_evo"

# W01-TEK: 300M steps, warp. Each eval task starts when its training
# task finishes (aftercorr).
T=$(ROBOT=wojtek NUM_TIMESTEPS=300000000 BACKEND=warp sbatch --parsable \
  --time=04:00:00 --dependency="afterok:$BUILD" --array=0-69 slurm/brax_ued.sbatch)
ROBOT=wojtek BACKEND=warp sbatch --dependency="aftercorr:$T" --array=0-69 \
  slurm/eval_brax.sbatch

# Playground robots: 1B steps, jax
for ROBOT in go1 go2 barkour spot; do
  T=$(ROBOT="$ROBOT" NUM_TIMESTEPS=1000000000 BACKEND=jax sbatch --parsable \
    --time=06:00:00 --dependency="afterok:$BUILD" --array=0-69 slurm/brax_ued.sbatch)
  ROBOT="$ROBOT" BACKEND=jax sbatch --dependency="aftercorr:$T" --array=0-69 \
    slurm/eval_brax.sbatch
done
```

- Task = mode index x 5 + seed. Array size = 5 x number of modes.
- All 20 curricula: add `accel_cenie traced ncc doraemon path rsdr` to
  `MODES` and use `--array=0-99`.
- Clusters may cap queued array tasks per user (WCSS: 500). Submit later
  robots once earlier tasks have finished.
- Checkpoints: `$PDW/artifacts/brax_ued/ued_<robot>_<mode>_seed<N>.pkl`.
  Evals: `$PDW/runs/final_eval/<run>_final_eval.{json,npz}`, also logged
  to wandb.
- Re-run evals for finished checkpoints: the same `eval_brax.sbatch` lines
  without `--dependency`.
- Cost: a W01-TEK run ~0.5 GPU-h (warp, H100), a Playground run ~1 GPU-h
  per 1B steps, PAIRED variants ~2x
  ([docs/training.md](docs/training.md#throughput)).
- Variables and defaults: [docs/slurm.md](docs/slurm.md#job-variables).
  Optional transfer test: `slurm/eval_sim2sim.sbatch`
  ([docs/evaluation.md](docs/evaluation.md#sim2sim)).

Copy the evals to a laptop. The rest runs without a GPU:

```bash
rsync -a "user@login-node:$PDW/runs/final_eval/" artifacts/final_eval/
```

### 4. Domination comparison

```bash
just domination eval_dir=artifacts/final_eval                  # ACCEL vs DR, d0.25
just domination eval_dir=artifacts/final_eval level_set=param_uniform \
  out=artifacts/paper/domination_param_uniform                  # appendix
just domination eval_dir=artifacts/final_eval method_a=plr method_b=dr \
  out=artifacts/paper/domination_plr_dr
```

Output in `artifacts/paper/domination/`. Method:
[docs/results.md](docs/results.md#domination-comparison).

### 5. Tables, statistics and figures

```bash
just paper-tables dump_wandb=artifacts/paper/summaries.json
just paper-tables eval_dir=artifacts/final_eval \
  train_summaries=artifacts/paper/summaries.json
just paper-figures dump_history=artifacts/paper/history.json
just paper-figures history=artifacts/paper/history.json
just paper-stats eval_dir=artifacts/final_eval \
  history=artifacts/paper/history.json
JAX_PLATFORMS=cpu just paper-figures terrains=true
```

| output | from |
|---|---|
| `artifacts/paper/tables/`: `main.tex`, `detail.tex`, `uniform.tex`, `envelopes.tex`, `results.csv` | final evals |
| `artifacts/paper/tables/compute.tex` | wandb run summaries |
| `artifacts/paper/stats/`: `stats.tex`, `stats.json`, `iqm.pdf`, `poi.pdf` | final evals (rliable) |
| `artifacts/paper/stats/`: `contrasts.*`, `pairwise.*` | final evals and histories (Welch, TOST, Holm) |
| `artifacts/paper/figs/`: `curves.pdf`, `composition.pdf` | wandb histories |
| `artifacts/paper/figs/`: `terrains.pdf`, `robots.pdf` | rendered levels (built assets) |

- `dump_wandb` and `dump_history` read the wandb project set in
  `src/paper/runs.py` (`ENTITY`, `PROJECT`).
- Robots without runs: `prefixes.<robot>=null`.
- Tables are bare booktabs `tabular`s. The paper owns floats, captions and
  labels.
- Details: [docs/results.md](docs/results.md).

## Repository layout

```
src/
  training/     brax-PPO student, the curricula, PAIRED, train loop
  hfield/       level spaces, tiled arena
  env/          FunctionalEnv on the shared arena, warp helpers
  robots/       Playground quadrupeds on the tiled arena
  evaluation/   final eval, sim2sim, domination
  paper/        tables, statistics, figures, labels
  export/       checkpoint to ONNX policy and its README
  scripts/      Hydra entry points behind `just` and slurm/
  wojtek_env/   W01-TEK env library (frozen)
conf/           Hydra configs: robot/ mode/ level_space/ arena/ network/ policy/
slurm/          job arrays: assets, train, final eval, sim2sim
tests/          pytest, mirrors src/
docs/           documentation
```

Full repo map: [docs/overview.md](docs/overview.md#repo-map).

## Documentation

Page map: [docs/index.md](docs/index.md).

| page | read it for |
|---|---|
| [overview](docs/overview.md) | methods, robots, level space, metrics, pipeline, repo map |
| [setup](docs/setup.md) | install, dependency pins, assets, outputs |
| [training](docs/training.md) | trainer, curricula, PAIRED, throughput |
| [robots](docs/robots.md) | per-robot models, scales, thresholds |
| [evaluation](docs/evaluation.md) | final eval, sim2sim, videos |
| [results](docs/results.md) | tables, statistics, figures, domination |
| [slurm](docs/slurm.md) | job variables, per-robot budgets, cluster values |
| [configuration](docs/configuration.md) | every Hydra config and field |
| [export](docs/export.md) | train from one YAML, export to ONNX |
| [development](docs/development.md) | layout rules, recipes, tests, adding features |

## Citation

```bibtex
@misc{gilewicz2026curriculum,
  title         = {Is It the Curriculum or Just the Easy Start? Benchmarking Unsupervised Environment Design on Quadrupeds},
  author        = {Gilewicz, Jakub and Galus, Dominik and Wojdas, Piotr},
  year          = {2026},
  eprint        = {2610.40364},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2610.40364}
}
```

## License

[MIT](LICENSE). The W01-TEK model comes from
[machinekind/w01-tek](https://github.com/machinekind/w01-tek) (Apache 2.0).
Fetched robot models keep their own licences
([docs/setup.md](docs/setup.md#build-generated-assets)).
