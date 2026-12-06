#!/bin/bash
#SBATCH --job-name=wued-brax-ued
#SBATCH --account=hpc-danbor2008-1756464546
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96gb
#SBATCH --time=16:00:00
#SBATCH --array=0-5
#SBATCH --output=/lustre/pd03/hpc-danbor2008-1756464546/jakgil6519/wojtek-ued/logs/%x_%A_%a.out
#SBATCH --error=/lustre/pd03/hpc-danbor2008-1756464546/jakgil6519/wojtek-ued/logs/%x_%A_%a.out
# Cluster-specific: the #SBATCH account, partition, gres and log paths above
# and the variables below (docs/slurm.md).
# task = mode_index * NSEEDS + seed offset over MODES (default "dr accel");
# seed = SEED0 + offset (NSEEDS 3, SEED0 0: seeds 0-2). Size the array as
# NSEEDS * number of modes. Assets (robot + accel arena) must already be
# built; tasks start together and must not rebuild. The donor controls
# (cl_yoked, cl_matched, cl_static) need their donor runs finished first.
set -euo pipefail

REPO="${REPO:-$HOME/workspace/ml-wojtek-ued}"
PDW="${PDW:-/lustre/pd03/hpc-danbor2008-1756464546/jakgil6519/wojtek-ued}"
WB_ENTITY=dominikgalus9-wroc-aw-university-of-science-and-technology
WB_PROJECT="${WB_PROJECT:-wojtek-benchmark-iclr}"

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
# fail instead of silently falling back to CPU when CUDA init fails
# (seen: CUDA_ERROR_MPS_CONNECTION_FAILED on some nodes)
export JAX_PLATFORMS=cuda
# warp allocates its collision scratch outside JAX's pool (env/warp.py)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# SRC=<dir>/src, a frozen copy with the built assets/ and conf/ beside it
# (wojtek_env and config.schema resolve them from src/..), keeps queued jobs
# on the submitted code
SRC="${SRC:-$REPO/src}"
export PYTHONPATH="$SRC"
cd "$REPO" || exit 1

read -ra MODES <<<"${MODES:-dr accel}"
NSEEDS="${NSEEDS:-3}"
VARIANT="${MODES[$((SLURM_ARRAY_TASK_ID / NSEEDS))]}"
# VARIANT = a conf/mode/ option; a "-s<scale>" suffix overrides the easy
# generator's mode.generator_scale. SPACE: conf/level_space/ option.
SPACE="${SPACE:-param}"
PREFIX="${PREFIX:-ued}"
# ROBOT: a conf/robot/ option
ROBOT="${ROBOT:-wojtek}"
# ROBOT_ARGS: robot.* Hydra overrides, space-separated ("robot.kp=50
# robot.scale=2.0"); the evals of a run need the same ones
read -ra ROBOT_ARGS <<<"${ROBOT_ARGS:-}"
for arg in "${ROBOT_ARGS[@]}"; do
  [[ "$arg" == robot.* ]] || {
    echo "ROBOT_ARGS entry '$arg' is not a robot.* override" >&2
    exit 1
  }
done
# BACKEND: auto (warp on the GPU) | jax | warp; TAGS: extra wandb tags
read -ra TAG_LIST <<<"${TAGS:-}"
TAG_LIST_CSV="$(
  IFS=,
  echo "${TAG_LIST[*]}"
)"
MODE="${VARIANT%-s*}"
OVERRIDES=("mode=$MODE" "level_space=$SPACE")
if [[ "$VARIANT" == *-s* ]]; then
  OVERRIDES+=("mode.generator_scale=${VARIANT##*-s}")
fi
OFFSET=$((SLURM_ARRAY_TASK_ID % NSEEDS))
SEED=$((${SEED0:-0} + OFFSET))
RUN="${PREFIX}_${ROBOT}_${VARIANT}_seed${SEED}"
CKPT="$PDW/artifacts/brax_ued"
# a donor control replays <PREFIX>_<ROBOT>_<DONOR_MODE>_seed<D>'s trace, D =
# this task's seed shifted cyclically by DONOR_SHIFT within the array's
# seeds: every donor serves one student, never one of its own seed
case "$MODE" in
cl_yoked | cl_matched | cl_static)
  SHIFT="${DONOR_SHIFT:-1}"
  if ((SHIFT % NSEEDS == 0)); then
    echo "DONOR_SHIFT=$SHIFT with NSEEDS=$NSEEDS gives $MODE its donor's" \
      "seed; pick a shift that is not a multiple of NSEEDS (NSEEDS >= 2)" >&2
    exit 1
  fi
  DONOR_SEED=$((${SEED0:-0} + (OFFSET + SHIFT % NSEEDS + NSEEDS) % NSEEDS))
  DONOR_RUN="${PREFIX}_${ROBOT}_${DONOR_MODE:-terrain_cl}_seed${DONOR_SEED}"
  OVERRIDES+=("mode.donor=$CKPT/$DONOR_RUN.curriculum.npz")
  ;;
esac
if [[ -n "${RESUME:-}" ]]; then
  OVERRIDES+=("resume=$RESUME")
fi
echo "job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} on ${SLURM_JOB_NODELIST}: $RUN"

uv run --no-sync python "$SRC/scripts/brax_ued.py" "${OVERRIDES[@]}" \
  "name=$RUN" "seed=$SEED" "entity=$WB_ENTITY" "project=$WB_PROJECT" \
  "num_timesteps=${NUM_TIMESTEPS:-300000000}" \
  "checkpoint_dir=$CKPT" "robot=$ROBOT" \
  "${ROBOT_ARGS[@]}" "backend=${BACKEND:-auto}" "tags=[$TAG_LIST_CSV]"
