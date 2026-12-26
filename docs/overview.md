# Overview

Quadruped UED Benchmark: Unsupervised Environment Design (UED) for quadruped
locomotion on procedural terrain. A brax-PPO student trains against a
curriculum that generates, replays or edits heightfield levels. 28 curricula
(`conf/mode/`) x 10 robots (`conf/robot/`), every level of an iteration on its
own tile of one shared MJX heightfield. Commands to reproduce the paper:
[README](../README.md#reproducing-the-paper).

## Pipeline

```mermaid
flowchart LR
  A["just build<br>just build-accel-arena"] --> T["train<br>scripts/brax_ued.py<br>&lt;run&gt;.pkl + wandb run"]
  T --> E["final eval<br>scripts/eval_brax.py<br>&lt;run&gt;_final_eval.{json,npz}"]
  T -. optional .-> S["sim2sim<br>scripts/eval_sim2sim.py"]
  T --> W["wandb summaries / histories"]
  E --> D["domination<br>scripts/compare_domination.py"]
  E --> P["paper tables<br>scripts/paper_tables.py"]
  W --> P
  E --> R["paper stats<br>scripts/paper_stats.py"]
  W --> F["paper figures<br>scripts/paper_figures.py"]
```

- Run name `<prefix>_<robot>_<mode>_seed<N>` (prefix `ued`); eval dumps
  `<run>_final_eval`. The paper scripts read `prefixes.<robot>`
  (default `ued_<robot>`). Commands: [README](../README.md#reproducing-the-paper).

## Methods

`mode=<option>` selects a curriculum (`conf/mode/`).

| `mode=` | curriculum | citation |
|---|---|---|
| `dr` | fresh uniform levels at full difficulty | domain randomization (Tobin et al. 2017) |
| `dr_easy` | DR over the easy generator (uniform levels shrunk to difficulty `generator_scale`) | ablation: "train easy" without a curriculum |
| `dr_mixed` | uniform levels scaled by a per-level difficulty `U(0, 1)` | ablation |
| `terrain_cl` | per lane a fixed uniform level at row `r` in `0..10` (shrunk to `d = r/10`); promote at >= 50 % success, demote below half the commanded distance | Terrain-CL (Rudin et al. 2022, legged_gym `terrain_levels`) |
| `plr` | robust PLR (PLR⊥): rank + staleness replay of high-regret levels, explore iterations score fresh DR levels without training | Jiang et al. 2021 (PLR; Replay-Guided Adversarial Environment Design) |
| `sfl` | PLR⊥ scored by learnability `p(1-p)` | approximation of SFL (Rutherford et al. 2024) |
| `accel` | PLR⊥ buffer + mutation of replayed levels; explore iterations score children + fresh easy levels | ACCEL (Parker-Holder et al. 2022) |
| `accel_grow` | ACCEL, mutation also scales the level away from flat by `U(1, grow_max)` | ablation |
| `accel_sfl` | `accel_grow` scored by learnability | ACCEL + SFL score |
| `accel_lp` | `accel` scored by learning progress: signed change in mean episodic return since the level's previous visit | ACCEL + learning progress (LP-ACRL, Li et al. 2026) |
| `accel_cenie` | `accel`, replay ranked half by positive value loss, half by novelty: how unlikely the level's state-action pairs are under a GMM of the student's recent ones | ACCEL-CENIE (Teoh et al. 2024) |
| `traced` | `accel` scored by positive value loss + a learned transition model's prediction error on the level; replay also ranks by Co-Learnability: how much training on the previous replay's levels lowered the scores of the levels replayed next | TRACED (Cho et al. 2026) |
| `ncc` | `sfl` with replay drawn from a teacher's distribution over the buffer, moved by projected gradient ascent on expected score + entropy | NCC (Monette et al. 2025) |
| `doraemon` | DR from a Beta per level parameter, started at flat terrain, whose entropy grows in KL-bounded steps while the student's estimated command-tracking success rate stays >= 50 % | DORAEMON (Tiboni et al. 2024) |
| `path` | for 40 % of the budget, paths of ever harder levels from easy sources: a mastered level (>= 50 % command tracking) gives way to its forward-edited child, one stuck for 20 visits to a fresh source; then ACCEL on them, mutating only mastered levels forward | PATH (Liu & Chen 2026) |
| `rsdr` | DR from a Gaussian mixture over the level parameters, started at the box centre and fitted each iteration by reverse KL to exp(-20 x command-tracking success): it leans on the levels the student fails | RSDR (Jeong & Yang 2026) |
| `qd` | MAP-Elites archive over the 7 eval capability axes (dominant axis x 10 magnitude bins x 3 background bins, 4 levels per cell, fitness = learnability on command tracking); replay balanced over the axes, explore iterations score stepping stones (a level of each axis' last mastered bin moved one bin further), mutations and 25 % fresh easy levels | new method, after MAP-Elites (Mouret & Clune 2015) |
| `qd_nobalance` | `qd`, replay by fitness rank + staleness over the whole archive | ablation |
| `qd_nostep` | `qd` without stepping stones (mutations + fresh levels) | ablation |
| `qd_travel` | `qd`, fitness and mastery on the `min_travel` success | ablation |
| `qd_cross` | `qd` + crossover: half the non-fresh explore lanes, and the stepping-stone lanes of an axis mastered to its top bin, combine two mastered levels of different axes (per feature the harder parent's value), so the archive reaches compound levels | variant |
| `qd_sae` | `qd_cross` with a learned cell: TopK sparse autoencoder over the heightmap (7 latents: dominant latent x activation bin x background), refit every 20 iterations; stepping stones = best of 16 mutations, uniform crossover | ablation, after k-sparse autoencoders (Makhzani & Frey 2013) |
| `qd_aurora` | `qd_sae` with a dense 3-D latent (z1 x z2 x z3 quantile bins) | ablation, after AURORA (Cully 2019) |
| `qd_sae_detrend` | `qd_sae` on the pooled heightmap minus its least-squares plane (slopes flatten, local structure stays) | ablation |
| `paired` | learned level generator, protagonist + antagonist, PAIRED regret | PAIRED (Dennis et al. 2020) |
| `paired_uni` | PAIRED + UniBC (protagonist distils the antagonist) | Mediratta et al. 2023 (Stabilizing UED with a Learned Adversary) |
| `paired_bi` | PAIRED + BiBC (both directions) | Mediratta et al. 2023 |
| `paired_evo` | ACCEL's buffer and mutation scored by PAIRED regret, two students | PAIRED regret + ACCEL editing |

Diagnostic controls of Terrain-CL, not benchmark methods: Terrain-CL's
lanes with the rows chosen without the student's results, to separate what
of Terrain-CL's result comes from its difficulty mix, its pacing and its
feedback ([training.md](training.md#terrain-cl-controls)).

| `mode=` | rows at iteration t | keeps | removes |
|---|---|---|---|
| `cl_static` | i.i.d. from a donor Terrain-CL run's time-aggregated row histogram | the difficulty mix | pacing, feedback |
| `cl_scheduled` | `10 x d(t)` stochastically rounded, `d` linear in training progress | a fixed pacing | Terrain-CL's pacing, feedback |
| `cl_matched` | the donor's rows of iteration t, permuted across lanes | the donor's pacing | per-lane feedback |
| `cl_yoked` | the donor's rows of iteration t, lane for lane (its exact levels) | the donor's level sequence | this student's feedback |

- Level score: positive value loss = mean positive GAE advantage of a lane
  (`plr`, `accel`, `accel_grow`); learnability (`sfl`, `accel_sfl`,
  `ncc`);
  learning progress (`accel_lp`); PAIRED regret (`paired*`). The `dr*`
  modes score nothing; `terrain_cl` moves lanes by success and travel;
  `doraemon` moves its distribution by the lanes' command tracking (no
  fall, >= half the commanded distance); `path` grows its paths on it and
  scores its buffer by positive value loss; `rsdr` tilts its mixture
  toward the levels of low command tracking; `qd` keeps per-cell levels by
  learnability on command tracking (`qd_travel`: on success).
  `accel_cenie` mixes a state-action novelty ranking into the positive
  value loss's; `traced` adds the transition prediction loss to the
  positive value loss and Co-Learnability to its ranking; `ncc` replaces
  rank + staleness replay with its teacher's distribution
  ([training.md](training.md#trainer)).
- Details and switches: [training.md](training.md#trainer), [PAIRED](training.md#paired).

## Robots

`robot=<option>` (`conf/robot/`).

| `robot=` | model | `SCALE` | physics DR |
|---|---|---|---|
| `wojtek` | W01-TEK (closed-chain legs, `wojtek_env`) | 1.0 | `wojtek_env` baseline |
| `go1` | Unitree Go1 (Playground) | 2.5 | Playground Go1 |
| `barkour` | Google Barkour vB (Playground) | 2.5 | none |
| `spot` | Boston Dynamics Spot (Playground) | 4.3 | none |
| `go2` | Unitree Go2 (Go1's env on the menagerie model) | 2.7 | Go1's |
| `lite3` | Deep Robotics Lite3 (Go1 joystick on the official MJCF) | 2.5 | Go1's |
| `a2` | Unitree A2 (Go1 joystick on Unitree’s feet-only MJCF) | 3.4 | Go1's |
| `b2` | Unitree B2 (Go1 joystick on Unitree’s feet-only MJCF) | 4.3 | Go1's |
| `a1` | Unitree A1 (Go1 joystick on a feet-only rewrite of Menagerie’s A1) | 2.5 | Go1's |
| `anymal_c` | ANYbotics ANYmal C (Go1 joystick on Menagerie's MJX model) | 3.9 | Go1's |

- A1, A2, B2, Lite3 and ANYmal C use leg length to scale terrain, the critic’s
  height scan and the success threshold. Go1, Go2, Barkour and Spot use
  their published scales.
- Details: [robots.md](robots.md).

## Export

`just train-export policy=<name>` / `just export checkpoint=<pkl>`: one YAML
(`conf/policy/`) defines a run; the result is `artifacts/export/<name>/`
(`policy.onnx`, `config.yaml`, a generated `README.md`).
[export.md](export.md).

## Level space

`level_space=param` (default; `conf/level_space/`).

- 8 parameters in `[0, 1]` + a never-mutated noise seed; ranges in Wojtek
  units: rough amplitude 0–0.10 m / wavelength 0.2–1.0 m, radial slope
  −20…+18°, radial stairs −0.08…+0.05 m high / 0.15–0.60 m wide, gaps
  0–0.06 m wide, blocks 0–0.06 m high / 0.15–0.60 m wide.
- Rendered onto a 6 m x 6 m patch (`arena=benchmark`, amplitude ±0.3 m,
  flat spawn pad 0.55 m), one level per tile of a 16 x 16 arena.
- `level_space=grid` (13 x 13 control-point genome) is the other option.
- Details: [levels.md](levels.md#level-spaces).

## Metrics

Computed by `eval_brax.py`.

- **Success**: no fall and >= `min_travel` (1 m x `SCALE`) from spawn after
  300 controls (6 s) for Wojtek, A1, Go1, Go2, Lite3 and Barkour, 420 (8.4 s) for A2, 480 (9.6 s) for ANYmal C, 540 (10.8 s) for B2 and 780 (15.6 s) for Spot. Evaluation uses the deterministic policy with physics DR off.
- **Sets**: `random/d<d>` (2048 genomes shrunk toward flat by each d in
  `difficulties`, 0 to 1, `random/d0.25` is the paper's headline),
  `param/uniform` (2048 levels from the full box), `suite/*` (28 held-out
  structured terrains), `flat`, `axis/<feature>` capability ramps.
- **CVaR10 / CVaR25**: mean success of the worst 10 / 25 % of levels,
  cross-fitted over two independent passes.
- **Solvable subset** (`paper_tables`): `param/uniform` levels some run of the
  robot passes, cross-fitted.
- **Axis envelope**: largest feature magnitude passed at 50 % success.
- **Domination** (`compare_domination`): per-level solve rates of two
  methods, `a_better` / `b_better` / ties, mean difference with bootstrap
  CI, binomial noise reference, method x method matrix.
- 95 % bootstrap CIs over levels. Details:
  [evaluation.md](evaluation.md#final-eval).

## Two layers

| Layer | Location | Role | Tooling |
|---|---|---|---|
| Env library | `src/wojtek_env/` | Wojtek MJX env, procedural terrain, Gymnasium wrapper, build/check CLIs | hatchling-packaged, excluded from ruff |
| Research code | `src/{config,env,robots,hfield,training,export,evaluation,rendering,paper,diagnostics,scripts}/` | trainer, curricula, levels, eval, paper tooling | ruff + ty |

`src/wojtek_env/` is extracted from the W01-TEK robot stack and treated as a
stable dependency (env only). Details: [environment.md](environment.md).

## Repo map

```
src/
  wojtek_env/        env library (see environment.md)
    envs/            MJX envs: joystick, getup, jump  (registry.make_env)
    terrain/         procedural terrain generator + curriculum wrapper
    gymnasium/       WojtekGymEnv
    tools/           build_model / build_terrain / check_* CLIs
    paths.py         repo-relative asset paths, robot constants
  config/            Hydra structured configs  (see configuration.md)
    hfield_config.py HFieldConfig (level envelope, the `arena` group)
    schema.py        schema dataclass per entry point, enums, CONF_DIR
    eval_name.py     eval run names derived from the checkpoint's basename
  env/               Wojtek / Playground robots as jit/vmap training envs
    functional.py    FunctionalEnv: pure reset/step on the shared arena; Obs
    factory.py       make_env (Wojtek or a Playground robot), check_wojtek_arena
    overrides.py     shared env override dicts (movement / terrain / arena)
    travel.py        TravelBounds: how far an env can read terrain per level
    divergence.py    end_diverged: end episodes whose physics blew up
    height_lookup.py Wojtek's terrain lookup rebuilt from hfield_data
    warp.py          warp backend memory checks and graph cache
  robots/
    terrain.py       TerrainRobot: arena scene, spawn, fall, scan, commands
    go1.py barkour.py spot.py go2.py lite3.py anymal_c.py a1.py a2.py b2.py   one file per Playground robot
    registry.py      TERRAIN_ROBOTS: robot name -> class
    scale.py         robot_scale, pd_gains, hfield_config, min_travel (robot.* overrides)
    record.py        RobotRecord: `<run>.robot.yaml` beside the checkpoint, checked by eval
    fetch_*.sh       pinned Lite3 / B2 / A2 model checkouts (`just fetch-*`)
  hfield/            heightfield levels  (see levels.md)
    manager.py       HFieldManager: generate / mutate / upsample a grid level
    level_space.py   level spaces (`param`, `grid`)
    arena.py         write the static tiled "accel" MJCF arena assets
    tiles.py         TileLayout: one level per tile of the shared arena
  training/          the trainer behind scripts/brax_ued.py
    ppo.py           brax PPO networks (hyperparameters: `ppo` / `network` config)
    student.py       Student: params, optimizer, jitted update / regret / BC KL
    unroll.py        jitted policy rollout on the shared arena
    context.py       TrainContext (everything build makes), KeyStream
    build.py         build a TrainContext from TrainConfig, check_config
    iteration.py     run_levels: one outer iteration over the lanes
    curricula.py     DR / Terrain-CL / its controls / ACCEL / PLR / PAIRED / PAIRED+Evo / DORAEMON / PATH / RSDR / QD iterations
    buffer.py        LevelBuffer (rank + staleness replay, or NCC's y)
    ncc.py           NCC teacher: truncated-simplex projection, TiAda-Adam ascent (ncc)
    doraemon.py      DORAEMON's Beta and its entropy-maximising update (doraemon)
    path.py          PATH's stage-1 path heads, stage switch, stage-2 edit bases (path)
    rsdr.py          RSDR's tanh-mapped Gaussian mixture and its GMMVI update (rsdr)
    archive.py       QD's capability-axis MAP-Elites archive, descriptor, stepping stones, crossover (qd*)
    descriptor.py    QD's learned descriptors: heightmap autoencoder, quantile bins (qd_sae, qd_sae_detrend, qd_aurora)
    progress.py      learning progress scoring (accel_lp)
    novelty.py       CENIE state-action coverage and novelty (accel_cenie)
    gmm.py           diagonal GMM: k-means++, EM, silhouette selection
    transition.py    TRACED transition model and prediction loss (traced)
    terrain_cl.py    Terrain-CL curriculum
    controls.py      Terrain-CL's controls: row rules, donor checks
    budget.py        env steps per iteration, iterations per run
    adversary.py     PAIRED adversary (single-step PPO on regret)
    generator.py     LevelGenerator network (PAIRED adversary policy)
    paired.py        PAIRED regret, student BC KL, BC weights
    evaluate.py      in-training eval on uniform levels
    metrics.py       level composition of the levels trained on
    train.py         the train loop: wandb, logging, checkpoint
    summary.py       final training metrics beside the checkpoint
    trace.py         the curriculum trace beside the checkpoint
    trace_segments.py  join the trace segments of resumed runs
    state.py         full training state: schedule, save, load
    restart.py       checks a resume request against the saved state
    snapshots.py     policy snapshots during training
    provenance.py    source revision, package versions, backend of a run
    atomic.py        atomic file writes
    archive-commit   revision stamp expanded by `git archive`
  export/            checkpoint + config -> ONNX policy + deployment README
    contract.py      obs layout, joints, gains, commands, built from the env
    playground_obs.py  Playground obs layout measured by shifting input signals
    onnx_graph.py    the deterministic actor as an ONNX graph
    verify.py        onnxruntime vs JAX at export
    readme.py        the generated README
    run.py           export_policy: the three output files
  evaluation/        behind eval_brax / eval_sim2sim / compare_domination
    rollout.py       EvalContext, chunked deterministic rollouts
    suite.py         held-out structured terrain suite
    stats.py         cross-fitted CVaR, bootstrap CIs, capability envelopes
    final_eval.py    eval_brax's level sets and metrics
    physics_variants.py  sim2sim's CPU MuJoCo model transforms
    cpu_physics.py   CpuPhysics: CPU MuJoCo stepping under the jax env
    sim2sim.py       sim2sim's level sets, metrics, build
    domination.py    level-by-level method comparison (solve rates, stats)
  rendering/
    scene.py         one-tile render model of a level
    video.py         mp4 clips (render_video)
  paper/
    runs.py          eval/run loading, solvable subset, wandb summaries
    labels.py        robot / method labels
    latex.py         booktabs cells and tabulars
    tables.py        main / envelopes / compute tables, CSV
    stats.py         rliable IQM, bootstrap CIs, probability of improvement
    stats_plots.py   interval estimates and probability-of-improvement figures
    contrasts.py     per-robot Welch and TOST method contrasts
    pairwise.py      all-pairs Welch tests, Holm correction, Hedges' g
    auc.py           learning-curve AUC from the wandb history dump
    figures.py       curves and composition figures
    domination.py    domination heatmaps and matrices
    terrains.py      rendered example levels
  diagnostics/
    arena_check.py   per-backend shared-arena check (check_hfield_batch.py)
    throughput.py    throughput profile of a training iteration (`just profile`)
  scripts/           thin Hydra entry points (`just` recipes, slurm/)
    brax_ued.py          train                       (`just train`)
    eval_brax.py         final eval of a checkpoint  (`just eval`)
    eval_sim2sim.py      CPU MuJoCo variants         (`just sim2sim`)
    render_video.py      mp4 clips of a checkpoint   (`just render-video`)
    paper_tables.py / paper_stats.py / paper_figures.py  (`just paper-*`)
    compare_domination.py  domination comparison     (`just domination`)
    train_export.py      train, then export          (`just train-export`)
    export_policy.py     export a checkpoint         (`just export`)
    profile_brax_ued.py  throughput profile          (`just profile`)
    check_hfield_batch.py  shared-arena check
conf/                Hydra YAML: one primary per entry point + groups
                     robot/ mode/ level_space/ arena/ network/ policy/
                     (see configuration.md)
slurm/               SLURM job arrays: train, final eval, sim2sim, assets
                     (see slurm.md)
tests/               pytest, mirrors src/
docs/                this documentation (see index.md)
```

## Glossary

- **Level / genome** — the `param` vector (or `grid` control points) in
  `[0, 1]`, rendered to a heightfield patch on its tile of the arena.
- **Lane** — one level of an iteration and its `envs_per_lane` envs.
- **Regret** — positive value loss: how much the critic under-estimated the
  return on a level. PAIRED: antagonist max return − protagonist mean.
- **Student** — the brax PPO policy; the protagonist under PAIRED.
