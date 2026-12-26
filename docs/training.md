# Training

The brax-PPO student, the 25 curricula (`conf/mode/`), Terrain-CL's four
diagnostic controls, the curriculum trace, PAIRED, and the measured
throughput.

## Trainer

Entry point `scripts/brax_ued.py`; code in `src/training/` (`student.py`,
`iteration.py` = one outer iteration, `curricula.py` = the modes below,
`train.py` = the loop and logging).

`just train mode=<option> name=<run> [overrides]` (`conf/train.yaml`;
every field: [configuration.md](configuration.md)).

`train()` runs `check_config`, then `build` (level space, donor, arena,
envs), then starts the wandb run: a failing startup check leaves no wandb
run behind.

`brax_ued.py` uses brax's PPO pieces with the mujoco_playground recipe
(networks, running obs normalizer, `compute_ppo_loss`, GAE, 20-step unrolls,
4 epochs x 32 minibatches, discount 0.97; the `ppo` and `network` config
fields, defaults = this recipe) and drives `FunctionalEnv` itself,
because `ppo.train` fixes each env's model for the whole run and cannot swap
levels.

- Outer iteration: `num_lanes` levels (at most the arena's `tiles²`, 256)
  written into tiles 0..num_lanes-1 of the shared arena, `envs_per_lane`
  envs reset onto each tile (plus a fresh physics DR draw), stepped
  `level_steps` in 20-step unrolls; when training, a PPO update follows
  every unroll. Lane regret = mean positive GAE advantage over the
  iteration. `tile_leak_frac`: envs that reached a neighbouring tile
  ([tiled arena](environment.md#tiled-arena)).
- Physics backend: `backend` (default `auto`: Wojtek warp on a GPU, jax on
  CPU; the Playground robots always jax, [robots](robots.md)). Compare runs
  within one backend
  ([Throughput](#throughput)).
- `mode=dr`: fresh uniform levels at full difficulty, train every
  iteration.
- `mode=dr_easy`: DR over ACCEL's easy generator (`param`: a uniform level
  shrunk to difficulty `generator_scale`, `grid`: control points within
  `generator_scale` of flat) — isolates the curriculum from "train easy".
- `mode=dr_mixed`: uniform levels scaled by a per-level difficulty
  drawn from `[0, 1]`.
- `mode=terrain_cl`: the game-inspired terrain curriculum of Rudin et al.
  2022 (legged_gym / Isaac Lab `terrain_levels`), per lane because all
  `envs_per_lane` envs of a lane share its tile (`training/terrain_cl.py`).
  - Column: each lane draws one uniform level (own noise seed) at the start
    of the run and keeps it.
  - Row `r` in `0..10`: the lane runs its column shrunk toward `flat` by
    `d = r / 10` (`LevelSpace.shrink`, the `random/d<d>` formula). Initial
    rows uniform in `0..5` (legged_gym `max_init_terrain_level`).
  - Every iteration trains (as DR); afterwards each lane moves: up one row
    when >= 50 % of its envs succeeded (no fall, >= `min_travel` m, as
    `train_success`), else down one row when its mean travel < 0.5 x its
    mean commanded distance; clipped at row 0. A lane promoted past row 10
    goes to a uniformly random row.
  - Commanded distance (`iteration.commanded_motion`): the displacement of
    a robot tracking the iteration's commands exactly, body-frame
    `(vx, vy)` integrated along the heading the `wz` commands turn, over
    every step (resets included). A constant straight command gives
    legged_gym's `|command_xy| x episode_length_s`. Travel is a
    displacement, so a path length (`sum |command_xy| x dt`) would demote
    perfect trackers: with the redrawn turning commands a perfect
    tracker's mean displacement is ~0.43 of it on Spot, ~0.56 on Go1/Go2.
  - Logged: `terrain_cl/row_mean`, `/row_p10`, `/row_p90` (rows the
    iteration ran), `/promote_frac`, `/demote_frac`, `/top_reset_frac`,
    plus the level composition; per-lane rows and moves go to the
    [curriculum trace](#curriculum-trace).
- `mode=cl_yoked` / `cl_matched` / `cl_static` / `cl_scheduled`:
  Terrain-CL's lanes with rows chosen without the student's results;
  diagnostic controls, see [Terrain-CL controls](#terrain-cl-controls).
- `mode=accel`: replay iterations (`replay_prob`, once the buffer holds
  `num_lanes` levels) train on rank+staleness-prioritized buffer levels,
  refresh their scores and queue their mutations; explore iterations do not
  train and score the queued children plus fresh easy levels (the easy generator
  above). The buffer keeps the `buffer_size`
  highest-regret levels. Replay weight of a level: rank weight
  `(1 / rank)^(1 / replay_temperature)` mixed with staleness at
  `replay_staleness` (0.3 and 0.3 on every buffered mode but PATH).
- ACCEL curriculum switches (`mode.*`; defaults reproduce plain ACCEL):
  - `mode.mutation=grow` — after the local edits, scale the level's deviation
    from flat by `U(1, grow_max)` (default 1.3). Plain symmetric edits
    smooth as often as they roughen.
  - `mode.score=learnability` — level score `p(1-p)` (SFL), `p` = fraction of
    the lane's envs that never fell and ended >= `min_travel` m out,
    instead of positive value loss.
  - `mode.score=lp` — learning progress, signed (`training/progress.py`),
    after LP-ACRL (Li et al. 2026, arXiv 2601.17428:
    `LP = R_c(ζ) - R_c-1(ζ)`, the change in expected episodic reward
    between consecutive stages), adapted to ACCEL's buffer:
    - `R` per visit of a level = mean over its `envs_per_lane` envs of the
      undiscounted return (full task reward) of the env's first episode on
      the level: reward summed from the level's first step through its
      first termination, else over all `H` = resolved `level_steps` steps
      (Spot 780, Wojtek 300). `lane_episode_return`, `LaneTotals` in
      `training/iteration.py`.
    - A terminated env (fall, divergence, Wojtek's `no_progress` cut)
      auto-resets onto its spawn on the same tile and keeps stepping for
      the rest of the level; those steps still train PPO and still count
      in `lane_returns` (PAIRED regret), but not in `R`. `H` stays below
      the env's 1000-step episode length, so no truncation inside a level.
    - Score = `R(this visit) - R(previous visit of the level)`: negative
      on forgetting. A level's first visit scores 0; LP is defined from
      its second visit on. A mutated child is a new level, so its first
      visit also scores 0: it does not inherit its parent's `R`, since a
      child-vs-parent difference mixes the change in difficulty the
      mutation made with the student's learning progress.
    - The buffer stores each level's last `R` (every buffered mode tracks
      it; only `lp` scores by it). Sampling, replay, mutation and the
      generator are plain ACCEL's. Negative scores rank last and are
      evicted first; at the start the buffer fills with 0-score fresh
      levels (eviction only past `buffer_size`) and replays them.
  - `mode.generator=mixed` — explore iterations draw fresh levels from the
    `dr_mixed` distribution instead of the easy generator.
  - `mode.novelty_coef=c` > 0 — CENIE (Teoh et al. 2024, "Improving
    Environment Novelty Quantification for Effective UED";
    `training/novelty.py`, `training/gmm.py`): replay and eviction rank a
    level by `(1 - c) P_score + c P_novelty` (Eq. 5; both rank weights at
    the buffer's temperature) instead of `P_score`; staleness mixes in
    after, as on every buffer. Default 0: the buffer is plain ACCEL's.
    Applies to every buffered curriculum (`accel`, `plr`, `paired_evo`);
    elsewhere it fails at startup.
    - Novelty of a level = negative mean log-likelihood of its state-action
      pairs under a GMM of the pairs the student met on its latest
      trained-on levels (Eq. 3).
    - Pairs: the actor obs, normalized as the policy reads it, next to the
      action; `novelty_pairs` (64) per lane, `ceil(novelty_pairs / unrolls)`
      per unroll and the first `novelty_pairs` kept, so late unrolls may
      contribute none (`run_levels` -> `lane_pairs`). On PAIRED+Evo the
      protagonist's.
    - Window: the latest `novelty_window` (256) trained-on levels, FIFO.
      Every visit is scored against the window as it stood; a replay
      iteration's levels then join it and the GMM is refit. The first
      scored iteration seeds the window (CENIE's initial levels), so its
      levels are scored against their own GMM.
    - GMM: diagonal covariance, k-means++ seeds, EM until the mean
      log-likelihood moves by < 1e-3 (at most 100 steps), variance floor
      1e-6 (PyCave's defaults, CENIE's Table 7); one per K in
      `novelty_components` ([6, 15]), the best silhouette score on 1024
      random pairs kept.
    - Children are scored on the next explore iteration against the GMM
      of the replay that queued them (Algorithm 1's order).
    - Differs from the paper: pairs subsampled per level (the paper fits
      every pair of its window of 32 levels, one level per rollout; one
      iteration here trains 256); staleness outside the mix.
    - Logged: `novelty_mean` (the iteration's levels), `gmm_components`,
      `gmm_silhouette` (the latest fit); the curriculum trace keeps each
      lane's `lane_novelty`.
    - Training states keep the window and its GMM; a fork that changes a
      `novelty_*` setting rebuilds the curriculum
      ([Training states](#training-states)).
  - `mode.transition_coef=α`, `mode.colearn_coef=β` > 0 — TRACED (Cho et
    al. 2026, "Transition-aware Regret Approximation with Co-learnability
    for Environment Design", arXiv 2506.19997; `training/transition.py`).
    Default 0: off. `accel` and `plr` only, with `mode.score=pvl` and
    without CENIE; anything else fails at startup.
    - Level score = positive value loss + α x ATPL (Eq. 4). ATPL = the
      level's transition prediction loss: mean squared error of a learned
      transition model predicting the next obs, over the lane's envs and
      steps (`run_levels` -> `lane_atpl`).
    - Transition model: LSTM (128) over the actor obs and the action, then
      a linear head to the next actor obs; obs normalized as the policy
      reads it. AdamW lr 1e-4, weight decay 1e-5, grad-norm clip 0.5, MSE
      (the paper's). One update per 20-step unroll on every env of the
      iteration, explore and replay (truncated BPTT; the LSTM state
      carries across the unrolls of a level). Each unroll's errors are
      taken before the update on it. A done step neither counts nor
      carries state into the next episode.
    - Replay and eviction rank a level by score + β x Co-Learnability
      (Eq. 7). Co-Learnability (Eq. 6) of the levels the previous replay
      trained on = the mean drop of the stored score over the levels this
      replay trains on (`LevelBuffer.credit`). A replayed level's own
      credit restarts at 0. Staleness mixes in after, as on every buffer.
    - Differs from the paper: the model updates per unroll, not per
      episode; one iteration replays 256 levels at once, so
      Co-Learnability is one value shared by the previous replay's levels;
      every replayed level is mutated (the paper mutates a subset); ACCEL's
      shared settings (buffer, temperature, staleness, replay probability,
      edits) are kept. α 1.5 and β 0.6 are the paper's BipedalWalker
      values; PVL and ATPL are not rescaled to each other.
    - Logged: `atpl_mean` (the iteration's levels), `colearnability`
      (replay iterations); the curriculum trace keeps each lane's
      `lane_atpl`.
    - Training states keep the transition model and its optimizer; a fork
      that changes `transition_coef` or `colearn_coef` rebuilds the
      curriculum ([Training states](#training-states)).
  - Logged: `buffer_roughness_mean`/`_p90`, `buffer_score_roughness_spearman`
    (rank correlation of level score vs roughness), `train_success`,
    `learnability_mean`, and on every mode `level_roughness_m`,
    `buffer_size`, `buffer_score_mean`.
  - Mode options `mode=accel_grow` (grow), `mode=accel_sfl` (grow +
    learnability), `mode=accel_lp` (plain ACCEL + `lp`) and
    `mode=accel_cenie` (plain ACCEL + `novelty_coef` 0.5, the paper's) and
    `mode=traced` (plain ACCEL + `transition_coef` 1.5, `colearn_coef`
    0.6).
    `level_space=grid` composes 16 edits for the two `grow` modes (8
    otherwise); `param` edits 2 parameters either way.
- `mode=paired` / `paired_uni` / `paired_bi` / `paired_evo`: PAIRED and
  its variants, two students; see [PAIRED](#paired).
- `mode=plr`: robust PLR (PLR⊥) - ACCEL's buffer, rank/staleness replay
  and score refresh, but no mutation; explore iterations score fresh
  uniform (DR) levels.
- `mode=sfl`: PLR⊥ scored by learnability `p(1-p)` instead of positive
  value loss — an approximation of SFL (Rutherford et al. 2024), not the
  original: the buffer persists with rank/staleness replay and explore
  iterations do not train, where SFL periodically rebuilds a top-K buffer
  from a large random pool and trains on a buffer/random mix.
- `mode=ncc`: NCC (Monette et al. 2025, "An Optimisation Framework for
  Unsupervised Environment Design", arXiv 2505.20659; `training/ncc.py`):
  `sfl`'s PLR⊥ scored by learnability, replay drawn from a teacher's
  distribution y over the buffer instead of rank + staleness.
  `mode.ncc_lr` > 0 turns it on (default 0: off). It applies to every
  buffered curriculum (`accel`, `plr`, `paired_evo`), without CENIE
  (`novelty_coef`) or TRACED's Co-Learnability (`colearn_coef`), with
  `0 < ncc_floor x buffer_size < 1`; anything else fails at startup.
  - Teacher: y maximises `y^T s + alpha H(y)` (Eq. 6, 8), `s` = the
    buffered levels' stored scores, `alpha` = `ncc_entropy_coef` (0.05).
    After every iteration's buffer change (an explore iteration's insert
    and eviction, or a replay's rescoring), one projected ascent step:
    TiAda-Adam (decays 0.9 / 0.999, second-moment exponent 0.4, epsilon
    1e-5, the authors' XLand-MiniGrid code) at step size `ncc_lr` (0.1),
    then the Euclidean projection onto the simplex with every entry >=
    `ncc_floor` (1e-5). Defaults are the authors' recommended values for
    learnability on MiniGrid (their `minigrid-ncc.yaml`; the paper gives
    no floor).
  - Replay draws `num_lanes` levels from y, with replacement and without
    staleness (`LevelBuffer.sample`). Eviction keeps the top
    `buffer_size` by score, as PLR⊥. A new level enters at y =
    1/`buffer_size` with zero moments, then y is projected back onto the
    simplex; an evicted level's mass and moments leave with it.
  - Differs from the paper: `s` is each level's score from its latest
    visit (the paper rescores the whole buffer every step); PLR⊥'s explore
    and replay iterations (`replay_prob`) are kept (the paper inserts
    fresh scored levels and trains on levels drawn from y every step); the
    buffer fills from empty (the paper's starts full of random levels); a
    new level starts at 1/`buffer_size` (in the paper it takes the
    evicted slot's y and moments).
  - Logged: `ncc_entropy` (H(y)) and `ncc_max_prob` (max y) every
    iteration; the curriculum trace keeps each lane's `lane_ncc_prob`.
  - Training states keep y and its moments; a fork that changes `ncc_lr`,
    and with NCC on `ncc_entropy_coef` or `ncc_floor`, rebuilds the
    curriculum ([Training states](#training-states)).
- `mode=doraemon`: DORAEMON (Tiboni et al. 2024, "Domain Randomization via
  Entropy Maximization", ICLR; `training/doraemon.py`): DR from an
  independent Beta per `param` level parameter (the noise seed stays
  uniform) whose entropy grows while the student's command-tracking
  success rate under it stays >= `doraemon_success`. `level_space=param`
  only; anything else fails at startup.
  - Every iteration trains on `num_lanes` levels drawn from the Beta, then
    updates it on their `lane_tracked`: the fraction of the lane's envs
    with no fall and travel >= half the commanded distance (legged_gym's
    test, Terrain-CL's demotion). Not `lane_success`: its fixed
    `min_travel` is out of reach of slow and turning commands, so a perfect
    tracker on flat ground scores 0.21 (ANYmal C) to 0.49 (A1), below the
    0.5 bound, on every Playground robot but Barkour (0.78). The update is
    the authors' `DORAEMON.step` with the flags of every paper run
    (`train_until_lb`, `hard_performance_constraint`), solved with scipy's
    `trust-constr` (`gtol` 1e-4, `xtol` 1e-6) over a and b mapped by a
    sigmoid onto their range.
  - No update until the batch's success rate first reaches
    `doraemon_success` (`doraemon/update` -1). Then each update maximises
    the Beta's entropy subject to KL(current || new) <=
    `doraemon_kl_bound` and the importance-sampled success rate under the
    new Beta >= `doraemon_success` (Eq. 4, 5; update 0).
  - A batch below the bound first moves to the most successful Beta in the
    trust region (Eq. 6): from there the entropy step when its estimate
    reaches the bound (1), else the run keeps that Beta (-2); a failed
    solve keeps the current one (-3).
  - Start: mean at `flat` (no roughness, gaps or blocks, level slope and
    steps) with the variance of Beta(`doraemon_init`, `doraemon_init`), the
    authors' start off the box centre (`get_starting_beta_parameters`). A
    parameter flat at 0 (roughness, gap width, block height), where their
    moments have no Beta, starts at Beta(1, b) of that variance, its mode
    at 0 (Beta(1, 26.3) at init 100). a and b stay in the authors' range
    for such a start: the start's, 10 % wider, within [<= 1, >= init + 10]
    ([0, 128] at init 100).
  - Defaults: `doraemon_success` 0.5 (every paper run), `doraemon_kl_bound`
    0.005 (the authors tune it per task; 0.005 is theirs for the
    8-parameter locomotion tasks Hopper and HalfCheetah), `doraemon_init`
    100 (theirs).
  - Differs from the paper: it starts at flat terrain, where the paper
    starts at its box centre (its nominal environment); one update per
    iteration, `num_lanes` levels x `envs_per_lane` envs (the authors' runs
    update every 100k SAC steps); a lane's success rate stands for its
    envs' success indicators, which share its level and so give the same
    importance-sampled estimate; success is command tracking, where each
    paper task sets its own return threshold.
  - Logged every iteration: `doraemon/update`, `/kl_step` (KL of the
    update), `/train_success` (the batch's rate), `/est_success` (the
    estimate under the updated Beta), `/entropy`, `/mean/<param>` and
    `/std/<param>`; the curriculum trace keeps each iteration's Beta
    (`doraemon_a`, `doraemon_b`) and the success it stepped on
    (`lane_tracked`).
  - Training states keep the Beta and whether the bound was reached; a
    fork that changes `doraemon_init`, `doraemon_kl_bound` or
    `doraemon_success` rebuilds the curriculum
    ([Training states](#training-states)).
- `mode=path`: PATH (Liu & Chen 2026, "Active Curriculum Refinement for
  Reinforcement Learning", ICML, arXiv 2608.26469; `training/path.py`,
  after the authors' BipedalWalker `train_path.py`): paths of ever harder
  levels grown from easy sources (stage 1, PATH:Random), then ACCEL on
  them editing only mastered levels (stage 2, PATH:Active).
  `level_space=param` with `mode.mutation=local`, `generator=easy` and
  `score=pvl`, without CENIE, TRACED or NCC; anything else fails at
  startup.
  - Mastered: a lane's `lane_tracked` >= `path_mastery` (0.5), the
    command-tracking success DORAEMON uses, in place of the authors'
    return threshold (150 on BipedalWalker).
  - Stage 1 keeps a FIFO of `path_fifo` (960) path heads (`PathHeads`).
    While it holds fewer, each iteration runs `num_lanes` fresh easy levels
    without training (the authors discard these rollouts' gradients) and
    appends them; past `path_fifo` the oldest leave.
  - Once full, each stage-1 iteration trains on `num_lanes` distinct heads
    drawn uniformly. A mastered head leaves; its one forward child, not
    yet run, joins at the tail with the head as parent, one edit deeper. A
    head replayed `path_patience` (20) times without mastery leaves for a
    fresh easy source.
  - Forward edit (`ParamSpace.forward`): `path_edits` (3) distinct
    parameters. A difficulty parameter moves U(0, `edit_scale`) away from
    `flat`: roughness, gap width and block height up from 0, slope and step
    height away from their interior flat on their side, either way at
    flat. A shape parameter (`SHAPE_PARAMS`: rough wavelength, step width,
    block size) moves U(-`edit_scale`, `edit_scale`). Clipped to [0, 1];
    the noise seed stays.
  - Stage 2 starts at the first iteration that starts at or past
    `path_switch` (0.4) x `num_timesteps` env steps (`switch_iteration`).
    The heads join the level buffer under their IDs, at score 0, seen at
    the switch (the authors' `_transfer_level_sampler_es_to_accel`); then
    every iteration is ACCEL's (`accel_iteration`) with the authors'
    buffer: `replay_prob` 0.9, `buffer_size` 1000, `replay_temperature`
    0.1, `replay_staleness` 0.5, PVL.
  - A stage-2 replay queues forward children of its mastered lanes only:
    the easiest by mean episodic return minus PVL (the authors'
    `base_levels=easy`, return minus value loss), at most a quarter of the
    lanes (their 4 of 16 envs), repeated over the lanes. Without a
    mastered lane it queues none, and the next explore iteration scores
    fresh easy levels. Mastered levels stay buffered.
  - `mode.path_switch=0` runs PATH:Active alone, `1` PATH:Random alone.
  - Defaults are the authors' BipedalWalker values
    (`train_scripts/path_example.sh`): patience 20, 3 edits, 960 heads,
    the switch at 8k of the paper's 20k PPO updates (their code's
    hardcoded 8000 updates).
  - Differs from the paper:
    - Mastery is command tracking on every robot; the paper sets a return
      threshold per domain.
    - A visit is one iteration on a level (`envs_per_lane` envs x
      `level_steps`); the authors' is one env's 2048-step rollout. With
      `num_lanes` = 256 of 960 heads per stage-1 replay, the replays
      before the switch visit each of the 960 slots about 12 times on
      Wojtek at 300M steps, about 16 on Spot and about 42 on Go1 at 1B,
      so a stuck head rarely reaches patience 20 on Wojtek.
    - The switch is a budget share, not the paper's count of terminated
      paths (`n >= T_switch`), which Algorithm 1 and the text count
      differently.
    - Stage 2 scores children on the next explore iteration, as ACCEL
      does here; the authors score them right after each replay.
    - The fill iterations count toward the budget, as ACCEL's explore
      iterations do.
  - Logged: `path_stage` (1, 2) every iteration; in stage 1 `path_heads`,
    `path_depth_mean` and `path_depth_max` (forward edits from a head's
    source), on its replays `path_mastered` and `path_stuck`; in stage 2
    ACCEL's buffer metrics. The curriculum trace keeps `path_stage`,
    `lane_tracked` and the lineage, whose parent IDs chain each path.
  - Training states keep the heads; a fork that changes a `path_*`
    setting, `generator_scale`, `level_space.edit_scale` or the buffer's
    settings rebuilds the curriculum ([Training states](#training-states)).
- `mode=rsdr`: RSDR (Jeong & Yang 2026, "Distributionally Robust Domain
  Randomization with Learned Risk-Sensitive Dynamics Samplers", NeurIPS;
  `training/rsdr.py`, after the authors' `gmmppo`): DR from a mixture of
  20 full-covariance Gaussians over the `param` genome, mapped onto
  [0, 1] by a tanh (the noise seed stays uniform), fitted after every
  iteration by reverse KL to the tilted target exp(`rsdr_beta` J) on the
  uniform box. `level_space=param` only; anything else fails at startup.
  - Every iteration trains on `num_lanes` levels drawn from the mixture,
    then updates it on their `lane_tracked` as J (the command-tracking
    success DORAEMON and PATH use; the authors' J is the mean clipped
    per-step reward, in [0, 1] on their tasks).
  - The update is the authors' GMMVI step (`make_gmm_update`) on the
    iteration's draws, against the components they came from weighted by
    their counts: each component's KL bound adapts (x0.9 unless its
    reward improved, else x1.1, within [1e-4, 1]); a weighted quadratic
    fit of log(target / mixture) per component (MORE) gives its natural
    gradient; a bisection on eta keeps KL(new || old) near the bound, eta
    >= 1; then the weights step by each component's expected log-ratio.
    A component whose fit or step fails stays. Component adaptation is
    off, as in theirs.
  - Start: the authors' 20 components with means ~ N(0, 0.1²) and
    covariance 0.01 I in the latent space, narrow around the box centre
    (their start is the centre, not the nominal dynamics). Drawn from a
    generator seeded by `seed`, apart from the run's level stream.
  - `rsdr_beta` -20: the authors' choice on 4 of their 6 tasks (CartPole,
    Walker and both Panda tasks; -30 on Acrobot and Cheetah). < 0 leans
    on low-success levels, 0 spreads it uniformly, > 0 on high-success
    ones.
  - Differs from the paper: J is command tracking, where they use the
    mean per-step reward; one update per iteration on `num_lanes` levels
    (theirs: every PPO update on 1024 envs, a draw per env); their critic
    observes the dynamics in every method, here none does; the fixed-KL-
    radius variant (`fixed_radius`) is not ported, their main runs fix
    beta.
  - Differs from the authors' code: the update reads each draw's latent
    point, where theirs maps the genome back through an arctanh clipped
    1e-6 from the box's faces (`inv_bijector`). Components that draw no
    levels still step every iteration and stretch into the tanh's
    saturation; past the clip their draws read hundreds of nats too
    unlikely, the weight step hands such a component the whole mixture,
    and every level then sits on a corner of the box.
  - With J in [0, 1] a level of 0 tracking weighs e^20 as much as a
    mastered one.
  - Logged every iteration: `rsdr/train_success` (mean J),
    `/kl_to_uniform` (KL(mixture || uniform), estimated on its draws),
    `/updated` (components stepped), `/kl_step` (their mean KL),
    `/stepsize` (mean KL bound), `/weight_entropy`, and `/mean/<param>`,
    `/std/<param>` of the iteration's levels; the curriculum trace keeps
    each iteration's mixture (`rsdr_log_weights`, `rsdr_means`,
    `rsdr_chols`) and J (`lane_tracked`).
  - Training states keep the mixture with its step sizes, regularizers,
    etas and rewards; a fork that changes `rsdr_beta` rebuilds the
    curriculum ([Training states](#training-states)).
- `mode=qd`: QD, a capability-axis MAP-Elites archive of levels
  (`training/archive.py`), `level_space=param` only; anything else fails
  at startup.
  - Axes: the 7 `axis/<feature>` eval ramps (`hfield.level_space.AXES`:
    rough, slope_up, slope_down, stairs_up, stairs_down, gaps, blocks). A
    level's magnitude on an axis = its parameter's distance from `flat`
    as the share of the way to the face the ramp ends at, clipped to
    [0, 1] (0 on the other side of a signed parameter): the ramp's `t`.
  - Cell of a level: dominant axis (largest magnitude; flat = rough), its
    magnitude bin (`qd_bins` equal bins, 10), and a background bin of the
    other axes' summed magnitude (`[0, 1/3)`, `[1/3, 2/3)`, `>= 2/3`):
    7 x 10 x 3 = 210 cells of `qd_cell_size` (4) levels.
  - Per level: its latest success p, fitness p(1 - p), visits, last visit.
    p = `lane_tracked` (no fall, >= half the commanded distance, the
    success DORAEMON and PATH use); `qd_success: travel` reads
    `lane_success` (>= `min_travel`) instead.
  - Insertion: a scored level goes to a free slot of its cell, else over
    the cell's lowest-fitness level if fitter, else it is dropped.
  - Replay iterations (`replay_prob`, from the first non-empty archive on)
    train on `num_lanes` levels drawn with replacement: each lane's axis
    uniform over the 7 (an axis without levels: a uniform populated one),
    then a level of that axis by fitness rank + staleness, the level
    buffer's rule at `replay_temperature` / `replay_staleness`. Their p and
    fitness are refreshed.
  - Explore iterations score without training: `round(qd_fresh_frac x
    num_lanes)` fresh easy levels (`generator_scale`; all lanes while the
    archive is empty) and children, lane j on axis j mod 7:
    - stepping stone: the axis' frontier = its lowest magnitude bin that is
      empty or whose levels' mean p < `qd_mastery` (0.5); the child of a
      random level of the bin below moves that axis' parameter one bin
      width further from flat (it lands in the frontier bin) and one
      random shape parameter by U(-`edit_scale`, `edit_scale`);
    - fill, when the frontier is bin 0 or past the top bin: ACCEL's
      `mutate` of a random level of the axis (of the archive if the axis
      is empty).
    - crossover (`qd_cross_frac` > 0): the last `round(qd_cross_frac x
      children)` lanes, and the stepping-stone lanes of an axis whose
      every bin is mastered (frontier = `qd_bins`). Parents: two mastered
      levels (stored p >= `qd_mastery`), axis A uniform over the axes
      with one, B uniform over the others on a different parameter
      (slope_up / slope_down and stairs_up / stairs_down cannot
      compound), a uniform level of each. The child takes per feature
      parameter the parent's value further from flat (it holds both
      parents' hardest features, its background bin >= both parents'),
      the shape parameters of a random parent and A's noise seed; its
      parent ID is A's. No such pair: the lane's stepping stone or fill.
  - Ablations: `qd_nobalance` (`qd_balance: false`: rank + staleness over
    the whole archive), `qd_nostep` (`qd_stepping: false`: fill children
    only), `qd_travel` (`qd_success: travel`). Variant: `qd_cross`
    (`qd_cross_frac: 0.5`, every other QD mode 0).
  - Learned descriptors (`qd_descriptor`, `training/descriptor.py`):
    `qd_sae` and `qd_aurora` = `qd_cross` with a cell learned from the
    heightmap instead of the axes. `hand` (default) is the axis
    descriptor above.
    - Input: `ParamSpace.heights` / robot scale, average-pooled to 32 x 32
      (1024), standardized by the training set's per-pixel mean and std.
      `sae_detrend` first subtracts each map's least-squares plane
      a + bx + cy (slopes flatten, local structure stays).
    - Model: MLP encoder 1024-256-k, decoder k-256-1024 (ReLU), MSE,
      Adam 1e-3, gradient norm clipped at 1, 1000 minibatches of 256,
      seeded from the run's rng. `sae`: k = 7, TopK (top 2) + ReLU, with
      a straight-through ReLU gradient on the kept latents (without it
      every latent dies). `aurora`: dense, k = 3.
    - Cell, same 7 x `qd_bins` x 3 layout (a slot plays an axis): `sae`
      slot = dominant latent, magnitude bin = its activation by quantiles
      over the training levels it dominates (fewer than 20: even bins over
      the latent's min..max), background = the other activations' sum in
      3 quantile bins; `aurora` z1 in 7, z2 in `qd_bins`, z3 in 3
      quantile bins.
    - Fits: before the first insert on 1024 uniform box levels plus the
      first fresh levels; then every 20 iterations (warm start) on those
      1024, the last <= 4096 explore levels and the archive. Each refit
      recomputes the bin edges and rebuilds the archive: every level is
      re-described, each cell keeps its `qd_cell_size` fittest (IDs,
      parents, success, visits and last visit kept), the rest is dropped.
      A fit takes about 2.5 s (pretrain) to 4.5 s on a laptop CPU, mostly
      heightmap rendering.
    - Stepping stone: 16 ACCEL `mutate` children of the parent (from the
      bin below the slot's frontier); the first landing one magnitude bin
      up in the same slot, else the one in the slot with the highest bin,
      else the first. Crossover: each of the 8 parameters from a random
      parent, A's noise seed, parents from any two different mastered
      slots. Fill, fresh levels, fitness and mastery as in `qd_cross`.
    - Logged per fit: `qd/ae_loss` (MSE on the standardized training
      set); per refit `qd/latent_axis_corr/<latent>/<axis>` (Spearman of
      the latent's activation with the hand axis magnitude over the
      archive; latents `0`..`6` for `sae`, `z1`..`z3` for `aurora`).
      `qd/frontier/<axis>` and `qd/replay_share/<axis>` name slot k by the
      k-th axis.
    - The run's end writes `<checkpoint_dir>/<name>.descriptor.npz`
      beside the checkpoint: `encoder_w<i>` / `encoder_b<i>`, `mean`,
      `std`, `slot_edges` (aurora's z1), `magnitude_edges` (slot x
      `qd_bins` - 1), `background_edges`, `kind`, `fitted_at`.
  - `score` (trace) = the iteration's fitness. Level IDs come from the
    level buffer, which stays empty.
  - Logged every iteration: `qd/levels`, `qd/filled_cells`,
    `qd/fitness_mean`, `qd/frontier/<axis>` (frontier bin, `qd_bins` when
    every bin is mastered); on replays `qd/replay_share/<axis>` and
    `qd/replay_background` (mean background bin of the replayed levels); on
    explore iterations `qd/inserted`, `qd/stepping`, `qd/cross`, `qd/fill`,
    `qd/fresh` (lanes).
    The curriculum trace keeps the lineage, `lane_tracked` and each lane's
    cell (`lane_qd_cell`).
  - Training states keep the archive with its learned descriptor (model,
    bin edges, prior and recent levels), so a resume refits on the same
    schedule; a fork that changes a `qd_*`
    setting, the replay settings, `generator_scale`, the mutation or the
    level-space edits rebuilds the curriculum
    ([Training states](#training-states)).
- `robot=go1|barkour|spot|go2|lite3|anymal_c|a1|b2|a2`: a Playground quadruped instead of Wojtek,
  see [Playground robots](robots.md).
- Eval every `eval_every` iterations: deterministic policy on `eval_levels`
  fixed uniform draws (2 episodes each, in chunks of at most `tiles²`
  levels) at difficulties 0.25/0.5/0.75/1.0 — `eval/d<d>/success_rate` (no
  fall and >= `min_travel` m from spawn), fall rate, travel, forward vs
  commanded speed.
- On iterations with PPO updates, wandb logs the mean of each Brax loss
  diagnostic over minibatches, epochs and unrolls under `ppo/` for the
  primary student and `antag_ppo/` for the PAIRED antagonist. These include
  `policy_loss`, `v_loss`, `entropy_loss`, `total_loss`, `kl_mean` and the
  policy distribution statistics. The PPO loss excludes BC. Explore
  iterations omit these keys.
- Curriculum composition (`level_space=param` only), every iteration over
  the levels the student ran on (replayed, explored or PAIRED-generated):
  `level/<param>` = mean physical value (`ParamSpace.physical`, robot
  units), `level/slope_deg_abs` / `level/step_height_m_abs` = mean |value|
  of the signed parameters, `level/genome_dist` = mean |genome - `flat`|.
- Compute accounting, every iteration: `sim_steps` (every training env step
  simulated: PAIRED's antagonist and ACCEL/PLR explore iterations included,
  eval rollouts not), `student_train_steps` (env steps whose data fed a
  student PPO update), `elapsed_s` (wall clock since launch, compile
  included). The run summary ends with `final/elapsed_h`, `final/sim_steps`,
  `final/student_train_steps` (`paper_tables.py` compute table).
- SLURM: `slurm/brax_ued.sbatch`, job interface in
  [slurm.md](slurm.md#job-variables); assets must be built
  beforehand since the array's tasks start together.
- Wojtek's arena must match the run's `arena` config (`hfield.arena.check_arena`:
  `pad_radius`, height scale, level grid, tiles, gap); the error names the
  `just build-accel-arena arena...` command for it. Training and the
  builder read the same `arena` group, so the default needs no override.
  Playground robots build their arena from the `arena` config.

## Terrain-CL controls

Four diagnostic controls of `terrain_cl`, not benchmark methods
(`training/controls.py`). Each keeps Terrain-CL's structure and changes
only how a lane's row is chosen, never from the student's results; each is
compared with `terrain_cl` at equal `num_timesteps`.

- Kept from Terrain-CL: one fixed column per lane, rows `0..10`, a lane's
  level = `space.shrink(column, row / 10)`, a PPO update every iteration
  (`replay` = 1, so `student_train_steps` = `env_steps`, as on
  `terrain_cl`). `cl_yoked` instead trains where its donor trained (see
  Donor below), which on a Terrain-CL donor is every iteration.

| `mode=` | columns | rows at iteration t | holds fixed | removes |
|---|---|---|---|---|
| `cl_yoked` | the donor's | the donor's `rows[t]`, lane for lane; the lanes run the donor's `levels[t]` as stored, bit for bit (noise seeds included), and train when the donor's `replay[t]` is 1 | the donor's level sequence and train/explore pattern; only the student differs (network init, env and action noise, from `seed`) | this student's feedback |
| `cl_matched` | the donor's | the donor's `rows[t]` permuted across lanes, a fresh permutation every iteration | the donor's per-iteration row histogram | the lane-level assignment: a lane's row is unrelated to its history |
| `cl_static` | the donor's | each lane i.i.d. from `q(r) = mean_t q_t(r)`, `q_t` = the donor's row histogram of iteration t, over the donor's first T iterations (T = this run's); redrawn every iteration | the overall difficulty mix | time structure |
| `cl_scheduled` | its own uniform draw, made as `terrain_cl` makes it (the same seed draws the same columns) | `10 x d(t)` stochastically rounded per lane (up with probability its fractional part), `d(t) = schedule_start + (schedule_end - schedule_start) x progress`, `progress` = fraction of `num_timesteps` done before iteration t: the mean row follows `10 d(t)` on the row grid | a fixed, feedback-free pace | Terrain-CL's pacing and feedback; needs no donor |

- Donor: `mode.donor` = a run's `<run>.curriculum.npz`
  ([curriculum trace](#curriculum-trace)), normally a `terrain_cl` run; a
  control's trace has columns and rows too and can serve as one.
  `cl_yoked` also takes a trace without rows (any curriculum): it replays
  both the donor's `levels[t]` and its train/explore pattern (no PPO
  update where `replay[t]` is 0, e.g. ACCEL/PLR explore iterations), so
  its `student_train_steps` equal the donor's; it logs and traces no rows.
  The other three controls train every iteration.
- A donor longer than the run: all three donor controls use the donor's
  first T iterations only (T = the iterations this run executes), Static's
  histogram included. Yoked and Matched consume exactly those iterations,
  so the three describe the same stretch of the donor: what a Terrain-CL
  run of this budget went through. `check_donor` prints a note naming both
  iteration counts.
- Startup checks (`check_config`, then `read_donor` / `check_donor` via
  `ControlLanes` in `build`, before any
  env and before the wandb run), each naming the fix:
  - a donor mode without `mode.donor`; `mode.donor` on any other
    curriculum; `schedule_start` / `schedule_end` outside `[0, 1]`;
  - a missing donor file, or one `load_trace` refuses; `replay` flags
    other than 0 and 1; a recorded `robot` that is not a mapping, or whose
    `name` is not a robot or whose `scale` is invalid (the path and the
    key named);
  - the donor's recorded config differs from the run's in what renders a
    genome or sizes an iteration (`controls.donor_clashes`):
    `robot.name`, the effective robot scale (`robot.scale`, else the
    robot's own), `level_space.kind`, the genome shape, any `arena.*`
    field, `num_lanes`, `envs_per_lane`, or the resolved steps per level;
  - `cl_matched` / `cl_static` on a donor without rows; donor rows outside
    `0..10`;
  - the donor holds fewer iterations than the run executes
    (`ceil(num_timesteps / env steps per iteration)`, `training/budget.py`).
  - Free to differ: the student side (`ppo`, `network`,
    `mode.student_entropy_coef`, `seed`) and ACCEL's mutation strength
    (`level_space.n_edits`, `edit_scale`), which no control uses.
- Seeds: a `cl_yoked` run at its donor's `seed` reproduces the donor's
  student: the curriculum's numpy rng does not feed it, so the jax key
  stream, the policy and the lane outcomes equal the donor's. On a
  Terrain-CL donor with the same student and eval settings every logged
  training and eval value does too (Terrain-CL's move stats aside); on a
  buffered donor (ACCEL, PLR, PAIRED+Evo) the buffer metrics are absent or
  differ, since Yoked keeps no buffer. That is a determinism check (the CPU
  smoke test holds it exactly on a Terrain-CL donor), not an error; for the
  experiment the seeds must differ
  (`slurm/brax_ued.sbatch` shifts the donor's seed,
  [slurm.md](slurm.md#task-layout)).
- Logged: `terrain_cl/row_mean`, `/row_p10`, `/row_p90` of the rows run, as
  Terrain-CL, so its curves and the composition figures cover the
  controls; no move stats.
- Trace: `columns` and `rows`, no move masks: a control decides no moves,
  and all-false masks would break Terrain-CL's row/move invariant. The
  loader still refuses a trace whose recorded `mode.curriculum` is
  `terrain_cl` without its moves.

## Training states

With `checkpoint_dir` set, `state_fractions=[0.25,0.5,0.75]` saves three
full states by default. Each target rounds up to the first completed
iteration reaching that fraction of `num_timesteps`. Targets in the same
iteration produce one file. Use `state_fractions=[]` to disable them.
Each file is published atomically after the iteration's updates, evaluation,
snapshot and log row under
`<checkpoint_dir>/<name>.states/<invocation>/iteration-<completed>.state`.
The zero-padded number is also the next zero-based iteration. The printed
path identifies the exact restart point.

```bash
just train mode=terrain_cl name=parent checkpoint_dir=artifacts/checkpoints
# STATE is a trusted .state file printed by the run above.
just train mode=terrain_cl name=parent checkpoint_dir=artifacts/checkpoints "resume=$STATE"
just train mode=cl_yoked name=parent_fork_yoked checkpoint_dir=artifacts/checkpoints "fork_from=$STATE" \
  mode.donor=artifacts/checkpoints/parent.curriculum.npz
just train mode=terrain_cl name=parent_fork_lower_lr checkpoint_dir=artifacts/checkpoints "fork_from=$STATE" \
  ppo.learning_rate=0.0001
```

- **Restart.** `resume` continues the saved configuration, including its
  name, seed, evaluation and save schedules. Only `checkpoint_dir` and
  `export_dir` may change. The two state-file options describe the current
  invocation. Supply at most one. A mismatch lists each differing key and
  its saved and requested values before the training environment is built.
  A restart warns when the known revisions differ or when either the
  saved or current working tree has uncommitted changes. The CPU acceptance tests compare the uninterrupted and restarted
  policy bytes, trace measurements and non-timing wandb rows exactly.
- **Fork.** `fork_from` requires the parent's seed, a distinct run name and
  budget remaining after the saved iteration. Names ending in `_seed<k>`
  are reserved for independent runs and fail at fork startup. Use
  `<parent>_fork_<intervention>`, e.g. `ued_go1_terrain_cl_seed2_fork_lower_lr`.
  Evaluate it as `<fork name>_final_eval`, keeping the intervention suffix.
  The paper loader matches only `<prefix>_<method>_seed<k>_final_eval`.
  Both students keep their policy, value function, Adam moments and
  observation normalizer when the target needs them. A single-student
  target continues the PAIRED protagonist. The random streams, counters,
  summary window and trace prefix carry over. Trace metadata `fork`
  records the next iteration, source state path and parent name.
- **Curriculum continuity.** A student-side change (`ppo.*`,
  `mode.student_entropy_coef`, or the BC settings) keeps the parent's
  lanes, buffer with scores, returns, novelty and lineage, queued
  children, CENIE's coverage window and GMM, TRACED's transition model and
  Co-Learnability, NCC's distribution y and its moments, DORAEMON's Beta,
  PATH's path heads, RSDR's mixture, QD's archive, and PAIRED adversary. The following
  differences rebuild the curriculum from the saved random streams at the
  saved iteration:
  - A different `mode.curriculum`.
  - For ACCEL, PLR, PAIRED+Evo and PATH, a change to `mode.replay_prob`,
    `buffer_size`, `replay_temperature`, `replay_staleness`, `score`,
    `novelty_coef`, `transition_coef`,
    `colearn_coef` or `ncc_lr`, with CENIE on (`novelty_coef` > 0)
    `novelty_window`, `novelty_pairs` or `novelty_components`, and with NCC
    on (`ncc_lr` > 0) `ncc_entropy_coef` or `ncc_floor`. A state
    saved before these fields existed counts as 0 for each coefficient
    and 0.3 for each replay setting. For ACCEL and PAIRED+Evo this also includes
    `mode.mutation`, `generator`, `grow_max` for grow mutations,
    `generator_scale` for the easy generator, or `level_space.n_edits`
    and `level_space.edit_scale`.
  - For DR-Easy, `mode.generator_scale`. For learned PAIRED,
    `mode.latent_dim`, `gen_learning_rate` or `gen_entropy_coef`. For
    DORAEMON, `mode.doraemon_init`, `doraemon_kl_bound` or
    `doraemon_success`. For PATH, `mode.path_mastery`, `path_patience`,
    `path_switch`, `path_fifo`, `path_edits`, `generator_scale` or
    `level_space.edit_scale`. For RSDR, `mode.rsdr_beta`. For QD, a
    `mode.qd_*` setting, `replay_prob`, `replay_temperature`,
    `replay_staleness`, `generator_scale`, `mutation`, `grow_max`,
    `level_space.n_edits` or `level_space.edit_scale`; a QD state saved
    before `qd_cross_frac` existed counts as 0, before `qd_descriptor`
    as `hand`.
  - For donor controls, `mode.donor`. For Scheduled, `mode.schedule_start`
    or `mode.schedule_end`.
  - All other compatible differences keep the curriculum. Controls use the
    absolute iteration and the requested budget for their time schedule
    or row histogram. Yoked reloads the donor from its saved absolute path
    and checks its SHA-256 digest. Matched and Static retain the donor's
    columns and rows in the state.
- **Compatibility.** Robot configuration, network, arena, level-space kind,
  lane count, envs per lane and level length must match. A single-student
  state lacks the antagonist required by PAIRED. Enabling tracing requires
  a saved trace prefix.
- **Outputs.** Each invocation starts a new wandb run under `name`.
  Its wandb step is the absolute iteration.
  Continued traces record the full level and outcome
  history. Fields belonging to only one regime, or with different fixed
  columns/eval levels, appear under `segment_0/`, `segment_1/`, etc.
  `load_trace(...).segments` exposes each segment's start iteration,
  configuration (`meta`) and those fields. Groups with common coverage
  keep their ordinary trace keys. Snapshot paths identify the policies
  from each invocation. Keep earlier snapshot files when copying a state.
  Restart resolves saved references from the original absolute checkpoint
  directory and rewrites them relative to the new output. When moving a
  checkpoint tree, keep the old snapshot paths reachable (for example via
  a mount or symlink).
- **Files.** A full state is a Python pickle containing the training
  objects. Load trusted state files with the same code and package
  versions. Final `.pkl` and intermediate `.snapshot` files contain
  inference parameters.

Estimated combined size in decimal MB for the three default saves, single
ACCEL student, default network, 256 lanes, trace on, 512 eval levels. The
estimate uses serialized prefixes with a full 4,000-level buffer and 256
queued children at every save. Smaller buffers and empty queues use less.

| run | completed iterations at saves | ACCEL `param` | ACCEL `grid` | Yoked donor references, all three saves¹ | Grid donor level copies avoided² |
|---|---|---:|---:|---:|---:|
| Wojtek, 300M | 31, 62, 92 | 24 MB | 109 MB | <0.003 MB | 128 MB |
| Go1, 1B | 102, 204, 306 | 43 MB | 268 MB | <0.003 MB | 423 MB |

¹ Donor input only, for paths under 800 bytes. Each state stores a path
and SHA-256 digest. The student's parameters and its own trace prefix
still contribute to total Yoked state size.
² Three copies of the full donor levels at 123 or 407 iterations × 256
lanes × 169 grid values × 8 bytes.

Each student contributes roughly three policy checkpoints of data per save
(parameters and two Adam moments). A full grid buffer contains 5.4 MB of
genomes per save, plus IDs, scores, returns, timestamps and NCC's y
with its moments. Each saved
trace includes that iteration's entire prefix. PAIRED stores the second
student and, in learned PAIRED, the generator and its optimizer. CENIE
stores its window (`novelty_window` x `novelty_pairs` float32 pairs of the
actor observation and action) and its GMM; TRACED its transition model and
AdamW state (1.3 MB on Wojtek's 54-wide actor obs, 4.4 MB on Barkour's 465).

## Policy snapshots

A run with `checkpoint_dir` can save the inference policy at in-training
evals. PAIRED saves the protagonist. For snapshot `k`, resolve
`trace.snapshot_path[k]` against the final checkpoint's parent directory.
The wandb and trace config also record `snapshot_dir`, the directory for
this training invocation, relative to the same parent. For example, with
`name=batch/run`, the parent is `<checkpoint_dir>/batch/` and
`snapshot_dir` is `run.snapshots/<run-id>/`. Each policy file
(`run_snapshot_<iteration>.snapshot`, a Brax pickle) becomes visible
after its matching `.robot.yaml` is in place.

`num_snapshots` defaults to 10. Zero disables snapshots. For T iterations
and S = min(T, num_snapshots), target j (1 through S) is the zero-based
iteration `ceil(j*T/S) - 1`. Save at the first evaluated iteration at or
after each target. Evals run at iteration 0, every `eval_every`
iterations, and on the final iteration. Targets that land on the same
eval produce one snapshot. For example, with 7 iterations, 3 targets and
`eval_every=4`, targets 2, 4 and 6 yield snapshots at 4 and 6. The final
scheduled snapshot equals the final policy.

A snapshot I/O failure logs a warning and training continues. The trace
indexes only successfully saved policies. Reusing a run name preserves
earlier snapshots. Use separate names for concurrent runs so their final
checkpoints and traces stay distinct. A published snapshot can be scored
before the final trace exists. See [evaluating a snapshot](evaluation.md#evaluating-a-snapshot).

## Curriculum trace

Every run with a `checkpoint_dir` (and `curriculum_trace=true`, the default)
writes `<checkpoint_dir>/<name>.curriculum.npz` beside the checkpoint: which
level each lane ran at each iteration, what it achieved there, for
Terrain-CL and its controls each lane's column and row, for Terrain-CL
each lane's move, for DORAEMON its Beta, for PATH its stages, for
RSDR its mixture and for QD each lane's archive cell
(`training/trace.py`).

- Recorded in `train()` from `run_iteration`'s output before
  `iteration_log` reduces it to the wandb row; the recorder only copies, so
  the rng, the key stream and every wandb value except the wall-clock ones
  (`elapsed_s`, `steps_per_sec`) are the same with it off.
- A checkpoint's trace is always its own run's or absent: saving a
  checkpoint first deletes the `.curriculum.npz` (and a learned QD
  descriptor's `.descriptor.npz`) beside it, and a run with
  `curriculum_trace=false` (or one that recorded nothing) leaves none. This
  holds for runs one after another: concurrent runs must not share a
  `name` and `checkpoint_dir`, since their checkpoint and sidecars
  (`.robot.yaml`, `.train.yaml`, `.curriculum.npz`) would interleave.
- Written to a temporary file beside the checkpoint, then renamed into place
  with the mode an ordinary file creation gets (umask): an interrupted save
  leaves the previous file (or none), never a partial one. A run killed
  before its final checkpoint writes no trace. An I/O error writing the
  trace logs a warning. The saved final policy and summary remain usable.
- Read it with `training.trace.load_trace(path)`: a frozen
  `CurriculumTrace`, every array read-only, `eval` a read-only mapping,
  `config` read-only all the way down (objects as mappings, lists as
  tuples). `trace_path(checkpoint)` names the file beside a `.pkl`.
- `load_trace` reads only the members below and refuses, naming the path
  and field, missing required arrays, partial optional groups, moves
  without rows, and a `terrain_cl` trace without moves. Genome arrays
  (`levels`, `columns`, `eval_levels`) require float64. Field shapes and
  dtype kinds must agree with the table. Invalid layouts raise ValueError,
  or TypeError when `meta` is not a JSON object.

In the table, T counts training iterations, L is `num_lanes`, E counts
all in-training evals, V counts evals with recorded episodes, and K counts
saved snapshots.

| array | shape | meaning |
|---|---|---|
| `levels` | (T, L, *space.shape) float64 | the genomes passed to `run_levels`, lane i on tile i. Exact: `ParamSpace` seeds a level's noise from `int(level[-1] * 2**31)`. PAIRED's float32 `grid` genomes are stored upcast, which renders the same |
| `replay` | (T,) | 1 when the student's PPO updated on the iteration |
| `env_steps` | (T,) | cumulative `env_steps` after the iteration |
| `lane_success`, `lane_travel`, `lane_cmd_distance`, `lane_episode_return`, `regret`, `score`, `lane_roughness` | (T, L) float64 | per-lane outputs of `run_levels` and the curriculum: success fraction, mean travel (m), mean commanded distance (m), mean first-episode return, mean positive GAE regret, the curriculum's level score (PAIRED regret on `paired*`, learning progress on `lp`), mean abs height (m). Protagonist values on PAIRED |
| `columns` | (L, *space.shape) float64 | Terrain-CL and its controls only: each lane's column genome |
| `rows` | (T, L) int | Terrain-CL and its controls only: the row each lane ran |
| `promote`, `demote`, `top_reset` | (T, L) bool | Terrain-CL only: the move decided after iteration t (`terrain_cl.LaneMoves`) |
| `eval_iteration`, `eval_env_steps` | (E,) | iteration and `env_steps` of each in-training `evaluate()` |
| `eval_names`, `eval_values` | (M,) str, (E, M) | one column per aggregate metric returned by any eval (`CurriculumTrace.eval[name]` has shape (E,)). An eval that omitted the metric has NaN in that column |
| `lane_fall_rate` | (T, L) float | fraction of envs in the lane with at least one fall during the iteration, protagonist on PAIRED |
| `lane_level_id`, `lane_parent_id`, `lane_origin` | (T, L) int64, int64, uint8 | buffered curricula only (PATH and QD included). A new level gets a run-unique ID on first exploration, even if immediately evicted; PATH's stage-1 levels get theirs on entering its heads. Its parent is the level mutated, or −1 for a fresh draw. A replay retains both IDs. Origin describes this visit (0 fresh, 1 replay, 2 child) |
| `lane_prot_mean_return`, `lane_antag_max_return` | (T, L) float | PAIRED only. Mean protagonist and maximum antagonist cumulative rollout return across the lane's envs. `max(antagonist max − protagonist mean, 0)` reproduces `score` |
| `lane_antag_success`, `lane_antag_travel` | (T, L) float | PAIRED only. Antagonist's success fraction and mean travel (m) |
| `lane_novelty` | (T, L) float | CENIE (`mode.novelty_coef` > 0) only. Each level's novelty on this visit, the negative mean log-likelihood of its pairs under the coverage GMM |
| `lane_atpl` | (T, L) float | TRACED (`mode.transition_coef` > 0) only. Each level's transition prediction loss on this visit. On replay iterations `score = regret + transition_coef x lane_atpl` |
| `lane_ncc_prob` | (T, L) float | NCC (`mode.ncc_lr` > 0) only. Each level's probability under the teacher's y after the iteration's step; NaN for a level evicted that iteration |
| `doraemon_a`, `doraemon_b` | (T, 8) float | DORAEMON only. The Beta (a, b per `param` level parameter, `PARAMS` order) the iteration's levels were drawn from, before its update |
| `lane_tracked` | (T, L) float | DORAEMON, PATH, RSDR and QD only. Fraction of the lane's envs with no fall and travel >= half the commanded distance: the success DORAEMON's update used, PATH's mastery, RSDR's J, QD's p (unless `qd_success: travel`) |
| `lane_qd_cell` | (T, L) int | QD only. Each lane's archive cell, `(axis x qd_bins + magnitude bin) x 3 + background bin` (`archive.describe`); with the lineage and the success, what the archive held |
| `path_stage` | (T,) int | PATH only. 1 while it grows paths, 2 from the switch on |
| `rsdr_log_weights`, `rsdr_means`, `rsdr_chols` | (T, 20), (T, 20, 8), (T, 20, 8, 8) float | RSDR only. The mixture the iteration's levels were drawn from, before its update: log-weights, latent means and Cholesky factors (`PARAMS` order; a genome is (tanh(z) + 1) / 2) |
| `eval_difficulties`, `eval_levels` | (D,) float, (D, N, *space.shape) float64 | difficulties and ordered eval genomes, saved once. N = `eval_levels` in the config |
| `eval_episode_iteration` | (V,) int | training iteration of each row of `eval_fell` and `eval_travel`. Match its value to `eval_iteration` for aggregate metrics or `snapshot_iteration` for a policy |
| `eval_fell`, `eval_travel` | (V, D, N, 2) bool, float | whether each episode fell and its final displacement in metres. Success uses the robot-scaled minimum travel and a fall-free episode |
| `snapshot_iteration`, `snapshot_env_steps` | (K,) int | zero-based iteration and cumulative protagonist env steps for each saved snapshot |
| `snapshot_path` | (K,) Unicode | policy filename including its invocation directory, relative to the final checkpoint's parent |
| `meta` | () str | wandb's training config as JSON, including this invocation's `snapshot_dir` relative to the final checkpoint's parent (null when disabled). Its `provenance` object records `git_commit`, `git_dirty`, resolved physics `backend`, JAX `device` and `device_kind`, and `versions` for `jax`, `mujoco`, `mujoco-mjx`, `warp-lang` and `brax` |

The loader also accepts traces without the falls, lineage, antagonist,
novelty, transition, episode or snapshot groups. Their attributes are `None` when
absent.
In older traces with episode arrays and no `eval_episode_iteration`, the
rows follow `eval_iteration`. These traces may also record snapshot
iterations and step counts without `snapshot_path`. The loader returns
`None` for each absent field. The same donor checks apply to all layouts.
Training logs a startup warning and records null `git_commit` and
`git_dirty` when it cannot obtain a revision from the archive stamp or
checkout. An unavailable package version is also recorded as null.

Each in-training eval redraws the genomes from NumPy seed 1234. With the
same level space, robot, terrain settings and number of levels, index
`[difficulty, level]` identifies the same terrain across evals, curricula
and run seeds. Each difficulty consumes a separate draw. The recorder
checks the difficulties and ordered genomes against the first eval. If
they change, it warns once and skips that eval's episode rows. The
aggregate metrics still cover every eval, and later matching evals
contribute episodes again. The CPU smoke test
compares stored genomes across two training seeds. Episode reset keys
come from the run's advancing JAX key stream, so the shared unit for
paired comparisons is the level.

Terrain-CL invariants (held in `tests/training/test_trace.py` and the CPU
smoke run):

- `levels[t] == space.shrink(columns, rows[t] / TOP_ROW)` (also on every
  control with rows: `tests/training/test_controls.py`).
- `rows[t+1] == max(rows[t] + promote[t] - demote[t], 0)` on every lane
  where `top_reset[t]` is false; a `top_reset` lane went to a uniformly
  random row.
- `terrain_cl/row_mean` of iteration t = `rows[t].mean()`, `promote_frac`
  = `promote[t].mean()`.

Size (uncompressed; `savez_compressed` barely shrinks random genomes),
T = ceil(`num_timesteps` / (`num_lanes` x `envs_per_lane` x resolved
`level_steps`)) (the loop runs until `env_steps` reaches the budget):
`levels` dominates at T x L x genome x 8 bytes.

| run | T | `param` (9 genes) | `grid` (13² = 169 genes) |
|---|---|---|---|
| Wojtek, 300M steps | 123 | ~2 MB + ~2 MB lane arrays | ~43 MB + ~2 MB |
| Go1 / Go2 / Barkour, 1B steps | 407 | ~8 MB + ~6 MB | ~141 MB + ~6 MB |
| Spot, 1B steps (780-step levels) | 157 | ~3 MB + ~2 MB | ~54 MB + ~2 MB |

Additional storage at default network size, 256 lanes, 512 eval levels per
difficulty and `eval_every=10` (decimal MB, trace arrays before compression):

| run | evals | 10 policy files | eval genomes and episodes, param / grid | lineage, buffered modes |
|---|---:|---:|---:|---:|
| Wojtek, 300M | 14 | 16.2 MB | 0.43 / 3.06 MB | 0.54 MB |
| Go1, 1B | 42 | 17.4 MB | 1.01 / 3.63 MB | 1.77 MB |

The estimates include one float64 genome per eval level, one bool and one
float32 per eval episode, and 17 bytes per buffered lane/iteration. Each
policy also has a small YAML robot record. Fall rates add four bytes per
lane/iteration. PAIRED stores the four additional lane outcome arrays.

## PAIRED

Two brax students (protagonist = the checkpointed deliverable, antagonist),
each with its own params, optimizer and running obs normalizer. PAIRED
(Dennis et al. 2020) and the variants of *Stabilizing UED with a Learned
Adversary* (Mediratta et al. 2023).

| `mode=` | level source | students | adversary |
|---|---|---|---|
| `paired` | learned adversary | both train every iteration | trained on regret |
| `paired_uni` | as `paired` | + UniBC | as `paired` |
| `paired_bi` | as `paired` | + BiBC | as `paired` |
| `paired_evo` | ACCEL's buffer / mutation | train on replay iterations | none |

`mode.bc` is a field, so the presets are just `paired` + `bc`; BC on
PAIRED+Evo is `mode=paired_evo mode.bc=uni|bi`. `mode.bc` on any curriculum
but `paired` / `paired_evo` fails at startup.

- **PAIRED regret** (`training/paired.py:paired_regret`), per level over its
  `envs_per_lane` episodes: `max(antag max return - prot mean return, 0)`.
  Both students run the same levels in separate rollouts (own reset keys
  and physics DR draws), protagonist first.
- **Adversary** (`paired`, `paired_uni`, `paired_bi`): `training/adversary.py` + `training/generator.py`, latent seed ->
  sigmoid-squashed Gaussian over the genome (`param`: the 8 parameters, a
  random seed appended), `num_lanes` levels per iteration; reward = PAIRED
  regret; single-step PPO, 5 epochs, clip 0.2, batch-mean baseline,
  `gen_entropy_coef` (0.1, HiEnt on the teacher), `gen_learning_rate`.
- **Student HiEnt**: `mode.student_entropy_coef` is brax's `entropy_cost`
  for every student of every mode; default `0.01` = the mujoco_playground
  recipe. HiEnt (Mediratta et al. 2023) = raising it on both PAIRED
  students (e.g. `mode.student_entropy_coef=0.05`).
- **UniBC / BiBC** (paper Sec. 4.3): adds `bc_coef * KL(pi_teacher ||
  pi_student)` to the student's PPO loss, teacher stop-gradient, on the
  student's own minibatch observations.
  - `uni`: protagonist <- antagonist. `bi`: also antagonist <- protagonist,
    the protagonist as this iteration's updates left it (it trains first).
  - Teacher = the other student's policy params and its own normalizer
    (`Student.as_teacher`), fixed during the student's iteration.
  - KL (`training/paired.py:policy_kl`): brax's `NormalTanhDistribution`
    turns the policy logits into `loc`, `softplus(raw) + 0.001`; both
    students push the Gaussian through the same tanh, and KL is invariant
    under a shared bijection, so the closed-form diagonal-Gaussian KL of
    the base distributions is the KL of the squashed policies.
  - Applied when `it % bc_every == 0` (`bc_coefs`); `bc_coef` reaches the
    jitted update as a traced scalar (0 on other iterations), so no
    recompile. A student that never distils (`none`; the antagonist under
    `uni`) gets no BC term at all, so `mode=paired` is plain PAIRED.
- **PAIRED+Evo** (`mode=paired_evo`): `accel_iteration` unchanged, with
  `score_levels` -> `run_pair`, so the level score is PAIRED regret over
  both students instead of positive value loss (`mode.score` must stay
  `pvl`).
  - Explore iterations: queued children plus fresh levels from ACCEL's
    explore generator (`mode.generator`), rolled out by both students
    without updates, scored, added to the buffer.
  - Replay iterations (`replay_prob`): rank+staleness-sampled buffer
    levels, both students train (HiEnt + `mode.bc`), scores refreshed,
    mutations (`mode.mutation`) queued and scored on the next explore
    iteration (ACCEL's order).
- **Logged** (all four): `paired_regret_mean`, `prot_return`,
  `antag_return`, `antag_forward_vel`, `prot_bc_kl` / `antag_bc_kl`
  (mean KL(other student || this one) over the iteration's observations,
  after each update; logged under `none` too, as a policy-distance
  diagnostic), `bc_coef` (the protagonist's weight this iteration, 0 when
  off or not training); `gen_loss` on `paired` / `paired_uni` / `paired_bi`; the ACCEL buffer stats
  on `paired_evo`. Student metrics without a prefix are the protagonist's.
- **Cost**: every iteration simulates both students, explore iterations of
  `paired_evo` included: `sim_steps` = 2 x `env_steps`;
  `env_steps`/`num_timesteps` and `student_train_steps` count protagonist
  steps. BC adds one teacher policy forward per minibatch and one KL
  forward per unroll (physics is ~98% of an iteration). Each student jits
  its own update, so compile time roughly doubles (CPU smoke, 2 x 16 envs:
  ~2.5 min to the first logged iteration).

## Throughput

Wojtek, one H100, 8192 envs (256 lanes x 32), 300-step levels;
`just profile` (`scripts/profile_brax_ued.py`, `diagnostics/throughput.py`)
measures it.

| backend | env steps/s | training iteration | `evaluate` | final eval |
|---|---|---|---|---|
| warp | 263k | ~10.8 s (2.46M steps) = ~227k steps/s | 17-23 s | ~8.5 min |
| jax | 12.9k | ~9.7k steps/s end to end | 106 s | ~55 min |

- Physics is ~98 % of an iteration on jax; DR draw, PPO update, regret and
  level rendering together < 5 %.
- 32M steps of `mode=accel` on warp: ~5 min wall clock, ~2 min of it
  compilation. A 300M-step run: ~0.5 GPU-h (PAIRED variants simulate two
  students: ~1 GPU-h).
- Playground robots run on jax: Go1 ~410k env steps/s on flat levels and
  ~335k in `mode=accel` on one H100, so a 1B-step run takes ~1 GPU-h.
- Whole-device GPU memory on warp: ~16 GB (JAX preallocation off).
- Warp is not jax: the same checkpoint scores differently on terrain and
  stands at a different height. Train, eval and compare within one
  backend.

