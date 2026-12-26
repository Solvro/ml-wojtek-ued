# Robots

The benchmark's nine MuJoCo Playground quadrupeds (open serial chains) next
to Wojtek (closed-chain legs, [environment.md](environment.md)). Select with
`robot=<name>` in every entry point with a `robot` group, `ROBOT=<name>` in
`slurm/`; sizes and the robot list: [overview.md](overview.md#robots).

| `robot=` | class | model | default `SCALE` | leg (m) | leg-rule scale | standing trunk (m) | DR |
|---|---|---|---|---|---|---|---|
| `go1` | `Go1Terrain` | Playground `go1_mjx_feetonly.xml` | 2.5 | 0.449 | 2.6 | 0.258 | Playground `go1/randomize.py` |
| `barkour` | `BarkourTerrain` | menagerie `google_barkour_vb/barkour_vb_mjx.xml` | 2.5 | 0.448 | 2.6 | 0.253 | none (Playground has none) |
| `spot` | `SpotTerrain` | Playground `spot_mjx_feetonly.xml` | 4.3 | 0.693 | 4.1 | 0.433 | none (Playground has none) |
| `go2` | `Go2Terrain` | menagerie `unitree_go2/go2_mjx.xml`, rewritten feet-only | 2.7 | 0.444 | 2.6 | 0.270 | Go1's `randomize.py` |
| `lite3` | `Lite3Terrain` | Deep Robotics Lite3 MJCF, rewritten feet-only | 2.5 | 0.432 | 2.5 | 0.338 | Go1's `randomize.py` |
| `a2` | `A2Terrain` | Unitree `unitree_robots/a2/a2.xml`, rewritten feet-only | 3.4 | 0.582 | 3.4 | 0.325 | Go1's `randomize.py` |
| `b2` | `B2Terrain` | Unitree `unitree_robots/b2/b2.xml`, rewritten feet-only | 4.3 | 0.732 | 4.3 | 0.477 | Go1's `randomize.py` |
| `a1` | `A1Terrain` | Menagerie `unitree_a1/a1.xml`, rewritten feet-only | 2.5 | 0.420 | 2.5 | 0.239 | Go1's `randomize.py` |
| `anymal_c` | `AnymalCTerrain` | Menagerie `anybotics_anymal_c/anymal_c_mjx.xml` | 3.9 | 0.660 | 3.9 | 0.550 | Go1's `randomize.py` |

Shared (`robots/terrain.py` `TerrainRobot`, a mixin over the Playground env;
a robot file keeps its constants, scene and what differs):

- Playground's own reward and obs (`robot.terrain_reward` changes the
  foot heights, [below](#terrain-reward)), each robot's own PD gains (table
  below), feet-only collisions, blind actor (`robot.actor_scan` gives it
  a scan around the feet, [below](#actor-scan)).
- jax backend only (`playground_backend`): `backend=auto` resolves to jax,
  `backend=warp` is refused because foot contacts with the tiled arena's
  hfield diverge on warp far from the origin.
- The tiled ACCEL arena written by `arena_scene` (no asset files): one
  `hfield` geom `floor` (geom 0, so a friction DR keyed on geom 0 hits it),
  sized by `HFieldConfig`; `reset` spawns on `spawn_xy`, the tile centre
  `FunctionalEnv` sets.
- Commands: the forward slice of each robot's own Playground command box
  (`native_command_range`): vx uniform from 0 to the robot's max, vy and
  wz uniform over their native ranges, no standing commands;
  `sample_command` redraws from the same box on the env's own schedule.

  | robot | vx (m/s) | vy (m/s) | wz (rad/s) | source |
  |---|---|---|---|---|
  | A1, A2, B2, Go1, Go2, Lite3, ANYmal C | 0-1.5 | +-0.8 | +-1.2 | `go1/joystick.py` `command_config.a` |
  | Barkour | 0-1.5 | +-0.8 | +-0.7 | `barkour/joystick.py` `lin_vel_x/y`, `ang_vel_yaw` |
  | Spot | 0-1.0 | +-0.8 | +-1.0 | `spot/joystick.py` `command_config` |

- Eval commands (`make_env(..., eval_travel=)`, used by brax_ued's eval,
  eval_brax and eval_sim2sim): straight ahead (vy = wz = 0), vx from
  `EVAL_SPEED_MARGIN` (1.2) x threshold / episode time up to the max, so
  every eval command can reach
  the success threshold (below) in the robot's level: A1, Go1, Barkour and Lite3 0.5-1.5, A2 and ANYmal C 0.49-1.5,
  B2 0.48-1.5, Go2 0.54-1.5, Spot 0.33-1.0 m/s at the benchmark's `min_travel=1.0`,
  `level_steps=300`.
  Training draws the full forward slice, so train success tops out below 1.
- Success threshold: `robots.scale.min_travel(cfg.robot, cfg.min_travel)`
  = `min_travel` x the robot's size, the one source for training success,
  the ACCEL / SFL / PLR scores, eval, sim2sim, `domination` and `paper`
  (both rebuild success from raw travel) and the export README.
- Level length: `robots.scale.level_steps(cfg.robot, cfg.level_steps)` =
  `level_steps` x the robot's `EPISODE_SCALE` control steps, the one source
  for training (unrolls per iteration, env-step count), eval, sim2sim and
  the export README. A2 uses 1.4 (420 steps), ANYmal C uses 1.6 (480 steps), B2 uses 1.8
  (540 steps), and Spot uses 2.6 (780 steps). For these robots the duration
  multiplier is Wojtek's top speed (0.6 m/s) times the robot's default scale
  divided by its top speed, rounded to the nearest one-decimal multiplier that gives a whole number of default PPO unrolls. This keeps the
  success threshold near the same fraction of top-speed travel. Other robots
  use 1.0. A `robot.scale` override leaves the duration fixed.

  | robot | threshold (m) | steps | / distance at eval vx floor | / distance at vx max |
  |---|---|---|---|---|
  | Wojtek | 1.0 | 300 | 0.83 | 0.28 |
  | Go1 | 2.5 | 300 | 0.83 | 0.28 |
  | A2 | 3.4 | 420 | 0.83 | 0.27 |
  | B2 | 4.3 | 540 | 0.83 | 0.27 |
  | A1 | 2.5 | 300 | 0.83 | 0.28 |
  | Go2 | 2.7 | 300 | 0.83 | 0.30 |
  | Lite3 | 2.5 | 300 | 0.83 | 0.28 |
  | ANYmal C | 3.9 | 480 | 0.83 | 0.27 |
  | Barkour | 2.5 | 300 | 0.83 | 0.28 |
  | Spot | 4.3 | 780 | 0.83 | 0.28 |

  Spot redraws its command every 200 steps (Barkour 500, Go1 / A1 / A2 / B2 / Go2 / Lite3 / ANYmal C every
  5 s on average). Straight commands are what make every level passable:
  with Playground's full yaw and strafe ranges held for the whole level,
  perfect tracking would reach the threshold in about 0.3 of Spot's levels,
  0.6 of Go1's, Go2's and A1's, 0.5 of A2's, 0.4 of Lite3's, 0.3 of B2's and
  ANYmal C's, and 0.95 of Barkour's.
- `forward_vel` (train and eval logs) is measured along the commands' x
  axis: `FunctionalEnv.forward_velocity`, for these robots the
  `local_linvel` velocimeter the reward tracks (`command_frame_velocity`).
  Barkour's velocimeter site `imu_frame` faces the torso's -x, so the root
  body frame would log its forward walking as negative.
- Wojtek's fall rule at the robot's size: trunk below 0.6 x `STANDING_HEIGHT`
  above the terrain under it (`terrain_height`, read off `hfield_data`), or
  gravity z > -0.4 in the trunk frame.
- The critic gets a clean 5x5 height scan (Wojtek's grid x `SCALE`) appended
  to `privileged_state`; the actor gets its own grid with
  `robot.actor_scan`.
- A1, A2, Lite3, ANYmal C and B2 use `round(LEG_LENGTH × 0.59 / 0.10 m, 1)`.
  At the home pose, measure the hip-pitch anchor to the knee anchor, then the
  knee anchor to the foot centre, and add the contact sphere radius. All nine
  feet-only models use spheres, including Barkour (17.5 mm) and Spot (36 mm).
  The reference fraction 0.59 is the rounded mean of standing trunk height
  divided by leg length for Go1, Go2, Barkour and Spot. Those four use their
  published scales by default. To use the leg rule for them, pass the table's
  leg-rule scale as `robot.scale`.
- Scale sizes the arena, including its reach, the terrain features, the scan
  and the success threshold. Standing height for the fall rule is the measured
  trunk height above the flat floor under zero action.
- Lite3, B2 and A2 load their assets from `just fetch-lite3`, `just fetch-b2` and `just fetch-a2`. A1, Go1, Go2, Barkour, Spot and ANYmal C
  need `mujoco_menagerie` under Playground's `external_deps` (meshes);
  `ensure_menagerie_exists()` clones it at the pinned commit
  ([setup.md](setup.md#build-generated-assets)); on a cluster whose login node cannot
  import mujoco, clone it on a compute node or by hand.
- `eval_sim2sim`'s `full_collision` variant exists for A1, A2, B2, Go1, Spot, Lite3 and ANYmal C
  (`FULL_COLLISION`); Barkour and Go2 refuse this variant.

## Overrides: gains and scale

`RobotConfig` (`config/schema.py`) has four fields that default to `null`
(= the robot's own value), so `conf/robot/<name>.yaml` sets only `name`; a
number replaces the robot's own value (`robot.kp=50 robot.scale=2.0`). `kp`
must be > 0, `kd` and `damping` >= 0:

| field | sets | Go1 | Go2 | Barkour | Spot | Lite3 | ANYmal C | A1 | B2 | A2 |
|---|---|---|---|---|---|---|---|---|---|---|
| `kp` | actuator position gain (`gainprm[0]`, `biasprm[1] = -kp`) | 35 | 100 | 50 | 300 | 100 | 200 | 35 | 400 | 100 / 100 / 150 |
| `kd` | actuator velocity gain kv (`biasprm[2] = -kd`) | 0 | 0.707 | 0.5 | 20 | 2.5 | 15 / 15 / 4 | 0.5 | 8 | 4 / 4 / 6 |
| `damping` | passive damping of the 12 leg joints (`dof_damping[6:]`; Playground's `Kd` for Go1 / Spot) | 0.5 | 2.828 | 0.024 | 1 | 0 | 0 | 0.01 | 1 | 0.2 / 0.2 / 1 |
| `scale` | size relative to Wojtek (`SCALE`) | 2.5 | 2.7 | 2.5 | 4.3 | 2.5 | 3.9 | 2.5 | 4.3 | 3.4 |

A scalar `robot.kp`, `robot.kd` or `robot.damping` override sets all twelve
joints, replacing the per-joint defaults on A2 and, for `kd`, on ANYmal C.

- Gains: `PDGains` (`robots/terrain.py`) edits the compiled `MjModel`
  after the robot's own setup and rebuilds the MJX model; all-null leaves
  the model untouched. Exported `kd` (`export/contract.py`) = `kd` +
  `damping`.
- Scale: `robots.scale.robot_scale(cfg.robot)` is the one value read by
  `hfield_config` (arena lengths, `reach`), `min_travel`, the param level
  space (`robot_scale`), the eval suite, the critic's height scan and the
  travel bounds; `make_env` passes it to the robot. Pass the same
  overrides to train, eval, sim2sim, render and export of a run
  (`ROBOT_ARGS` in `slurm/`). Fall rule, spawn height and the level length
  (`EPISODE_SCALE`) do not scale (they are the robot's own).
- Wojtek refuses every non-null field.
- Defaults: Go1 and Spot keep Playground's gains, Barkour its menagerie
  model's (Playground's env would set kp 35, damping 0.5239), Go2 its own
  `GAINS` (`robots/go2.py`, below).
- Record: training writes `<name>.robot.yaml` beside the checkpoint (`name`,
  the compiled `kp` / `kd` / `damping`, `scale`, `min_travel_m`,
  `level_steps` (resolved), `actor_scan`;
  `robots/record.py`). eval and sim2sim rebuild it from their own config
  and refuse a mismatch, naming the fields; without the file they warn and
  run. The record stores uniform `kp`, `kd` and `damping` as scalars and
  per-joint values as lists in actuator order.

## Terrain reward

`robot.terrain_reward` (`RobotConfig`, default `false` = Playground's
reward unchanged) switches the foot heights of the Playground reward
(`TerrainRobot._get_reward`, `step`):

- Foot height: `feet_clearance` (feet sites' z) and `feet_height` (the
  swing peak, kept in `info["terrain_swing_peak"]`, zeroed at contact)
  read each foot's z minus `terrain_height` under it (the bilinear arena
  lookup of the height scan and fall rule), not world z against the fixed
  `max_foot_height` (0.10 m Go1). Go1 family and Spot; Barkour has neither
  term.
- The step reward keeps Playground's clip to `[0, 10000]`: without it Go1
  fell more on gaps, blocks and stairs (grid 4, 3 to 9 pp success).
- Why: on raised or lowered terrain world-z foot height penalises every
  swing in proportion to altitude. Wojtek's reward already measures
  clearance from the terrain.
- Wojtek refuses it (`make_env`). Not in the checkpoint record: pass the
  same value to train and every eval of a run (`ROBOT_ARGS` in `slurm/`).

## Actor scan

`robot.actor_scan` (`RobotConfig`, default `false` = blind actor) appends
a height scan around the feet to the actor obs `state`
(`TerrainRobot._with_scan`):

- Its own 5x5 grid, `ACTOR_SCAN_X` (-0.12, 0.20) x `ACTOR_SCAN_Y`
  (-0.10, 0.10) x `scale` in the body yaw frame: Go1 -0.30 to +0.50 m ahead,
  +-0.25 m wide, covering every foot. The critic's grid (`SCAN_X` x `SCAN_Y`
  x `scale`, Go1 1.62 to 3.62 m ahead) is unchanged. A memoryless actor
  with the far grid loses a drop or gap before it is under its feet.
- Same convention as the critic's: terrain height minus the lowest foot,
  clipped to +-`SCAN_CLIP` x `scale`. Actor obs grows by 25 (Go1 48 to 73,
  Barkour 465 to 490).
- Train envs (`make_env(train=True)`) add Gaussian noise of std
  `ACTOR_SCAN_NOISE` = 0.02 m to the actor's copy, flat (not x `scale`),
  as Playground's own obs noise. Eval envs and the critic's scan are clean.
- Barkour's 15-frame history keeps only Playground's 465 values
  (`barkour.HISTORY`); the scan is the newest one, after it. Spot's
  joint-error history sits in `info` and is unchanged.
- Eval reach (`TravelBounds.actor_sensing`) counts the actor grid's reach
  (within the feet margin for every robot), `sensing` the farther of both
  grids.
- The checkpoint record (`.robot.yaml`) stores `actor_scan`; an eval with
  another value is refused. Records without the field read `false`.
- Wojtek refuses it (`make_env`): its actor obs is `obs.state` in
  wojtek_env. ONNX export has no scan channel and fails on the obs size.

## Per robot

- **Go1**: Playground `Go1JoystickRoughTerrain`, spawning 0.35 m above the
  tile.
- **Barkour vB**: Playground `barkour.Joystick` (18 dof, 12 joints
  clipped to its limits, perturbation kicks always on). Its env builds from a
  fixed menagerie scene and returns one obs vector (a 15-step history, 465
  values, `HISTORY`), so `BarkourTerrain` builds the arena scene itself, adds the foot
  contact sensors in XML (Playground adds them with `MjSpec`), uses the
  vector as the actor obs and `[obs, height scan]` as the critic obs, and
  carries a copy of `step` whose termination is the shared fall rule plus
  Playground's joint-limit check: its own `torso z < 0.18` is a world height,
  wrong on a pit or raised tile. Commands are redrawn every 500 steps.
- **Spot**: Playground `spot.Joystick` (`Kp` 300, `Kd` 1, 3-step joint-error
  history, feet position obs). `get_gravity` there is the up vector, so the
  fall rule negates it. Playground's `early_termination` flag and `gravity z <
  0.85` termination are replaced by the shared rule. Spot's standing trunk is
  0.433 m, scale 4.3, `reach` 43 m. Commands are redrawn every 200 steps;
  levels are 780 steps (`EPISODE_SCALE` 2.6, above).
- **Go2**: Playground has no Go2 env: `Go2Terrain` is `Go1Terrain` (Go1's
  joystick reward and obs) on the menagerie model with `GAINS` kp 100,
  kv 0.707, joint damping 2.828: menagerie's kp 50 doubled, kv and damping
  x sqrt(2), so the damping ratio stays menagerie's. The trunk stands at
  0.270 m (Go1's `Kp` 35 sags it to 0.219 m).
  `go2_mjx.xml` collides every link and lacks the names Go1's env reads, so
  `feet_only_model` rewrites it (each substitution must match exactly once):
  trunk `base` -> `trunk`, foot sites `FL_foot` -> `FL`, only the four foot
  spheres collide (no hfield-sphere `margin` in MJX), the `upvector`,
  `local_linvel`, per-foot `*_global_linvel` and `*_floor_found` sensors are
  added, the model's own keyframe is dropped. Go1's randomization fits
  (hfield = geom 0, trunk = body 1, 12 joints = dofs 6:).

### Lite3

- **Model and order.** The 12 unit-gear motors become position servos.
  Position targets use each joint's angle limits. Only the four
  original 22 mm foot spheres collide during training. CPU sim2sim's
  `full_collision` restores all 13 original collision meshes (torso, hips,
  thighs and shanks) alongside those spheres. It retains the upstream
  collision classes and geometry transforms. The tiled floor replaces the
  original plane, and the original adjacent-link exclusions are redundant
  because the robot geoms collide only with terrain. The trunk, IMU and feet gain
  Playground names and contact/velocity sensors. FL, FR, HL, HR each carry
  HipX, HipY, Knee in both the MJCF and the vendor's RL runner. HipX rotates
  about −x, HipY and Knee about −y, matching the corresponding URDF axes.
  RL and RR are Playground site names for HL and HR. [Official MJCF][model],
  [URDF axes][urdf], [Isaac joint order][order], [runner joint order][runner].
- **Pose and targets.** Spawn height is 0.375 m and the home angles are
  (0, −0.65, 1.30) rad per leg. Like Go1 and Go2, the benchmark maps a
  tanh-bounded policy action to a joint offset of up to 0.5 rad. Deep
  Robotics scales its Gaussian policy actions by (0.125, 0.25, 0.25) rad
  and clips actions at ±100. Its scales would restrict foot clearance with
  the benchmark's ±1 actions. The benchmark uses Go1's command range,
  including ±1.2 rad/s yaw. The vendor uses ±0.8 rad/s.
  [Isaac spawn and pose][asset], [vendor action scales and clipping][actions],
  [vendor command box][commands].
- **Gains and limits.** The stand-up gains of 100 Nm/rad and 2.5 Nm·s/rad
  hold the zero-action calibration pose. The actuator clips the complete PD
  torque at ±24 Nm for HipX and HipY and ±36 Nm for Knee, matching both the
  URDF and Isaac. The source MJCF uses ±30 Nm throughout and the deployment
  controller specifies 40/40/65 Nm. The URDF's speed limits of 26.2 rad/s
  for hips and 17.3 rad/s for knees are unmodelled. The manufacturer's RL
  gains are available via `robot.kp=30 robot.kd=1`. At those gains the
  zero-action robot pitches backward on flat ground. At the benchmark gains
  it settles at 0.338 m. Its 0.432 m leg gives scale 2.5 and a 2.5 m
  threshold, 28% of top-speed travel in 300 controls.
  [URDF limits][urdf], [Isaac effort limits and RL gains][asset],
  [MJCF motors][model], [deployment gains and limits][stand], [stand-up state][standuse].
- **Integration and randomization.** Each 50 Hz policy action runs for
  twenty 1 ms Euler steps. This uses the vendor simulator's timestep and
  preserves torque clipping in both MJX and native MuJoCo. The contact
  solver allows three Newton iterations and seven line-search iterations.
  All velocity feedback is inside the motor limit. With zero passive joint
  damping, disabling implicit Euler damping makes MJX advance the solver’s
  acceleration directly, as native MuJoCo does.
  Joint armature stays at the MJCF and Isaac value of zero. The J60 data
  sheet supplies no measured rotor inertia to replace it. Go1's multiplicative
  armature and friction-loss randomization leaves both at zero on Lite3.
  Gain or armature randomization for hardware transfer requires an explicit
  implementation. [Simulator clock][clock], [Isaac actuators][asset],
  [J60 specifications][j60].
- **Controller interface.** The benchmark and Isaac policy run at 50 Hz. The
  vendor deployment runner requests inference every 12 incoming state
  updates and assembles 45 inputs. The benchmark export defines its 48 inputs,
  their scaling and its 20 ms period. [Isaac policy period][rate],
  [runner decimation][decimation], [scheduling][schedule],
  [runner observations][obs], [benchmark export](export.md#robots).
- **Venture trim.** The compiled MJCF totals 11.9376 kg with no added
  payload. Deep Robotics lists the second trim (Venture/Discovery) at
  approximately 12.2 kg with battery, 4.5 kg continuous payload, one
  wide-angle camera and two ultrasonic sensors. The generic Lite3 MJCF
  includes depth-camera and lidar frames. The benchmark actor uses
  proprioception and estimated velocity. The published assets do not
  establish the team's as-equipped mass distribution, payload or sensor
  calibration. [Lite3 trim comparison][venture], [manufacturer specifications][spec],
  [MJCF bodies and sensor frames][model].

[j60]: https://www.deeprobotics.cn/en/products/detail/8.html
[model]: https://github.com/DeepRoboticsLab/deep_robotics_model/blob/d87167d022441480821c5b952781b51ff7521b4c/Lite3/mjcf/Lite3.xml#L45-L172
[urdf]: https://github.com/DeepRoboticsLab/deep_robotics_model/blob/d87167d022441480821c5b952781b51ff7521b4c/Lite3/urdf/Lite3.urdf#L78-L448
[asset]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/assets/deeprobotics.py#L31-L63
[order]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/quadruped/deeprobotics_lite3/rough_env_cfg.py#L22-L27
[actions]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/quadruped/deeprobotics_lite3/rough_env_cfg.py#L70-L74
[commands]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/quadruped/deeprobotics_lite3/rough_env_cfg.py#L213-L215
[rate]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L927-L931
[stand]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/state_machine/parameters/lite3_control_parameters.cpp#L10-L20
[standuse]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/state_machine/standup_state.hpp#L79-L89
[runner]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/run_policy/lite3_test_policy_runner_onnx.cpp#L62-L101
[clock]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/interface/robot/simulation/mujoco_simulation.py#L16-L25
[decimation]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/run_policy/lite3_test_policy_runner_onnx.cpp#L127
[schedule]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/state_machine/rl_control_state_onnx.hpp#L66-L76
[obs]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/run_policy/lite3_test_policy_runner_onnx.cpp#L148-L165
[venture]: https://www.deeprobotics.cn/en/index/lite3.html
[spec]: https://www.deeprobotics.cn/en/products/detail/7.html

### ANYmal C

The BSD-3-Clause Menagerie MJX model supplies the mass distribution, joint limits and four 30 mm foot spheres. The arena preserves the foot positions and adds the named sites and sensors used by Go1. Native `full_collision` restores the trunk and leg primitives from the companion model. [MJX model][any-mjx], [full model][any-full], [licence][any-license].

- The standing keyframe starts the trunk at 0.56 m. Joint order is LF, RF, LH, RH, each with HAA, HFE and KFE. The front angles are (0, π/6, −π/4) and the hind legs reverse both flexion signs. Go1's bounded ±0.5 radian target offset spans 82% of each HAA range after clipping and 5.3% of the HFE and KFE ranges. Servo target limits match the joint limits. [Standing pose and actuator order][any-pose].
- The benchmark chooses 200 Nm/rad stiffness to limit loaded stance sag. Velocity gains are 15, 15 and 4 Nm·s/rad for HAA, HFE and KFE. These are rounded critical-damping estimates for individual hinges at the standing pose, using each Menagerie hinge’s inertia with the other coordinates held fixed. The lighter knee needs less velocity feedback to settle in swing. Both feedback terms share the ±80 Nm effort limit. A scalar `robot.kd` overrides all twelve motors. Values above about 9 erode the unloaded knee’s stability margin at 2 ms, and a gain of 14 can cause alternating saturated torques. [Menagerie plant][any-mjx].
- Menagerie uses stiffness 100 and passive joint damping 1. ETH’s ANYmal C PD fallback uses 80/2, equivalent to a velocity gain of 5 at stiffness 200 by its gain ratio. Isaac Lab’s simple ANYdrive model uses 40/5, equivalent to 25. Their ANYmal C tasks use learned actuators. The manufacturer’s URDF specifies zero passive damping and friction, 80 Nm and 7.5 rad/s. The benchmark models the effort limit and leaves the speed limit unmodelled. Armature is zero. [Manufacturer URDF][any-urdf], [Menagerie defaults][any-mjx], [ETH controller][any-eth], [Isaac Lab actuators][any-isaac].
- Policy targets update every 20 ms with ten 2 ms Euler substeps. The Newton contact solve uses four iterations and eight line searches because one iteration under-resolves the 45 kg plant’s contacts at Menagerie’s friction-to-normal impedance ratio of 100. The model retains pyramidal friction and the disabled Euler damping flag. [Solver options][any-mjx].
- Go1's 0.10 m swing target fits the kinematic workspace. The task retains Go1's torque, energy and tracking weights and forward command box. Its 0.660 m leg gives scale 3.9 and a 3.9 m threshold, 27% of top-speed travel in 480 controls. Its 0.550 m standing height sets the fall threshold. Go1's randomizer addresses the floor at geom 0, the trunk at body 1 and the 12 leg joints after the free joint.
- The four foot spheres have lower priority than the arena floor, so the floor sets contact impedance and the full randomized sliding friction range of 0.4–1.0. This replaces Menagerie’s priority-1 foot contact with the benchmark convention. The stance splays slowly under load. Standing height uses the last quarter of the six-second zero-action stand. Link masses vary by ±10%. The absolute ±1 kg trunk addition and ±5 cm COM shifts are proportionally smaller on this body. Scaling zero joint armature and friction loss leaves both zero. [Menagerie foot parameters][any-foot].

[any-mjx]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/anybotics_anymal_c/anymal_c_mjx.xml#L4-L28
[any-foot]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/anybotics_anymal_c/anymal_c_mjx.xml#L20-L23
[any-pose]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/anybotics_anymal_c/anymal_c_mjx.xml#L233-L253
[any-full]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/anybotics_anymal_c/anymal_c.xml
[any-license]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/anybotics_anymal_c/LICENSE
[any-urdf]: https://github.com/ANYbotics/anymal_c_simple_description/blob/87b68511622f0f17e78d9ddca7d862f150a93fb4/urdf/anymal.urdf#L619-L774
[any-eth]: https://github.com/leggedrobotics/legged_gym/blob/8fa29acc6fd1910c3d9659eef6310bdd301cde0a/legged_gym/envs/anymal_c/mixed_terrains/anymal_c_rough_config.py#L41-L69
[any-isaac]: https://github.com/isaac-sim/IsaacLab/blob/b394817136b0411788b3498fe132b548298e7e73/source/isaaclab_assets/isaaclab_assets/robots/anymal.py#L38-L134

### A1

The A1 stands at 0.239 m over the six-second stand. Its 0.420 m leg gives scale 2.5 and a 2.5 m threshold, 83% of travel at the evaluation speed floor and 28% at top speed over 300 controls.

- The A1 uses the 12.453 kg Menagerie model with its original joint order (FR, FL, RR, RL, each with hip, thigh and calf), masses and inertia tensors. The home keyframe starts the trunk at 0.27 m and targets (0, 0.9, −1.8) rad per leg. The IMU is at the trunk origin as in Unitree’s URDF. Each original 20 mm foot sphere gets a colocated site and Go1’s contact and velocity sensors. Native `full_collision` enables all 33 original non-foot collision primitives, including the two coincident cylinders on the front-left hip. [Menagerie plant][a1-mj], [home and actuators][a1-pose], [Unitree IMU and limits][a1-urdf].
- The benchmark chooses Go1’s gain pair of 35 Nm/rad and 0.5 Nm·s/rad. Go1 applies the velocity gain as passive damping. On A1 both feedback terms share the ±33.5 Nm actuator limit. Unitree’s separate passive damping of 0.01 Nm·s/rad brings the isolated home-pose damping ratios to 0.247, 0.252 and 0.327 for hip, thigh and calf. Under load the trunk settles about 30 mm below its 0.269 m kinematic home height. Menagerie supplies stiffness 100 and passive damping 1/2/2. ETH’s 20/0.5 alternative was evaluated only on Menagerie’s home pose. Unitree specifies friction loss of 0.2 Nm and a 21 rad/s speed limit. The benchmark models the friction loss and leaves the speed limit unmodelled. [Go1 controller][a1-go1], [Menagerie defaults][a1-mj], [ETH A1 controller][a1-eth], [manufacturer limits][a1-urdf].
- With an action bounded at ±1, Go1’s ±0.5 rad offset spans 62%, 19% and 56% of the hip, thigh and calf ranges. Target limits match the joint limits. ETH uses a 0.25 action scale, a 0.42 m spawn, abducted hips and different front and rear thigh angles. The benchmark retains Go1’s 50 Hz policy, 0.10 m swing target and forward joystick command box. ETH’s inherited velocity box is ±1 m/s in both horizontal directions with ±1 rad/s yaw. [ETH pose and actions][a1-eth], [ETH command ranges][a1-box], [Go1 task][a1-go1].
- Each control runs five 4 ms Euler steps. Following Menagerie’s Go2 MJX conversion, A1 keeps the source friction-to-normal impedance ratio of 100 and joint armature of 0.01 kg·m², uses a pyramidal cone, disables implicit Euler damping and puts velocity feedback inside the motor limit. Playground Go1 provides the precedent for feet-only training, floor-governed contact and retaining dry joint friction. Unitree’s URDF supplies the passive damping outside the motor limit. The four zero-margin foot spheres have lower priority than the floor, which sets three-dimensional contact, impedance and randomized sliding friction. Go1’s randomizer also changes link masses, trunk mass and centre of mass, joint references, armature and friction loss. [MJX conversion precedent][a1-go2], [Go1 feet-only model][a1-feet], [randomization ranges][a1-dr].
- The benchmark retains impedance ratio 100 for fidelity to the Menagerie A1. At that ratio, one Newton iteration biases the exploration reward. Four iterations and eight line searches agree with the higher-iteration reference within seed uncertainty. Go1’s impedance ratio of 1, one iteration and five line searches also converge on A1, cost about as much as Go1 on CPU and give a stance about 6 mm lower. [Menagerie contact settings][a1-mj], [Go1 solver][a1-feet], [compute budget](slurm.md#per-robot-budgets).

[a1-mj]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/unitree_a1/a1.xml#L4-L185
[a1-pose]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/unitree_a1/a1.xml#L188-L205
[a1-urdf]: https://github.com/unitreerobotics/unitree_ros/blob/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/a1_description/urdf/a1.urdf#L338-L439
[a1-eth]: https://github.com/leggedrobotics/legged_gym/blob/8fa29acc6fd1910c3d9659eef6310bdd301cde0a/legged_gym/envs/a1/a1_config.py#L33-L74
[a1-box]: https://github.com/leggedrobotics/legged_gym/blob/8fa29acc6fd1910c3d9659eef6310bdd301cde0a/legged_gym/envs/base/legged_robot_config.py#L68-L78
[a1-go1]: https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/go1/joystick.py#L28-L94
[a1-feet]: https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/go1/xmls/go1_mjx_feetonly.xml#L4-L69
[a1-go2]: https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/unitree_go2/go2_mjx.xml#L4-L45
[a1-dr]: https://github.com/google-deepmind/mujoco_playground/blob/124a73fa3303f75a62f8fe04d329b829ed0ebdfb/mujoco_playground/_src/locomotion/go1/randomize.py#L23-L88

### B2

- The pinned Unitree MJCF weighs 83.50 kg, the URDF totals 74.58 kg, and the manufacturer lists about 60 kg including the battery. The benchmark keeps the MJCF mass distribution. Grouping fixed URDF links with their parents, each MJCF thigh is 2.646 kg heavier. [MJCF bodies][b2-model], [URDF bodies][b2-urdf], [Unitree specifications][b2-spec].
- Unitree RL Lab supplies the 0.58 m spawn and reference pose. Left/right hip angles are +0.1/−0.1 rad, front/rear thighs 0.8/1.0 rad, and calves −1.5 rad. The source MJCF's crouched keyframe places the calves at −2.84 rad, beyond their −2.82 rad lower limit. Go1's bounded ±0.5 rad action fits every joint at the reference pose. Its full excursion spans 57%, 18% and 42% of the hip, thigh and calf ranges. Policy, observation and export order is FL, FR, RL, RR, each with hip, thigh and calf. To send a policy vector in SDK order, take its leg triples in the order FR, FL, RR, RL (indices 1, 0, 3, 2). [RL pose and SDK mapping][b2-rl], [motors and keyframe][b2-motors].
- With Unitree’s FixStand stand-up gains (400 Nm/rad and 8 Nm·s/rad), Go1’s absolute energy penalty makes positive rewards rare at half amplitude (0.6% for B2 versus 10.7% for Go1 at floor friction 0.4), while quarter-amplitude shares are comparable (49% versus 44%). Position and velocity feedback share the URDF and RL Lab actuator limits of ±200/200/320 Nm, while each hinge’s passive damping of 1 Nm·s/rad acts outside those limits. The source torque motor caps the calf at 300 Nm. The 23/23/14 rad/s velocity limits are unmodelled. Under zero action, Unitree’s RL gains of 160/5 lose the stance on the 83.5 kg MJCF but keep the robot upright for 12 s when masses and inertias are scaled to the URDF’s 74.6 kg, with the trunk still sinking. The SDK stand example uses 1000/10 on a different pose. The RL Lab deployment bridge passes the exported controller gains to the original torque motors, whose MJCF joint damping remains active. [FixStand gains][b2-stand], [RL actuator settings][b2-rl], [URDF limits][b2-limits], [SDK sample][b2-sdk], [deployment gains][b2-deploy], [MuJoCo bridge][b2-bridge].
- The benchmark preserves the MJCF’s inertia tensors, armature of 0.1 and zero joint friction loss. The benchmark keeps the vendor’s free-joint armature of 0.1 and damping of 1, adding about 6% to trunk roll inertia at the reference pose and a small drag on base motion. Go1’s randomization varies floor friction, hinge armature, hinge references, link and trunk mass and trunk centre of mass. Multiplying zero friction loss leaves it zero. The actuator gains are fixed. [Unitree joint defaults][b2-model], [Go1 randomization][a1-dr].
- The four original 32 mm foot spheres use zero margin and lower priority than the tiled floor. The floor sets friction, three-dimensional contact and impedance. Native `full_collision` also enables all 28 non-foot collision primitives. The original IMU site supplies Go1’s inertial signals. The benchmark uses Menagerie’s pyramidal MJX contact conversion and Playground’s feet-only training model. Impedance ratio 1 follows Go1 and the upstream B2 default. Euler integration with implicit damping disabled advances the solver acceleration directly and clips PD torques identically in both engines. [B2 geometry][b2-model], [Menagerie conversion][a1-go2], [Playground contact model][a1-feet].
- Each 20 ms control runs 10 Euler substeps, with 5 Newton iterations and 3 line searches. The level lasts 540 controls. At scale 4.3, the 4.3 m success threshold is 27% of the distance at maximum commanded speed. A thigh and shank of 0.35 m each plus the 32 mm foot radius give 0.732 m of leg length. The settled trunk height of 0.477 m is 65% of that length. The unchanged Go1 task uses its 0.10 m swing target, velocity box and absolute torque and power penalties. [Go1 task][a1-go1], [B2 dimensions][b2-model].

[b2-model]: https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/b2/b2.xml#L4-L167
[b2-motors]: https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/b2/b2.xml#L170-L236
[b2-urdf]: https://github.com/unitreerobotics/unitree_ros/blob/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/b2_description/urdf/b2_description.urdf#L1-L828
[b2-limits]: https://github.com/unitreerobotics/unitree_ros/blob/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/b2_description/urdf/b2_description.urdf#L136-L252
[b2-spec]: https://www.unitree.com/b2/
[b2-rl]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py#L122-L210
[b2-stand]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/b2/config/config.yaml#L15-L26
[b2-sdk]: https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/example/b2/b2_stand_example.cpp#L40-L71
[b2-deploy]: https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/include/FSM/State_RLBase.h#L12-L24
[b2-bridge]: https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/simulate/src/unitree_sdk2_bridge.h#L178-L187

## A2

`robot=a2` runs the Go1 joystick task on Unitree’s 40.071 kg A2. Fetch the model with `just fetch-a2`. The inputs, reward and command distribution follow Go1. Its ±0.5 rad action covers 50% of the hip range, 18% of the thigh range and 45% of the calf range. The 0.10 m swing target is measured at the foot centre. [Unitree model][a2-model], [Go1 task][a1-go1].

The position gains are 100, 100 and 150 Nm/rad for hip, thigh and calf. The corresponding actuator velocity gains of 4, 4 and 6 Nm·s/rad share the ±120, ±120 and ±180 Nm torque limits with position feedback. Passive damping is 0.2, 0.2 and 1 Nm·s/rad, joint friction loss is 1, 1 and 3 Nm, and each hinge has 0.03 kg·m² of armature. Go1 randomization varies the floor friction, link and trunk masses, trunk centre of mass, hinge armature and friction loss. [Unitree joint dynamics][a2-model], [Unitree position servos][a2-controller], [Go1 randomization][a1-dr]. Unitree’s MJLab trains these gains on the same bodies without the passive joint damping and friction loss retained here, using an action scale of 0.25 and a 5 ms physics step. [MJLab plant][a2-mjlab-plant], [action scale][a2-mjlab-action], [physics step][a2-mjlab-step].

The reference pose starts the trunk at 0.4 m with left hips at −0.1 rad, right hips at +0.1 rad, thighs at 0.9 rad and calves at −1.8 rad. Policy order follows the model’s joints (FL, RL, FR, RR); the source torque motors use FR, FL, RR, RL. The standing-height protocol averages controls 226–300 under zero action. The feet gradually slip on the benchmark floor, so the trunk continues to sink from about 0.325 m in this window toward 0.295 m. The fall rule uses this 0.325 m height. The 0.275 m thigh, 0.275 m calf and 32 mm foot radius give a 0.582 m leg, so the leg rule gives scale 3.4 and a 3.4 m threshold, 27% of top-speed travel in 420 controls. [Unitree initial state][a2-controller], [original joints and motors][a2-model].

The training model enables only the four 32 mm foot spheres. Each has three-dimensional contact and lower priority than the floor, which supplies the friction and contact parameters. The native `full_collision` variant also enables the source trunk and leg collision primitives. Each 20 ms control runs 10 Euler substeps of 2 ms with 6 Newton iterations and 12 line searches. Implicit damping is disabled so that each substep applies the clipped actuator feedback explicitly. [Unitree geometry][a2-model], [Menagerie conversion][a1-go2], [Playground foot contacts][a1-feet].

[a2-model]: https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/a2/a2.xml#L3-L166
[a2-controller]: https://github.com/unitreerobotics/unitree_rl_mjlab/blob/2d393b4a0b12fa03df4abe09fe63fa45c31675b3/src/assets/robots/unitree_a2/a2_constants.py#L29-L65
[a2-mjlab-plant]: https://github.com/unitreerobotics/unitree_rl_mjlab/blob/2d393b4a0b12fa03df4abe09fe63fa45c31675b3/src/assets/robots/unitree_a2/xmls/a2.xml#L6-L154
[a2-mjlab-action]: https://github.com/unitreerobotics/unitree_rl_mjlab/blob/2d393b4a0b12fa03df4abe09fe63fa45c31675b3/src/tasks/velocity/velocity_env_cfg.py#L199-L209
[a2-mjlab-step]: https://github.com/unitreerobotics/unitree_rl_mjlab/blob/2d393b4a0b12fa03df4abe09fe63fa45c31675b3/src/tasks/velocity/velocity_env_cfg.py#L475-L485
