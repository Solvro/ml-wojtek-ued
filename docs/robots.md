# Robots

The benchmark's five MuJoCo Playground quadrupeds (open serial chains) next
to Wojtek (closed-chain legs, [environment.md](environment.md)). Select with
`robot=<name>` in every entry point with a `robot` group, `ROBOT=<name>` in
`slurm/`; sizes and the robot list: [overview.md](overview.md#robots).

| `robot=` | class | model | `SCALE` | standing trunk (m) | DR |
|---|---|---|---|---|---|
| `go1` | `Go1Terrain` | Playground `go1_mjx_feetonly.xml` | 2.5 | 0.258 | Playground `go1/randomize.py` |
| `barkour` | `BarkourTerrain` | menagerie `google_barkour_vb/barkour_vb_mjx.xml` | 2.5 | 0.253 | none (Playground has none) |
| `spot` | `SpotTerrain` | Playground `spot_mjx_feetonly.xml` | 4.3 | 0.433 | none (Playground has none) |
| `go2` | `Go2Terrain` | menagerie `unitree_go2/go2_mjx.xml`, rewritten feet-only | 2.7 | 0.270 | Go1's `randomize.py` |
| `lite3` | `Lite3Terrain` | Deep Robotics Lite3 MJCF, rewritten feet-only | 3.4 | 0.338 | Go1's `randomize.py` |

Shared (`robots/terrain.py` `TerrainRobot`, a mixin over the Playground env;
a robot file keeps its constants, scene and what differs):

- Playground's own reward and obs, each robot's own PD gains (table
  below), feet-only collisions, blind actor.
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
  | Go1, Go2, Lite3 | 0-1.5 | +-0.8 | +-1.2 | `go1/joystick.py` `command_config.a` |
  | Barkour | 0-1.5 | +-0.8 | +-0.7 | `barkour/joystick.py` `lin_vel_x/y`, `ang_vel_yaw` |
  | Spot | 0-1.0 | +-0.8 | +-1.0 | `spot/joystick.py` `command_config` |

- Eval commands (`make_env(..., eval_travel=)`, used by brax_ued's eval,
  eval_brax and eval_sim2sim): vx only from `EVAL_SPEED_MARGIN` (1.2) x
  threshold / episode time up to the max, so every eval command can reach
  the success threshold (below) in the robot's level: Go1, Barkour 0.5-1.5,
  Go2 0.54-1.5, Lite3 0.486-1.5, Spot 0.33-1.0 m/s at the benchmark's `min_travel=1.0`,
  `level_steps=300`.
  Training draws the full forward slice, so train success tops out below 1.
- Success threshold: `robots.scale.min_travel(cfg.robot, cfg.min_travel)`
  = `min_travel` x the robot's size, the one source for training success,
  the ACCEL / SFL / PLR scores, eval, sim2sim, `domination` and `paper`
  (both rebuild success from raw travel) and the export README.
- Level length: `robots.scale.level_steps(cfg.robot, cfg.level_steps)` =
  `level_steps` x the robot's `EPISODE_SCALE` control steps, the one source
  for training (unrolls per iteration, env-step count), eval, sim2sim and
  the export README; `level_steps` is in Wojtek's steps. `EPISODE_SCALE` is
  1 except Lite3's 1.4 (420 steps, 8.4 s) and Spot's 2.6 (780 steps, 15.6 s): Wojtek's top vx per unit size
  (0.6 m/s / 0.1 m) over Spot's (1.0 m/s / 0.43 m), rounded to 0.1, so the
  4.3 m threshold is the same share of the distance at top speed as for
  Wojtek, Go1 and Barkour. `robot.scale` does not change it.

  | robot | threshold (m) | steps | / distance at eval vx floor | / distance at vx max |
  |---|---|---|---|---|
  | Wojtek | 1.0 | 300 | 0.83 | 0.28 |
  | Go1 | 2.5 | 300 | 0.83 | 0.28 |
  | Go2 | 2.7 | 300 | 0.83 | 0.30 |
  | Lite3 | 3.4 | 420 | 0.83 | 0.27 |
  | Barkour | 2.5 | 300 | 0.83 | 0.28 |
  | Spot | 4.3 | 780 | 0.83 | 0.28 |

  Spot redraws its command every 200 steps (Barkour 500, Go1 / Go2 / Lite3 every
  5 s on average); with turning, perfect tracking of eval commands reaches
  the threshold in 62 % of Spot's levels, 70 % of Go1's and Go2's, 95 %
  of Barkour's.
- `forward_vel` (train and eval logs) is measured along the commands' x
  axis: `FunctionalEnv.forward_velocity`, for these robots the
  `local_linvel` velocimeter the reward tracks (`command_frame_velocity`).
  Barkour's velocimeter site `imu_frame` faces the torso's -x, so the root
  body frame would log its forward walking as negative.
- Wojtek's fall rule at the robot's size: trunk below 0.6 x `STANDING_HEIGHT`
  above the terrain under it (`terrain_height`, read off `hfield_data`), or
  gravity z > -0.4 in the trunk frame.
- The critic gets a clean 5x5 height scan (Wojtek's grid x `SCALE`) appended
  to `privileged_state`.
- `SCALE` = standing trunk height / Wojtek's 0.10 m, rounded to 0.1;
  `robot.scale` overrides it (below). The
  trunk height is measured: the settled `qpos[2]` over flat ground under zero
  action (the PD pose), which sags below the kinematic height.
  `tests/robots/test_terrain_robots.py` re-measures it per robot. `SCALE`
  scales the arena (`hfield_config`, `reach` included), level lengths and
  `min_travel`; slopes do not scale.
- Lite3 loads the assets from `just fetch-lite3`. Go1, Go2, Barkour and Spot
  need `mujoco_menagerie` under Playground's `external_deps` (meshes);
  `ensure_menagerie_exists()` clones it at the pinned commit
  ([setup.md](setup.md#build-generated-assets)); on a cluster whose login node cannot
  import mujoco, clone it on a compute node or by hand.
- `eval_sim2sim`'s `full_collision` variant exists for Go1, Spot and Lite3
  (`FULL_COLLISION`); Barkour and Go2 refuse this variant.

## Overrides: gains and scale

`RobotConfig` (`config/schema.py`) has four fields that default to `null`
(= the robot's own value), so `conf/robot/<name>.yaml` sets only `name`; a
number replaces the robot's own value (`robot.kp=50 robot.scale=2.0`). `kp`
must be > 0, `kd` and `damping` >= 0:

| field | sets | Go1 | Go2 | Barkour | Spot | Lite3 |
|---|---|---|---|---|---|---|
| `kp` | actuator position gain (`gainprm[0]`, `biasprm[1] = -kp`) | 35 | 100 | 50 | 300 | 100 |
| `kd` | actuator velocity gain kv (`biasprm[2] = -kd`) | 0 | 0.707 | 0.5 | 20 | 2.5 |
| `damping` | passive damping of the 12 leg joints (`dof_damping[6:]`; Playground's `Kd` for Go1 / Spot) | 0.5 | 2.828 | 0.024 | 1 | 0 |
| `scale` | size relative to Wojtek (`SCALE`) | 2.5 | 2.7 | 2.5 | 4.3 | 3.4 |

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
  `level_steps` (resolved);
  `robots/record.py`). eval and sim2sim rebuild it from their own config
  and refuse a mismatch, naming the fields; without the file they warn and
  run.

## Per robot

- **Go1**: Playground `Go1JoystickRoughTerrain`, spawning 0.35 m above the
  tile.
- **Barkour vB**: Playground `barkour.Joystick` (18 dof, 12 joints
  clipped to its limits, perturbation kicks always on). Its env builds from a
  fixed menagerie scene and returns one obs vector (a 15-step history, 465
  values), so `BarkourTerrain` builds the arena scene itself, adds the foot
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
  Their original torque control ranges become force limits (±30 Nm) and
  each joint's angle limits become position target limits. Only the four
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
- **Pose and targets.** Spawn z is 0.375 m. Each leg starts at
  (0, −0.65, 1.30) rad. A unit policy action offsets its joints by
  (0.125, 0.25, 0.25) rad. The benchmark uses the Go1 command box above,
  including its ±1.2 rad/s yaw range. Deep Robotics' rough-terrain config
  uses ±0.8 rad/s yaw. [Isaac spawn and pose][asset],
  [action scales][actions], [native command box][commands], [runner][runner].
- **Gains.** The benchmark uses the manufacturer's stand-up gains, kp 100
  Nm/rad and kv 2.5 Nm·s/rad, so zero action holds the pose used to measure
  scale. The actuator supplies all damping and the MJCF supplies zero
  passive joint damping. The manufacturer's RL gains are accessible with
  `robot.kp=30 robot.kd=1`. Its MuJoCo simulator receives the commanded
  gains and joint targets from its C++ runner and uses its bundled
  `Lite3_stair.xml` model. Isaac's actuator effort limits are 24 Nm
  (hips) and 36 Nm (knees). This benchmark keeps the MJCF motor limits.
  [Stand-up constants][stand], [stand-up state][standuse],
  [RL gains and effort limits][asset], [ONNX runner][runner], [simulator PD][sim].
- **Zero-action comparison.** On flat ground at the RL home pose, inverse
  dynamics with minimum-norm vertical foot loads (26.4–32.1 N) requires
  1.81–2.35 Nm at HipX, 0.38–0.51 Nm at HipY and 3.22–3.94 Nm at the
  knees (absolute values). With kp 30 these knee moments imply 0.107–0.131
  rad of deflection. In native MuJoCo from the unperturbed spawn on the
  robot-scaled flat test arena, the body sinks and pitches back. At 1.70 s
  its trunk crosses the fall-height threshold, 0.223 m behind spawn with
  0.66 rad of backward pitch. Peak torque up to the fall is 26.8 Nm.
  At 100/2.5, MJX settles at 0.338 m. The shared
  rounding rule gives scale 3.4. The duration multiplier is
  `round(0.6 × 3.4 / 1.5, 1) = 1.4`, preserving the threshold's share
  of maximum travel over 420 steps.
- **Timing and observations.** The benchmark and Isaac policy run at 50 Hz.
  Lite3 uses 15 `implicitfast` substeps of 1/750 s (1⅓ ms) per policy
  action. The vendor simulator uses 1 ms. Contact solver iterations (1)
  and line-search iterations (5) follow Playground's Go1 feet-only XML. The deployment
  runner requests inference every 12 incoming state updates (nominally
  12 ms for 1 ms updates). It assembles 45 inputs, scales gyro by 0.25
  and joint velocity by 0.05, and places commands before joint positions.
  The benchmark export defines its 48 inputs, including estimated body
  linear velocity, scaling, and its 20 ms period. [Isaac policy period][rate],
  [simulator clock][clock], [runner decimation][decimation],
  [runner scheduling][schedule], [runner observations][obs],
  [export contract](export.md#robots).
- **Timestep comparison.** On the flat tiled arena, four matched reset seeds
  ran a full 420-step level at each setting. The 1 ms Euler reference
  completed all four zero, smooth and uniform-random action sequences.
  At 2 ms, explicit actuator damping tipped all four standing robots.
  Passive damping and `implicitfast` both held the standing pose, but
  two and three random rollouts fell, respectively. At 4 ms all random
  rollouts fell with either method. Even with zero action, the 4 ms
  `implicitfast` robot travelled 2.58–3.56 m from its initial position.
  MJX 3.10.0 Euler integrates passive damping implicitly. Its
  `implicitfast` integrator also includes the actuator velocity derivative.
  Moving the velocity term into the joints adds an uncapped
  `−2.5 × joint velocity` Nm to the clipped motor torque. At 2 rad/s,
  typical of the upper end of the smooth sequence, that is another 5 Nm
  when both terms brake in the same direction. At 2 ms, actuator plus
  passive torque exceeded 30 Nm in 2.45% of random joint-substep samples
  and peaked at 441 Nm. The benchmark keeps damping inside the motor limit.
  Across 16 seeds the selected 1⅓ ms setting and the 1 ms reference both
  finished every standing and smooth rollout upright. On the smooth sequence
  their paired RMS differences were 5.8 mm in trunk height and 0.040 rad
  over the 12 joints. Random actions caused 2/16 falls at 1⅓ ms, 3/16 at
  the reference, 5/16 at the next coarser `implicitfast` step (20/14 ms)
  and 15/16 at 2 ms. Different fall outcomes raised the full-level random
  RMS height difference at 1⅓ ms to 186 mm. Up to the first fall of either
  paired run the differences were 10.7 mm and 0.057 rad. For comparison,
  adding 0.000001 rad to one initial hip angle at 1 ms gave 174 mm over
  the full random level and 10.1 mm before either run fell.
- **Joint armature.** The vendor MJCF and Isaac model use zero. Deep
  Robotics' Lite3 VMC dynamics code overwrites its initial rotor tensor
  with the identity before scaling it by 10⁻⁶ kg·m². Its hip/knee
  ratios of 12/18 give joint armatures of
  0.000144/0.000324 kg·m². The published J60 specifications do not
  identify a measured rotor inertia for either joint. [MJCF][model],
  [Isaac actuator groups][asset], [VMC rotor and gearing][vmc], [J60 specifications][j60].
  With the VMC values and 2 ms `implicitfast`, all 16 flat-terrain
  standing trials settled, but 13/16 random trials fell versus 1/16 at
  the same armature and 1 ms Euler. With uniform armatures of 0.005
  and 0.01 kg·m², 15/16 and 16/16 standing trials settled at 2 ms
  under actuator-damped Euler, but 8/16 and 7/16 random trials fell.
  Both 1 ms references had 2/16 random falls. At 4 ms with the same
  integrator and damping, neither model settled on any seed. At 1 ms the
  added armature shifted the 30/1 native tip-over from 1.623 s to
  1.743 s and 1.822 s, respectively. At 600 Hz, 0.005 kg·m² with actuator
  damping and Euler ran 1.24× as fast as the default on an Apple M1.
  All standing and smooth trials stayed upright, with 5/16 random falls.
  This tradeoff uses a borrowed inertia.
- **Venture trim.** The compiled MJCF totals 11.9376 kg with no added
  payload. Deep Robotics lists the second trim (Venture/Discovery) at
  approximately 12.2 kg with battery, 4.5 kg continuous payload, one
  wide-angle camera and two ultrasonic sensors. The generic Lite3 MJCF
  includes depth-camera and lidar frames. The benchmark actor uses
  proprioception and estimated velocity. The published assets do not
  establish the team's as-equipped mass distribution, payload or sensor
  calibration. [Lite3 trim comparison][venture], [manufacturer specifications][spec],
  [MJCF bodies and sensor frames][model].

[vmc]: https://github.com/DeepRoboticsLab/Lite3_VMC/blob/724aa54dee0cc374bd5417c86d649fb08d4d309a/src/quadruped/src/robots/qr_robot_lite3.cpp#L190-L238
[j60]: https://www.deeprobotics.cn/en/products/detail/8.html
[model]: https://github.com/DeepRoboticsLab/deep_robotics_model/blob/d87167d022441480821c5b952781b51ff7521b4c/Lite3/mjcf/Lite3.xml#L45-L172
[urdf]: https://github.com/DeepRoboticsLab/deep_robotics_model/blob/d87167d022441480821c5b952781b51ff7521b4c/Lite3/urdf/Lite3.urdf#L78-L448
[asset]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/assets/deeprobotics.py#L31-L63
[order]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/quadruped/deeprobotics_lite3/rough_env_cfg.py#L22-L27
[actions]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/quadruped/deeprobotics_lite3/rough_env_cfg.py#L70-L74
[commands]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/quadruped/deeprobotics_lite3/rough_env_cfg.py#L213-L215
[rate]: https://github.com/DeepRoboticsLab/rl_training/blob/704ebfaa9312873f726906ec8b1cd960879a5a6d/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L927-L931
[stand]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/state_machine/parameters/lite3_control_parameters.cpp#L10-L13
[standuse]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/state_machine/standup_state.hpp#L79-L89
[runner]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/run_policy/lite3_test_policy_runner_onnx.cpp#L62-L101
[clock]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/interface/robot/simulation/mujoco_simulation.py#L16-L25
[decimation]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/run_policy/lite3_test_policy_runner_onnx.cpp#L127
[schedule]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/state_machine/rl_control_state_onnx.hpp#L66-L76
[obs]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/run_policy/lite3_test_policy_runner_onnx.cpp#L148-L165
[sim]: https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/interface/robot/simulation/mujoco_simulation.py#L164-L195
[venture]: https://www.deeprobotics.cn/en/index/lite3.html
[spec]: https://www.deeprobotics.cn/en/products/detail/7.html
