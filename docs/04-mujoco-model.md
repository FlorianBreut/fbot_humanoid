# MuJoCo model

[training/Fbot_training.xml](../training/Fbot_training.xml) is the ACDC4Robot export plus the elements CAD cannot provide. The export and the final model share the same bodies and masses; everything else in the training model is added on top of the export.

## Defaults: friction, joint losses, classes

```xml
<default>
  <geom condim="4" friction="1.0 0.01 0.001" />
  <joint type="hinge" damping="0.0" armature="0.00" frictionloss="0.2"
         range="-3.14159 3.14159" limited="true" />
  <default class="ball_dof"> ... </default>         <!-- extra axes of a rod-end bearing -->
  <default class="passive_linkage"> ... </default>  <!-- unpowered ankle linkage pivots -->
  <default class="ak80"> ... </default>             <!-- joint + actuator properties, AK80-64 -->
  <default class="ak45"> ... </default>             <!-- same, AK45-36 -->
</default>
```

- `condim="4"`: sliding friction in two directions plus torsional friction, so a foot resists twisting on the floor.
- `friction="1.0 0.01 0.001"`: sliding, torsional, rolling. MuJoCo takes the larger value of the two geoms in contact, so foot on floor uses 1.0.
- Joints default to a small dry friction and a ±π range; the classes override these.

Joints reference their class, for example `<joint name="rev_R_knee" class="ak80" ... />`. Axis, position and range come from the export.

## Actuators

Each of the 23 joints gets a `<position>` actuator, a PD controller: force = `kp * (ctrl - q) - kv * dq`, clipped to `forcerange`. `ctrl` is the target joint angle in rad. With `gear="1"` the force limit is the output torque in N·m.

| | AK80-64 (`ak80`) | AK45-36 (`ak45`) |
|---|---|---|
| `forcerange` (peak torque) | ±120 N·m | ±24 N·m |
| `kp` | 600 N·m/rad | 120 N·m/rad |
| `kv` | 20 N·m·s/rad | 4 N·m·s/rad |
| joint `armature`, `frictionloss`, `damping` | larger | smaller |

```xml
<default class="ak80">
  <joint armature="0.24" frictionloss="2.5" damping="0.4" />
  <position gear="1" kp="600" kv="20" forcerange="-120 120" ctrllimited="true" forcelimited="true" />
</default>
...
<position name="act_R_knee" class="ak80" joint="rev_R_knee" ctrlrange="-1.919862 0.0" />
```

Parameter sources:

- Force limits: peak torques from the manufacturer pages ([Hardware](00-hardware.md)).
- Armature: a geared actuator behaves as if the joint carried extra inertia (rotor inertia times gear ratio squared). It also conditions the solver.
- Friction loss and damping: nominal values for a planetary gearbox, to be refined with measurements on the real actuators.
- `ctrlrange` equals the joint range, so the policy cannot command an unreachable angle.
- On the robot the gains correspond to the position and damping gains of the motor driver ([Sim to real](07-sim-to-real.md)).

The actuators are tested in the viewer before training: `Control` panel, one slider per actuator.

```powershell
python -m mujoco.viewer --mjcf=training/Fbot_training.xml
```

| Control panel | Hip pitch driven by hand |
|---|---|
| ![Control sliders](images/03-actuator-position-control.png) | ![Hip pitch](images/03-hips-pitch-manual-control.png) |

Joint-space poses verify limits, axes and signs on both sides. The ranges of the two legs are mirrored.

| | |
|---|---|
| ![Pose 1](images/03-pose-example-1.png) | ![Pose 2](images/03-pose-example-2.png) |

![Posing the robot with the control sliders](images/03-controlling-pose.png)

## Collision geometry

The export has visual geoms only. Each body gets a second geom for collisions:

```xml
<geom name="Left_leg_4_1_geom" type="mesh" mesh="Left_leg_4_1" contype="0" conaffinity="0" group="2" rgba="..." />
<geom name="Left_leg_4_1_col"  type="mesh" mesh="Left_leg_4_1" contype="1" conaffinity="1" group="3" rgba="0.9 0.15 0.15 0.3" />
```

- Visual geom (`_geom`, group 2): `contype=0`, `conaffinity=0`, never collides.
- Collision geom (`_col`, group 3): same mesh, collision enabled, drawn translucent red. Group 3 is toggled in the viewer's `Group enable` panel.
- MuJoCo collides meshes through their convex hull, so a hollow or concave part behaves as a solid convex shape. Finer shapes need boxes, capsules or split convex pieces.
- The environment reads `F_L0_1_1_col` and `F_L0-v16_1_col` (left and right foot) for foot contact, and `floor`.

## Excluding parent-child contacts

Two bodies joined by a joint touch by design, so their contact is ignored. MuJoCo already filters parent-child contacts by default; the model also lists every pair explicitly:

```xml
<contact>
  <exclude body1="Core_1" body2="Left_arm_1_1" />
  <exclude body1="Left_arm_1_1" body2="Left_arm_2_1" />
  ...
</contact>
```

There is one exclusion per link of the body tree. `Core_1` against the world is deliberately not excluded, so the torso can still touch the floor in a fall.

Bodies further apart in the tree, and the two legs against each other, are not excluded.

## Closed-chain constraints: the ankle

Each ankle loop was cut between a rod and a foot-side block in Fusion. MuJoCo closes it with a site on each side of the cut and a `connect` equality constraint, which pins the two sites together like a ball joint:

```xml
<body name="E_AL_H_1" ...>
  <site name="site_E_AL_H" pos="0 0 0" size="0.001" />
  <joint name="rev_R_ankle_R_top_BJ"   class="passive_linkage" ... />   <!-- exported hinge -->
  <joint name="rev_R_ankle_R_top_BJ_2" class="ball_dof"        ... />   <!-- added -->
  <joint name="rev_R_ankle_R_top_BJ_3" class="ball_dof"        ... />   <!-- added -->
  ...
</body>
<body name="F_L1_1_1" ...>
  <site name="site_F_L1_1" pos="0 0 0.0055" size="0.001" />
  ...
</body>
...
<equality>
  <connect name="eq_1" site1="site_E_AL_H" site2="site_F_L1_1" />
  <connect name="eq_2" site1="site_F_L1"   site2="site_E_AL_L" />
  <connect name="eq_3" site1="site_F_L1_2" site2="site_E_AL_L_1" />
  <connect name="eq_4" site1="site_F_L1_3" site2="site_E_AL_H_1" />
</equality>
```

- Sites: named points on a body, massless and non-colliding, in the body's local frame. One per rod end and one per foot-side block, at the position of the deleted Fusion joint.
- `connect`: removes the three translational DoF between two sites. Four constraints close the four loops.
- Rod ends are spherical bearings, so each needs three rotational DoF. The export gives one hinge (`*_top_BJ`); two more hinges at the same point (`_BJ_2`, `_BJ_3`, class `ball_dof`, ±10°, very low friction) complete the ball joint. At the foot end the `connect` constraint is spherical by itself.

Result: four actuated joints (two per leg) drive a 2-DoF foot orientation through the rods, and the centre pivot (`ankle_C_pitch`, `ankle_C_roll`) is passive. MuJoCo constraints are soft, so a residual gap remains under load.

### Checking loop closure

The distance between the two sites of each constraint, at the reference pose and after holding it for 1 s:

```python
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_path("training/Fbot_training.xml"); d = mujoco.MjData(m)
for name, deg in (("rev_L_shoulder_roll", 100), ("rev_R_shoulder_roll", -100)):   # reference pose
    d.qpos[m.jnt_qposadr[m.joint(name).id]] = np.deg2rad(deg)
mujoco.mj_forward(m, d)
for i in range(m.nu):                                   # hold the pose with the PD actuators
    d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
gap = lambda: [1000 * np.linalg.norm(d.site_xpos[m.eq_obj1id[i]] - d.site_xpos[m.eq_obj2id[i]]) for i in range(m.neq)]
print("t=0 [mm]:", np.round(gap(), 1))
while d.time < 1.0: mujoco.mj_step(m, d)
print("t=1 s [mm]:", np.round(gap(), 1))
```

The site pairs do not coincide exactly at the reference pose. The solver pulls the linkage together in the first steps and a small residual gap remains.

## Ground, free joint and initial pose

```xml
<geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.82" material="grid_mat" contype="1" conaffinity="1" />
...
<body name="Core_1" pos="0 0 0">
  <freejoint name="root" />
```

- The floor is an infinite plane placed at the standing height of the core, below its start position.
- The free joint gives the root six floating DoF; its qpos is position (3) and quaternion (4).
- The initial pose is the Fusion zero pose with both shoulders rolled to raise the arms into a T-pose. The environment sets it at reset ([Gymnasium environment](05-training-environment.md)).

## Inertia and mass

The `<inertial>` blocks come from Fusion's physical properties and are used as exported (`inertiafromgeom="false"`). Reflected motor inertia enters through `armature`. The body masses are those of the CAD parts, so the battery and electronics of the 35 kg target are not included. They belong in the `Core_1` inertial once final.

## Simulation settings

```xml
<option timestep="0.002" integrator="implicitfast" />
```

Physics runs at 500 Hz and the implicit-fast integrator keeps the stiff PD gains stable. The policy acts every 10 physics steps (50 Hz).

## Modelling limits

- The actuators have no speed limit: full torque is available at any speed, whereas the real actuators have a finite no-load speed.
- Friction, damping and rotor inertia are nominal values, not identified on the hardware.
- Collisions use a simplified shape of each link: the mesh is wrapped in its convex hull, as if shrink-wrapped, so hollow or concave parts behave as solid.
- The ankle linkage is held together by a spring-like constraint, not by a truly rigid joint, so the rod ends can drift slightly apart under load.
- Battery and electronics mass is not included.
- The policy observation includes the passive ankle joints, which have no sensors on the real robot.

## Outputs

| File | Content |
|---|---|
| [training/Fbot_training.xml](../training/Fbot_training.xml) | Classes, actuators, collisions, exclusions, sites, constraints, floor |
| [training/meshes/](../training/meshes) | Meshes loaded by the XML (relative path `meshes/`) |
