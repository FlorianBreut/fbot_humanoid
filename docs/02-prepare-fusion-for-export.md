# Preparing the Fusion model for export

The design assembly is a valid CAD model but not yet a robot description. ACDC4Robot builds a tree of rigid bodies connected by joints, which is also what MuJoCo expects. The export-ready document is [FBot_Mujoco_no_closed_chain_export_ready.f3d](../cad/fusion/FBot_Mujoco_no_closed_chain_export_ready.f3d), derived from the design document.

Exporter requirements (from the add-in's MJCF guide):

- Flat assembly: no sub-assemblies inside components.
- Every visible link contains at least one solid body.
- Unique names for every occurrence and joint.
- All links form one tree, connected by rigid, revolute or slider joints. Cylindrical, pin-slot, planar and ball joints are rejected.
- Every joint connects two component occurrences. A joint to the Fusion root or ground is rejected.
- Every moving joint has a valid joint origin, since MuJoCo needs the axis location.

## Grouping parts that move together

A limb link in the design is built from several components (structure, actuator housing for the next joint, brackets). Parts that never move relative to each other must be one link. Each rigid group is moved into one new component, and the exporter then writes one MuJoCo body per component with the combined mass, centre of mass and inertia.

| Before: loose design components | After: grouped components |
|---|---|
| ![Loose components](images/01-part-design.png) | ![Grouped components](images/02-part-grouping-conversion.png) |

The grouped assembly looks like this:

| Group | Components |
|---|---|
| Torso and head | `Core`, `Neck_pitch`, `Head` |
| Hips | `Hips` |
| Arms | `Left_arm_1` to `Left_arm_4`, `Right_arm_1` to `Right_arm_4` |
| Legs | `Left_leg_1` to `Left_leg_4`, `Right_leg_1` to `Right_leg_4` |
| Each ankle | `F_L2` (centre pivot), `F_L0` (foot), two `F_L1` (foot-side rod-end blocks), `E_AH_H`, `E_AH_L` (actuator arms), `E_AL_H`, `E_AL_L` (rods) |

![Close-up of the grouping](images/02-part-grouping-closeup.png)

The exporter keeps the occurrence suffix (`:1`, `:2`) in link and mesh names, so repeated components do not overwrite each other. Components are renamed before joints are created, so joint and body names stay readable.

## Joint tree

Joints define the tree, so they are created from the central body outwards: each new joint connects a link already in the tree (parent) to a new one (child).

1. Root. `Core` is the root and carries the free joint in MuJoCo. It is not grounded in Fusion and has no joint to the origin, because the exporter rejects joints to root or ground. A fixed base would go into a component of its own.
2. Joint creation. `Assemble > Joint`, type Revolute. In the exported tree, occurrence one is the child and occurrence two the parent.
3. Origin and axis. The joint origin is placed on the actuator axis, centred on the output face. The axis arrow defines the sign convention of the joint in MuJoCo.
4. Limits. The exporter copies them when both minimum and maximum are enabled.
5. Naming. `rev_<side>_<joint>` for actuated joints (`rev_L_shoulder_pitch`, `rev_R_knee`, `rev_neck_yaw`). Passive joints carry a suffix: `_bot` for the foot-side pivots, `_top_BJ` for the rod-end pivots.

![Joint tree in the Fusion browser](images/02-joint-definition-overview.png)

Joint limits follow the mechanical range of each joint. The right and left legs have mirrored ranges, for example for the knee. The neck and the ankle actuators have no limit in the export; the actuator control range restricts them later.

The resulting chains: `Core > Left_arm_1 > ... > Left_arm_4`, `Core > Neck_pitch > Head`, and `Core > Hips > {Right_leg_1 ... Right_leg_4, Left_leg_1 ... Left_leg_4}`, with the hips attached to the core through `rev_core_yaw`.

## Breaking the closed loops

Each ankle has closed kinematic loops: shin, actuator arm, rod and foot. A body tree, in Fusion's export or in MuJoCo's body hierarchy, cannot contain a loop, since every body has exactly one parent.

![Ankle linkage in Fusion](images/02-ankle-mechanism-closeup.png)

Each loop is cut at one joint, the tree is exported, and the loop is closed again in MuJoCo with an equality constraint (see [MuJoCo model](04-mujoco-model.md#closed-chain-constraints-the-ankle)):

1. Cut point: the joint between each rod and its foot-side block. The rod stays attached to its actuator arm. The foot-side block (`F_L1`) stays attached to the foot. The two are no longer joined.
2. The Fusion joint at the cut is deleted, and its position is noted. In MuJoCo one site is placed on the rod end and one on the block at that position, and the sites are joined by a constraint. The exporter writes neither sites nor constraints.
3. After the cut, every body has one parent and arm, rod, foot and block form open chains.

![Ankle with the loops opened](images/02-break-closed-loops.png)

Four loops are cut, two per leg, which gives the four `connect` constraints of the MuJoCo model.

Two further points on the ankle:

- A rod-end bearing is a ball joint, which the exporter rejects. Each one is modelled as a single revolute joint in Fusion (`*_top_BJ`). Two extra hinge joints are added at the same point in MuJoCo to restore three rotational DoF.
- The centre of the ankle is a passive two-axis pivot (`F_L2` pitch, then `F_L0` roll). The two rods drive it differentially: equal rod motion pitches the foot, opposite motion rolls it.

## Checks before export

- Every joint moves correctly with `Assemble > Drive Joints`.
- No hidden components; the exporter fails on hidden or dangling endpoints.
- External references are frozen (link broken or version pinned) so the export is reproducible.
- Joint count: the export report lists the actuated joints plus the passive ankle pivots (centre pitch and roll, foot-side and rod-end pivots of each leg). The full list is in [the report](../mujoco/acdc4robot_export/acdc4robot-export-report.json).

## Outputs

| File | Content |
|---|---|
| [cad/fusion/FBot_Mujoco_no_closed_chain_export_ready.f3d](../cad/fusion/FBot_Mujoco_no_closed_chain_export_ready.f3d) | Grouped components, joint tree, ankle loops cut |
