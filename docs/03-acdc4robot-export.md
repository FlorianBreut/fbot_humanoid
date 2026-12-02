# ACDC4Robot export

[ACDC4Robot](https://github.com/bionicdl-sustech/ACDC4Robot) is a Fusion add-in from BionicDL (SUSTech) that exports the assembly as a robot description. The MJCF (MuJoCo XML) output of version 1.1.1 is used.

## Installation

1. Get the ACDC4Robot sources.
2. In Fusion: `Utilities > Add-Ins > Scripts and Add-Ins` (Shift+S).
3. On the `Add-Ins` tab, click the green plus and select the `ACDC4Robot` folder, the one containing `ACDC4Robot.manifest`.
4. Select the add-in and `Run`. The manifest enables run-on-startup.

## Export

1. Open [FBot_Mujoco_no_closed_chain_export_ready.f3d](../cad/fusion/FBot_Mujoco_no_closed_chain_export_ready.f3d).
2. Start the ACDC4Robot command, choose MJCF and an output folder.
3. The exporter runs a preflight on the whole assembly and stops before writing anything if it finds a problem. It names the offending object and the fix: joint attached to ground, hidden component, duplicate name, missing joint origin, unsupported joint type, surface body instead of solid. The Fusion document is corrected and the export rerun.
4. A successful export creates a folder named after the document, here `FBot_Mujoco_no_closed_chain-v10`.

Fusion works in millimetres and MuJoCo in metres. STL files stay in millimetres and every mesh asset carries `scale="0.001 0.001 0.001"`.

## Output

```
FBot_Mujoco_no_closed_chain-v10/
  FBot_Mujoco_no_closed_chain-v10.xml    MuJoCo model
  acdc4robot-export-report.json          preflight result and joint list
  meshes/                                one STL per link
```

Stored in [mujoco/acdc4robot_export](../mujoco/acdc4robot_export).

The XML contains:

- One body per component, nested as the joint tree with `Core_1` at the root.
- Per body: pose from Fusion, mass, centre of mass and full inertia tensor (`<inertial ... fullinertia=...>`). The model sets `inertiafromgeom="false"`, so the Fusion values are used.
- Hinge joints with axis, origin and, where defined in Fusion, a range.
- One visual mesh geom per body (`contype="0"`, group 2).
- `<compiler angle="radian" eulerseq="XYZ">` and `<option timestep="0.002" integrator="implicitfast">`.

The report lists type, parent and child of every joint, the preflight result, unit system, plug-in version and link count.

## What the export does not contain

CAD cannot know the following, so the exporter leaves it out. All of it is added by hand in the [MuJoCo model](04-mujoco-model.md):

| Missing | Consequence |
|---|---|
| Actuators | The robot cannot be driven |
| Joint damping, friction, armature | Depend on the real gearbox and motor |
| Collision geometry | Exported geoms are visual only; the robot falls through the floor |
| Contact exclusions | Neighbouring links collide with each other |
| Floor | No ground in the file |
| Free joint on the root | The root body is fixed to the world |
| Sites and equality constraints | The ankle loops stay open |
| Extra rod-end axes | Ball joints are written as a single hinge |

## First check in MuJoCo

The raw export can be loaded before any editing to check that it compiles and that the joints are where they should be:

```powershell
python -m mujoco.viewer --mjcf=mujoco/acdc4robot_export/FBot_Mujoco_no_closed_chain-v10.xml
```

The root is fixed, so the robot hangs in the air. The `Joint` panel moves each joint for comparison with Fusion.

![Imported model in MuJoCo](images/03-import-outcome.png)

Colours identify the links, which makes the grouping easy to verify:

![Moving assemblies in MuJoCo](images/03-moving-assemblies.png)

Typical faults: a joint moving the wrong link means parent and child are swapped in the Fusion joint; a joint turning the wrong way has a flipped axis; a limb in the wrong place has its joint origin off the actuator axis.

## Outputs

| File | Content |
|---|---|
| `mujoco/acdc4robot_export/*.xml` | Structural MuJoCo model, no actuators or collisions |
| `mujoco/acdc4robot_export/meshes/*.stl` | Link meshes in millimetres |
| `mujoco/acdc4robot_export/acdc4robot-export-report.json` | Preflight and export report |
