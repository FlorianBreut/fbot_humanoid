# Artefacts

What each stage of the pipeline consumes and produces. Paths are relative to the repository root.

| Stage | Tool | Input | Output | Format | Location |
|---|---|---|---|---|---|
| Part design | Fusion | Layout, actuator dimensions | Design document, STL per part | `.f3d`, binary `.stl` (mm) | `cad/fusion/FBot_Joints_parts_design.f3d`, `cad/stl/` |
| Export preparation | Fusion | Design document | Assembly with grouped components, joint tree, loops cut | `.f3d` | `cad/fusion/FBot_Mujoco_no_closed_chain_export_ready.f3d` |
| Export | ACDC4Robot 1.1.1 | Export-ready assembly | Structural model, link meshes, report | MJCF `.xml`, `.stl`, `.json` | `mujoco/acdc4robot_export/` |
| Model completion | Text editor, MuJoCo viewer | Exported XML | Training model | MJCF `.xml` | `training/Fbot_training.xml`, `training/meshes/` |
| Environment | Python, Gymnasium | Training model | Environment class | `.py` | `training/fbot_env.py` |
| Training | Stable-Baselines3 PPO | Environment | Checkpoints, normaliser statistics, logs | `.zip`, `.pkl`, TensorBoard events | `training/checkpoints/` (logs not stored) |
| Evaluation, replay | Python, MuJoCo viewer | Checkpoint | Survival and tracking figures, viewer replay | table, window | [Training and evaluation](06-training-ppo.md#evaluation) |
| Policy export | Python | Checkpoint and normaliser | Actor with folded normaliser | `.npz`, `.onnx` | [Sim to real](07-sim-to-real.md#export) |
| Deployment | ROS2, STM32 firmware | Exported actor, joint table | Running robot | | not built yet |

## Fusion files

| File | Content |
|---|---|
| `FBot_Joints_parts_design.f3d` | All parts and the linked actuator components |
| `FBot_Mujoco_no_closed_chain_export_ready.f3d` | Grouped components, joint tree, ankle loops cut |


## STL files

`cad/stl/` holds one STL per designed part, plus the two actuator models. They are exports of the individual design parts, in millimetres. The link meshes in `training/meshes/` are different: they are the grouped links, with several parts fused per link.

## MuJoCo model

| File | Content |
|---|---|
| `mujoco/acdc4robot_export/FBot_Mujoco_no_closed_chain-v10.xml` | Raw exporter output: bodies, inertials, hinge joints, visual meshes |
| `mujoco/acdc4robot_export/acdc4robot-export-report.json` | Joint list, parent and child per joint, preflight result |
| `training/Fbot_training.xml` | Export plus default classes, free joint, floor, collision geoms, exclusions, extra rod-end axes, sites, `connect` constraints, 23 position actuators |

## Policy files

| File | Format | Content | Needed to run |
|---|---|---|---|
| `fbot_ppo_<N>_steps.zip` | Stable-Baselines3 zip (JSON + PyTorch `state_dict`s) | Actor, critic, optimiser, hyperparameters | Stable-Baselines3, PyTorch |
| `fbot_ppo_vecnormalize_<N>_steps.pkl` | Pickle of `VecNormalize` | Observation mean and variance, clip value | Stable-Baselines3 (to unpickle) |
| `fbot_policy.npz` | NumPy archive | Actor weights, folded normaliser | NumPy |
| `fbot_policy.onnx` | ONNX | Same actor as a graph | An ONNX runtime |

Replay: `python -m fbot_training_watch --checkpoint <zip>` (the `.pkl` must sit next to it). Embedding: [Sim to real](07-sim-to-real.md).

## Media

| Location | Content |
|---|---|
| `docs/images/01-*` | Fusion renders: overview, close-ups, actuators and DoF |
| `docs/images/02-*` | Fusion preparation: grouping, joint tree, ankle linkage |
| `docs/images/03-*` | MuJoCo import and manual joint control |
| `docs/videos/` | Shortened recordings of training and of trained policies (H.264 MP4 with poster image) |
