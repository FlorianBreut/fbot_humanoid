# FBot humanoid

FBot is a 1.1 m, 23-actuator humanoid robot. This repository covers the full path from mechanical design to a locomotion policy: the Fusion CAD, the MuJoCo model exported with ACDC4Robot and completed by hand, the Gymnasium environment, the PPO training code with checkpoints, and the plan for deploying the policy on the robot (ROS2 on a D-Robotics RDK X5, STM32H7 real-time hub, CAN actuators).

![FBot in Fusion](docs/images/01-overview-front.png)

[![Trained walking policy in MuJoCo](docs/videos/walking-outcome.jpg)](docs/videos/walking-outcome.mp4)

## Specifications

| | |
|---|---|
| Height | 1.1 m |
| Mass | 35 kg target, battery included  |
| Actuators | 23 CubeMars QDD actuators: 13 AK80-64 KV80, 10 AK45-36 V3.0 KV80 |
| Battery | 24 V, 37.2 Ah |
| Network | CAN to all actuators |
| High-level controller | D-Robotics RDK X5, Linux RT, ROS2 |
| Real-time hub | STM32H7 |
| Sensing | IMU, stereo vision, actuator encoders |

DoF: neck 2, core yaw 1, arms 2 x 4, legs 2 x 6 (hip roll/pitch/yaw, knee, two ankle actuators driving a parallel linkage). Actuator data is in [Hardware and architecture](docs/00-hardware.md).

![Actuator locations and DoF](docs/images/01-actuators-and-dof.png)

## Documentation

The documents follow the development pipeline. Each one lists the artefacts it produces.

| Stage | Document | Output |
|---|---|---|
| Hardware | [Hardware and architecture](docs/00-hardware.md) | Robot overview, system architecture, actuator specs |
| CAD | [CAD design in Fusion](docs/01-cad-design-in-fusion.md) | Part designs, STL files |
| CAD | [Preparing the Fusion model for export](docs/02-prepare-fusion-for-export.md) | Assembly with joint tree and no closed loops |
| Export | [ACDC4Robot export](docs/03-acdc4robot-export.md) | MJCF, meshes, export report |
| Simulation | [MuJoCo model](docs/04-mujoco-model.md) | `Fbot_training.xml`: actuators, collisions, closed-chain constraints, floor |
| Simulation | [Gymnasium environment](docs/05-training-environment.md) | `fbot_env.py`: observations, actions, rewards, termination |
| Learning | [Training and evaluation with PPO](docs/06-training-ppo.md) | Checkpoints, normaliser statistics, evaluation |
| Deployment | [Sim to real](docs/07-sim-to-real.md) | Exported policy, ROS2 / STM32 integration plan |
| Reference | [Artefacts](docs/artefacts.md) | Every file and format, per stage |

## Repository layout

```
cad/
  fusion/              Fusion documents (.f3d): part design, export-ready assembly
  stl/                 STL of each designed part
mujoco/
  acdc4robot_export/   raw ACDC4Robot output: MJCF, meshes, report
training/
  Fbot_training.xml    completed MuJoCo model used for training
  meshes/              link meshes referenced by the model
  fbot_env.py          Gymnasium environment
  fbot_train_walk.py   PPO training
  fbot_callbacks.py    TensorBoard logging, command curriculum
  fbot_training_watch.py   replay a checkpoint in the MuJoCo viewer
  checkpoints/         policy and normaliser statistics, saved every 1M steps
docs/                  documentation, images, videos
```

## Replaying a trained policy

Python 3.10 or newer:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install mujoco==3.13.0 gymnasium==1.3.0 "stable-baselines3[extra]==2.9.0" tensorboard
cd training
python -m fbot_training_watch --checkpoint checkpoints/fbot_ppo_6700000_steps.zip --vx 0 --vy -0.5
```

The MuJoCo viewer opens and the policy walks forward (forward is -y in the robot frame). Without `--vx`/`--vy` the random command schedule of training is used.

Training from scratch:

```powershell
cd training
python fbot_train_walk.py --xml Fbot_training.xml --timesteps 10_000_000 --p_sideways 0.1
tensorboard --logdir logs
```

The command curriculum needs a non-zero `--p_sideways`, see [Training and evaluation](docs/06-training-ppo.md#command-curriculum).

## Status

- Simulation: the policy stands and walks forward at moderate speed. Faster commands end in a fall.
- The training environment has no domain randomisation, actuator latency or sensor noise.
- The observation contains quantities the robot cannot measure directly (world-frame base velocity and base height). Options are in [Sim to real](docs/07-sim-to-real.md).
- Not yet tested on hardware.

## References

- [ACDC4Robot](https://github.com/bionicdl-sustech/ACDC4Robot), Fusion add-in by BionicDL, SUSTech.
- [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org), [Stable-Baselines3](https://stable-baselines3.readthedocs.io).
- CubeMars [AK80-64 KV80](https://www.cubemars.com/product/ak80-64-kv80-robotic-actuator.html) and [AK45-36 V3.0 KV80](https://www.cubemars.com/product/ak45-36-v3-0-kv80-robotic-actuator.html).
