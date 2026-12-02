# Sim to real

This page describes the deployment target (ROS2 on the RDK X5, two STM32H7 real-time hubs, CAN actuators), how the trained policy is taken out of Stable-Baselines3, and the differences between simulation and hardware. The policy has not yet been run on the robot.

## The policy

The deployable object is a feed-forward network mapping 99 inputs to 23 outputs at 50 Hz:

```
obs (99) -> normalise -> Linear 99x256 -> tanh -> Linear 256x256 -> tanh -> Linear 256x23 -> clip [-1, 1] -> action (23)
```

- The network is small. One forward pass is negligible for the RDK X5 CPU at 50 Hz, and within reach of the STM32H7.
- The observation normaliser (mean and variance in the `.pkl`) is part of the policy.
- Only the actor is needed. The critic, optimiser state and action noise are training-only.

## Export

The checkpoint (`.zip`) and its normaliser (`.pkl`) are read with Stable-Baselines3, and the actor is written to a plain NumPy archive:

```python
import pickle, numpy as np, torch
from stable_baselines3 import PPO

zip_path = "training/checkpoints/fbot_ppo_6700000_steps.zip"
pkl_path = "training/checkpoints/fbot_ppo_vecnormalize_6700000_steps.pkl"
model = PPO.load(zip_path, device="cpu")
vn = pickle.load(open(pkl_path, "rb"))                       # VecNormalize object

p = model.policy
lin = [m for m in p.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [p.action_net]
w = {"obs_mean": vn.obs_rms.mean.astype(np.float32), "obs_var": vn.obs_rms.var.astype(np.float32),
     "obs_eps": np.float32(vn.epsilon), "obs_clip": np.float32(vn.clip_obs)}
for i, l in enumerate(lin):
    w[f"W{i}"] = l.weight.detach().numpy().astype(np.float32)   # (out, in)
    w[f"b{i}"] = l.bias.detach().numpy().astype(np.float32)
np.savez("fbot_policy.npz", **w)

def policy(obs):                                              # float32 (99,) -> float32 (23,)
    x = np.clip((obs - w["obs_mean"]) / np.sqrt(w["obs_var"] + w["obs_eps"]), -w["obs_clip"], w["obs_clip"])
    x = np.tanh(w["W0"] @ x + w["b0"])
    x = np.tanh(w["W1"] @ x + w["b1"])
    return np.clip(w["W2"] @ x + w["b2"], -1.0, 1.0)
```

Check against Stable-Baselines3 on random observations (`predict` expects the normalised observation):

```python
rng = np.random.default_rng(0); std = np.sqrt(w["obs_var"]); worst = 0.0
for _ in range(200):
    obs = (w["obs_mean"] + rng.normal(size=99) * std).astype(np.float32)
    xn = np.clip((obs - w["obs_mean"]) / np.sqrt(w["obs_var"] + w["obs_eps"]), -w["obs_clip"], w["obs_clip"])
    ref, _ = model.predict(xn[None], deterministic=True)
    worst = max(worst, float(np.abs(ref[0] - policy(obs)).max()))
print(worst)   # should be at float32 rounding level
```

For an ONNX file, the same weights go into a small `torch.nn.Module` (normalisation, three `Linear` layers, two `tanh`, clamp) exported with `torch.onnx.export(..., input_names=["obs"], output_names=["action"])`, which needs `pip install onnx onnxscript`. On the RDK X5 the ONNX model runs with ONNX Runtime or is converted with the vendor toolchain for the BPU.

| Format | Use |
|---|---|
| `.npz` | NumPy inference on any Python; source of constants for a C implementation. Also the reference for checking any port |
| `.onnx` | ONNX Runtime, or the vendor conversion toolchain |

## Replay before deployment

The exported file is run in MuJoCo through the same observation and action code the robot will use, so that the export and the robot-side code can be validated in simulation first. Replay of a checkpoint with Stable-Baselines3 is described in [Training and evaluation](06-training-ppo.md#replay).

## Proposed architecture

```mermaid
flowchart LR
    subgraph RDK["RDK X5 - Linux RT - ROS2"]
        EST["State estimator<br/>IMU + joint encoders"]
        POL["Policy node<br/>50 Hz"]
        CMD["Velocity command<br/>(teleop / navigation)"]
        VIS["Stereo vision<br/>perception"]
        IMU["IMU and BMS<br/>CAN driver"]
    end
    subgraph MCU["2 x STM32H7 - real-time hubs"]
        BUS["CAN scheduler<br/>2 buses each"]
        SAFE["Limits, watchdog,<br/>e-stop"]
    end
    CMD --> POL
    VIS --> CMD
    EST --> POL
    IMU -->|"orientation, rates"| EST
    POL -->|"joint targets, 50 Hz, SPI"| SAFE
    SAFE --> BUS
    BUS -->|"q, dq, torque, temperature, SPI"| EST
    BUS <-->|CAN| ACT["23 actuators"]
```

| Layer | Rate | Role |
|---|---|---|
| Actuator driver | kHz, inside each actuator | Position, velocity and torque loops, encoder, current limit, temperature |
| STM32H7 (x2) | 100 to 1000 Hz | CAN traffic to the actuators of their two buses, clamping of targets to joint limits, watchdog, state report |
| RDK X5 (ROS2) | 50 Hz policy | State estimation, policy, velocity command source, vision, IMU and BMS on a dedicated CAN bus |

The split follows timing. A policy trained at 50 Hz tolerates a few milliseconds of jitter, but the safety logic must keep running if the Linux side stalls. On a missed deadline the STM32H7 holds the last good target for a bounded time, then brings the robot to a safe state.

Each STM32H7 is linked to the RDK X5 by SPI, with the RDK X5 as master. The link needs deterministic latency and modest bandwidth: setpoints go down and the joint state comes back in one fixed-size frame per cycle.

### CAN bandwidth

With one command and one reply per actuator and cycle, 23 actuators fit on a single CAN bus at around 100 Hz but not at kHz rates, so they are split over four buses by limb, two on each STM32H7 (see [Hardware](00-hardware.md#system-architecture)).

## Mapping simulation to hardware

### Action to actuator command

In simulation (see [Gymnasium environment](05-training-environment.md#action)):

```
target   = clip(q_nominal + scale * action, joint range)
filtered = filtered + 0.3 * (target - filtered)          # every 20 ms
torque   = kp * (filtered - q) - kv * dq                 # PD, 500 Hz in simulation
```

The CubeMars actuators in MIT mode implement the same structure in the driver, `torque = kp * (p_des - p) + kd * (v_des - v) + t_ff`:

| Simulation | MIT-mode command |
|---|---|
| `filtered` | `p_des` |
| 0 | `v_des` |
| 0 | `t_ff` |
| `kp` of the actuator class | `kp` |
| `kv` of the actuator class | `kd` |

Constraints on the mapping:

- MIT-mode packets encode `kp` and `kd` over a limited range given in the manufacturer's manual. If the simulated gains exceed it, either retrain with gains that fit or use servo mode and tune gains in the driver.
- The low-pass filter, joint zero offsets and signs are reproduced on the controller. One table line per actuator: CAN ID, sign, offset between the MuJoCo zero pose and the encoder zero, limits.
- `ctrlrange` equals the joint range in the model. The STM32H7 applies the same range as a hard clamp.

| MuJoCo actuator | CAN ID | Sign | Zero offset [rad] | Min [rad] | Max [rad] | Actuator |
|---|---|---|---|---|---|---|
| `act_R_hips_pitch` | | | | | | AK80-64 |
| `act_R_knee` | | | | | | AK80-64 |
| ... all 23, in XML order | | | | | | |

### Ankle

Each leg has two actuated ankle joints (`ankle_R_top`, `ankle_L_top`) moving two rods. The policy output for these is the angle of the actuator arms, not foot pitch and roll, so sending the targets straight to the two actuators respects the linkage geometry.

### Observation

All 99 inputs exist in simulation. On the robot:

| Observation | Source | Status |
|---|---|---|
| Angles and velocities of the 23 actuated joints | Actuator encoders over CAN | Available; velocity is noisy |
| Base orientation (quaternion) | IMU | Available; yaw drifts without a magnetometer |
| Base angular velocity | IMU gyro | Available; frame is the base frame, as in MuJoCo |
| Command (vx, vy) | Higher-level controller (teleop or navigation) | Input, not a sensor |
| Base height z | none directly | Needs an estimate (visual-inertial odometry and leg kinematics) |
| Base linear velocity, world frame | none directly | Needs a state estimator (visual-inertial odometry, leg odometry, IMU) |

Two routes are possible: build a state estimator and feed the policy estimated values, or train with an observation limited to what the robot measures (actuated joint positions and velocities, IMU orientation and angular velocity, command, previous action). The `obs_gait` option of the environment already appends the previous action; the second route removes world-frame velocity and height from `_get_obs`.

### Other simulation-to-hardware gaps

| Item | Simulation | Robot | Action |
|---|---|---|---|
| Mass | lower than the real robot | 35 kg with battery | Update the torso inertial, retrain |
| Actuator speed limit | none | limited no-load speed | Speed-dependent torque limit in the model |
| Friction, backlash, rotor inertia | nominal values, no backlash | real values | Identify and update the model |
| Latency | none | CAN, link to RDK X5, ROS2 scheduling | Measure, add the delay in the environment |
| Sensor noise | none | IMU and encoder noise | Add observation noise in training |
| Floor | one friction value, flat | varies | Randomise friction, add pushes |
| Ankle linkage | soft constraint | rigid rods | Refine site placement |
| Contact | MuJoCo contact model | real compliance | Randomise contact parameters |

The environment has no domain randomisation: the only randomness is the initial state noise and the command schedule. Randomisation of mass, friction, gains, delay and observation noise is the next step for robustness on the real robot.

## Bring-up sequence

1. Verify the exported policy against Stable-Baselines3 and run it in MuJoCo.
2. Bench-test each actuator over CAN: direction, zero, limits, torque limit, temperature readout.
3. STM32H7 firmware with all 23 actuators powered and no policy: hold a pose, test watchdog and e-stop.
4. Robot hung from a gantry, feet off the ground, policy running: targets should resemble the simulated ones.
5. Lower until the feet carry part of the weight, gantry catching.
6. Free standing with slack gantry, then walking at low speed.

Torque limits stay low and a hardware e-stop stays within reach throughout. Observations, actions and CAN replies are logged so a run can be replayed through the exported policy.

## Artefacts

| File | Format | Content |
|---|---|---|
| `fbot_policy.npz` | NumPy archive | Actor weights and folded normaliser |
| `fbot_policy.onnx` | ONNX (optional) | The same actor as a graph |
| Joint table | project file | CAN ID, sign, offset, limits per actuator |
