# Gymnasium environment

[training/fbot_env.py](../training/fbot_env.py) wraps the MuJoCo model as a Gymnasium environment. The task is velocity tracking: a command (vx, vy) gives the desired speed in the robot's own frame, and the reward favours following it while staying upright with a clean gait. Standing is the zero command.

Dependencies, in a virtual environment (Python 3.10 or newer):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install mujoco gymnasium "stable-baselines3[extra]" tensorboard
```

The checkpoints were produced with MuJoCo 3.13, Gymnasium 1.3, Stable-Baselines3 2.9 and PyTorch 2.14.

## Usage

```python
from fbot_env import make_fbot_env
env = make_fbot_env("Fbot_training.xml", fixed_vel=(0.0, -0.5))   # walk forward at 0.5 m/s
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`make_fbot_env` adds a 20 s time limit. `fixed_vel=None` gives the random command schedule used in training. `make_env_from_args` builds the same environment from command-line arguments, shared by the training and replay scripts so they stay consistent.

Forward is the negative y axis of the robot frame, so "forward at 0.5 m/s" is `vy = -0.5`.

## Timing

Physics runs at 500 Hz and the policy at 50 Hz (10 physics steps per action). An episode lasts 20 s.

## Observation

The observation is a flat vector with:

- base height, base orientation (quaternion) and the joint angles (the base x and y position are dropped, so the policy has no notion of where it is on the floor),
- base linear velocity (world frame), base angular velocity (body frame) and the joint velocities,
- the velocity command (vx, vy).

An optional extension (`obs_gait`) adds foot contacts, foot duty cycles and the previous action; it is off by default and was off for the shipped checkpoints.

### Observation sources on the robot

In simulation every value is read directly from the physics state. On the robot each one comes from a sensor, directly or through an estimate, except the command, which is an input:

No visual-inertial odometry model, state estimator or sensor noise is simulated here: the policy is trained on exact state values.

| Observation | Source | Calculation |
|---|---|---|
| Angles of the actuated joints | Actuator encoders | Direct reading, corrected for sign and zero offset |
| Velocities of the actuated joints | Actuator encoders | Velocity reported by the driver, or the derivative of the angle, low-pass filtered |
| Base orientation | IMU | Orientation filter (complementary, Madgwick or Kalman) fusing gyroscope and accelerometer; roll and pitch are observable from gravity, yaw drifts without a heading reference |
| Base angular velocity | IMU gyroscope | Bias-corrected gyro reading, already expressed in the base frame |
| Base linear velocity | Stereo camera, IMU, joint encoders | Visual-inertial odometry (stereo images fused with the IMU) gives the base velocity directly. It is usually fused with leg odometry (the stance foot is assumed fixed, so the base velocity follows from the joint velocities) in a Kalman filter. The result is expressed in the world frame with the base orientation |
| Base height | Stereo camera, IMU, joint encoders | Visual-inertial odometry gives the height relative to its starting point. The height above the floor is obtained by combining it with forward kinematics from the stance foot to the base, assuming flat ground |
| Velocity command | Higher-level controller | Input sent to the policy by the teleoperation or navigation layer, not a measurement |

Observations are normalised by `VecNormalize` (running mean and variance). The statistics are saved with every checkpoint, see [Training and evaluation](06-training-ppo.md).

## Action

One value in [-1, 1] per actuator, in the order of the `<actuator>` block of the XML. The action is a joint-angle offset around the nominal pose, not a torque:

```
target   = clip(q_nominal + scale * action, joint range)
filtered = filtered + 0.3 * (target - filtered)      # low-pass filter on the target
data.ctrl = filtered                                  # the PD actuators of the MuJoCo model do the rest
```

An action of zero holds the nominal pose. The scale is set per joint group: small for the arms, which stay near their raised initial pose, and largest for hip pitch and knee. The low-pass filter smooths the commands, and a real controller has to reproduce it or the policy sees a different system ([Sim to real](07-sim-to-real.md)).

## Command schedule

During training a new command is drawn every few seconds, from three states: forward, sideways and static. Forward commands cover backward-to-fast ranges along the robot's y axis, sideways commands a smaller range along x. The ranges and the probability of each state are command-line options. A scale factor shrinks both ranges and is used by the curriculum ([Training and evaluation](06-training-ppo.md#command-curriculum)).

## Reward

The reward is a weighted sum of terms. The weights live in one dictionary (`DEFAULT_REWARD_WEIGHTS`) and each term is logged separately in TensorBoard (`rew_terms/`).

| Term | Effect | Role |
|---|---|---|
| `velocity` | Gaussian kernel on the error between commanded and measured base velocity, tighter for a zero command so that shaking in place is penalised | Main task reward |
| `alive` | Constant bonus per step without falling | Task |
| `posture`, `core_height`, `yaw_rate` | Torso upright, at standing height, not spinning | Shaping |
| `head_level` | Head kept level, with a narrow and a wide kernel so there is a gradient even at large tilt | Shaping |
| `support` | Single support while walking, double support while standing | Gait |
| `clearance` | Swinging foot lifted to a target height | Gait |
| `air_time` | Reward at touchdown for a reasonable swing duration; sparse | Gait refinement |
| `flight` | Penalty when both feet are off the ground | Gait |
| `duty_sym` | Penalty for left/right stance asymmetry while moving | Gait |
| `foot_slip` | Penalty for a planted foot that slides | Gait |
| `torque` | Penalty on torque relative to the actuator limit | Efficiency |
| `action_rate` | Penalty on the change of action between steps; the anti-shaking term | Smoothness |
| `base_ang_vel`, `base_vz` | Penalties on torso wobble and vertical bounce | Smoothness |
| `termination` | One-off penalty when the episode ends in a fall | Task |
| `contact` | Optional hand-and-foot contact term, off by default | |

Two mechanisms limit reward farming without actually walking. The gait terms are scaled by a progress factor based on the speed achieved along the command, so stepping or shaking on the spot earns very little of them. And the gait shaping is kept to a fraction of the tracking reward, so it refines the gait without drowning the task.

## Termination and reset

An episode ends early when the torso drops (or rises) too far from its starting height, or tilts too far from vertical. Otherwise the 20 s time limit ends it.

Each reset starts from the reference pose, arms raised, with a little noise on joint angles, base pose and velocities, and draws a new command when the schedule is random.

## Diagnostics

`info["terms"]` holds the weighted reward terms (they sum to the reward) and `info["diag"]` holds gait and tracking diagnostics: duty cycles, foot heights, contacts, tracking error, head and torso tilt, how many actuators sit at their limit, the active command. `fbot_callbacks.py` averages them per episode for TensorBoard.

## Outputs

| File | Content |
|---|---|
| [training/fbot_env.py](../training/fbot_env.py) | Environment, argument parser shared by training and replay, `register_env` helper (`FBotVelocity-v0`) |
