# Training and evaluation with PPO

The policy is trained with PPO from Stable-Baselines3 on 8 parallel copies of the [Gymnasium environment](05-training-environment.md). Script: [training/fbot_train_walk.py](../training/fbot_train_walk.py).

## Running a training

```powershell
cd training
python fbot_train_walk.py --xml Fbot_training.xml --timesteps 10_000_000 --p_sideways 0.1
tensorboard --logdir logs
```

Logs go to `./logs`, a checkpoint every 100,000 steps to `./checkpoints`, and at the end `fbot_ppo_final.zip` with `vecnormalize_final.pkl`.

| Option | Default | Meaning |
|---|---|---|
| `--n_envs` | 8 | Parallel environments (subprocesses) |
| `--timesteps` | 10,000,000 | Total environment steps |
| `--vx`, `--vy` | none | Fixed command instead of the random schedule |
| `--warm_start`, `--warm_start_vecnorm` | none | Continue from a checkpoint and its normaliser |
| `--log_std_init` | -0.5 | Initial log standard deviation of the action noise |
| `--target_kl` | 0.02 | Stop a PPO epoch early when the policy moves too far |
| `--no_curriculum` | off | Full command ranges from the start |
| `--head_weight`, `--head_stabilize` | 0.4, off | Head-levelling reward weight, or a closed-loop head leveller replacing the policy output |

## Network and hyperparameters

| | |
|---|---|
| Algorithm | PPO, `MlpPolicy` |
| Actor | 99 inputs, 2 hidden layers of 256 units (tanh), 23 outputs (Gaussian mean) |
| Critic | Separate network, 99 inputs, 2 x 256 (tanh), 1 output |
| Action noise | State-independent learned `log_std`, one per action, initial -0.5 |
| Observation normalisation | `VecNormalize`, running mean and variance, clip ±10 |
| Reward normalisation | `VecNormalize` |
| Rollout | `n_steps` 2048 per environment |
| Minibatch | 4096 |
| Epochs per update | 10 |
| Learning rate | 3e-4, constant |
| `gamma` / `gae_lambda` | 0.99 / 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.0 |
| `target_kl` | 0.02 |
| Checkpoints | every 100,000 steps, with the `VecNormalize` statistics |

Evaluation and deployment use the deterministic mean of the action distribution.

## How the training works

The policy learns by trial and error in simulation, with no demonstrations and no gait prescribed in advance. Each iteration:

1. Eight copies of the environment run in parallel with the current policy. Every control step the policy sees the observation (its own joint state, the torso orientation and motion, and the velocity command), outputs joint-angle offsets, and receives a reward. Actions are sampled from a Gaussian around the network output, which is what makes the robot explore.
2. After a fixed number of steps per environment, the collected experience is turned into advantages: for each action, how much better the outcome was than what the critic expected. The critic is a second network trained to predict the future reward.
3. PPO then updates the policy on this batch for a few epochs. Its clipped objective stops any single update from changing the behaviour too much, which matters for a robot that can go from walking to falling after a bad update. The `target_kl` setting adds a second safeguard.
4. The loop repeats. Early on the robot falls within a second or two, and the termination penalty plus the alive bonus teach it to stay up first. Tracking the command and a clean gait come later.

Two mechanisms make this learnable. Observations and rewards are normalised with running statistics, so the network sees well-scaled inputs whatever the units of each signal. And the command curriculum starts with gentle commands and widens the range as the robot copes, so it is not asked to run before it can stand.

Each reward term is logged separately in TensorBoard, together with gait diagnostics (foot contacts, duty cycle, head and torso tilt, tracking error per command type). When a checkpoint behaves badly in the viewer, the per-term curves show which term the policy exploits, and the reward or a setting is adjusted for the next run.

## Command curriculum

The command ranges start small and grow step by step whenever the robot tracks the current commands well enough ([fbot_callbacks.py](../training/fbot_callbacks.py), logged as `curriculum/cmd_scale`).

The widening condition needs both forward and sideways episodes, so `--p_sideways` must be non-zero when the curriculum is on. `--no_curriculum` uses the full ranges from the start.

## Reward design

The reward is a weighted sum of terms, kept in one dictionary so each can be tuned on its own. The terms fall into four groups. The reasoning behind each choice:

Task: follow the command and stay up.
- Velocity tracking is the main reward. A smooth bell-shaped function of the velocity error gives a useful gradient even when the robot is far from the target, which a hard threshold would not. The bell is tighter when the command is zero, so shaking in place while told to stand is not tolerated, and wider for fast commands, so the robot still gets a signal when it cannot reach the target.
- A constant alive bonus and a one-off penalty for falling make staying up worth more than any shortcut that ends the episode.

Posture and stability: keep the body in a state that can walk.
- Torso upright, torso at standing height and low yaw rate prevent the policy from crouching, leaning or spinning to gain speed. The height term exists to prevent a crouched posture with a low centre of gravity.
- Head level keeps the head steady. A narrow and a wide version are combined because the narrow one alone gives no signal once the head is far off.

Gait structure: ask for walking and not for sliding, hopping or shuffling.
- Single support while walking and double support while standing encode the basic pattern of a biped gait.
- Foot clearance and air time reward a proper swing phase instead of dragging the feet. Air time is sparse and only refines the gait, so it does not drive it.
- Penalties on flight (both feet in the air), on left/right asymmetry and on foot slip remove the usual exploits: jumping, favouring one leg and skating.
- All gait terms are scaled by the progress made along the command, so stepping on the spot does not collect them.

Smoothness and efficiency: make the motion something a real robot can execute.
- The action-rate penalty is the most important one here. It suppresses the jittery, high-frequency commands that give high reward in simulation and would shake or damage real actuators.
- Torque, torso roll and pitch rate and vertical bounce penalties favour gentle, efficient motion and keep the loads on the actuators and the structure down.

The relative weights are what shape the behaviour. The tracking and survival terms dominate, the gait shaping is a smaller share so that it guides the gait without becoming the goal, and the penalties are small enough not to prevent the robot from moving at all. A contact term for hands and feet exists in the code but is switched off.

## Training stages

Training went through two stages, standing and then walking. Clicking a poster plays the MP4.

### Standing

[![Standing, training progression](videos/standing-progression.jpg)](videos/standing-progression.mp4)

Four checkpoints, from very early training to 2M steps.

The standing reward needed several shaping terms. The recordings below show typical exploits of an incomplete reward:

[![Standing, reward hacking](videos/standing-reward-hacking.jpg)](videos/standing-reward-hacking.mp4)

1. Too few reward terms: the reward did not describe standing well enough.
2. A different exploit of the reward in a longer run.
3. A low centre of gravity with continued body movement that still collects reward, addressed by the `core_height` term and the termination height.

Standing with looser constraints on the upper body (arms and head):

[![Standing, limited upper-body constraints](videos/standing-upper-body.jpg)](videos/standing-upper-body.mp4)

### Walking

Training in progress, not complete: forward walking at an intermediate stage, followed by backward walking.

[![Walking, training](videos/walking-training.jpg)](videos/walking-training.mp4)

The walking reward adds the gait terms (support pattern, foot clearance, air time, symmetry, slip), a tight velocity kernel for the static command so the robot does not shake in place, penalties on torso wobble and bounce, and progress gating of the gait terms. A two-scale head-level term keeps a gradient at large head tilt.

### Trained policies

[![Trained walking policy](videos/walking-outcome.jpg)](videos/walking-outcome.mp4)

## Evaluation

Checkpoints are evaluated headless on fixed commands, recording how long the robot stays up and the speed it achieves along the command.

```python
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from fbot_env import make_fbot_env

def evaluate(steps, cmd, episodes=3):
    env = DummyVecEnv([lambda: make_fbot_env("Fbot_training.xml", fixed_vel=cmd, episode_seconds=20.0)])
    env = VecNormalize.load(f"checkpoints/fbot_ppo_vecnormalize_{steps}_steps.pkl", env)
    env.training, env.norm_reward = False, False
    model = PPO.load(f"checkpoints/fbot_ppo_{steps}_steps.zip", env=env, device="cpu")
    out = []
    for seed in range(episodes):
        env.seed(seed); obs = env.reset(); done, v, n = False, [], 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, d, info = env.step(action); done = bool(d[0]); n += 1
            v.append(info[0]["diag"]["vel_along_cmd"])
        out.append((n * 0.02, np.mean(v)))               # survival [s], mean speed along command
    return out

print(evaluate(6700000, (0.0, -0.5)))                    # run from the training directory
```

Behaviour of three checkpoints on fixed commands:

| Checkpoint | Standing | Walking forward, moderate speed |
|---|---|---|
| 1M steps | falls within seconds | falls |
| 3M steps | stable | falls after a few seconds |
| 6.7M steps | stable | stable for the full episode, but slower than commanded |

## Artefacts

| File | Format | Content |
|---|---|---|
| `checkpoints/fbot_ppo_<N>_steps.zip` | Stable-Baselines3 zip | Actor and critic weights, optimiser state, hyperparameters |
| `checkpoints/fbot_ppo_vecnormalize_<N>_steps.pkl` | Pickle of a `VecNormalize` object | Running mean and variance of observations and rewards, clip value, epsilon |
| `logs/PPO_<k>/events.out.tfevents...` | TensorBoard events | Reward terms, gait diagnostics, tracking error per command state, curriculum, PPO losses (not in the repository) |

Files with the same `<N>` belong together. A policy loaded with the wrong normaliser looks broken because its inputs are scaled differently from training.

Content of the zip:

| Entry | Content |
|---|---|
| `data` | JSON: policy class, hyperparameters, spaces |
| `policy.pth` | PyTorch `state_dict`: actor, critic, `log_std` |
| `policy.optimizer.pth` | Adam state |
| `pytorch_variables.pth` | Extra tensors |
| `_stable_baselines3_version`, `system_info.txt` | Versions at save time |

Stored here: every 1M steps (1M to 6M) and the last checkpoint (6.7M).

## Replay

```powershell
cd training
python -m fbot_training_watch --checkpoint checkpoints/fbot_ppo_6700000_steps.zip --vx 0 --vy -0.5   # fixed command
python -m fbot_training_watch --checkpoint checkpoints/fbot_ppo_6700000_steps.zip                      # random schedule
python -m fbot_training_watch --debug                                                                  # newest checkpoint, 1 line/s of diagnostics
```

The script opens the MuJoCo viewer, paces the simulation in real time, loads the matching `VecNormalize` file, freezes its statistics and uses the deterministic action. Environment arguments must match the training run. The viewer needs a display.
