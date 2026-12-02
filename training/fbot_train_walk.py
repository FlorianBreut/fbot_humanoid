"""
Train a velocity-tracking policy for FBot with PPO (Stable-Baselines3).

By default the velocity command follows a random schedule: every 5 s the robot
is told to walk forward (vx=0, vy~U(-3,3)), walk sideways (vy=0, vx~U(-1,1)) or
stand still. Episodes last 20 s of simulated time (1000 control steps).

Usage:
    python fbot_train_walk.py --xml FBot_training.xml --timesteps 20_000_000
    # fixed command instead of the schedule:
    python fbot_train_walk.py --vx 0.0 --vy -0.5
    # command curriculum is ON by default: the command ranges start at 25 % of the full ranges
    # and widen by 10 % whenever the robot reaches >= 60 % of the commanded speed
    python fbot_train_walk.py --curriculum_start 0.25 --curriculum_thresh 0.6
    python fbot_train_walk.py --no_curriculum          # full ranges from step 0
"""
import argparse
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from fbot_callbacks import RewardTermsCallback
from fbot_env import add_env_args, make_env_from_args


def make_env_fn(args):
    def _init():
        import torch
        torch.set_num_threads(1)
        return make_env_from_args(args)      # TimeLimit(20 s) already applied
    return _init


def main():
    p = argparse.ArgumentParser()
    add_env_args(p)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--timesteps", type=int, default=10_000_000)
    p.add_argument("--logdir", default="./logs")
    p.add_argument("--ckptdir", default="./checkpoints")
    p.add_argument("--warm_start", default=None,
                   help="Path to a saved .zip policy to load and continue training. "
                        "The observation/action shapes are unchanged, so checkpoints from "
                        "the previous version load fine (the rewards differ, though).")
    p.add_argument("--warm_start_vecnorm", default=None)
    p.add_argument("--log_std_init", type=float, default=-0.5,
                   help="Initial log-std of the Gaussian policy (ignored with --warm_start). "
                        "1.0 means std=2.7: most sampled actions get clipped to +-1.")
    p.add_argument("--target_kl", type=float, default=0.02,
                   help="Stop a PPO epoch early once approx_kl exceeds 1.5x this (0 disables). "
                        "The first random-command run had approx_kl 0.036 / clip_fraction 0.33.")
    # command curriculum
    p.add_argument("--no_curriculum", action="store_true")
    p.add_argument("--curriculum_start", type=float, default=0.25)
    p.add_argument("--curriculum_step", type=float, default=0.1)
    p.add_argument("--curriculum_thresh", type=float, default=0.6)
    p.add_argument("--curriculum_episodes", type=int, default=40)
    args = p.parse_args()

    fixed_cmd = args.vx is not None or args.vy is not None
    use_curriculum = not args.no_curriculum and not fixed_cmd
    if use_curriculum:
        args.cmd_scale = args.curriculum_start       # the envs are created at the starting scale

    # "fork" is fastest but Linux-only; None lets SB3 pick a safe default elsewhere (Windows/macOS).
    start_method = "fork" if sys.platform.startswith("linux") else None
    env = make_vec_env(
        make_env_fn(args),
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs=dict(start_method=start_method) if start_method else {},
    )
    if args.warm_start_vecnorm:
        env = VecNormalize.load(args.warm_start_vecnorm, env)
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if args.warm_start:
        model = PPO.load(args.warm_start, env=env, tensorboard_log=args.logdir)
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            n_steps=2048,
            batch_size=4096,
            n_epochs=10,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            learning_rate=3e-4,
            target_kl=args.target_kl if args.target_kl > 0 else None,
            policy_kwargs=dict(net_arch=[256, 256], log_std_init=args.log_std_init),
            tensorboard_log=args.logdir,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(100_000 // args.n_envs, 1),
        save_path=args.ckptdir,
        name_prefix="fbot_ppo",
        save_vecnormalize=True,
    )
    terms_cb = RewardTermsCallback(
        curriculum=use_curriculum, start_scale=args.curriculum_start, step=args.curriculum_step,
        threshold=args.curriculum_thresh, min_episodes=args.curriculum_episodes, verbose=1)
    model.learn(total_timesteps=args.timesteps,
                callback=CallbackList([checkpoint_cb, terms_cb]))

    model.save(f"{args.ckptdir}/fbot_ppo_final")
    env.save(f"{args.ckptdir}/vecnormalize_final.pkl")


if __name__ == "__main__":
    main()
