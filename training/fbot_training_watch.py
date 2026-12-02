"""
Watch a saved FBot checkpoint acting in the MuJoCo GUI. Run this in a separate
terminal any time -- it only reads checkpoint files and does not interfere with
a training run in progress.

The environment is built by the same code as in training (same 20 s time limit,
same random command schedule), and the arguments below must match the ones you
trained with. Command changes are printed with the simulated time.

With no arguments it picks the NEWEST checkpoint in ./checkpoints that has its matching
VecNormalize file, and (if the training used the command curriculum) the command range the
policy has been trained on so far:

    py -m fbot_training_watch

Other uses:
    py -m fbot_training_watch --ckptdir path/to/checkpoints
    py -m fbot_training_watch --checkpoint checkpoints/fbot_ppo_1000000_steps.zip   # vecnorm inferred
    py -m fbot_training_watch --cmd_scale 1.0        # full command ranges, whatever was trained
    py -m fbot_training_watch --vx 0.0 --vy -0.5     # fixed command instead of the random schedule
    py -m fbot_training_watch --no_vecnorm           # only if training really had no VecNormalize
"""
import argparse
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from fbot_env import add_env_args, make_env_from_args

STATE_NAMES = {0: "static", 1: "forward", 2: "sideways"}


def vecnorm_for(zip_path: Path, prefix: str) -> Path:
    """VecNormalize file that CheckpointCallback saved next to a model .zip."""
    m = re.fullmatch(rf"{re.escape(prefix)}_(\d+)_steps", zip_path.stem)
    if m:
        return zip_path.with_name(f"{prefix}_vecnormalize_{m.group(1)}_steps.pkl")
    if zip_path.stem == f"{prefix}_final":
        return zip_path.with_name("vecnormalize_final.pkl")
    return zip_path.with_suffix(".pkl")


def find_latest_checkpoint(ckpt_dir: Path, prefix: str = "fbot_ppo"):
    """Newest model .zip (by modification time) that already has its VecNormalize file.

    Considers fbot_ppo_<N>_steps.zip and fbot_ppo_final.zip. Requiring the .pkl skips a
    checkpoint that training is still in the middle of writing (model first, vecnorm second).
    """
    if not ckpt_dir.is_dir():
        raise SystemExit(f"Checkpoint folder '{ckpt_dir}' does not exist (use --ckptdir).")
    zips = [z for z in ckpt_dir.glob(f"{prefix}_*.zip")
            if re.fullmatch(rf"{re.escape(prefix)}_(\d+_steps|final)", z.stem)]
    zips.sort(key=lambda z: z.stat().st_mtime, reverse=True)
    for z in zips:
        pkl = vecnorm_for(z, prefix)
        if pkl.exists():
            return z, pkl
    raise SystemExit(f"No '{prefix}_<N>_steps.zip' / '{prefix}_final.zip' with a matching "
                     f"VecNormalize .pkl found in '{ckpt_dir}'.")


def main():
    p = argparse.ArgumentParser()
    add_env_args(p)
    p.set_defaults(cmd_scale=None)             # None -> "auto": use the range the policy was trained on
    p.add_argument("--ckptdir", default="./checkpoints",
                   help="Folder searched for the newest checkpoint when --checkpoint is not given.")
    p.add_argument("--prefix", default="fbot_ppo", help="Checkpoint file prefix used in training.")
    p.add_argument("--checkpoint", default=None,
                   help="PPO .zip to load. Default: the newest one in --ckptdir.")
    p.add_argument("--vecnorm", default=None,
                   help="VecNormalize .pkl. Default: the one saved next to the checkpoint.")
    p.add_argument("--no_vecnorm", action="store_true",
                   help="Run without observation normalisation (the policy will usually look broken).")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions instead of using the policy mean.")
    p.add_argument("--debug", action="store_true",
                   help="Print a diagnostics line once per simulated second.")
    args = p.parse_args()

    # ---- which checkpoint / vecnorm ----
    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        if ckpt.suffix != ".zip":
            ckpt = ckpt.with_suffix(".zip")
        pkl = Path(args.vecnorm) if args.vecnorm else vecnorm_for(ckpt, args.prefix)
    else:
        ckpt, pkl = find_latest_checkpoint(Path(args.ckptdir), args.prefix)
        if args.vecnorm:
            pkl = Path(args.vecnorm)
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint '{ckpt}' not found.")
    if args.no_vecnorm:
        pkl = None
    elif not pkl.exists():
        raise SystemExit(f"VecNormalize file '{pkl}' not found. Pass --vecnorm <file>, or --no_vecnorm "
                         f"if training really had none.")
    stamp = datetime.fromtimestamp(ckpt.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    print(f"checkpoint: {ckpt}  (saved {stamp})")
    print(f"vecnorm   : {pkl if pkl else 'NONE'}")

    # ---- command range: what the (curriculum) training has reached, unless overridden ----
    if args.cmd_scale is None:
        scale_file = ckpt.parent / "cmd_scale.txt"
        try:
            args.cmd_scale = float(scale_file.read_text().strip())
            print(f"cmd_scale : {args.cmd_scale:.2f}  (from {scale_file}; override with --cmd_scale)")
        except (OSError, ValueError):
            args.cmd_scale = 1.0
            print("cmd_scale : 1.00  (no cmd_scale.txt found)")
    else:
        print(f"cmd_scale : {args.cmd_scale:.2f}  (--cmd_scale)")

    probe = make_env_from_args(args)            # only used to read dt
    dt = probe.unwrapped.dt
    probe.close()
    max_steps = int(round(args.episode_seconds / dt))

    env = DummyVecEnv([lambda: make_env_from_args(args, render_mode="human")])
    if pkl is not None:
        env = VecNormalize.load(str(pkl), env)
        env.training = False       # freeze running statistics
        env.norm_reward = False    # print the real reward

    model = PPO.load(str(ckpt), env=env)

    for ep in range(args.episodes):
        obs = env.reset()
        done, ep_reward, step = False, 0.0, 0
        last_cmd = None
        acc = defaultdict(float)          # per-episode sums of a few diagnostics
        prev_a = None
        t_next = time.perf_counter()
        while not done:
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, reward, done_arr, info = env.step(action)
            done = bool(done_arr[0])
            ep_reward += float(reward[0])
            step += 1
            env.render()

            d = info[0]["diag"]
            for k in ("head_tilt_deg", "core_tilt_deg", "act_sat_frac", "neck_pitch_deg", "neck_pitch_action"):
                acc[k] += d[k]
            a = np.asarray(action[0])
            acc["act_jitter"] += 0.0 if prev_a is None else float(np.mean(np.abs(a - prev_a)))
            prev_a = a
            st_name = STATE_NAMES[int(d["cmd_state"])]
            acc[f"speed_{st_name}"] += d["vel_along_cmd"]
            acc[f"n_{st_name}"] += 1
            cmd = (round(d["cmd_vx"], 2), round(d["cmd_vy"], 2))
            if cmd != last_cmd:
                print(f"  t={step * dt:5.1f}s  command -> {STATE_NAMES[int(d['cmd_state'])]:8s} "
                      f"vx={cmd[0]:+.2f}  vy={cmd[1]:+.2f} m/s")
                last_cmd = cmd

            if args.debug and step % int(round(1.0 / dt)) == 0:
                print(f"    t={step * dt:5.1f}s  v_along_cmd={d['vel_along_cmd']:+.2f}/{d['cmd_speed']:.2f}  "
                      f"core_tilt={d['core_tilt_deg']:4.1f}  head_tilt={d['head_tilt_deg']:4.1f}  "
                      f"neck_pitch={d['neck_pitch_deg']:+5.1f} deg (action {d['neck_pitch_action']:+.2f})  "
                      f"act_saturated={d['act_sat_frac']:.0%}  progress={d['progress']:.2f}  "
                      f"duty L/R={d['duty_left']:.2f}/{d['duty_right']:.2f}")

            # deadline pacing: a slow iteration is compensated by a shorter sleep next time
            t_next += dt
            delay = t_next - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = time.perf_counter()

        d = info[0]["diag"]
        n = max(step, 1)
        per_state = ", ".join(
            f"{s} {acc[f'speed_{s}'] / acc[f'n_{s}']:+.2f} m/s" for s in STATE_NAMES.values() if acc[f"n_{s}"] > 0)
        print(f"  means: head tilt {acc['head_tilt_deg'] / n:.1f} deg | torso tilt {acc['core_tilt_deg'] / n:.1f} deg | "
              f"neck pitch {acc['neck_pitch_deg'] / n:+.1f} deg (action {acc['neck_pitch_action'] / n:+.2f}) | "
              f"actions pinned at +-1: {100 * acc['act_sat_frac'] / n:.0f}% | mean |da| per step {acc['act_jitter'] / n:.2f}")
        print(f"  speed along command: {per_state}")
        print(f"episode {ep}: {step} steps = {step * dt:.1f} s sim time"
              f" (limit {max_steps * dt:.0f} s), "
              f"return {ep_reward:.1f}, last head/core tilt {d['head_tilt_deg']:.1f}/{d['core_tilt_deg']:.1f} deg, "
              f"duty L/R {d['duty_left']:.2f}/{d['duty_right']:.2f}")

    env.close()


if __name__ == "__main__":
    main()