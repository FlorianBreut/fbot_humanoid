"""
TensorBoard logging of the per-term reward breakdown and gait diagnostics, plus an
optional command-range curriculum.

Logging (per-step MEAN over each finished episode, averaged until the next dump):
    rew_terms/<name>       weighted contribution of each reward term
    gait/<name>            diagnostics (duty cycles, head tilt, act_sat_frac, ...)
    cmd/<metric>_<state>   tracking quality split by command state
                           (static / forward / sideways): target_speed,
                           speed_along_cmd, vel_err

Curriculum (RewardTermsCallback(curriculum=True)):
    Starts with both command ranges scaled by `start_scale` and multiplies them up by
    `step` (to a maximum of 1.0 = your full ranges) whenever, over the last
    `min_episodes` episodes that contained that state, the robot achieved at least
    `threshold` of the commanded speed (sum(speed along cmd) / sum(target speed)) for
    BOTH forward and sideways commands. Logged as curriculum/*.
"""
from collections import defaultdict, deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

STATE_NAMES = {0: "static", 1: "forward", 2: "sideways"}


class RewardTermsCallback(BaseCallback):
    def __init__(self, curriculum=False, start_scale=0.25, step=0.1, threshold=0.6,
                 min_episodes=40, verbose=0):
        super().__init__(verbose)
        self.curriculum = curriculum
        self.scale = float(start_scale)
        self.step_size = step
        self.threshold = threshold
        self.min_episodes = min_episodes

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self._sums = [defaultdict(float) for _ in range(n)]
        self._counts = np.zeros(n, dtype=np.int64)
        # per command state: [n_steps, sum target_speed, sum speed_along_cmd, sum vel_err]
        self._state = [defaultdict(lambda: np.zeros(4)) for _ in range(n)]
        self._ratios = {1: deque(maxlen=self.min_episodes), 2: deque(maxlen=self.min_episodes)}
        self._since_change = {1: 0, 2: 0}
        if self.curriculum:
            self._apply_scale()

    def _apply_scale(self):
        try:
            self.training_env.env_method("set_cmd_scale", self.scale)
        except Exception as e:   # e.g. very old SB3 that cannot reach through the wrappers
            raise RuntimeError(
                "Could not call set_cmd_scale on the sub-environments (needs SB3 >= 2.2 / "
                "gymnasium wrappers' get_wrapper_attr). Train with --no_curriculum instead.") from e

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]
        for i, (info, done) in enumerate(zip(infos, dones)):
            for k, v in info.get("terms", {}).items():
                self._sums[i]["rew_terms/" + k] += v
            diag = info.get("diag", {})
            for k, v in diag.items():
                self._sums[i]["gait/" + k] += v
            if "cmd_state" in diag:
                st = int(diag["cmd_state"])
                self._state[i][st] += (1.0, diag["cmd_speed"], diag["vel_along_cmd"], diag["vel_err"])
            self._counts[i] += 1

            if done:
                for key, total in self._sums[i].items():
                    self.logger.record_mean(key, total / self._counts[i])
                for st, (n, tgt, along, err) in self._state[i].items():
                    if n > 0:
                        name = STATE_NAMES[st]
                        self.logger.record_mean(f"cmd/target_speed_{name}", tgt / n)
                        self.logger.record_mean(f"cmd/speed_along_cmd_{name}", along / n)
                        self.logger.record_mean(f"cmd/vel_err_{name}", err / n)
                        if st in self._ratios and tgt > 1e-6:
                            self._ratios[st].append(along / tgt)
                            self._since_change[st] += 1
                self._sums[i].clear()
                self._state[i].clear()
                self._counts[i] = 0
        return True

    def _on_rollout_end(self) -> None:
        if not self.curriculum:
            return
        ready = all(self._since_change[s] >= self.min_episodes for s in (1, 2))
        r_fwd = float(np.mean(self._ratios[1])) if self._ratios[1] else float("nan")
        r_side = float(np.mean(self._ratios[2])) if self._ratios[2] else float("nan")
        if ready and self.scale < 1.0 and min(r_fwd, r_side) >= self.threshold:
            self.scale = min(1.0, round(self.scale + self.step_size, 4))
            self._apply_scale()
            self._since_change = {1: 0, 2: 0}
            for d in self._ratios.values():
                d.clear()
            if self.verbose:
                print(f"[curriculum] command ranges scaled to {self.scale:.2f}")
        self.logger.record("curriculum/cmd_scale", self.scale)
        self.logger.record("curriculum/track_ratio_forward", r_fwd)
        self.logger.record("curriculum/track_ratio_sideways", r_side)
