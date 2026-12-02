"""
FBot velocity-tracking environment (rewritten reward + per-term logging).

What changed vs. the previous version
-------------------------------------
* Foot-clearance term: sign fixed (it is now a REWARD for a swing foot near
  the target height), foot velocity comes from mj_objectVelocity instead of
  data.cvel (cvel is referenced to the robot CoM, not the foot), and height is
  measured above the planted-foot height instead of an absolute z.
* Gait symmetry: sign fixed and made |duty_L - duty_R| (a cost), gated on
  "command is non-zero". duty_ema is now reset every episode.
* Gait structure: reward single support while walking (double support while
  standing), penalise flight (both feet airborne), thresholded air-time reward,
  foot-slip penalty.
* Velocity kernel: exp(-e^2 / (2 sigma^2)), sigma = vel_sigma (default 0.35).
* All terms are weighted through ONE dict (self.w) and returned in
  info["terms"]; per-step diagnostics in info["diag"]. See fbot_callbacks.py
  for the TensorBoard logger.
* Dead terms removed. The hand+foot contact term is wired into the reward
  again but is off by default (weight 0).
* reset(): quaternion is re-normalised after noise; contact state is read from
  the real initial contacts instead of assuming "airborne".
* Optional gait observations (foot contacts, duty EMA, previous action).
  Off by default so the observation shape is unchanged.

Later additions
---------------
* head_level reward: keeps the local z axis of body "Head_1" vertical (i.e. the
  head's XY plane parallel to the world XY plane).
* Random command schedule: every cmd_interval_s (5 s) a state is drawn from
  {forward, sideways, static} and a fixed speed is drawn for that segment.
    forward : vx = 0, vy ~ U(fwd_vy_range)     (robot-local frame; -y is "forward")
    sideways: vy = 0, vx ~ U(side_vx_range)
    static  : vx = vy = 0
  The command is part of the observation, so the observation shape is unchanged.
* make_fbot_env / add_env_args / make_env_from_args: one place that builds the
  env (TimeLimit included), shared by the train and watch scripts so the two
  cannot drift apart.

Fixes after the first random-command run (head pinned at the action limit, robot
shaking on the spot, forward commands ignored)
-------------------------------------------------------------------------
* head_level: two-scale kernel (narrow + wide). The narrow Gaussian alone is ~0 beyond
  ~25 deg of tilt, so a head that was pinned at 38 deg received no gradient at all.
* cmd_scale + set_cmd_scale(): shrinks both command ranges; used by the curriculum
  callback to start with gentle commands and widen them as tracking improves.
* vel_sigma_static: tight velocity kernel when the command is "static", so shaking
  while told to stand still is actually punished.
* base_ang_vel / base_vz penalties damp roll/pitch wobble and vertical bouncing.
* head_stabilize (opt-in): neck pitch is driven by a closed-loop leveller on the
  measured head tilt instead of the policy. A guaranteed fallback for the head.
"""
import argparse

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers import TimeLimit

from mujoco import mju_rotVecQuat, mju_negQuat


# Per-step magnitude budget (approx., walking):
#   velocity <= 3.0, alive 0.4        -> ~3.4 "task" reward
#   support 0.5 + clearance <= 0.3    -> ~0.8 dense gait shaping (~25 % of task)
#   air_time is sparse (per touchdown), so it is only a refinement.
DEFAULT_REWARD_WEIGHTS = dict(
    # positive terms (raw value in [0, 1] unless noted)
    velocity=3.0,
    alive=0.4,
    core_height=0.1,
    posture=0.3,        # torso upright; kernel width: posture_sigma
    yaw_rate=0.05,
    head_level=0.4,     # Head_1 local z axis vertical (kernel width: head_sigma)
    support=0.5,        # single support while moving / double support at rest
    clearance=0.3,      # swing foot near swing_height while it is moving
    air_time=5.0,       # per touchdown, raw = clip(t_air - min, 0, max - min)
    # penalties (the weight is a positive magnitude, the sign is applied below)
    flight=0.5,         # both feet off the ground
    duty_sym=0.3,       # |duty_L - duty_R|, only while command != 0
    foot_slip=0.05,     # horizontal speed^2 of a foot that is in contact
    torque=0.05,        # mean((tau / tau_max)^2)
    action_rate=0.3,    # mean((a_t - a_{t-1})^2)  -- the anti-shaking term
    base_ang_vel=0.05,  # torso roll/pitch rate^2 [rad/s]^2  (wobble)
    base_vz=0.2,        # vertical torso speed^2 [m/s]^2     (bouncing)
    termination=1.0,    # one-off penalty when the episode terminates
    # optional hand+foot contact constraint (+w if satisfied, -w otherwise)
    contact=0.0,
)


class FBotVelocityEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str,
        target_vel=(0.0, 0.0),
        frame_skip: int = 10,
        vel_sigma: float = 0.35,
        vel_sigma_static: float = 0.15,   # kernel width when the command is "static" (tight: no shaking)
        contact_weight: float = 0.0,
        reward_weights: dict | None = None,
        swing_height: float = 0.10,       # target foot lift above planted height [m]
        swing_sigma: float = 0.05,
        air_time_min: float = 0.15,       # [s] touchdowns after less than this earn nothing
        air_time_max: float = 0.40,       # [s] reward saturates here
        stand_height: float = 0.80,       # desired core height above floor [m]
        duty_ema_alpha: float = 0.02,     # 0.02 @ 50 Hz ~ 1 s averaging window
        healthy_z_range=(-0.3, 0.3),
        healthy_up_dot: float = 0.87,
        obs_gait: bool = False,
        nominal_actions: bool = True,     # action 0 == hold the initial pose
        arm_action_scale: float = 0.15,   # [rad]; 0.0 freezes the arms in the initial pose
        # ---- head ----
        head_body: str = "Head_1",        # MuJoCo names are case-sensitive
        head_sigma: float = 0.15,         # narrow kernel on sin(tilt); 0.15 ~ 8.6 deg
        head_sigma_wide: float = 0.5,     # wide kernel (keeps a gradient up to ~40 deg)
        head_stabilize: bool = False,     # True: neck pitch is driven by a closed-loop leveller
        # ---- command schedule ----
        command_mode: str = "random",     # "random" (schedule below) or "fixed" (use target_vel)
        cmd_interval_s: float = 5.0,      # a new state + speed is drawn every this many seconds
        fwd_vy_range=(-2.0, 0.5),         # vy in the robot frame while "forward"
        side_vx_range=(-0.5, 0.5),        # vx in the robot frame while "sideways"
        cmd_state_probs=(0.8, 0.1, 0.1),   # P(forward), P(sideways), P(static)
        moving_thresh: float = 0.15,      # |cmd| [m/s] above which the walking-gait terms apply
        cmd_scale: float = 1.0,           # multiplies both command ranges (curriculum knob, 0..1)
        # ---- anti "stepping on the spot" ----
        vel_sigma_rel: float = 0.1,      # velocity kernel width grows with the command: sigma = max(vel_sigma, rel*|cmd|)
        gait_progress_speed: float = 0.5, # [m/s] speed along the command needed to earn the full gait reward
        gait_progress_floor: float = 0.1, # gait reward fraction earned with zero progress
        posture_sigma: float = 0.25,      # kernel width on sin(torso tilt); 0.25 ~ 14.5 deg
        render_mode: str | None = None,
    ):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.FOOT_GEOMS = ["F_L0_1_1_col", "F_L0-v16_1_col"]     # [left, right]
        self.HAND_GEOMS = ["Left_arm_4_1_col", "Right_arm_4_1_col"]
        self.FLOOR_GEOM = "floor"

        self.n_feet = len(self.FOOT_GEOMS)
        self.foot_geom_ids = np.array([self.model.geom(n).id for n in self.FOOT_GEOMS])

        # ---- reward config -------------------------------------------------
        self.w = dict(DEFAULT_REWARD_WEIGHTS)
        self.w["contact"] = contact_weight
        if reward_weights:
            unknown = set(reward_weights) - set(self.w)
            if unknown:
                raise KeyError(f"Unknown reward weight(s): {sorted(unknown)}")
            self.w.update(reward_weights)

        self.vel_sigma = vel_sigma
        self.swing_height = swing_height
        self.swing_sigma = swing_sigma
        self.air_time_min = air_time_min
        self.air_time_max = air_time_max
        self.stand_height = stand_height
        self.duty_ema_alpha = duty_ema_alpha
        self.healthy_z_range = healthy_z_range
        self.healthy_up_dot = healthy_up_dot
        self.obs_gait = obs_gait
        self.render_mode = render_mode
        self.head_sigma = head_sigma
        self.head_sigma_wide = head_sigma_wide
        self.head_stabilize = head_stabilize
        self.vel_sigma_static = vel_sigma_static
        self.cmd_scale = float(cmd_scale)
        self.vel_sigma_rel = vel_sigma_rel
        self.gait_progress_speed = gait_progress_speed
        self.gait_progress_floor = gait_progress_floor
        self.posture_sigma = posture_sigma
        assert command_mode in ("random", "fixed"), command_mode
        self.command_mode = command_mode
        self.fwd_vy_range = tuple(map(float, fwd_vy_range))
        self.side_vx_range = tuple(map(float, side_vx_range))
        p = np.asarray(cmd_state_probs, dtype=np.float64)
        self.cmd_state_probs = p / p.sum()
        self.moving_thresh = moving_thresh
        tv = np.asarray(target_vel, dtype=np.float64)       # label for a fixed command (random mode overwrites it)
        self.cmd_state = 0 if np.linalg.norm(tv) <= moving_thresh else (2 if abs(tv[0]) > abs(tv[1]) else 1)
        self._step_count = 0

        # ---- initial pose (arms raised) -----------------------------------
        for jname, deg in (("rev_L_shoulder_roll", 100.0), ("rev_R_shoulder_roll", -100.0)):
            adr = self.model.jnt_qposadr[self.model.joint(jname).id]
            self.data.qpos[adr] = np.deg2rad(deg)
        mujoco.mj_forward(self.model, self.data)

        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip
        self.cmd_interval_steps = max(1, int(round(cmd_interval_s / self.dt)))
        self.target_vel = np.asarray(target_vel, dtype=np.float64)

        self.init_qpos = self.data.qpos.copy()
        self.init_qvel = self.data.qvel.copy()

        # ---- ids -------------------------------------------------------------
        self._foot_ids = [self._geom_id(n) for n in self.FOOT_GEOMS]
        self._hand_ids = [self._geom_id(n) for n in self.HAND_GEOMS]
        self._floor_id = self._geom_id(self.FLOOR_GEOM)

        body = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
        self.l_foot_id = body("F_L0_1_1")
        self.r_foot_id = body("F_L0-v16_1")
        self._foot_body_ids = [self.l_foot_id, self.r_foot_id]   # [left, right]
        self.core_id = body("Core_1")
        self.head_id = body(head_body)
        if self.head_id < 0:
            raise ValueError(f"Body '{head_body}' not found (names are case-sensitive).")
        # the head frame's local z must point up at the initial pose for the tilt term to make sense
        head_up0 = self.data.xmat[self.head_id].reshape(3, 3)[2, 2]
        if head_up0 < 0.95:
            print(f"[FBotVelocityEnv] WARNING: {head_body} local z is not vertical at init "
                  f"(world-z component {head_up0:.2f}); check the head_level term.")

        # floor height + height of the foot-body origin when planted (init pose)
        self.floor_z = float(self.model.geom_pos[self._floor_id][2])
        self.foot_rest_h = np.array(
            [self.data.xpos[b][2] - self.floor_z for b in self._foot_body_ids]
        )

        # ---- actions ---------------------------------------------------------
        self.nu = self.model.nu
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self._prev_ctrl = self._ctrl_target_from_qpos(self.init_qpos)

        # action 0 -> nominal (initial) joint angle; action +-1 -> +-scale [rad] around it
        self.nominal_actions = nominal_actions
        self._q_nom = self._prev_ctrl.copy()
        scale_by_keyword = [                       # first match on the actuator name wins
            ("shoulder", arm_action_scale), ("elbow", arm_action_scale),
            ("neck_pitch", 0.50), ("neck", 0.30), ("core_yaw", 0.20),
            ("hips_roll", 0.20), ("hips_yaw", 0.20), ("hips_pitch", 0.60),
            ("knee", 0.80), ("ankle", 0.40),
        ]
        self._act_scale = np.full(self.nu, 0.3)
        for i in range(self.nu):
            name = self.model.actuator(i).name
            for key, sc in scale_by_keyword:
                if key in name:
                    self._act_scale[i] = sc
                    break
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.nu,), dtype=np.float32)
        self._prev_action = np.zeros(self.nu, dtype=np.float32)
        self._force_limit = self.model.actuator_forcerange[:, 1].copy()
        self._neck_pitch_act = next(
            (i for i in range(self.nu) if "neck_pitch" in self.model.actuator(i).name), None)
        self._neck_pitch_qadr = (
            None if self._neck_pitch_act is None
            else int(self.model.jnt_qposadr[self.model.actuator_trnid[self._neck_pitch_act, 0]]))

        # ---- persistent gait state (re-initialised in reset) ---------------
        self.air_time = np.zeros(self.n_feet)
        self.in_contact = np.zeros(self.n_feet, dtype=bool)
        self.last_contact = np.zeros(self.n_feet, dtype=bool)
        self.duty_ema = np.full(self.n_feet, 0.5)

        obs = self._get_obs()
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float64)
        self._viewer = None

    # ------------------------------------------------------------------ utils
    def _geom_id(self, name):
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid == -1:
            raise ValueError(f"Geom '{name}' not found in model.")
        return gid

    def _any_contact(self, geom_ids, other_id):
        target = set(geom_ids)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == other_id and c.geom2 in target:
                return True
            if c.geom2 == other_id and c.geom1 in target:
                return True
        return False

    def _get_foot_contacts(self):
        contact = np.zeros(self.n_feet, dtype=bool)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self._floor_id or c.geom2 == self._floor_id:
                for f_idx, gid in enumerate(self.foot_geom_ids):
                    if c.geom1 == gid or c.geom2 == gid:
                        contact[f_idx] = True
                        break
        return contact

    def _foot_kinematics(self):
        """Per foot: height above its planted height, and horizontal speed.

        Uses mj_objectVelocity (true velocity of the foot body, world frame),
        NOT data.cvel, which is expressed at the whole-robot CoM.
        """
        heights = np.empty(self.n_feet)
        speeds = np.empty(self.n_feet)
        v6 = np.zeros(6)                       # [angular(3), linear(3)]
        for i, bid in enumerate(self._foot_body_ids):
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, v6, 0
            )
            speeds[i] = np.hypot(v6[3], v6[4])
            heights[i] = self.data.xpos[bid][2] - self.floor_z - self.foot_rest_h[i]
        return heights, speeds

    def _get_obs(self):
        parts = [
            self.data.qpos[2:],     # drop world x, y
            self.data.qvel,
            self.target_vel,
        ]
        if self.obs_gait:
            parts += [
                self.in_contact.astype(np.float64),
                self.duty_ema,
                self._prev_action.astype(np.float64),
            ]
        return np.concatenate(parts).astype(np.float64)

    def get_local_xy_velocity(self):
        quat = self.data.qpos[3:7]
        v_world = self.data.qvel[0:3].copy()
        q_inv = np.zeros(4)
        mju_negQuat(q_inv, quat)
        v_local = np.zeros(3)
        mju_rotVecQuat(v_local, v_world, q_inv)
        return v_local[0:2]

    def _is_healthy(self):
        z = self.data.qpos[2]
        if not (self.healthy_z_range[0] < z < self.healthy_z_range[1]):
            return False
        up_dot = self.data.xmat[1].reshape(3, 3)[2, 2]
        return up_dot > self.healthy_up_dot

    def _ctrl_target_from_qpos(self, qpos):
        ctrl = np.zeros(self.nu, dtype=np.float64)
        for i in range(self.nu):
            joint_id = self.model.actuator_trnid[i, 0]
            ctrl[i] = qpos[self.model.jnt_qposadr[joint_id]]
        return ctrl

    def _sample_command(self):
        """Draw a new (state, speed). Uses self.np_random so it is seeded per env."""
        state = int(self.np_random.choice(3, p=self.cmd_state_probs))   # 0 forward, 1 sideways, 2 static
        if state == 0:
            lo, hi = self.fwd_vy_range
            vx, vy = 0.0, float(self.np_random.uniform(lo * self.cmd_scale, hi * self.cmd_scale))
        elif state == 1:
            lo, hi = self.side_vx_range
            vx, vy = float(self.np_random.uniform(lo * self.cmd_scale, hi * self.cmd_scale)), 0.0
        else:
            vx, vy = 0.0, 0.0
        # stored with the diag convention: 0 static, 1 forward, 2 sideways
        self.cmd_state = {0: 1, 1: 2, 2: 0}[state]
        self.target_vel = np.array([vx, vy], dtype=np.float64)

    def set_cmd_scale(self, scale: float):
        """Called by the curriculum callback via env_method; applies from the next draw."""
        self.cmd_scale = float(np.clip(scale, 0.0, 1.0))
        return self.cmd_scale

    # -------------------------------------------------------------------- API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0
        if self.command_mode == "random":
            self._sample_command()

        qpos_noise = 0.0174 * 2
        self.data.qpos[:] = self.init_qpos + self.np_random.uniform(
            -qpos_noise, qpos_noise, size=self.model.nq
        )
        q = self.data.qpos[3:7]                 # free-joint quaternion
        q /= np.linalg.norm(q)                  # noise made it non-unit

        qvel_noise = 0.0174
        self.data.qvel[:] = self.init_qvel + self.np_random.uniform(
            -qvel_noise, qvel_noise, size=self.model.nv
        )
        mujoco.mj_forward(self.model, self.data)

        self._prev_action[:] = 0.0
        self._prev_ctrl = self._ctrl_target_from_qpos(self.data.qpos)

        # gait state: start from the real contact state, balanced duty
        self.air_time[:] = 0.0
        self.in_contact = self._get_foot_contacts()
        self.last_contact = self.in_contact.copy()
        self.duty_ema = np.full(self.n_feet, 0.5)
        return self._get_obs(), {}

    def step(self, action):
        self._step_count += 1
        # ---------------- actuation ----------------
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        if self.nominal_actions:
            target = np.clip(self._q_nom + self._act_scale * action,
                             self._ctrl_low, self._ctrl_high)
        else:   # legacy: action in [-1, 1] spans the whole ctrlrange (0 -> mid-range)
            target = self._ctrl_low + (action + 1.0) * 0.5 * (self._ctrl_high - self._ctrl_low)
        if self.head_stabilize and self._neck_pitch_act is not None:
            # neck-pitch axis is world +x: rotating the head by theta about +x gives head_up = (0, -sin t, cos t)
            hu = self.data.xmat[self.head_id].reshape(3, 3)[:, 2]
            tilt_x = np.arctan2(-hu[1], hu[2])
            q_neck = self.data.qpos[self._neck_pitch_qadr]
            i = self._neck_pitch_act
            target[i] = np.clip(q_neck - tilt_x, self._ctrl_low[i], self._ctrl_high[i])
        alpha = 0.3                                     # low-pass on the commanded target
        filtered = self._prev_ctrl + alpha * (target - self._prev_ctrl)
        self.data.ctrl[:] = filtered
        self._prev_ctrl = filtered.copy()
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # ---------------- gait / contact state ----------------
        prev_contact = self.in_contact.copy()
        self.last_contact = prev_contact
        self.in_contact = self._get_foot_contacts()
        touchdown = self.in_contact & ~prev_contact
        td_air_time = np.where(touchdown, self.air_time, 0.0)   # flight time that just ended
        self.air_time = np.where(self.in_contact, 0.0, self.air_time + self.dt)
        self.duty_ema = (
            (1.0 - self.duty_ema_alpha) * self.duty_ema
            + self.duty_ema_alpha * self.in_contact.astype(float)
        )
        n_down = int(self.in_contact.sum())
        moving = float(np.linalg.norm(self.target_vel) > self.moving_thresh)  # gait terms only when commanded

        # ---------------- raw (unweighted) quantities ----------------
        v_local = self.get_local_xy_velocity()
        v_err2 = float(np.sum((v_local - self.target_vel) ** 2))
        cmd_speed = float(np.linalg.norm(self.target_vel))
        # a wider kernel for fast commands keeps a gradient where the robot cannot reach the target
        if cmd_speed <= self.moving_thresh:
            sigma = self.vel_sigma_static                # told to stand: punish any shaking
        else:
            sigma = max(self.vel_sigma, self.vel_sigma_rel * cmd_speed)
        r_velocity = np.exp(-v_err2 / (2.0 * sigma ** 2))
        v_along = (float(np.dot(v_local, self.target_vel) / cmd_speed) if cmd_speed > 1e-8
                   else float(np.linalg.norm(v_local)))
        # Gait terms (support / clearance / air-time) only pay in proportion to real progress along the
        # command, so stepping or shaking on the spot cannot farm them.
        if moving:
            progress = float(np.clip(v_along / min(cmd_speed, self.gait_progress_speed), 0.0, 1.0))
            progress = self.gait_progress_floor + (1.0 - self.gait_progress_floor) * progress
        else:
            progress = 1.0

        foot_h, foot_speed = self._foot_kinematics()
        swing = ~self.in_contact
        r_clearance = float(np.sum(
            swing
            * np.tanh(5.0 * foot_speed)
            * np.exp(-(foot_h - self.swing_height) ** 2 / (2.0 * self.swing_sigma ** 2))
        ))
        r_foot_slip = float(np.sum(self.in_contact * foot_speed ** 2))

        if moving:
            r_support = float(n_down == 1) * progress      # alternate single support
        else:
            r_support = float(n_down == 2)      # stand on both feet
        r_flight = float(n_down == 0)

        r_air = float(np.sum(np.clip(
            td_air_time - self.air_time_min, 0.0, self.air_time_max - self.air_time_min
        )))
        duty_diff = float(abs(self.duty_ema[0] - self.duty_ema[1]))

        local_z = self.data.xmat[self.core_id].reshape(3, 3)[:, 2]
        r_posture = np.exp(-(local_z[0] ** 2 + local_z[1] ** 2) / (2.0 * self.posture_sigma ** 2))
        core_tilt_deg = float(np.degrees(np.arccos(np.clip(local_z[2], -1.0, 1.0))))
        head_up = self.data.xmat[self.head_id].reshape(3, 3)[:, 2]   # world direction of Head_1's local z
        head_tilt2 = float(head_up[0] ** 2 + head_up[1] ** 2)         # sin^2(tilt)
        r_head = 0.5 * np.exp(-head_tilt2 / (2.0 * self.head_sigma ** 2)) \
               + 0.5 * np.exp(-head_tilt2 / (2.0 * self.head_sigma_wide ** 2))
        head_tilt_deg = float(np.degrees(np.arccos(np.clip(head_up[2], -1.0, 1.0))))
        z_core = self.data.xpos[self.core_id][2]
        z_target = self.floor_z + self.stand_height
        r_core_height = np.exp(-((z_core - z_target) ** 2) / 0.01)
        yaw_rate = self.data.cvel[self.core_id][2]       # angular z (world), reference-point independent
        r_yaw = np.exp(-yaw_rate ** 2)

        torque_frac = self.data.actuator_force / self._force_limit
        c_torque = float(np.mean(torque_frac ** 2))
        c_action_rate = float(np.mean((action - self._prev_action) ** 2))
        # clipped so that a fall / violent transient cannot create huge reward outliers
        c_ang_vel = float(min(self.data.qvel[3] ** 2 + self.data.qvel[4] ** 2, 16.0))   # body-frame roll/pitch rate^2
        c_vz = float(min(self.data.qvel[2] ** 2, 1.0))
        self._prev_action[:] = action

        foot_down = bool(n_down > 0)
        hand_down = bool(self._any_contact(self._hand_ids, self._floor_id)) if self.w["contact"] else False

        terminated = not self._is_healthy()
        truncated = False

        # ---------------- weighted terms (sum == reward) ----------------
        w = self.w
        terms = {
            "velocity":     w["velocity"] * r_velocity,
            "alive":        w["alive"],
            "core_height":  w["core_height"] * r_core_height,
            "posture":      w["posture"] * r_posture,
            "yaw_rate":     w["yaw_rate"] * r_yaw,
            "head_level":   w["head_level"] * r_head,
            "support":      w["support"] * r_support,
            "clearance":    w["clearance"] * r_clearance * moving * progress,
            "air_time":     w["air_time"] * r_air * moving * progress,
            "flight":      -w["flight"] * r_flight,
            "duty_sym":    -w["duty_sym"] * duty_diff * moving,
            "foot_slip":   -w["foot_slip"] * r_foot_slip,
            "torque":      -w["torque"] * c_torque,
            "action_rate": -w["action_rate"] * c_action_rate,
            "base_ang_vel": -w["base_ang_vel"] * c_ang_vel,
            "base_vz":     -w["base_vz"] * c_vz,
            "termination": -w["termination"] * float(terminated),
            "contact":      w["contact"] * (1.0 if (foot_down and hand_down) else -1.0),
        }
        terms = {k: float(v) for k, v in terms.items()}
        reward = float(sum(terms.values()))

        info = {
            # per-step reward breakdown; summed to `reward`
            "terms": terms,
            # diagnostics that explain *what the gait looks like*
            "diag": {
                "duty_left": float(self.duty_ema[0]),
                "duty_right": float(self.duty_ema[1]),
                "duty_diff": duty_diff,
                "contact_left": float(self.in_contact[0]),
                "contact_right": float(self.in_contact[1]),
                "single_support": float(n_down == 1),
                "double_support": float(n_down == 2),
                "flight": r_flight,
                "foot_h_left": float(foot_h[0]),
                "foot_h_right": float(foot_h[1]),
                "vel_err": float(np.sqrt(v_err2)),
                # speed along the commanded direction (or total speed if command is 0)
                "vel_along_cmd": v_along,
                "core_height": float(z_core - self.floor_z),
                "head_tilt_deg": head_tilt_deg,
                "core_tilt_deg": core_tilt_deg,
                "progress": progress,
                "act_sat_frac": float(np.mean(np.abs(action) > 0.99)),   # fraction of actuators pinned at +-1
                # + = head nods down, - = looks up (axis is world +x, walking "forward" is world -y)
                "neck_pitch_deg": (0.0 if self._neck_pitch_qadr is None
                                   else float(np.degrees(self.data.qpos[self._neck_pitch_qadr]))),
                "neck_pitch_action": (0.0 if self._neck_pitch_act is None
                                      else float(action[self._neck_pitch_act])),
                # the command that was active for THIS step's reward
                "cmd_state": float(self.cmd_state),     # 0 static, 1 forward, 2 sideways
                "cmd_vx": float(self.target_vel[0]),
                "cmd_vy": float(self.target_vel[1]),
                "cmd_speed": float(np.linalg.norm(self.target_vel)),
            },
            # kept from the old version
            "r_velocity": float(r_velocity),
            "foot_down": foot_down,
            "hand_down": hand_down,
            "local_xy_vel": v_local,
        }
        # The reward above used the command the policy had seen when it chose `action`.
        # A new segment starts with the NEXT observation.
        if self.command_mode == "random" and self._step_count % self.cmd_interval_steps == 0:
            self._sample_command()
            info["cmd_changed"] = True
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            return None
        if self._viewer is None:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._viewer.sync()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


def make_fbot_env(xml_path, fixed_vel=None, episode_seconds=20.0, render_mode=None, **env_kwargs):
    """Build one TimeLimit-wrapped env. fixed_vel=None -> random command schedule."""
    if fixed_vel is not None:
        env_kwargs.update(command_mode="fixed", target_vel=tuple(fixed_vel))
    env = FBotVelocityEnv(xml_path=xml_path, render_mode=render_mode, **env_kwargs)
    max_steps = int(round(episode_seconds / env.dt))      # 20 s / 0.02 s = 1000
    return TimeLimit(env, max_episode_steps=max_steps)


def add_env_args(p: argparse.ArgumentParser):
    """CLI arguments shared by the training and watching scripts."""
    g = p.add_argument_group("environment (must match between training and watching)")
    g.add_argument("--xml", default="FBot_training.xml")
    g.add_argument("--vx", type=float, default=None,
                   help="Give --vx and/or --vy to use a FIXED command; omit both for the random schedule.")
    g.add_argument("--vy", type=float, default=None)
    g.add_argument("--episode_seconds", type=float, default=20.0)
    g.add_argument("--cmd_interval", type=float, default=5.0, help="seconds between command changes")
    g.add_argument("--fwd_vy_min", type=float, default=-2.0)
    g.add_argument("--fwd_vy_max", type=float, default=0.5)
    g.add_argument("--side_vx_min", type=float, default=-0.5)
    g.add_argument("--side_vx_max", type=float, default=0.5)
    g.add_argument("--p_forward", type=float, default=0.9)
    g.add_argument("--p_sideways", type=float, default=0)
    g.add_argument("--p_static", type=float, default=0.1)
    g.add_argument("--head_weight", type=float, default=0.4)
    g.add_argument("--head_stabilize", action="store_true",
                   help="Drive neck pitch with a closed-loop head leveller instead of the policy.")
    g.add_argument("--cmd_scale", type=float, default=1.0,
                   help="Multiplier on both command ranges (1.0 = full range). Training with the "
                        "curriculum overrides the starting value.")
    g.add_argument("--contact_weight", type=float, default=0.0)
    return p


def make_env_from_args(args, render_mode=None):
    fixed = None
    if args.vx is not None or args.vy is not None:
        fixed = (args.vx or 0.0, args.vy or 0.0)
    return make_fbot_env(
        args.xml,
        fixed_vel=fixed,
        episode_seconds=args.episode_seconds,
        render_mode=render_mode,
        contact_weight=args.contact_weight,
        cmd_interval_s=args.cmd_interval,
        fwd_vy_range=(args.fwd_vy_min, args.fwd_vy_max),
        side_vx_range=(args.side_vx_min, args.side_vx_max),
        cmd_state_probs=(args.p_forward, args.p_sideways, args.p_static),
        reward_weights={"head_level": args.head_weight},
        head_stabilize=args.head_stabilize,
        cmd_scale=args.cmd_scale,
    )


def register_env(xml_path: str, episode_seconds: float = 20.0, **env_kwargs):
    """Registers 'FBotVelocity-v0' with gymnasium.make()."""
    model = mujoco.MjModel.from_xml_path(xml_path)
    dt = model.opt.timestep * env_kwargs.get("frame_skip", 10)
    gym.register(
        id="FBotVelocity-v0",
        entry_point=lambda **kw: FBotVelocityEnv(xml_path=xml_path, **{**env_kwargs, **kw}),
        max_episode_steps=int(round(episode_seconds / dt)),
    )
