"""PROOF-Loco teacher reward terms adapted to REAL's Isaac Gym environment.

PROOF-Loco source: syw-robotics/proof-loco, BSD-3-Clause. This is not an
identical reproduction: REAL provides waypoint commands and net contact forces
instead of Isaac Lab's velocity-command and contact-history interfaces.
"""
import torch

from .mei_robot import MeiRobot


class MeiProofRobot(MeiRobot):
    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        if len(env_ids):
            standing = torch.rand(len(env_ids), device=self.device) < self.cfg.commands.proof_standing_fraction
            self.commands[env_ids[standing], :2] = 0.0

    def _init_buffers(self):
        super()._init_buffers()
        self.proof_previous_action = torch.zeros_like(self.actions)
        shape = self.feet_air_time.shape
        self.proof_contact = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.proof_air = torch.zeros(shape, device=self.device)
        self.proof_ground = torch.zeros(shape, device=self.device)
        self.proof_last_air = torch.zeros(shape, device=self.device)
        self.proof_last_ground = torch.zeros(shape, device=self.device)
        self.proof_first_contact = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.proof_raw_torques = torch.zeros_like(self.torques)

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if hasattr(self, "proof_previous_action"):
            for name in ("proof_previous_action", "proof_contact", "proof_air",
                         "proof_ground", "proof_last_air", "proof_last_ground",
                         "proof_first_contact", "proof_raw_torques"):
                getattr(self, name)[env_ids] = 0

    def _compute_torques(self, actions):
        # Capture the same P controller's pre-clipping torque, as PROOF does.
        if self.cfg.control.control_type != "P":
            raise ValueError("MeiProofRobot torque reward requires P control")
        error = actions * self.cfg.control.action_scale + self.default_dof_pos_all - self.dof_pos
        if self.cfg.domain_rand.randomize_motor:
            raw = self.motor_strength[0] * self.p_gains * error - self.motor_strength[1] * self.d_gains * self.dof_vel
        else:
            raw = self.p_gains * error - self.d_gains * self.dof_vel
        self.proof_raw_torques[:] = raw
        return torch.clip(raw, -self.torque_limits, self.torque_limits)

    def compute_reward(self):
        contact = self.contact_filt
        landed = contact & ~self.proof_contact
        lifted = ~contact & self.proof_contact
        self.proof_first_contact[:] = landed
        self.proof_last_air[:] = torch.where(landed, self.proof_air + self.dt, self.proof_last_air)
        self.proof_last_ground[:] = torch.where(lifted, self.proof_ground + self.dt, self.proof_last_ground)
        self.proof_air[:] = torch.where(contact, torch.zeros_like(self.proof_air), self.proof_air + self.dt)
        self.proof_ground[:] = torch.where(contact, self.proof_ground + self.dt, torch.zeros_like(self.proof_ground))
        self.proof_contact[:] = contact
        super().compute_reward()
        self.proof_previous_action[:] = self.last_actions

    def _goal_commands(self):
        # REAL commands are forward speed + world-frame waypoint, not PROOF's
        # base-frame vx/vy/yaw command. Turn the waypoint into local velocity.
        direction = self.target_pos_rel / torch.norm(self.target_pos_rel, dim=1, keepdim=True).clamp(min=1e-5)
        speed = self.commands[:, 0]
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        vx = speed * (c * direction[:, 0] + s * direction[:, 1])
        vy = speed * (-s * direction[:, 0] + c * direction[:, 1])
        yaw_error = torch.atan2(torch.sin(self.target_yaw - self.yaw), torch.cos(self.target_yaw - self.yaw))
        yaw_cmd = torch.clamp(0.8 * yaw_error, -1.0, 1.0)
        yaw_cmd = torch.where(speed.abs() > 0.1, yaw_cmd, torch.zeros_like(yaw_cmd))
        return vx, vy, yaw_cmd

    def _reward_proof_tracking_lin_vel(self):
        vx, vy, _ = self._goal_commands()
        actual_x = self.base_lin_vel[:, 0]
        # REAL terrain types 15,16,18,19 correspond to obstacle/gap courses;
        # 17 is its flat parkour terrain. Relax overspeed on obstacle courses.
        parkour = (self.env_class == 15) | (self.env_class == 16) | (self.env_class == 18) | (self.env_class == 19)
        actual_x = torch.where(parkour, torch.minimum(actual_x, vx + 0.1), actual_x)
        error = (vx - actual_x).square() + (vy - self.base_lin_vel[:, 1]).square()
        return torch.exp(-error / 0.25)

    def _reward_proof_tracking_ang_vel(self):
        _, _, yaw_cmd = self._goal_commands()
        return torch.exp(-(yaw_cmd - self.base_ang_vel[:, 2]).square() / 0.25)

    def _reward_proof_lin_vel_z(self):
        return self.base_lin_vel[:, 2].square()

    def _reward_proof_stand_still(self):
        vx, vy, yaw = self._goal_commands()
        cmd_norm = torch.sqrt(vx.square() + vy.square() + yaw.square())
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (cmd_norm < 0.1)

    def _reward_proof_joint_deviation(self):
        return torch.sum((self.dof_pos - self.default_dof_pos).square(), dim=1)

    def _reward_proof_torque_soft_limit(self):
        tau = self.proof_raw_torques.abs().clamp(max=50.0)
        soft = self.cfg.rewards.proof_torque_soft_factor * self.torque_limits
        hard = self.cfg.rewards.proof_torque_hard_factor * self.torque_limits
        return (tau.square() + 50.0 * (tau - soft).clamp(min=0.0).square()
                + 25.0 * tau.square() * (tau >= hard)).sum(dim=1)

    def _reward_proof_joint_power(self):
        return torch.sum(torch.abs(self.torques * self.dof_vel), dim=1)

    def _reward_proof_action_rate(self):
        return torch.sum((self.actions - self.last_actions).square(), dim=1) * (self.episode_length_buf > 1)

    def _reward_proof_action_smoothness(self):
        diff = self.actions - 2.0 * self.last_actions + self.proof_previous_action
        return torch.sum(diff.square(), dim=1) * (self.episode_length_buf > 2)

    def _reward_proof_contacts(self):
        return (torch.norm(self.contact_forces[:, self.penalised_contact_indices], dim=-1) > 1.0).float().sum(dim=1)

    def _reward_proof_feet_air_time(self):
        reward = ((self.proof_last_air - 0.5) * self.proof_first_contact).sum(dim=1)
        return reward * (self.commands[:, 0].abs() > 0.1)

    def _reward_proof_feet_air_time_variance(self):
        variance = self.proof_last_air.clamp(max=0.5).var(dim=1) + self.proof_last_ground.clamp(max=0.5).var(dim=1)
        parkour = (self.env_class == 15) | (self.env_class == 16) | (self.env_class == 18) | (self.env_class == 19)
        return torch.where(parkour, torch.zeros_like(variance), variance)

    def _reward_proof_feet_slide(self):
        foot_velocity = torch.norm(self.rigid_body_states[:, self.feet_indices, 7:9], dim=-1)
        contact = torch.norm(self.contact_forces[:, self.feet_indices], dim=-1) > 1.0
        return (foot_velocity * contact).sum(dim=1)

    def _reward_proof_alive(self):
        return (~self.reset_buf).float()

    def _reward_termination(self):
        return (self.reset_buf & ~self.time_out_buf).float()
