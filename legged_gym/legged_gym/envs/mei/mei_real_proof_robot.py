"""MEI environment using REAL rewards and selected PROOF-inspired terms.

The existing MeiProofRobot supplies contact timers and the three selected
PROOF-inspired reward functions, adapted from Isaac Lab to Isaac Gym.
"""
import torch
from .mei_robot import MeiRobot
from .mei_proof_robot import MeiProofRobot


class MeiRealProofRobot(MeiProofRobot):
    def _init_buffers(self):
        super()._init_buffers()
        self.stuck_elapsed = torch.zeros(self.num_envs, device=self.device)
        self.stuck_reset_triggered = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_commands(self, env_ids):
        # Keep REAL/MEI's original distribution. MeiProofRobot adds 10% zero
        # commands, which would otherwise change the task beyond the rewards.
        return MeiRobot._resample_commands(self, env_ids)

    def _update_stuck_reset(self):
        """Mark continuous low-motion stalls, excluding stationary/turning goals."""
        self.stuck_reset_triggered.zero_()
        cfg = self.cfg.stuck_reset
        if not cfg.enabled:
            self.stuck_elapsed.zero_()
            return
        commanded = self.commands[:, 0].abs() > cfg.min_command_speed
        slow = torch.norm(self.base_lin_vel[:, :2], dim=1) < cfg.max_linear_speed
        not_turning = self.base_ang_vel[:, 2].abs() < cfg.max_yaw_rate
        far_from_goal = torch.norm(self.target_pos_rel, dim=1) > self.cfg.env.next_goal_threshold
        stalled = commanded & slow & not_turning & far_from_goal & ~self.reset_buf
        self.stuck_elapsed[:] = torch.where(stalled, self.stuck_elapsed + self.dt,
                                            torch.zeros_like(self.stuck_elapsed))
        self.stuck_reset_triggered[:] = stalled & (self.stuck_elapsed >= cfg.duration_s)
        self.reset_buf |= self.stuck_reset_triggered

    def check_termination(self):
        super().check_termination()
        self._update_stuck_reset()

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        stuck_fraction = self.stuck_reset_triggered[env_ids].float().mean()
        super().reset_idx(env_ids)
        self.stuck_elapsed[env_ids] = 0.0
        self.stuck_reset_triggered[env_ids] = False
        # The runner logs episode fields to W&B under Episode_rew/.
        self.extras["episode"]["stuck_reset_fraction"] = stuck_fraction
