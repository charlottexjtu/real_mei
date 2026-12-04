"""REAL Mei environment: robot reset and simulated depth pipeline."""
import numpy as np
import torch
import torch.nn.functional as F
from isaacgym import gymtorch
from isaacgym.torch_utils import torch_rand_float
from legged_gym.envs.base.legged_robot import LeggedRobot


class MeiRobot(LeggedRobot):
    def _reset_dofs(self, env_ids):
        """Match the reference Mei run: default pose, velocity in [-1, 1]."""
        self.dof_pos[env_ids] = self.default_dof_pos
        low, high = self.cfg.init_state.joint_velocity_range
        self.dof_vel[env_ids] = torch_rand_float(
            low, high, (len(env_ids), self.num_dof), device=self.device
        )
        ids = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(ids), len(ids)
        )

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if hasattr(self, "_mei_mask_remaining"):
            ids = env_ids.detach().cpu().numpy()
            self._mei_mask_remaining[ids] = 0

    def process_depth_image(self, depth_image, env_id):
        # Base PROOF/vanilla camera pipeline, adapted to REAL's per-env depth
        # callback. Block artifacts use hard-edged rectangles, an approximation
        # of LocoLab's interpolated artifact masks. Source: BSD-3-Clause
        # https://github.com/syw-robotics/proof-loco/blob/main/source/proof_parkour/proof_parkour/tasks/locomotion/parkour/config/vanilla_vision_parkour_env_cfg.py
        if not hasattr(self, "_mei_mask_remaining"):
            self._mei_mask_remaining = np.zeros(self.num_envs, dtype=np.int32)
            self._mei_mask_width = np.zeros(self.num_envs, dtype=np.int32)
            self._mei_mask_side = np.zeros(self.num_envs, dtype=np.int32)
            self._mei_mask_value = np.zeros(self.num_envs, dtype=np.float32)

        # Isaac Gym depth is negative; ray misses (-inf) correspond to 2 m.
        depth = torch.nan_to_num(-depth_image, nan=2.0, posinf=2.0, neginf=0.0)
        depth = torch.clamp(depth, 0.0, 2.0)[2:-2, 2:-2]
        if not hasattr(self, "_mei_blur_kernel"):
            coords = torch.arange(-1, 2, device=depth.device, dtype=depth.dtype)
            weights = torch.exp(-0.5 * coords.square())
            kernel = weights[:, None] * weights[None, :]
            self._mei_blur_kernel = (kernel / kernel.sum()).view(1, 1, 3, 3)
        depth = F.conv2d(F.pad(depth[None, None], (1, 1, 1, 1), mode="reflect"), self._mei_blur_kernel)[0, 0]

        # Source: 1e-4 seed probability/pixel; patch dimensions N(2, 0.5)
        # pixels and values 0 or 1 metre, before depth normalization.
        height, width = depth.shape
        seeds = np.argwhere(np.random.random((height, width)) < 0.0001)
        for y, x in seeds:
            h = max(1, int(round(np.random.normal(2.0, 0.5))))
            w = max(1, int(round(np.random.normal(2.0, 0.5))))
            y0, x0 = max(0, y - h // 2), max(0, x - w // 2)
            depth[y0:min(height, y0 + h), x0:min(width, x0 + w)] = float(np.random.randint(2))

        depth = (torch.clamp(depth, 0.1, 2.0) - 0.1) / 1.9
        if self._mei_mask_remaining[env_id] == 0 and np.random.random() < 0.02:
            self._mei_mask_side[env_id] = np.random.randint(2)
            self._mei_mask_width[env_id] = np.random.randint(0, 9)
            self._mei_mask_value[env_id] = float(np.random.randint(2))
            self._mei_mask_remaining[env_id] = np.random.randint(2, 11)
        if self._mei_mask_remaining[env_id] > 0:
            n = int(self._mei_mask_width[env_id])
            if n > 0:
                if self._mei_mask_side[env_id] == 0:
                    depth[:, :n] = float(self._mei_mask_value[env_id])
                else:
                    depth[:, -n:] = float(self._mei_mask_value[env_id])
            self._mei_mask_remaining[env_id] -= 1

        # PROOF's 23x44 image is resized only to satisfy REAL's 58x87 CNN;
        # centering converts PROOF's [0,1] to REAL's [-0.5,0.5].
        depth = F.interpolate(depth[None, None], size=(58, 87), mode="bilinear", align_corners=False)[0, 0]
        return depth - 0.5

    def update_depth_buffer(self):
        # 20 Hz cannot be sampled exactly at every 0.02 s policy step. Alternate
        # 0.04 and 0.06 s, giving 20 Hz on average. Parent step emits the
        # previous sampled frame every 5 steps (10 Hz); exact history and noise
        # semantics are not identical to the source RayCaster pipeline.
        if not self.cfg.depth.use_camera or getattr(self.cfg.depth, "blind", False):
            return
        if self.depth_rand_enabled:
            raise RuntimeError("Mei camera cadence currently requires depth_rand.enabled=False")
        if self.global_counter % 5 not in (0, 2):
            return
        original_interval = self.cfg.depth.update_interval
        try:
            self.cfg.depth.update_interval = 1
            super().update_depth_buffer()
        finally:
            self.cfg.depth.update_interval = original_interval

