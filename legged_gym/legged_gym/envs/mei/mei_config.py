"""Mei quadruped configuration for REAL's parkour task."""
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class MEIRoughCfg(LeggedRobotCfg):
    class init_state(LeggedRobotCfg.init_state):
        # Matched to the saved Mei velocity-training configuration.
        pos = [0.0, 0.0, 0.4]
        default_joint_angles = {
            "FL_hip_joint": 0.1, "FR_hip_joint": -0.1,
            "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5, "FR_calf_joint": -1.5,
            "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
        }
        # Local Isaac Lab run used reset_joints_by_scale position_range=(1,1)
        # and velocity_range=(-1,1).
        joint_velocity_range = [-1.0, 1.0]

    class control(LeggedRobotCfg.control):
        control_type = "P"
        stiffness = {"joint": 25.0}
        damping = {"joint": 0.5}
        action_scale = 0.25
        decimation = 4

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/mei/urdf/mei_description.urdf"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf", "base"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1
        # Preserve the existing Mei visual setting; do not mirror the mesh.
        flip_visual_attachments = False

    class rewards(LeggedRobotCfg.rewards):
        # Keep the existing REAL/Go2 parkour reward target and inherited scales.
        soft_dof_pos_limit = 0.9
        base_height_target = 0.27

    class depth(LeggedRobotCfg.depth):
        position = [0.22627609, 0.0175, 0.07215]
        angle = [30.0, 30.0]
        horizontal_fov = 87.0
        original = (48, 27)
        resized = (87, 58)
        near_clip = 0.1
        far_clip = 2.0
        update_interval = 5


class MEIRoughCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ""
        experiment_name = "rough_mei"
