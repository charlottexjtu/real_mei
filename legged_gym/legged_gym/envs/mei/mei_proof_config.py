"""Independent PROOF-Loco-inspired reward experiment for REAL's Mei task.

Reward coefficients originate in PROOF-Loco's Go2 heightmap teacher config
(BSD-3-Clause). REAL's waypoint commands and Isaac Gym sensor interfaces
require explicit adaptations; see mei_proof_robot.py.
"""
from .mei_config import MEIRoughCfg, MEIRoughCfgPPO


class MeiProofCfg(MEIRoughCfg):
    class commands(MEIRoughCfg.commands):
        # REAL's non-curriculum speed range starts at 0.3 m/s, so PROOF's
        # stand-still reward otherwise never runs. Preserve the moving speed
        # range and sample a small number of stationary command intervals.
        proof_standing_fraction = 0.1

    class rewards(MEIRoughCfg.rewards):
        # Replace, rather than inherit, the REAL reward scale list.
        class scales:
            proof_tracking_lin_vel = 1.5
            proof_tracking_ang_vel = 1.0
            proof_lin_vel_z = -1.0
            ang_vel_xy = -0.05
            proof_stand_still = -1.0
            hip_pos = -0.2
            proof_joint_deviation = -0.0025
            dof_acc = -2.5e-7
            proof_torque_soft_limit = -1.0e-4
            proof_joint_power = -2.0e-5
            dof_pos_limits = -10.0
            proof_action_rate = -0.01
            proof_action_smoothness = -0.01
            proof_contacts = -1.0
            proof_feet_air_time = 0.5
            proof_feet_air_time_variance = -0.1
            feet_stumble = -0.5
            proof_feet_slide = -0.025
            proof_alive = 0.1
            termination = -100.0

        only_positive_rewards = False
        tracking_sigma = 0.25
        # Go2's nominal 30 Nm cannot be assumed for Mei; use the loaded URDF
        # per-joint effort limits as the simulation reference instead.
        proof_torque_soft_factor = 0.8
        proof_torque_hard_factor = 0.95


class MeiProofCfgPPO(MEIRoughCfgPPO):
    class runner(MEIRoughCfgPPO.runner):
        experiment_name = "mei_proof_reward"
