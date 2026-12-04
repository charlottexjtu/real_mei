"""Working server REAL reward plus a few cautious PROOF-inspired terms.

The base reward code was checked against the W&B snapshot for the successful
Go2 experiment teacher-dofnbaseheight (run 37cnzukc). MEI-specific robot,
control and terrain settings remain inherited from MEIRoughCfg.
"""
from .mei_config import MEIRoughCfg, MEIRoughCfgPPO


class MeiRealProofCfg(MEIRoughCfg):
    class stuck_reset:
        # Reset after continuously being unable to move for this duration.
        enabled = True
        duration_s = 3.0
        min_command_speed = 0.1  # m/s
        max_linear_speed = 0.1  # m/s
        max_yaw_rate = 0.3  # rad/s; allow turning in place

    class rewards(MEIRoughCfg.rewards):
        class scales(MEIRoughCfg.rewards.scales):
            # PROOF action smoothness and foot slide coefficients.  Use a smaller
            # air-time coefficient than PROOF's 0.5 for the first comparison.
            #proof_action_smoothness = -0.01
            #proof_feet_slide = -0.025
            proof_feet_air_time = 0.5 
            proof_feet_air_time_variance = -0.1

class MeiRealProofCfgPPO(MEIRoughCfgPPO):
    class runner(MEIRoughCfgPPO.runner):
        experiment_name = "mei_real_proof"
