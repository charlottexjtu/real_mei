"""MEI with zero joint velocity on episode reset."""
from .mei_config import MEIRoughCfg


class MeiZeroVelCfg(MEIRoughCfg):
    class init_state(MEIRoughCfg.init_state):
        joint_velocity_range = [0.0, 0.0]
