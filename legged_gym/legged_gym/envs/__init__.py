# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from .base.legged_robot import LeggedRobot
from .go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO

from legged_gym.utils.task_registry import task_registry

task_registry.register("go2", LeggedRobot, GO2RoughCfg(), GO2RoughCfgPPO())

from .mei.mei_config import MEIRoughCfg, MEIRoughCfgPPO
from .mei.mei_robot import MeiRobot

task_registry.register("mei", MeiRobot, MEIRoughCfg(), MEIRoughCfgPPO())

from .mei.mei_proof_config import MeiProofCfg, MeiProofCfgPPO
from .mei.mei_proof_robot import MeiProofRobot
task_registry.register("mei_proof", MeiProofRobot, MeiProofCfg(), MeiProofCfgPPO())

# This optional variant may not be present in every checkout.
from importlib.util import find_spec
if find_spec(__name__ + ".mei.mei_proof_v2_config") and find_spec(__name__ + ".mei.mei_proof_v2_robot"):
    from .mei.mei_proof_v2_config import MeiProofV2Cfg, MeiProofV2CfgPPO
    from .mei.mei_proof_v2_robot import MeiProofV2Robot
    task_registry.register("mei_proof_v2", MeiProofV2Robot, MeiProofV2Cfg(), MeiProofV2CfgPPO())

from .mei.mei_real_proof_config import MeiRealProofCfg, MeiRealProofCfgPPO
from .mei.mei_real_proof_robot import MeiRealProofRobot
task_registry.register("mei_real_proof", MeiRealProofRobot, MeiRealProofCfg(), MeiRealProofCfgPPO())

from .mei.mei_zero_vel_config import MeiZeroVelCfg
task_registry.register("mei_zero_vel", MeiRobot, MeiZeroVelCfg(), MEIRoughCfgPPO())
