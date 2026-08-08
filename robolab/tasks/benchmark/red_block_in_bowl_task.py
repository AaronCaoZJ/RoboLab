# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Added for AgentRobot/MVTOKEN (2026-08-04): the simplest possible instance of the atomic
# pick-and-place motion -- one plain coloured cube, one bowl, nothing else on the table.
# It is a GENERALISATION variant of the main task: identical geometry, different
# object colour, so it isolates appearance from motion.
#
# The scene is rubiks_cube_bowl.usda with the cube's payload swapped for
# objects/basic/red_block.usd (derived from red_block.usd by recolouring its material),
# so the geometry, the table and the bowl are identical to the validated RubiksCubeTask --
# only the object's appearance changes. Keeping the geometry fixed is deliberate: the
# grasp calibration (FLANGE_TO_FINGERTIP_M) and the carry/drop heights were measured
# against this exact cube size.

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_in_container, pick_and_place
from robolab.core.task.task import Task


@configclass
class RedBlockInBowlTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_in_container,
        params={"object": "red_block", "container": "bowl",
                "require_contact_with": True, "require_gripper_detached": True},
    )


@dataclass
class RedBlockInBowlTask(Task):
    contact_object_list = ["red_block", "bowl", "table"]
    scene = import_scene("red_block_bowl.usda", contact_object_list)
    terminations = RedBlockInBowlTerminations
    instruction = {
        "default": "Put the red block in the bowl",
        "vague": "Put it in the bowl",
        "specific": "Pick up the red block on the table and place it inside the bowl",
    }
    episode_length_s: int = 40
    attributes = ['color']
    subtasks = [
        pick_and_place(
            object=["red_block"],
            container="bowl",
            logical="all",
            score=1.0,
        )
    ]
