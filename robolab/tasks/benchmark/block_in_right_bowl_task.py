# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Added for AgentRobot/MVTOKEN (2026-08-04): the simplest possible instance of the atomic
# pick-and-place motion -- one plain coloured cube, one bowl, nothing else on the table.
# It is the MAIN training task; the RoboLab-authored scenes are used for generalisation.
#
# LEFT/RIGHT are the MVTOKEN base-frame convention (MV_LEFT = -Y, MV_RIGHT = +Y),
# so bowl_left sits at y = -0.17 and bowl_right at y = +0.17 with the block between
# them. Two REAL containers rather than a computed offset, because the oracle places
# into a declared container -- this keeps the spatial instruction honest without
# teaching the planner a new placement mode.
# The scene is rubiks_cube_bowl.usda with the cube's payload swapped for
# objects/basic/orange_block.usd (derived from red_block.usd by recolouring its material),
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
class BlockInRightBowlTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_in_container,
        params={"object": "orange_block", "container": "bowl_right",
                "require_contact_with": True, "require_gripper_detached": True},
    )


@dataclass
class BlockInRightBowlTask(Task):
    contact_object_list = ['orange_block', 'bowl_left', 'bowl_right', 'table']
    scene = import_scene("block_two_bowls.usda", contact_object_list)
    terminations = BlockInRightBowlTerminations
    instruction = {
        "default": "Put the orange block in the right bowl",
        "vague": "Put it in the bowl",
        "specific": "Pick up the orange block and place it inside the bowl on the right",
    }
    episode_length_s: int = 40
    attributes = ['spatial']
    subtasks = [
        pick_and_place(
            object=["orange_block"],
            container="bowl_right",
            logical="all",
            score=1.0,
        )
    ]
