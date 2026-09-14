"""Purpose:
Move the end-effector to a target pose via inverse kinematics, optionally approaching from directly above first.

Usage:
skill = GotoPose(goto_pose=<atomic tool>); skill(pos, quat, z_approach=0.1)

Examples:
>>> skill = GotoPose(goto_pose=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'goto_pose' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['goto_pose']

class GotoPose:
    """Move the end-effector to a target pose via inverse kinematics, optionally approaching from directly above first."""

    def __init__(self, goto_pose):
        self.goto_pose = goto_pose

    def __call__(self, *args, **kwargs):
        return self.goto_pose(*args, **kwargs)


SKILL_CLASS = GotoPose
