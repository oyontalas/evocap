"""Purpose:
Move the end-effector to a target pose via inverse kinematics, optionally approaching from directly above first.

Usage:
skill = GotoPose(); skill(pos, quat, z_approach=0.1)

Examples:
>>> skill = GotoPose()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# kind=code level=1 status=stable dependencies=['goto_pose']

class GotoPose:
    """Move the end-effector to a target pose via inverse kinematics, optionally approaching from directly above first."""

    def __init__(self, goto_pose):
        self.goto_pose = goto_pose

    def __call__(self, *args, **kwargs):
        return self.goto_pose(*args, **kwargs)


SKILL_CLASS = GotoPose
