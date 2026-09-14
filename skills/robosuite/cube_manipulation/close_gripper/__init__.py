"""Purpose:
Close the gripper fully (grasp).

Usage:
skill = CloseGripper(); skill()

Examples:
>>> skill = CloseGripper()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# kind=code level=1 status=stable dependencies=['close_gripper']

class CloseGripper:
    """Close the gripper fully (grasp)."""

    def __init__(self, close_gripper):
        self.close_gripper = close_gripper

    def __call__(self, *args, **kwargs):
        return self.close_gripper(*args, **kwargs)


SKILL_CLASS = CloseGripper
