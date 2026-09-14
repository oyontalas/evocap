"""Purpose:
Open the gripper fully.

Usage:
skill = OpenGripper(); skill()

Examples:
>>> skill = OpenGripper()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying privileged atomic tool's correctness (ground-truth simulator state, no perception in the loop).
"""

# kind=code level=1 status=stable dependencies=['open_gripper']

class OpenGripper:
    """Open the gripper fully."""

    def __init__(self, open_gripper):
        self.open_gripper = open_gripper

    def __call__(self, *args, **kwargs):
        return self.open_gripper(*args, **kwargs)


SKILL_CLASS = OpenGripper
