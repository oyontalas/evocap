"""Purpose:
Sample a top-down grasp position/orientation for an object from a natural-language/scene-object-name description.

Usage:
skill = SampleGraspPose(); pos, quat = skill("alphabet_soup")

Examples:
>>> skill = SampleGraspPose()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying privileged atomic tool's correctness (ground-truth simulator state, no perception in the loop).
"""

# kind=code level=1 status=stable dependencies=['sample_grasp_pose']

class SampleGraspPose:
    """Sample a top-down grasp position/orientation for an object from a natural-language/scene-object-name description."""

    def __init__(self, sample_grasp_pose):
        self.sample_grasp_pose = sample_grasp_pose

    def __call__(self, *args, **kwargs):
        return self.sample_grasp_pose(*args, **kwargs)


SKILL_CLASS = SampleGraspPose
