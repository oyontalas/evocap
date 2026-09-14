"""Purpose:
Sample a grasp position/orientation for an object from a natural-language description.

Usage:
skill = SampleGraspPose(sample_grasp_pose=<atomic tool>); pos, quat = skill("red cube")

Examples:
>>> skill = SampleGraspPose(sample_grasp_pose=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'sample_grasp_pose' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['sample_grasp_pose']

class SampleGraspPose:
    """Sample a grasp position/orientation for an object from a natural-language description."""

    def __init__(self, sample_grasp_pose):
        self.sample_grasp_pose = sample_grasp_pose

    def __call__(self, *args, **kwargs):
        return self.sample_grasp_pose(*args, **kwargs)


SKILL_CLASS = SampleGraspPose
