"""Purpose:
Estimate a per-pixel relative monocular depth map for an RGB image (Depth Anything 3 client skill).

Usage:
skill = EstimateDepth(estimate_depth=<atomic tool>); skill(image)

Examples:
>>> skill = EstimateDepth(estimate_depth=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'estimate_depth' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['estimate_depth']

class EstimateDepth:
    """Estimate a per-pixel relative monocular depth map for an RGB image (Depth Anything 3 client skill)."""

    def __init__(self, estimate_depth):
        self.estimate_depth = estimate_depth

    def __call__(self, *args, **kwargs):
        return self.estimate_depth(*args, **kwargs)


SKILL_CLASS = EstimateDepth
