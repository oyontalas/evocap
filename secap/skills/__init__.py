"""Evolving skill library for SeCAP.

Automatically extracts reusable functions from successful trial code,
tracks usage frequency, and promotes popular skills for injection into
future trials.

The skill library is shared between the ExecutorAgent (which reads promoted
skills for code generation) and the SummarizerAgent (which writes new skills
extracted from successful code).
"""

from secap.skills.library import Skill, SkillLibrary

__all__ = ["Skill", "SkillLibrary"]
