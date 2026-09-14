import tempfile

from benchmark.mock_fixtures import CUBE_CANNED_SKILL_PROPOSALS
from evocap.core.types import Trajectory
from evocap.evolver import Evolver
from evocap.llm.mock import MockLLMClient
from evocap.skills.library import SkillLibrary

ATOMIC = {"goto_pose", "close_gripper", "open_gripper", "get_object_pose", "sample_grasp_pose"}


def _mock_llm() -> MockLLMClient:
    return MockLLMClient(canned_skill_proposals=CUBE_CANNED_SKILL_PROPOSALS)

_STACK_CODE = """import numpy as np
_, _, base_ext = get_object_pose("green cube", return_bbox_extent=True)
_, _, top_ext = get_object_pose("red cube", return_bbox_extent=True)
pick_pos, pick_quat = sample_grasp_pose("red cube")
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
lift_pos = pick_pos.copy()
lift_pos[2] += 0.15
goto_pose(lift_pos, pick_quat)
base_pos, _, _ = get_object_pose("green cube")
place_pos = base_pos.copy()
place_pos[2] = base_pos[2] + base_ext[2] + top_ext[2]
place_quat = np.array([0.0, 0.0, 1.0, 0.0])
goto_pose(place_pos, place_quat, z_approach=0.1)
open_gripper()
"""


def _traj(task_name: str, code: str, success: bool = True) -> Trajectory:
    return Trajectory(
        trajectory_id="t1", task_name=task_name, seed=0, code=code, success=success, reward=1.0, error=None
    )


def test_review_trajectory_skips_failures():
    lib = SkillLibrary(tempfile.mkdtemp(), atomic_tool_names=ATOMIC)
    evolver = Evolver(_mock_llm())
    decision = evolver.review_trajectory(_traj("cube_stack", _STACK_CODE, success=False), library=lib)
    assert decision.action == "skip"
    assert not lib.records


def test_review_trajectory_creates_new_skill_when_library_empty():
    lib = SkillLibrary(tempfile.mkdtemp(), atomic_tool_names=ATOMIC)
    evolver = Evolver(_mock_llm())
    decision = evolver.review_trajectory(_traj("cube_stack", _STACK_CODE), library=lib)
    assert decision.action == "create"
    assert decision.skill_name in lib.records
    record = lib.records[decision.skill_name]
    assert record.class_name  # a real class was extracted
    assert record.dependencies  # depends on at least one atomic tool
    assert all(d in ATOMIC for d in record.dependencies)


def test_review_trajectory_merges_similar_skill_across_tasks():
    lib = SkillLibrary(tempfile.mkdtemp(), atomic_tool_names=ATOMIC)
    evolver = Evolver(_mock_llm())
    d1 = evolver.review_trajectory(_traj("cube_stack", _STACK_CODE), library=lib)
    assert d1.action == "create"

    tower_code = (
        "import numpy as np\n\n"
        "def _stack(top_name, base_name):\n"
        "    _, _, base_ext = get_object_pose(base_name, return_bbox_extent=True)\n"
        "    _, _, top_ext = get_object_pose(top_name, return_bbox_extent=True)\n"
        "    pick_pos, pick_quat = sample_grasp_pose(top_name)\n"
        "    goto_pose(pick_pos, pick_quat, z_approach=0.12)\n"
        "    close_gripper()\n"
        "    lift_pos = pick_pos.copy()\n"
        "    lift_pos[2] += 0.18\n"
        "    goto_pose(lift_pos, pick_quat)\n"
        "    base_pos, _, _ = get_object_pose(base_name)\n"
        "    place_pos = base_pos.copy()\n"
        "    place_pos[2] = base_pos[2] + base_ext[2] + top_ext[2]\n"
        "    place_quat = np.array([0.0, 0.0, 1.0, 0.0])\n"
        "    goto_pose(place_pos, place_quat, z_approach=0.12)\n"
        "    open_gripper()\n\n"
        '_stack("red cube", "blue cube")\n'
        '_stack("green cube", "red cube")\n'
    )
    d2 = evolver.review_trajectory(_traj("cube_tower", tower_code), library=lib)
    assert d2.action == "modify"
    assert d2.skill_name == d1.skill_name
    record = lib.records[d1.skill_name]
    assert set(record.source_tasks) == {"cube_stack", "cube_tower"}
    assert record.occurrences == 2


def test_verify_skill_promotes_on_high_success_rate():
    lib = SkillLibrary(tempfile.mkdtemp(), atomic_tool_names=ATOMIC)
    evolver = Evolver(_mock_llm(), verify_min_trials=3, verify_success_rate=0.6, stable_min_tasks=2)
    decision = evolver.review_trajectory(_traj("cube_stack", _STACK_CODE), library=lib)
    record = lib.records[decision.skill_name]

    evolver.verify_skill(record, num_trials=3, run_trial_fn=lambda i: True)
    assert record.status.value == "verified"

    record.source_tasks = ("cube_stack", "cube_tower")
    evolver.verify_skill(record, num_trials=1, run_trial_fn=lambda i: True)
    assert record.status.value == "stable"


def test_verify_skill_does_not_promote_on_low_success_rate():
    lib = SkillLibrary(tempfile.mkdtemp(), atomic_tool_names=ATOMIC)
    evolver = Evolver(_mock_llm(), verify_min_trials=3, verify_success_rate=0.6)
    decision = evolver.review_trajectory(_traj("cube_stack", _STACK_CODE), library=lib)
    record = lib.records[decision.skill_name]

    evolver.verify_skill(record, num_trials=3, run_trial_fn=lambda i: False)
    assert record.status.value == "candidate"
