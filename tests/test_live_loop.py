from unittest.mock import Mock

import pytest

from evocap.agents.orchestrator import SelfImprovementLoop
from evocap.core.types import PrincipleKind, SkillDoc, SkillRecord, SkillStatus, TaskSpec
from scripts.run_training import Args, FixedProgram, main
from tools.base import ToolRegistry


def make_loop(tmp_path, responses):
    env = Mock()
    env.reset.return_value = ({}, {"init_state_index": 5})
    env.task_completed.return_value = True
    env.compute_reward.return_value = 1.0
    task = TaskSpec("demo", lambda *a, **kw: env, "Do a test", platform="test")
    llm = Mock()
    llm.complete.side_effect = responses
    loop = SelfImprovementLoop(
        llm, tmp_path, task_lookup=lambda name: task,
        tool_registry_factory=Mock(side_effect=lambda *a: ToolRegistry()),
        skill_root_base=tmp_path / "skills", enable_skill_io_logging=False,
        max_debug_attempts=1, verify_num_trials=3,
    )
    return loop, task, env


def test_retry_rebuilds_controllers_and_restarts_same_scene(tmp_path):
    loop, task, env = make_loop(tmp_path, ["raise RuntimeError('terminated')", "pass"])
    traj = loop.run_trial(task, 55, freeze=True)
    assert traj.success and traj.num_attempts == 2
    assert [call.kwargs for call in env.reset.call_args_list] == [{"seed": 55}, {"seed": 55}]
    assert loop.tool_registry_factory.call_count == 2
    assert loop.history.trials[0].init_state_index == 5
    env.close.assert_called_once()


def test_failed_initialization_releases_environment(tmp_path):
    loop, task, env = make_loop(tmp_path, [])
    env.reset.side_effect = RuntimeError("reset failed")
    with pytest.raises(RuntimeError, match="reset failed"):
        loop.run_trial(task, 55)
    env.close.assert_called_once()


def test_candidate_needs_actual_calls_and_principles_are_excluded(tmp_path):
    loop, task, env = make_loop(tmp_path, ["pass", "Move()()", "Move()()"])
    library = loop.skills_for(task)
    record = SkillRecord(
        name="move", code="class Move:\n    def __call__(self):\n        return True",
        doc=SkillDoc(purpose="move", usage="Move()()", tests="demo"), source_tasks=(task.name,),
    )
    library.upsert(record)
    library.upsert_principle("Remember this", PrincipleKind.GUIDING, task_name=task.name)
    loop.verify_pending_skills(0)
    assert [t.target_called for t in loop.history.trials] == [False, True, True]
    assert all(t.verification_target == "move" for t in loop.history.trials)
    assert record.trial_attempts == record.trial_successes == 2
    assert record.status == SkillStatus.CANDIDATE
    assert len(loop.history.verifications) == 1
    assert loop.history.verifications[0].successes == 2
    assert loop.llm.complete.call_count == 3


def test_replay_preserves_program_and_cannot_train(tmp_path):
    path = tmp_path / "fixed.py"
    path.write_text("RESULT = 42\n")
    assert FixedProgram(path).complete([]) == "RESULT = 42"
    with pytest.raises(ValueError, match="Replay needs"):
        main(Args(replay_program=path, num_rounds=1, tasks=("cube_lift",)))
    path.write_text("  ")
    with pytest.raises(ValueError, match="non-empty"):
        FixedProgram(path)
