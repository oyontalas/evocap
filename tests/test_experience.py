import tempfile
from pathlib import Path

from evocap.core.types import Trajectory
from evocap.experience.analysis import TrajectoryAnalyzer
from evocap.experience.manager import TrajectoryStore
from evocap.llm.mock import MockLLMClient

# Principle-related behavior (dedup-by-merge, retrieval, outcome bookkeeping)
# now lives on SkillLibrary as TEXT-kind SkillRecords -- see
# test_skills.py's test_skill_library_upsert_principle_dedups_similar /
# test_skill_library_retrieve_and_record_principle_outcome. This module only
# covers raw trajectory-history storage and offline batch analysis.


def test_trajectory_store_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trajectories.json"
        store = TrajectoryStore(path)
        traj = store.new_trajectory(
            task_name="cube_stack", seed=0, code="pass", success=True, reward=1.0, error=None
        )
        store.save()

        store2 = TrajectoryStore(path)
        assert traj.trajectory_id in store2.trajectories
        assert store2.trajectories[traj.trajectory_id].task_name == "cube_stack"


def test_trajectory_store_recent_trajectories_filters_and_orders():
    with tempfile.TemporaryDirectory() as tmp:
        store = TrajectoryStore(Path(tmp) / "trajectories.json")
        for i in range(3):
            store.new_trajectory(task_name="cube_stack", seed=i, code="pass", success=True, reward=1.0, error=None)
        store.new_trajectory(task_name="cube_lift", seed=0, code="pass", success=True, reward=1.0, error=None)

        recent = store.recent_trajectories("cube_stack")
        assert len(recent) == 3
        assert all(t.task_name == "cube_stack" for t in recent)
        assert len(store.recent_trajectories()) == 4


def test_trajectory_analyzer_clusters_and_hypothesizes():
    trajs = [
        Trajectory(
            trajectory_id=f"t{i}", task_name="cube_stack", seed=i, code="goto_pose()\nclose_gripper()\n",
            success=False, reward=0.0, error="ValueError: wrong axis",
        )
        for i in range(3)
    ] + [
        Trajectory(
            trajectory_id="t_ok", task_name="cube_stack", seed=99, code="goto_pose()\nopen_gripper()\n",
            success=True, reward=1.0, error=None,
        )
    ]
    analyzer = TrajectoryAnalyzer(MockLLMClient())
    result = analyzer.analyze("cube_stack", trajs)
    assert result.num_trajectories == 4
    assert result.failure_clusters
    assert result.hypotheses
