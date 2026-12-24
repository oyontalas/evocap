import os
from pathlib import Path
import subprocess
import sys


def test_mock_errors_are_repeatable_across_interpreters():
    code = """
from evocap.llm.mock import MockContext, MockLLMClient

client = MockLLMClient(clean_templates={"task": "ok"}, bug_modes=[("fail", lambda _: "fail")])
for seed in range(32):
    print(client.complete([], mock_context=MockContext("task", seed)))
"""

    def run(hash_seed):
        return subprocess.check_output(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
            text=True,
        ).splitlines()

    first = run(1)
    assert set(first) == {"ok", "fail"}
    assert first == run(2)
