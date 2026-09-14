from evocap.sandbox import InProcessSandbox


def test_sandbox_runs_clean_code():
    sandbox = InProcessSandbox()
    result = sandbox.run("x = 1 + 1\nlog('done', x=x)\n", {})
    assert result.ok
    assert result.events and result.events[0].tag == "done"
    assert result.events[0].fields == {"x": 2}


def test_sandbox_captures_exception():
    sandbox = InProcessSandbox()
    result = sandbox.run("raise ValueError('boom')\n", {})
    assert not result.ok
    assert "ValueError: boom" in result.stderr


def test_sandbox_times_out():
    sandbox = InProcessSandbox()
    result = sandbox.run("while True:\n    pass\n", {}, timeout_s=0.2)
    assert not result.ok
    assert "Timeout" in result.stderr
