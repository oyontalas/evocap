from tools.base import ToolRegistry


def sample_tool(x: int, y: int = 1) -> int:
    """Add two numbers.

    Args:
        x: first number
        y: second number
    """
    return x + y


def test_tool_registry_register_and_bind():
    registry = ToolRegistry()
    registry.register(sample_tool, examples=("sample_tool(1, 2)",))
    assert registry.names() == ["sample_tool"]

    ns: dict = {}
    registry.bind_into_namespace(ns)
    assert ns["sample_tool"](2, 3) == 5

    doc = registry.prompt_doc()
    assert "sample_tool" in doc
    assert "Add two numbers." in doc
    assert "sample_tool(1, 2)" in doc


def test_tool_registry_override_name():
    registry = ToolRegistry()
    registry.register(sample_tool, name="renamed_tool")
    assert registry.get("renamed_tool") is not None
    assert registry.get("sample_tool") is None
