import tempfile

import pytest

from evocap.core.types import PrincipleKind, SkillDoc, SkillRecord, SkillStatus
from evocap.skills.extractor import called_names_in_snippet, extract_top_level_functions
from evocap.skills.graph import CycleError, SkillGraph
from evocap.skills.library import SkillLibrary


def _class_name(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_"))


def _record(name: str, deps: tuple[str, ...] = ()) -> SkillRecord:
    """A minimal, constructor-injected skill class -- ``dependencies``
    becomes ``__init__``'s parameter list; ``__call__`` just calls through
    each in turn and returns the last result (good enough to exercise
    persistence/graph/injection wiring in tests)."""
    cls = _class_name(name)
    init_params = ", ".join(deps)
    init_body = "\n".join(f"        self.{d} = {d}" for d in deps) or "        pass"
    call_body = "\n".join(f"        self.{d}()" for d in deps) or "        return None"
    code = f"class {cls}:\n    def __init__(self, {init_params}):\n{init_body}\n\n    def __call__(self):\n{call_body}\n"
    return SkillRecord(name=name, code=code, doc=SkillDoc(purpose="p", usage="u", tests="t"))


def test_extract_top_level_functions_finds_calls():
    code = "def foo(x):\n    goto_pose(x)\n    bar(x)\n"
    funcs = extract_top_level_functions(code)
    assert len(funcs) == 1
    assert funcs[0].name == "foo"
    assert funcs[0].called_names == frozenset({"goto_pose", "bar"})


def test_called_names_in_snippet_ignores_attribute_calls():
    code = "import numpy as np\nx = np.array([1, 2])\nfoo(x)\n"
    assert called_names_in_snippet(code) == frozenset({"foo"})


def test_skill_graph_computes_levels():
    graph = SkillGraph()
    graph.set_atomic_names({"goto_pose"})
    graph.upsert_node("pick", {"goto_pose"})
    graph.upsert_node("pick_and_place", {"pick", "goto_pose"})
    assert graph.level_of("pick") == 1
    assert graph.level_of("pick_and_place") == 2


def test_skill_graph_rejects_cycles():
    graph = SkillGraph()
    graph.upsert_node("a", {"b"})
    with pytest.raises(CycleError):
        graph.upsert_node("b", {"a"})


def test_skill_library_persists_and_reloads():
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp, atomic_tool_names={"goto_pose"})
        lib.upsert(_record("pick", deps=("goto_pose",)))
        lib.save()

        lib2 = SkillLibrary(tmp, atomic_tool_names={"goto_pose"})
        assert lib2.get("pick") is not None
        assert lib2.get("pick").level == 1
        assert lib2.get("pick").class_name == "Pick"
        assert (lib2.root / "pick" / "__init__.py").exists()


def test_skill_library_search_similar():
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp)
        r = _record("stack_on")
        r.doc = SkillDoc(purpose="Stack one cube on another cube", usage="stack_on(a, b)", tests="t")
        lib.upsert(r)
        hits = lib.search_similar("stack a cube on top of another")
        assert hits and hits[0][0].name == "stack_on"


def test_skill_library_inject_into_namespace_respects_topo_order():
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp, atomic_tool_names={"goto_pose"})
        base = SkillRecord(
            name="base_fn",
            code=(
                "class BaseFn:\n"
                "    def __init__(self):\n"
                "        pass\n\n"
                "    def __call__(self):\n"
                "        return 1\n"
            ),
            doc=SkillDoc(purpose="p", usage="u", tests="t"),
        )
        composite = SkillRecord(
            name="composite_fn",
            code=(
                "class CompositeFn:\n"
                "    def __init__(self, base_fn):\n"
                "        self.base_fn = base_fn\n\n"
                "    def __call__(self):\n"
                "        return self.base_fn() + 1\n"
            ),
            doc=SkillDoc(purpose="p", usage="u", tests="t"),
        )
        lib.upsert(base)
        lib.upsert(composite)
        assert lib.get("composite_fn").dependencies == ("base_fn",)
        assert lib.get("composite_fn").level == 2

        # inject_into_namespace binds each skill's *class* (keyed by its
        # class_name), never a pre-built instance -- the caller (here,
        # standing in for LLM-generated code) constructs instances itself
        # via constructor injection, in dependency order.
        ns: dict = {"goto_pose": lambda: None}
        bound = lib.inject_into_namespace(ns)
        assert set(bound) == {"base_fn", "composite_fn"}
        assert "BaseFn" in ns and "CompositeFn" in ns
        assert "base_fn" not in ns and "composite_fn" not in ns  # not the snake_case name

        base_instance = ns["BaseFn"]()
        composite_instance = ns["CompositeFn"](base_fn=base_instance)
        assert composite_instance() == 2

        # Also genuinely importable, not just bound in the sandbox namespace.
        import sys

        assert "composite_fn" in sys.modules
        assert sys.modules["composite_fn"].SKILL_CLASS.__name__ == "CompositeFn"


def test_skill_library_inject_into_namespace_auto_wires_atomic_tool_deps():
    """A skill whose sole constructor parameter matches a real atomic
    tool's name should be zero-argument-constructible once ``atomic_tools``
    is passed to ``inject_into_namespace`` -- the Executor LLM never needs
    to know the tool's name to build/use it."""
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp, atomic_tool_names={"goto_pose"})
        lib.upsert(_record("goto_pose_skill", deps=("goto_pose",)))

        calls: list[str] = []
        atomic_tools = {"goto_pose": lambda: calls.append("called")}

        ns: dict = {}
        lib.inject_into_namespace(ns, atomic_tools=atomic_tools)

        # Zero-argument construction: the "goto_pose" parameter is silently
        # filled in from ``atomic_tools`` since it matches a real tool name.
        instance = ns["GotoPoseSkill"]()
        instance()
        assert calls == ["called"]

        # Explicitly passing an override still wins over the auto-injected
        # default.
        override_calls: list[str] = []
        overridden = ns["GotoPoseSkill"](goto_pose=lambda: override_calls.append("override"))
        overridden()
        assert override_calls == ["override"] and calls == ["called"]

        # A tool-only dependency never shows up in the rendered per-skill
        # "Depends on" line -- it's invisible plumbing, not something the
        # LLM needs to construct/pass itself. (The header comment block
        # mentions the phrase "Depends on" generically to explain the
        # convention -- only the skill's own section matters here.)
        skill_section = lib.get_skill_docs().split("## goto_pose_skill")[1]
        assert "Depends on" not in skill_section


def test_skill_library_get_skill_docs_only_lists_skill_deps():
    """A composite skill depending on *another skill* (not an atomic tool)
    must still show up in 'Depends on' -- only atomic-tool dependencies are
    hidden."""
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp, atomic_tool_names={"goto_pose"})
        lib.upsert(_record("base", deps=("goto_pose",)))
        lib.upsert(_record("composite", deps=("base", "goto_pose")))

        docs = lib.get_skill_docs()
        assert "## base" in docs
        # "base"'s only dependency is an atomic tool -> no "Depends on" line
        # right after its own section.
        base_section = docs.split("## base")[1].split("## composite")[0]
        assert "Depends on" not in base_section
        # "composite" depends on both the "base" skill and an atomic tool;
        # only the skill dependency should be listed.
        composite_section = docs.split("## composite")[1]
        assert "Depends on: base" in composite_section
        assert "goto_pose" not in composite_section.split("Depends on:")[1].splitlines()[0]


def test_skill_library_upsert_principle_dedups_similar():
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp)
        p1 = lib.upsert_principle(
            "Retract after placing the cube.", PrincipleKind.GUIDING, task_name="cube_stack"
        )
        p2 = lib.upsert_principle(
            "Retract after placing the cube.", PrincipleKind.GUIDING, task_name="cube_stack"
        )
        assert p1.name == p2.name
        assert p2.occurrences == 2
        assert sum(1 for r in lib.records.values() if r.kind.value == "text") == 1


def test_skill_library_retrieve_and_record_principle_outcome():
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp)
        lib.upsert_principle(
            "Check axis ordering for height.", PrincipleKind.CAUTIONARY, task_name="cube_stack"
        )
        text, used = lib.retrieve_principles("cube_stack height axis")
        assert used
        assert "Distilled Experience Principles" in text
        lib.record_principle_outcome(used, success=True)
        record = lib.records[used[0]]
        assert record.trial_attempts == 1 and record.trial_successes == 1


def test_skill_library_principles_excluded_from_code_apis():
    with tempfile.TemporaryDirectory() as tmp:
        lib = SkillLibrary(tmp, atomic_tool_names={"goto_pose"})
        lib.upsert(_record("pick", deps=("goto_pose",)))
        lib.upsert_principle("Always retract after placing.", PrincipleKind.GUIDING, task_name="cube_stack")

        # TEXT-kind principles never show up as CODE skills: not in
        # usable_skills()/get_skill_docs(), not injected into a namespace,
        # and code-similarity search never surfaces one either.
        assert {r.name for r in lib.usable_skills()} == {"pick"}
        assert "Always retract" not in lib.get_skill_docs()
        ns: dict = {"goto_pose": lambda: None}
        bound = lib.inject_into_namespace(ns)
        assert "pick" in bound
        assert not any(lib.records[name].kind.value == "text" for name in bound)
        assert lib.search_similar("retract after placing") == []
