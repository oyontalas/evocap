"""AST-based extraction of candidate skills (functions) and their
dependency edges from trial code.

Using ``ast`` instead of regex (cf. ``selfcap/skills/extractor.py``) buys us
the dependency-graph extraction that section 5.1 requires ("需要用一个图结构
去维护图的调用关系"): once we have a real syntax tree for a function body we
can enumerate every ``ast.Call`` whose callee is a plain name and treat that
as "this skill depends on X", which is exactly the edge set
:mod:`evocap.skills.graph` needs to compute hierarchy levels.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass
class ExtractedFunction:
    name: str
    code: str
    docstring: str
    called_names: frozenset[str]


def extract_top_level_functions(code: str) -> list[ExtractedFunction]:
    """Parse ``code`` and return every top-level ``def`` with the set of
    plain-name calls made anywhere in its body (candidate dependencies)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    out: list[ExtractedFunction] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        segment = ast.get_source_segment(code, node)
        if segment is None:
            continue
        docstring = ast.get_docstring(node) or ""
        called = frozenset(_called_names(node))
        out.append(
            ExtractedFunction(name=node.name, code=segment, docstring=docstring, called_names=called)
        )
    return out


def called_names_in_snippet(code: str) -> frozenset[str]:
    """Same call-name extraction as :func:`extract_top_level_functions`, but
    for an arbitrary snippet (e.g. an executor-generated trial's top-level
    code, not just a ``def`` body) -- used to log which tools/skills a
    trajectory actually exercised."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return frozenset()
    return frozenset(_called_names(tree))


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            names.add(child.func.id)
    return names


@dataclass
class ExtractedSkillClass:
    """One skill, as a Python class + package.

    ``dependencies`` is read directly off ``__init__``'s parameter names --
    not inferred by walking the method bodies for ``ast.Call`` nodes like
    :class:`ExtractedFunction` does -- because every skill class receives
    its lower-level skills/atomic tools via constructor injection (never a
    bare global name lookup from inside a method body), so the constructor
    signature *is* the complete, exact dependency list by construction.
    """

    class_name: str
    code: str  # the full class definition source (docstring included)
    docstring: str
    dependencies: frozenset[str]


def extract_skill_class(code: str) -> ExtractedSkillClass | None:
    """Parse ``code`` (expected to be exactly one top-level class
    definition implementing a skill) and return its class name, docstring,
    and constructor-parameter dependency set.

    Returns ``None`` if ``code`` doesn't parse or doesn't contain exactly
    one top-level class definition (an LLM proposal that fails this is
    treated as "no valid skill class proposed", same as a function proposal
    that fails to parse previously).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    if len(classes) != 1:
        return None
    node = classes[0]
    segment = ast.get_source_segment(code, node)
    if segment is None:
        return None
    docstring = ast.get_docstring(node) or ""
    init_node = next(
        (n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"),
        None,
    )
    dependencies: frozenset[str] = frozenset()
    if init_node is not None:
        # args.args[0] is `self`; every remaining positional-or-keyword
        # parameter name is one constructor-injected dependency.
        dependencies = frozenset(a.arg for a in init_node.args.args[1:])
    return ExtractedSkillClass(class_name=node.name, code=segment, docstring=docstring, dependencies=dependencies)


_CAMEL_BOUNDARY_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")


def camel_to_snake(name: str) -> str:
    """``"LocalizeObject3D"`` -> ``"localize_object_3d"``. Used to derive a
    skill's callable/file name from its (LLM-chosen) PascalCase class name."""
    step1 = _CAMEL_BOUNDARY_1.sub(r"\1_\2", name)
    return _CAMEL_BOUNDARY_2.sub(r"\1_\2", step1).lower()


__all__ = [
    "ExtractedFunction",
    "extract_top_level_functions",
    "called_names_in_snippet",
    "ExtractedSkillClass",
    "extract_skill_class",
    "camel_to_snake",
]
