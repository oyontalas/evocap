"""Atomic tool registry: the interface boundary between LLM-generated code
and the underlying perception/control modules.

Every atomic tool is registered once as a :class:`RegisteredTool` (a plain
callable + a :class:`~evocap.core.ToolSpec` describing it). The
:class:`ToolRegistry`:

  - exposes ``prompt_doc()`` -- the *only* thing the LLM ever sees about a
    tool (never its Python implementation, never raw sensor arrays);
  - exposes ``bind_into_namespace()`` -- the *only* way generated/skill code
    ever reaches the implementation, by name, inside the sandbox exec
    namespace.

This indirection is what lets a perception tool's implementation change
(e.g. swapping a ground-truth ``get_object_pose`` for a real SAM3+VLM
pipeline later) without touching a single line of the Executor, the Evolver,
or any already-distilled skill: they all only ever refer to the tool by
name and by ``ToolSpec``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evocap.core.types import ToolSpec

# NOTE: this module intentionally has no other ``evocap.*`` imports and no
# simulator-specific code -- it is the one piece of tool machinery generic
# enough to be shared by every platform (see package docstring).


@dataclass
class RegisteredTool:
    spec: ToolSpec
    fn: Callable[..., Any]


def describe_function(fn: Callable[..., Any], *, examples: tuple[str, ...] = ()) -> ToolSpec:
    """Build a :class:`ToolSpec` by introspecting a plain function's
    signature + Google-style docstring (reuses the same convention cap-x's
    ``ApiBase.combined_doc`` already established, so existing privileged-API
    docstrings need no rewriting)."""
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(...)"
    doc = inspect.getdoc(fn) or ""
    summary = doc.splitlines()[0].strip() if doc else ""
    return ToolSpec(
        name=fn.__name__,
        signature=sig,
        summary=summary,
        doc=doc,
        examples=examples,
    )


class ToolRegistry:
    """Holds every atomic tool available to a given task/environment."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self, fn: Callable[..., Any], *, examples: tuple[str, ...] = (), name: str | None = None
    ) -> None:
        spec = describe_function(fn, examples=examples)
        if name:
            spec = ToolSpec(
                name=name,
                signature=spec.signature,
                summary=spec.summary,
                doc=spec.doc,
                examples=spec.examples,
            )
        self._tools[spec.name] = RegisteredTool(spec=spec, fn=fn)

    def register_many(self, functions: dict[str, Callable[..., Any]]) -> None:
        for name, fn in functions.items():
            self.register(fn, name=name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def prompt_doc(self) -> str:
        lines = ["# Atomic Tools (already imported; call directly by name)"]
        for name in self.names():
            lines.append("")
            lines.append(self._tools[name].spec.as_prompt_doc())
        return "\n".join(lines)

    def bind_into_namespace(self, namespace: dict[str, Any]) -> None:
        for name, tool in self._tools.items():
            namespace[name] = tool.fn

    def as_callables(self) -> dict[str, Callable[..., Any]]:
        """Name -> real callable for every registered tool -- used by
        :meth:`~evocap.skills.library.SkillLibrary.inject_into_namespace` to
        auto-fill a skill constructor's atomic-tool-named parameters,
        independently of (and without requiring) also binding the raw tools
        into a sandbox namespace."""
        return {name: tool.fn for name, tool in self._tools.items()}

    def merge(self, *others: "ToolRegistry") -> "ToolRegistry":
        """Combine this registry with one or more others into a new
        registry containing every tool from all of them.

        Perception atomic tools (segmentation, depth, captioning -- each a
        thin client against a service running in a separate process, see
        ``tools.perception_services``) sit in the *exact same*
        namespace/``prompt_doc()`` as control atomic tools (e.g.
        ``goto_pose``), with the Executor never distinguishing between them.
        This is what makes that possible: build each side separately, then
        ``control_tools.merge(perception_tools)`` before handing the
        combined registry to a trial.

        Raises on name collisions rather than silently letting one
        implementation shadow another.
        """
        merged = ToolRegistry()
        merged._tools.update(self._tools)
        for other in others:
            for name, tool in other._tools.items():
                if name in merged._tools:
                    raise ValueError(f"Tool name collision while merging registries: '{name}'")
                merged._tools[name] = tool
        return merged


__all__ = ["RegisteredTool", "ToolRegistry", "describe_function"]
