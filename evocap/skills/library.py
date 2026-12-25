"""Hierarchical, governed skill library.

A "skill" here is an abstract concept with two concrete kinds
(:class:`~evocap.core.types.SkillKind`), sharing one store, one persistence
format, and one credit-assignment mechanism (``trial_successes``/
``trial_attempts``):

  - **CODE** -- every skill is a **Python class**, forming its own
    importable package
    (``evocap/skills/<platform>/<skill_group>/<skill_name>/__init__.py``,
    exporting ``SKILL_CLASS``) rather than a bare module-level function. A
    skill's dependencies (other skills / atomic tools) are received via
    **constructor injection**, never a bare global-name lookup from inside a
    method body -- see :meth:`SkillLibrary.upsert`, which derives
    ``dependencies`` directly from ``__init__``'s parameter names (single
    source of truth: the graph can never drift from what the code actually
    requires). :meth:`inject_into_namespace` binds each skill's **class**
    (never a pre-built instance) into the sandbox namespace, under its
    PascalCase ``class_name`` -- generated code decides for itself when and
    how to construct an instance via constructor injection, exactly as
    every skill's own ``usage`` doc describes (``skill = ClassName(dep=...);
    skill(...)``). This is deliberate: it's what lets generated code
    actually *operate on classes* (hold an instance, pass it to another
    skill's constructor, reuse it across calls, ...), not just invoke an
    opaque pre-made callable.

    Any constructor parameter whose name matches a real **atomic tool**
    (a raw, platform-specific function, e.g. ``get_object_pose``) is the one
    exception: :meth:`inject_into_namespace` auto-fills it for you (see
    :func:`_wrap_init_with_tool_defaults`), so the LLM never needs to know
    the underlying tool exists at all -- ``GetObjectPose()`` just works, and
    a composite whose every dependency happens to be a tool (e.g.
    ``LocalizeObjectPointCloud``) becomes fully zero-argument. Only
    dependencies on *other skills* -- genuine skill-to-skill composition --
    still require the LLM to construct and pass an instance explicitly (see
    :meth:`get_skill_docs`'s "Depends on" line, which is the only place
    this distinction is surfaced). This is what keeps the platform's raw
    tool interface fully hidden behind the skill abstraction while still
    letting the LLM meaningfully compose higher-level skills out of
    lower-level ones.
  - **TEXT** -- a pure natural-language guiding/cautionary principle with no
    associated code, e.g. a distilled "always retract after placing"
    lesson. Never exec'd/instantiated/bound into a namespace; only ever
    rendered into the Executor's prompt via :meth:`retrieve_principles`.

Differences from the flat, occurrence-counted library the prior project
(``selfcap/skills/library.py``) used:

  - dependencies feed a :class:`~evocap.skills.graph.SkillGraph`, giving
    each CODE skill a hierarchy **level** (1 + max(level of its
    dependencies); atomic tools are level 0) -- TEXT skills never enter the
    graph and stay at level 0.
  - each CODE skill is persisted as its own package directory whose
    ``__init__.py`` module docstring *is* the mandatory purpose/usage/tests
    header, so the file is simultaneously the prompt text shown to the LLM
    and a normal importable/readable Python module.
  - two separate similarity indices (``_code_index``, ``_principle_index``)
    back "do we already have a skill/principle for this?" dedup checks, used
    by :mod:`evocap.evolver` for CODE governance and by
    :meth:`upsert_principle` for TEXT merge-or-create, kept apart so a
    code-skill query never surfaces a principle as a "similar skill" or vice
    versa.
  - CODE skills carry a lifecycle status (candidate -> verified -> stable)
    driven by repeated-trial robustness checks, not just a raw occurrence
    counter.
"""

from __future__ import annotations

import inspect
import json
import shutil
import sys
import time
import types
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evocap.core import skill_io_logging
from evocap.core.interfaces import SkillLibraryInterface
from evocap.core.types import LogEvent, PrincipleKind, SkillDoc, SkillKind, SkillRecord, SkillStatus
from evocap.skills.extractor import extract_skill_class
from evocap.skills.graph import CycleError, SkillGraph
from evocap.skills.similarity import TextIndex

_STATUS_RANK = {
    SkillStatus.STABLE: 3,
    SkillStatus.VERIFIED: 2,
    SkillStatus.CANDIDATE: 1,
    SkillStatus.DEPRECATED: 0,
}

# Repo root: this file lives at ``evocap/evocap/skills/library.py`` --
# parents[2] is the repo root ``evocap/`` (sibling of the ``evocap`` package
# itself). Predefined atomic skills and extracted skills live in a separate
# top-level directory rather than inside the ``evocap.evocap`` package, so
# they're plain, human-inspectable/renamable folders independent of the
# Python package that manages them.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _safe_repr(value: Any, *, max_len: int = 300) -> Any:
    """A JSON-serializable, size-bounded stand-in for a skill call's
    args/kwargs/result (e.g. a numpy point cloud isn't directly JSON-able
    and could be huge) -- used only for ``skill_io.jsonl`` logging, never
    for anything behavior-affecting."""
    try:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [_safe_repr(v, max_len=max_len) for v in value]
        if isinstance(value, dict):
            return {str(k): _safe_repr(v, max_len=max_len) for k, v in value.items()}
        text = repr(value)
    except Exception:  # noqa: BLE001
        text = "<unrepr-able>"
    return text[:max_len]


def _wrap_call_with_logging(cls: type, skill_name: str) -> None:
    """Patch ``cls.__call__`` in place so every future instance of it (however
    many the LLM-generated code constructs, and whenever it does so) reports
    its calls through the transparent skill-IO logging channel.

    This is a *class*-level patch (applied once, right after the skill's
    module is ``exec``'d, before the class is bound into the sandbox
    namespace) rather than an instance-wrapping proxy, because the LLM now
    owns instantiation itself (see :meth:`SkillLibrary.inject_into_namespace`)
    -- wrapping instances would either require intercepting every
    constructor call site (impossible, they're arbitrary generated code) or
    hiding the real class behind a proxy (breaking ``isinstance`` and
    defeating the point of exposing real classes at all). Patching
    ``__call__`` once keeps every constructed instance a genuine instance of
    the real class, identical call signature/behavior, with logging enabled
    only when ``evocap.core.skill_io_logging.is_enabled()`` is true --
    invisible to both the LLM-generated calling code and the skill's own
    implementation.
    """
    original_call = cls.__call__

    def _logged_call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not skill_io_logging.is_enabled():
            return original_call(self, *args, **kwargs)
        sink = skill_io_logging.current_sink()
        try:
            result = original_call(self, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if sink is not None:
                sink.append(
                    LogEvent(
                        tag="skill_io",
                        fields={
                            "skill": skill_name,
                            "args": _safe_repr(args),
                            "kwargs": _safe_repr(kwargs),
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                    )
                )
            raise
        if sink is not None:
            sink.append(
                LogEvent(
                    tag="skill_io",
                    fields={
                        "skill": skill_name,
                        "args": _safe_repr(args),
                        "kwargs": _safe_repr(kwargs),
                        "result": _safe_repr(result),
                    },
                )
            )
        return result

    cls.__call__ = _logged_call


def _wrap_init_with_tool_defaults(cls: type, atomic_tools: dict[str, Any]) -> None:
    """Patch ``cls.__init__`` in place so any constructor parameter whose
    name exactly matches a currently-available atomic tool gets that tool's
    real callable auto-filled whenever the caller omits it -- e.g.
    ``GetObjectPose()`` just works, silently equivalent to
    ``GetObjectPose(get_object_pose=<the real tool>)``.

    This is the mechanism that actually hides the platform's raw tool
    interface from the Executor LLM: every L1 client skill's ``usage``/
    ``examples`` text can therefore say ``skill = GetObjectPose()`` and
    never mention the wrapped tool's name at all (see
    :func:`evocap.skills.library.SkillLibrary.get_skill_docs`, which drops
    any dependency name that resolves to an atomic tool from the rendered
    "Depends on" line for the same reason). A composite skill whose *every*
    dependency happens to be an atomic tool (e.g. ``LocalizeObjectPointCloud``)
    becomes fully zero-argument-constructible for the same reason; a skill
    that depends on *another skill* (e.g. ``LocalizeObject3D`` needing a
    ``LocalizeObjectPointCloud`` instance) is deliberately left alone here --
    that dependency name won't be a key in ``atomic_tools``, so no default is
    injected, and the LLM must still construct-and-pass it itself. This is
    what keeps skill-to-skill composition an explicit, LLM-controlled act
    while tool-to-skill wiring becomes invisible plumbing.

    A caller who explicitly passes a tool-named argument anyway (positionally
    or by keyword) always wins -- this only fills in what's *missing*.
    No-op if none of ``cls.__init__``'s parameters match any name in
    ``atomic_tools``.
    """
    if not atomic_tools:
        return
    original_init = cls.__init__
    try:
        sig = inspect.signature(original_init)
    except (TypeError, ValueError):
        return
    tool_param_names = {p for p in sig.parameters if p != "self"} & set(atomic_tools)
    if not tool_param_names:
        return

    def _init_with_tool_defaults(self: Any, *args: Any, **kwargs: Any) -> None:
        bound = sig.bind_partial(self, *args, **kwargs)
        for name in tool_param_names:
            if name not in bound.arguments:
                kwargs[name] = atomic_tools[name]
        original_init(self, *args, **kwargs)

    cls.__init__ = _init_with_tool_defaults


def default_skill_root(platform: str, skill_group: str) -> Path:
    """The persistent, repo-level (not run-scoped) home for one skill
    library: ``evocap/skills/<platform>/<skill_group>/``.

    Deliberately *not* namespaced by run: skills accumulate here across
    every training run by default (real self-improving "memory"), can be
    inspected by hand as plain package directories, and a fresh extraction
    can be started simply by renaming/removing this directory. Both
    predefined (hand-authored) atomic skills and ones the Evolver distills
    live side by side here, flat, regardless of hierarchy level (see
    ``_hierarchy.json``, written by ``save()``, for the level bookkeeping
    the Evolver -- and only the Evolver -- needs).
    """
    return _REPO_ROOT / "skills" / platform / skill_group


class SkillLibrary(SkillLibraryInterface):
    def __init__(self, root: str | Path, atomic_tool_names: set[str] | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # This manifest (level/deps/status/provenance/kind) is governance
        # bookkeeping for the Evolver only. The Executor only ever sees
        # ``get_skill_docs()``'s rendered text, which never includes it.
        self.index_path = self.root / "_hierarchy.json"
        self.records: dict[str, SkillRecord] = {}
        self.graph = SkillGraph()
        self.graph.set_atomic_names(set(atomic_tool_names or ()))
        self._tools_known = atomic_tool_names is not None
        # Kept apart (rather than one shared index) so a CODE-skill
        # similarity query (Evolver governance) never surfaces a TEXT
        # principle as a "similar skill", and vice versa.
        self._code_index = TextIndex()
        self._principle_index = TextIndex()
        self._load()

    # ------------------------------------------------------------------
    def set_atomic_tool_names(self, names: set[str]) -> None:
        self.graph.set_atomic_names(set(names))
        self._tools_known = True

    def _skill_dir(self, name: str) -> Path:
        return self.root / name

    def _skill_file(self, name: str) -> Path:
        return self._skill_dir(name) / "__init__.py"

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        data = json.loads(self.index_path.read_text())
        for name, info in data.get("skills", {}).items():
            doc = SkillDoc(**info["doc"])
            principle_kind_raw = info.get("principle_kind")
            record = SkillRecord(
                name=name,
                code=info.get("code", ""),
                doc=doc,
                class_name=info.get("class_name", ""),
                dependencies=tuple(info.get("dependencies", ())),
                level=info.get("level", 1),
                status=SkillStatus(info.get("status", "candidate")),
                occurrences=info.get("occurrences", 1),
                source_tasks=tuple(info.get("source_tasks", ())),
                trial_successes=info.get("trial_successes", 0),
                trial_attempts=info.get("trial_attempts", 0),
                created_at=info.get("created_at", 0.0),
                updated_at=info.get("updated_at", 0.0),
                platform=info.get("platform", ""),
                predefined=info.get("predefined", False),
                kind=SkillKind(info.get("kind", "code")),
                principle_kind=PrincipleKind(principle_kind_raw) if principle_kind_raw else None,
            )
            self.records[name] = record
        # Rebuild the dependency graph + similarity indices from scratch so
        # they're always consistent with ``self.records`` (source of truth).
        # TEXT-kind records never participate in the graph (no dependencies,
        # always level 0).
        for record in self.records.values():
            if record.kind == SkillKind.CODE:
                self.graph.upsert_node(record.name, set(record.dependencies))
        for record in self.records.values():
            if record.kind == SkillKind.CODE:
                record.level = self.graph.level_of(record.name)
                self._code_index.upsert(record.name, self._code_index_text(record))
            else:
                record.level = 0
                self._principle_index.upsert(record.name, self._principle_index_text(record))

    def save(self) -> None:
        data = {
            "skills": {
                name: {
                    "code": r.code,
                    "class_name": r.class_name,
                    "doc": asdict(r.doc),
                    "dependencies": list(r.dependencies),
                    "level": r.level,
                    "status": r.status.value,
                    "occurrences": r.occurrences,
                    "source_tasks": list(r.source_tasks),
                    "trial_successes": r.trial_successes,
                    "trial_attempts": r.trial_attempts,
                    "created_at": r.created_at,
                    "updated_at": r.updated_at,
                    "platform": r.platform,
                    "predefined": r.predefined,
                    "kind": r.kind.value,
                    "principle_kind": r.principle_kind.value if r.principle_kind else None,
                }
                for name, r in self.records.items()
            }
        }
        self.index_path.write_text(json.dumps(data, indent=2))
        for record in self.records.values():
            self._write_skill_file(record)

    def _write_skill_file(self, record: SkillRecord) -> None:
        path = self._skill_file(record.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if record.kind == SkillKind.TEXT:
            # Text-only: no class, no ``SKILL_CLASS`` export -- just the
            # rendered principle text as the module docstring, plus a meta
            # comment for human inspection (``_hierarchy.json`` remains the
            # authoritative, machine-read source for ``kind``/``principle_kind``).
            header = f'"""{record.doc.render()}"""\n'
            meta = (
                f"# kind=text principle_kind={record.principle_kind.value if record.principle_kind else ''} "
                f"status={record.status.value}\n"
            )
            path.write_text(header + meta)
            return
        header = f'"""{record.doc.render()}"""\n\n'
        meta = f"# kind=code level={record.level} status={record.status.value} dependencies={list(record.dependencies)}\n"
        body = record.code.strip()
        # Every CODE skill package must export ``SKILL_CLASS`` so it can be
        # imported for real, by name, from anywhere else -- appended here
        # rather than required of every caller so Evolver/preset code only
        # ever has to write the class definition itself.
        footer = f"\n\n\nSKILL_CLASS = {record.class_name}\n"
        path.write_text(header + meta + "\n" + body + footer)

    def _code_index_text(self, record: SkillRecord) -> str:
        return f"{record.name}\n{record.doc.purpose}\n{record.doc.usage}"

    def _principle_index_text(self, record: SkillRecord) -> str:
        scope = " ".join(record.source_tasks)
        return f"{scope} {record.doc.purpose}"

    # ------------------------------------------------------------------
    # SkillLibraryInterface
    # ------------------------------------------------------------------
    def get(self, name: str) -> SkillRecord | None:
        return self.records.get(name)

    def search_similar(self, query: str, top_k: int = 5) -> list[tuple[SkillRecord, float]]:
        hits = self._code_index.query(query, top_k=top_k)
        return [(self.records[name], score) for name, score in hits if name in self.records]

    def usable_skills(self, min_status: Any = None) -> list[SkillRecord]:
        # A disabled tool also makes wrappers and their composite dependents
        # unavailable. Recompute per episode so the stored library stays intact.
        available = set(self.graph.atomic_names)
        records = []
        for name in self.graph.topo_sorted():
            r = self.records[name]
            if r.status == SkillStatus.DEPRECATED:
                continue
            if self._tools_known and not available.issuperset(r.dependencies):
                continue
            records.append(r)
            available.add(name)
        return sorted(records, key=lambda r: (r.level, -_STATUS_RANK[r.status], r.name))

    def get_skill_docs(self) -> str:
        """Every usable CODE-kind skill's doc text, unfiltered and
        untruncated -- there is no relevance ranking or top-k cutoff. And
        critically, only ``SkillDoc.render()`` (purpose / usage / examples /
        tests) is shown, never ``r.code``: the description is what the LLM
        needs to *construct and call* the skill (its class is bound in the
        exec namespace under ``class_name``, see
        :meth:`inject_into_namespace`); the source is only ever exec'd, not
        read by the model. TEXT-kind principles are a separate section of
        the Executor's prompt (see :meth:`retrieve_principles`), not mixed
        in here.

        The rendered "Depends on" line (see below) deliberately excludes any
        dependency name that resolves to an atomic tool (``self.graph.
        atomic_names``) -- those are auto-wired for free at injection time
        (see :func:`_wrap_init_with_tool_defaults`), so mentioning them here
        would just leak the platform's raw tool interface back into the
        prompt for no benefit. Only dependencies on *other skills* -- which
        the LLM genuinely must construct and pass in itself -- are listed.
        """
        # Always present in ascending hierarchy-level order, so composite
        # skills appear after the atomic-adjacent ones they build on
        # (easier for the LLM to read top-to-bottom).
        candidates = sorted(self.usable_skills(), key=lambda r: (r.level, r.name))

        if not candidates:
            return "No skills in the library yet."

        # Ordered by hierarchy level internally (see above) so composites read
        # after what they build on, but the level *number* itself is never
        # printed here -- that's governance metadata for the Evolver
        # (``build_governance_messages`` does show it), not something the
        # Executor needs or should anchor on.
        lines = [
            f"# Skill Library ({len(candidates)} skills)",
            "# Every skill below is a Python class bound in this namespace under its class",
            "# name (NOT yet instantiated) -- construct an instance yourself via constructor",
            "# injection, then call it: skill = ClassName(...); result = skill(...). A skill",
            "# with no 'Depends on' line takes no constructor arguments at all -- just write",
            "# skill = ClassName(). A skill WITH a 'Depends on' line needs you to construct",
            "# and pass in an instance of each named skill yourself, e.g.:",
            "#   dep_skill = DepClassName()",
            "#   skill = ClassName(dependency_name=dep_skill)",
            "# Each is also a real importable package, e.g. `from <skill_name> import SKILL_CLASS`.",
        ]
        for r in candidates:
            sr = "n/a" if r.success_rate is None else f"{r.success_rate:.2f} ({r.trial_attempts} trials)"
            lines.append("")
            lines.append(f"## {r.name}  [status={r.status.value} success_rate={sr}]")
            lines.append(f"Class: {r.class_name}")
            lines.append(r.doc.render().strip())
            skill_deps = [d for d in r.dependencies if d not in self.graph.atomic_names]
            if skill_deps:
                lines.append(f"Depends on: {', '.join(skill_deps)}")
        return "\n".join(lines)

    def inject_into_namespace(
        self, namespace: dict[str, Any], atomic_tools: dict[str, Any] | None = None
    ) -> list[str]:
        """Bind every usable CODE-kind skill's **class** (never a
        pre-built instance) into ``namespace``, under its PascalCase
        ``class_name`` -- e.g. ``namespace["LocalizeObject3D"] =
        LocalizeObject3D``, not ``namespace["localize_object_3d"] =
        <instance>``.

        ``atomic_tools`` (name -> real callable, typically
        ``ToolRegistry.as_callables()``), if given, is used to patch each
        loaded class's ``__init__`` (see :func:`_wrap_init_with_tool_defaults`)
        so any constructor parameter matching an atomic tool's name is
        auto-filled when omitted -- this is what lets, e.g.,
        ``GetObjectPose()`` or ``LocalizeObjectPointCloud()`` work with zero
        arguments, keeping the platform's raw tool interface entirely out of
        what the Executor LLM ever needs to know or write. A skill whose
        dependency is *another skill* (not an atomic tool) is untouched by
        this and still requires the LLM to construct-and-pass it explicitly
        -- see :meth:`get_skill_docs`'s "Depends on" line, which only ever
        lists that kind of dependency.

        Beyond that, deliberately does *not* instantiate anything or resolve
        the remaining (skill-typed) constructor dependencies here: the
        LLM-generated code the sandbox runs is itself responsible for
        constructing an instance via constructor injection (``skill =
        SomeClass(dep=dep, ...)``, exactly as every skill's own ``usage``
        doc describes) and calling it -- this is what keeps generated code
        able to *operate on classes* (construct one, hold onto it, pass it
        around, subclass it, ...) instead of only ever calling an opaque
        pre-made callable. If a constructor parameter's name isn't actually
        resolvable at the point generated code tries to build the skill,
        that surfaces as a normal ``NameError``/``KeyError`` sandbox
        exception -- the same kind of bug ``ExecutorAgent.debug_fix``
        already handles, not a separate injection-time failure mode.

        Binding by ``class_name`` (rather than the skill's snake_case
        ``name``) also avoids a namespace collision: an L1 client skill's
        ``name`` is often identical to the atomic tool it wraps (e.g. both
        called ``mask_to_world_points``), so binding under ``name`` would
        silently shadow the raw atomic tool function that
        ``tools.bind_into_namespace`` already bound. Binding under
        ``class_name`` leaves every atomic tool directly callable,
        unshadowed, alongside every skill class.

        TEXT-kind principles never reach the graph in the first place (see
        :meth:`upsert_principle`), so ``self.graph.topo_sorted()`` already
        only ever contains CODE-kind names -- no separate filtering needed
        here. Topological order is no longer load-bearing for dependency
        resolution (nothing gets resolved at injection time any more), but
        is kept so ``get_skill_docs()``/log output/iteration order stay
        stable and lower-level skills are always defined before the
        composites that reference them in a doc example.

        Each skill's class is loaded as a genuine module registered in
        ``sys.modules`` (not just ``exec()``-ed into a shared dict), so
        Executor-generated code can *also* do a real
        ``from <skill_name> import SKILL_CLASS`` if it wants raw access.

        NOTE: registering skill modules under their bare name in the global
        ``sys.modules`` assumes at most one skill library is "live" (i.e.
        mid-injection-then-immediately-executed) at a time per process --
        true for every current call site, which always re-injects into a
        fresh namespace immediately before running one sandboxed trial.
        """
        bound: list[str] = []
        seen_class_names: dict[str, str] = {}
        for record in self.usable_skills():
            name = record.name
            try:
                cls = self._load_skill_class(record, atomic_tools or {})
                if record.class_name in seen_class_names:
                    raise ValueError(
                        f"class name '{record.class_name}' collides with skill "
                        f"'{seen_class_names[record.class_name]}' -- skipping"
                    )
                namespace[record.class_name] = cls
                seen_class_names[record.class_name] = name
                bound.append(name)
            except Exception as exc:  # noqa: BLE001
                print(f"[SkillLibrary] failed to inject skill '{name}': {exc}")
        return bound

    def _load_skill_class(self, record: SkillRecord, atomic_tools: dict[str, Any]) -> type:
        """``exec`` one skill's source into its own real module (registered
        in ``sys.modules``), patch its class's ``__call__`` for transparent
        IO logging (see :func:`_wrap_call_with_logging`) and its
        ``__init__`` to auto-fill any atomic-tool-named constructor
        parameter (see :func:`_wrap_init_with_tool_defaults`), and return
        the class itself -- ready to be bound into a namespace for
        generated code to instantiate."""
        module = types.ModuleType(record.name)
        module.__file__ = str(self._skill_file(record.name))
        source = record.code.strip() + f"\n\n\nSKILL_CLASS = {record.class_name}\n"
        exec(compile(source, module.__file__, "exec"), module.__dict__)  # noqa: S102
        sys.modules[record.name] = module

        cls = module.SKILL_CLASS
        _wrap_call_with_logging(cls, record.name)
        _wrap_init_with_tool_defaults(cls, atomic_tools)
        return cls

    def upsert(self, record: SkillRecord) -> None:
        if record.kind == SkillKind.TEXT:
            self.records[record.name] = record
            self._principle_index.upsert(record.name, self._principle_index_text(record))
            return
        existing = self.records.get(record.name)
        if existing is not None and existing.predefined and not record.predefined:
            raise ValueError(
                f"Refusing to overwrite predefined atomic skill '{record.name}' with a "
                "non-predefined replacement -- hand-authored atomic skills are protected "
                "from Evolver rewrites."
            )
        # `dependencies`/`class_name` are always re-derived from `code`
        # itself (constructor-parameter names) rather than trusted from the
        # caller, so the dependency graph can never drift from what the code
        # actually requires at instantiation time.
        extracted = extract_skill_class(record.code)
        if extracted is None:
            raise ValueError(
                f"Skill '{record.name}' code must be exactly one top-level Python class definition."
            )
        record.class_name = extracted.class_name
        record.dependencies = tuple(sorted(extracted.dependencies))
        try:
            self.graph.upsert_node(record.name, set(record.dependencies))
        except CycleError as exc:
            raise ValueError(f"Refusing to upsert skill '{record.name}': {exc}") from exc
        record.level = self.graph.level_of(record.name)
        self.records[record.name] = record
        self._code_index.upsert(record.name, self._code_index_text(record))

    def upsert_principle(
        self,
        text: str,
        principle_kind: PrincipleKind,
        *,
        task_name: str,
        platform: str = "",
        source_trajectory_id: str = "",
        similarity_threshold: float = 0.75,
    ) -> SkillRecord:
        """Create-or-merge one TEXT-kind principle scoped to ``task_name``
        (EvolveR-style dedup-by-merge reflection): if a near-identical
        principle already exists for this same task, bump its usage
        bookkeeping (``occurrences``) instead of growing the store with
        paraphrases; otherwise create a new TEXT :class:`SkillRecord`.

        Deliberately *not* routed through the Evolver's
        CREATE_NEW/MODIFY/REJECT LLM rubric (that's CODE-governance
        machinery) -- kept as simple, direct library bookkeeping, the same
        complexity level the original per-trial principle distillation used.
        """
        for name, score in self._principle_index.query(f"{task_name} {text}", top_k=1):
            existing = self.records.get(name)
            if (
                existing is not None
                and existing.kind == SkillKind.TEXT
                and score > similarity_threshold
                and task_name in existing.source_tasks
            ):
                existing.occurrences += 1
                existing.updated_at = time.time()
                return existing
        record = SkillRecord(
            name=f"principle_{uuid.uuid4().hex[:12]}",
            code="",
            doc=SkillDoc(purpose=text, usage="(text-only principle; not directly callable)", tests=""),
            kind=SkillKind.TEXT,
            principle_kind=principle_kind,
            source_tasks=(task_name,),
            platform=platform,
        )
        del source_trajectory_id  # accepted for interface symmetry with CODE provenance; not separately tracked
        self.upsert(record)
        return record

    def retrieve_principles(self, query: str, top_k: int = 4) -> tuple[str, list[str]]:
        hits = self._principle_index.query(query, top_k=top_k)
        used = [name for name, _ in hits if self.records.get(name) is not None and self.records[name].kind == SkillKind.TEXT]
        if not used:
            return "", []
        lines = ["# Distilled Experience Principles"]
        for name in used:
            r = self.records[name]
            kind = r.principle_kind.value if r.principle_kind else PrincipleKind.GUIDING.value
            lines.append(f"- [{kind}, score={r.laplace_score:.2f}] {r.doc.purpose}")
        return "\n".join(lines), used

    def record_principle_outcome(self, names: list[str], *, success: bool) -> None:
        for name in names:
            r = self.records.get(name)
            if r is None or r.kind != SkillKind.TEXT:
                continue
            r.trial_attempts += 1
            if success:
                r.trial_successes += 1

    def remove(self, name: str) -> None:
        record = self.records.get(name)
        if record is not None and record.predefined:
            raise ValueError(f"Refusing to remove predefined atomic skill '{name}'.")
        self.records.pop(name, None)
        self.graph.remove_node(name)
        self._code_index.remove(name)
        self._principle_index.remove(name)
        sys.modules.pop(name, None)
        skill_dir = self._skill_dir(name)
        if skill_dir.is_dir():
            shutil.rmtree(skill_dir, ignore_errors=True)

    def deprecate(self, name: str, *, superseded_by: str | None = None) -> None:
        record = self.records.get(name)
        if record is None:
            return
        if record.predefined:
            raise ValueError(f"Refusing to deprecate predefined atomic skill '{name}'.")
        record.status = SkillStatus.DEPRECATED
        if superseded_by:
            record.doc.purpose += f"\n(Deprecated: superseded by '{superseded_by}'.)"

    # ------------------------------------------------------------------
    def summary(self) -> str:
        code_records = {n: r for n, r in self.records.items() if r.kind == SkillKind.CODE}
        principle_records = {n: r for n, r in self.records.items() if r.kind == SkillKind.TEXT}
        if not code_records and not principle_records:
            return "Skill library is empty."
        lines = [f"Skill Library: {len(code_records)} skills, {len(principle_records)} principles", "-" * 50]
        for name in sorted(code_records, key=lambda n: (code_records[n].level, n)):
            r = code_records[name]
            sr = "n/a" if r.success_rate is None else f"{r.success_rate:.2f}"
            lines.append(
                f"  [L{r.level}] {name} ({r.status.value}) "
                f"occ={r.occurrences} success_rate={sr} tasks={list(r.source_tasks)}"
            )
        if principle_records:
            lines.append("")
            lines.append("Principles:")
            for name in sorted(principle_records, key=lambda n: -principle_records[n].laplace_score):
                r = principle_records[name]
                kind = r.principle_kind.value if r.principle_kind else "guiding"
                lines.append(
                    f"  [{kind}] {name} occ={r.occurrences} score={r.laplace_score:.2f} "
                    f"tasks={list(r.source_tasks)}: {r.doc.purpose[:80]}"
                )
        return "\n".join(lines)


__all__ = ["SkillLibrary", "default_skill_root"]
