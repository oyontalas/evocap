"""Skill dependency DAG: tracks which skills each skill depends on, so the
library can compute a hierarchy level for every skill and structure
create/modify/reject changes around that.

Deliberately implemented with plain dicts/sets (no networkx dependency) --
the graph here has, realistically, tens to low-hundreds of nodes, so a
handful of O(V+E) passes is plenty and keeps the dependency footprint small.
Nodes are skill names; atomic tools are level-0 leaves that participate in
edges but are never nodes of their own (they have no further dependencies to
track).
"""

from __future__ import annotations

from dataclasses import dataclass, field


class CycleError(Exception):
    """Raised when adding an edge would create a dependency cycle.

    Skills may only depend on strictly lower-or-equal-level skills that were
    already registered, so a cycle would mean two skills call each other --
    which should never happen for code distilled from single, linear
    trial trajectories, but we check explicitly so a bug fails loudly rather
    than infinite-looping level computation.
    """


@dataclass
class SkillGraph:
    # name -> set of names it directly calls (edges point dependency-ward)
    edges: dict[str, set[str]] = field(default_factory=dict)
    # names known to be atomic tools (level 0, always leaves)
    atomic_names: set[str] = field(default_factory=set)

    def set_atomic_names(self, names: set[str]) -> None:
        self.atomic_names = set(names)

    def upsert_node(self, name: str, dependencies: set[str]) -> None:
        """Register/replace ``name``'s outgoing edges to skills-only
        dependencies (atomic tool deps don't need a graph node, only a
        level-0 contribution -- see :meth:`level_of`).

        A dependency counts as a real (skill) edge whenever a node is
        already registered under that exact name, *even if* that name is
        also listed in ``atomic_names`` -- this matters because the preset
        perception-client skills are deliberately named identically to the
        atomic tool they wrap (e.g. skill ``segment_object`` wraps tool
        ``segment_object``), and a composite skill depending on that name
        means "depend on the *skill*", which sits at level >= 1, not
        "depend on the raw level-0 tool". Only truly tool-only names (never
        registered as a skill node) fall back to the level-0 contribution.
        """
        deps = {d for d in dependencies if d != name and (d in self.edges or d not in self.atomic_names)}
        self.edges[name] = deps
        if self._has_cycle():
            # Roll back rather than leave the graph in a broken state; the
            # caller (Evolver) treats this as "reject/needs-manual-review".
            del self.edges[name]
            raise CycleError(f"Registering '{name}' -> {deps} would create a cycle")

    def remove_node(self, name: str) -> None:
        self.edges.pop(name, None)
        for deps in self.edges.values():
            deps.discard(name)

    def level_of(self, name: str, dependencies: set[str] | None = None) -> int:
        """1 + max(level of each dependency); atomic-tool-only or
        no-recognized-dependency skills are level 1 (they sit directly on
        top of the atomic layer, which is level 0)."""
        deps = dependencies if dependencies is not None else self.edges.get(name, set())
        skill_deps = [d for d in deps if d in self.edges and d != name]
        if not skill_deps:
            return 1
        return 1 + max(self._level_cached(d, {}) for d in skill_deps)

    def _level_cached(self, name: str, memo: dict[str, int]) -> int:
        if name in memo:
            return memo[name]
        deps = [d for d in self.edges.get(name, set()) if d in self.edges and d != name]
        level = 1 if not deps else 1 + max(self._level_cached(d, memo) for d in deps)
        memo[name] = level
        return level

    def all_levels(self) -> dict[str, int]:
        memo: dict[str, int] = {}
        return {name: self._level_cached(name, memo) for name in self.edges}

    def _has_cycle(self) -> bool:
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in self.edges}

        def visit(n: str) -> bool:
            color[n] = GRAY
            for m in self.edges.get(n, ()):
                if m not in color:
                    continue
                if color[m] == GRAY:
                    return True
                if color[m] == WHITE and visit(m):
                    return True
            color[n] = BLACK
            return False

        return any(color.get(n) == WHITE and visit(n) for n in list(self.edges))

    def topo_sorted(self) -> list[str]:
        """Names ordered so every dependency precedes its dependents
        (used to ``exec`` skill code in a valid definition order)."""
        levels = self.all_levels()
        return sorted(levels, key=lambda n: (levels[n], n))


__all__ = ["SkillGraph", "CycleError"]
