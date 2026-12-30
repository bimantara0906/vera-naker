"""Graph integrity validation and active amendment resolution for corpus nodes."""

from collections import deque
from collections.abc import Callable

from pydantic import BaseModel, Field

from vera_naker.schema import ClauseNode

_RELATION_FIELDS = ("amends", "amended_by", "implements", "references")
_AMENDED_STATUSES = {"diubah", "inkonstitusional_bersyarat"}


class ValidationReport(BaseModel):
    """Result of validating a corpus norm graph."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    node_count: int


def validate_corpus_graph(
    nodes: list[ClauseNode],
    token_counter: Callable[[str], int] | None = None,
    max_tokens: int = 1200,
) -> ValidationReport:
    """Validate duplicate IDs, relation integrity, symmetry, cycles, and token limits."""
    errors: list[str] = []
    warnings: list[str] = []
    index: dict[str, ClauseNode] = {}

    # 1. Duplicate clause_id check
    for node in nodes:
        if node.clause_id in index:
            errors.append(f"Duplicate clause_id: {node.clause_id}")
        else:
            index[node.clause_id] = node

    # 2–4. Referential integrity, self-loops, and amends <-> amended_by symmetry
    for node in index.values():
        for field in _RELATION_FIELDS:
            targets = getattr(node.relations, field)
            for target_id in targets:
                if target_id == node.clause_id:
                    errors.append(f"Self-loop in {node.clause_id}.relations.{field}")
                if target_id not in index:
                    errors.append(
                        f"Missing target '{target_id}' referenced by "
                        f"{node.clause_id}.relations.{field}"
                    )
                    continue
                target_node = index[target_id]
                if field == "amends" and node.clause_id not in target_node.relations.amended_by:
                    errors.append(
                        f"Asymmetric relation: {node.clause_id} amends {target_id}, "
                        f"but {target_id}.relations.amended_by is missing {node.clause_id}"
                    )
                if field == "amended_by" and node.clause_id not in target_node.relations.amends:
                    errors.append(
                        f"Asymmetric relation: {node.clause_id} amended_by {target_id}, "
                        f"but {target_id}.relations.amends is missing {node.clause_id}"
                    )

        # 5. Status consistency check
        if node.status in _AMENDED_STATUSES and not node.relations.amended_by:
            errors.append(
                f"Node {node.clause_id} has status '{node.status}' "
                "but relations.amended_by is empty"
            )

        # 7. Optional token limit check
        if token_counter is not None:
            count = token_counter(node.text_body)
            if count > max_tokens:
                errors.append(
                    f"Node {node.clause_id} exceeds token limit: {count} > {max_tokens}"
                )

    # 6. Cycle detection on amended_by edges (DFS 3-color: 0=unvisited, 1=visiting, 2=done)
    color: dict[str, int] = {cid: 0 for cid in index}

    def _dfs(cid: str) -> None:
        color[cid] = 1
        for next_id in index[cid].relations.amended_by:
            if next_id not in index:
                continue
            state = color[next_id]
            if state == 1:
                errors.append(f"Cycle detected in amended_by chain involving {cid} -> {next_id}")
            elif state == 0:
                _dfs(next_id)
        color[cid] = 2

    for cid in index:
        if color[cid] == 0:
            _dfs(cid)

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        node_count=len(nodes),
    )


def resolve_active_amendments(clause_id: str, index: dict[str, ClauseNode]) -> list[ClauseNode]:
    """Traverse amended_by edges via BFS and return reachable nodes with status == 'aktif'."""
    if clause_id not in index:
        return []

    visited: set[str] = {clause_id}
    queue: deque[str] = deque(index[clause_id].relations.amended_by)
    active_nodes: list[ClauseNode] = []

    while queue:
        current_id = queue.popleft()
        if current_id in visited or current_id not in index:
            continue
        visited.add(current_id)
        node = index[current_id]
        if node.status == "aktif":
            active_nodes.append(node)
        for next_id in node.relations.amended_by:
            if next_id not in visited:
                queue.append(next_id)

    return active_nodes
