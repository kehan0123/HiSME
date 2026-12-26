"""Build a weighted overlap graph of trace segments and skills."""
from __future__ import annotations

from functools import lru_cache
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ── Tunables (env override) ────────────────────────────────────────────────


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except Exception:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except Exception:
        return default


MIN_EDGE_WEIGHT = _env_float("OVERLAP_GRAPH_MIN_WEIGHT", 0.18)
EMBEDDING_THRESHOLD = _env_float("OVERLAP_GRAPH_EMBEDDING_THRESHOLD", 0.78)
TOOL_THRESHOLD = _env_float("OVERLAP_GRAPH_TOOL_THRESHOLD", 0.34)
SEGMENT_MAX_AGE_TASKS = _env_int("OVERLAP_GRAPH_SEGMENT_MAX_AGE", 30)
"""Trace segment nodes older than this many tasks get pruned at the start of
``incremental_update`` so G doesn't blow up memory across long training."""

CLIQUE_MAX_SIZE = _env_int("OVERLAP_GRAPH_CLIQUE_MAX_SIZE", 6)

CLIQUE_MIN_SIZE = _env_int("OVERLAP_GRAPH_CLIQUE_MIN_SIZE", 2)


# ── Node / Edge dataclasses ────────────────────────────────────────────────


@dataclass
class GraphNode:
    """One node in G. ``node_type`` ∈ {segment, skill_active, skill_pending}."""

    id: str                        # globally unique
    node_type: str
    text: str = ""                 # normalized text used for lexical hashing
    embedding: Optional[List[float]] = field(default=None, repr=False)
    tools: Set[str] = field(default_factory=set)
    # Lifecycle
    extracted_at_round: int = -1   # for trace segments == task index
    source_task_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    """One typed edge between two nodes (undirected, store by sorted ids)."""

    a: str
    b: str
    edge_type: str
    weight: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Clique:
    """A clique of related trace segments or skills."""

    nodes: List[str]               # node ids
    edges: List[GraphEdge]
    edge_types_present: Set[str] = field(default_factory=set)

    def has_segment(self) -> bool:
        return any(n.startswith("seg::") for n in self.nodes)

    def has_skill(self) -> bool:
        return any(n.startswith("sk::") for n in self.nodes)

    def is_pure_skill(self) -> bool:
        """Return whether the clique contains only skills."""
        return self.has_skill() and not self.has_segment()

    def skill_node_ids(self) -> List[str]:
        return [n for n in self.nodes if n.startswith("sk::")]

    def segment_node_ids(self) -> List[str]:
        return [n for n in self.nodes if n.startswith("seg::")]


# ── Tokenization & similarity helpers ─────────────────────────────────────


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "from", "with", "into", "this", "that", "your",
        "have", "will", "are", "was", "but", "not", "you", "use", "our",
        "all", "can", "any", "obs", "step", "log", "def", "self", "controller",
    }
)


def _tokenize(text: str) -> Set[str]:
    if not text:
        return set()
    out: Set[str] = set()
    for m in _TOKEN_RE.finditer(text.lower()):
        tok = m.group(0)
        if len(tok) <= 2:
            continue
        if tok in _STOPWORDS:
            continue
        out.add(tok)
    return out


@lru_cache(maxsize=2048)
def _ngrams(text: str) -> Set[str]:
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]
    return set(words) | {a + " " + b for a, b in zip(words, words[1:])}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return inter / float(len(a | b))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


# ── OverlapGraph main class ───────────────────────────────────────────────


class OverlapGraph:
    """In-memory heterogeneous graph G. Not threadsafe; called from the
    serial train main loop only."""

    def __init__(self) -> None:
        self.nodes: Dict[str, GraphNode] = {}
        # adjacency keyed by sorted (a, b) tuple → list of edges (multi-typed)
        self.edges: Dict[Tuple[str, str], List[GraphEdge]] = {}
        # neighbor lookup: id → set of neighbor ids
        self._adj: Dict[str, Set[str]] = {}
        self._vectors: Dict[str, List[float]] = {}

    # ── Mutation API ────────────────────────────────────────────────────

    def add_node(self, node: GraphNode) -> bool:
        """Insert or update a node. Returns True iff the node is new."""
        is_new = node.id not in self.nodes
        self.nodes[node.id] = node
        self._adj.setdefault(node.id, set())
        return is_new

    def remove_node(self, node_id: str) -> None:
        if node_id not in self.nodes:
            return
        for nb in list(self._adj.get(node_id, set())):
            key = tuple(sorted((node_id, nb)))
            self.edges.pop(key, None)  # type: ignore[arg-type]
            self._adj[nb].discard(node_id)
        self._adj.pop(node_id, None)
        self.nodes.pop(node_id, None)

    def _add_edge(
        self,
        a: str,
        b: str,
        edge_type: str,
        weight: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if a == b:
            return
        if a not in self.nodes or b not in self.nodes:
            return
        key = tuple(sorted((a, b)))  # type: ignore[assignment]
        edge = GraphEdge(
            a=key[0], b=key[1], edge_type=edge_type,
            weight=float(weight), metadata=metadata or {},
        )
        bucket = self.edges.setdefault(key, [])
        # de-dup: replace existing same-type edge
        for i, ex in enumerate(bucket):
            if ex.edge_type == edge_type:
                if weight > ex.weight:
                    bucket[i] = edge
                return
        bucket.append(edge)
        self._adj[a].add(b)
        self._adj[b].add(a)


    def incremental_update(
        self,
        *,
        trace_segments: Sequence["SegmentNode"],  # noqa: F821
        active_skills: Sequence[Any],
        pending_skills: Sequence[Any],
        current_round: int,
    ) -> Dict[str, int]:
        """Add new nodes and rewire edges to/from changed nodes.

        Returns a small report ``{added_segments, added_skills, edges_added,
        segments_pruned}`` for logging.
        """
        report = {
            "added_segments": 0,
            "added_skills": 0,
            "edges_added": 0,
            "segments_pruned": 0,
        }

        # ── 1. Prune stale segments ────────────────────────────────────
        cutoff = current_round - SEGMENT_MAX_AGE_TASKS
        if cutoff > 0:
            for nid in list(self.nodes):
                if not nid.startswith("seg::"):
                    continue
                if self.nodes[nid].extracted_at_round < cutoff:
                    self.remove_node(nid)
                    report["segments_pruned"] += 1

        # ── 2. Add segment nodes ───────────────────────────────────────
        new_segment_ids: List[str] = []
        for seg in trace_segments or []:
            node = _segment_to_node(seg, current_round)
            if node is None:
                continue
            if self.add_node(node):
                report["added_segments"] += 1
            new_segment_ids.append(node.id)

        # ── 3. Add skill nodes (active + pending) ──────────────────────
        new_skill_ids: List[str] = []
        for sk in list(active_skills or []) + list(pending_skills or []):
            node = _skill_to_node(sk, current_round)
            if node is None:
                continue
            if self.add_node(node):
                report["added_skills"] += 1
            new_skill_ids.append(node.id)

        # Remove skill nodes whose status flipped to disabled/archived
        live_skill_ids = set(new_skill_ids)
        for nid in list(self.nodes):
            if nid.startswith("sk::") and nid not in live_skill_ids:
                self.remove_node(nid)

        # ── 4. Wire edges between newly-added/changed nodes and ALL
        #       existing nodes (cheap since each node is small). ─────────
        edges_added = 0
        new_ids_set = set(new_segment_ids) | set(new_skill_ids)
        all_ids = list(self.nodes.keys())
        self._encode_nodes([self.nodes[n] for n in sorted(new_ids_set)])

        # Rebuild edges incident to changed nodes, including older segments
        # whose IDs sort before the current node. Drop obsolete weights first.
        for a in sorted(new_ids_set):
            for b in all_ids:
                if a == b or (b in new_ids_set and b < a):
                    continue
                self.edges.pop(tuple(sorted((a, b))), None)
                self._adj[a].discard(b)
                self._adj[b].discard(a)
                edges_added += self._wire_pair(self.nodes[a], self.nodes[b])

        report["edges_added"] = edges_added
        return report

    def _encode_nodes(self, nodes: Sequence[GraphNode]) -> None:
        """Batch only new texts. No external requests without explicit embedding credentials."""
        from .embedding_config import embedding_credentials
        if not os.getenv("SKILL_EMBEDDING_API_KEY") or os.getenv("SKILL_RETRIEVER_BACKEND") == "bow":
            return
        from openai import OpenAI
        key, base = embedding_credentials()
        inputs = sorted({n.text for n in nodes if n.text and not n.embedding and n.text not in self._vectors})
        if inputs:
            client = OpenAI(api_key=key, base_url=base)
            options = {"model": os.getenv("SKILL_EMBEDDING_MODEL", "text-embedding-3-small")}
            if os.getenv("SKILL_EMBEDDING_DIMENSIONS"):
                options["dimensions"] = int(os.environ["SKILL_EMBEDDING_DIMENSIONS"])
            for i in range(0, len(inputs), 64):
                batch = inputs[i:i + 64]
                response = client.embeddings.create(input=batch, **options)
                if len(response.data) != len(batch):
                    raise ValueError("Incomplete graph embedding batch")
                for row in response.data:
                    self._vectors[batch[row.index]] = row.embedding
        for node in nodes:
            if not node.embedding:
                node.embedding = self._vectors.get(node.text)

    def _wire_pair(self, a: GraphNode, b: GraphNode) -> int:
        # Cosine of binary n-gram vectors discounts length differences
        # between short observations and functions containing boilerplate.
        left, right = _ngrams(a.text), _ngrams(b.text)
        sparse = len(left & right) / math.sqrt(max(1, len(left) * len(right)))
        semantic = _cosine(a.embedding or [], b.embedding or [])
        errors = _jaccard(_tokenize(a.metadata.get("error", "")), _tokenize(b.metadata.get("error", "")))
        tools = _jaccard(a.tools, b.tools)
        weight = 0.45 * sparse + 0.35 * semantic + 0.20 * errors
        if weight < MIN_EDGE_WEIGHT:
            return 0
        purity = []
        if tools >= TOOL_THRESHOLD:
            purity.append("tool")
        if semantic >= EMBEDDING_THRESHOLD:
            purity.append("embedding")
        if errors > 0:
            purity.append("error")
        self._add_edge(a.id, b.id, "overlap", weight, {
            "sparse": sparse, "semantic": semantic, "errors": errors, "purity": purity,
        })
        return 1


    def find_candidate_cliques(
        self,
        *,
        max_size: int = CLIQUE_MAX_SIZE,
        min_size: int = CLIQUE_MIN_SIZE,
    ) -> List[Clique]:
        """Find candidate cliques with a bounded Bron–Kerbosch search."""
        cliques: List[Clique] = []

        def bk(R: Set[str], P: Set[str], X: Set[str]) -> None:
            if len(R) >= min_size and (not P and not X or len(R) >= max_size):
                cliques.append(self._materialize_clique(R))
                if len(R) >= max_size:
                    return
            if len(R) >= max_size:
                return
            # pivot for efficiency
            if P or X:
                pivot = max(sorted(P | X), key=lambda u: len(self._adj.get(u, set()) & P), default=None)
                pivot_neighbors = self._adj.get(pivot, set()) if pivot is not None else set()
            else:
                pivot_neighbors = set()
            for v in sorted(P - pivot_neighbors):
                v_neighbors = self._adj.get(v, set())
                bk(R | {v}, P & v_neighbors, X & v_neighbors)
                P = P - {v}
                X = X | {v}

        bk(set(), set(self.nodes.keys()), set())

        # de-dup by frozenset(node ids)
        seen: Set[frozenset] = set()
        unique: List[Clique] = []
        for c in cliques:
            key = frozenset(c.nodes)
            if key in seen:
                continue
            seen.add(key)
            unique.append(c)
        # sort by total weight desc
        unique.sort(key=lambda c: -sum(e.weight for e in c.edges))
        return unique

    def _materialize_clique(self, ids: Set[str]) -> Clique:
        edge_list: List[GraphEdge] = []
        types: Set[str] = set()
        ids_sorted = sorted(ids)
        for i, a in enumerate(ids_sorted):
            for b in ids_sorted[i + 1:]:
                key = (a, b)
                for e in self.edges.get(key, []):  # type: ignore[arg-type]
                    edge_list.append(e)
                    types.add(e.edge_type)
                    types.update(e.metadata.get("purity", []))
        return Clique(nodes=ids_sorted, edges=edge_list, edge_types_present=types)


    def filter_cliques(
        self,
        cliques: Sequence[Clique],
        *,
        require_current_window_trace_segment: bool = True,
        forbid_pure_skill_only: bool = True,
        require_train_task_coverage: bool = True,
        min_train_task_coverage: int = 2,
        min_size: int = 2,
    ) -> List[Clique]:
        """Filter by clique size, node types and source task coverage."""
        out: List[Clique] = []
        for c in cliques:
            if len(c.nodes) < min_size:
                continue
            if forbid_pure_skill_only and c.is_pure_skill():
                continue
            if require_current_window_trace_segment and not c.has_segment():
                continue
            if require_train_task_coverage:
                tasks = set()
                for nid in c.nodes:
                    n = self.nodes.get(nid)
                    if n and n.source_task_id:
                        tasks.add(n.source_task_id)
                if len(tasks) < min_train_task_coverage:
                    continue
            out.append(c)
        return out

    # ── Helpers for downstream readers ─────────────────────────────────

    def skill_summaries_for_clique(
        self,
        clique: Clique,
        *,
        store: Any,
    ) -> List[Dict[str, Any]]:
        """Look up the Skill summaries that ``store.summaries(clique.skill_nodes)``
        would have returned. Decoupled here so refactor.py can call it."""
        out = []
        for nid in clique.skill_node_ids():
            sk_name = nid[len("sk::"):]
            sk = store.get(sk_name) if store else None
            if sk is None:
                continue
            out.append({
                "name": sk.name,
                "description": (sk.description or "")[:400],
                "status": sk.status,
                "version": sk.version,
                "kind": sk.kind,
                "used_count": sk.used_count,
                "helpful_ratio": sk.helpful_ratio,
                "deps": list(sk.dependencies or []),
                "code_preview": (sk.code or "")[:600],
            })
        return out

    def stats(self) -> Dict[str, int]:
        n_seg = sum(1 for n in self.nodes.values() if n.node_type == "segment")
        n_skill_a = sum(1 for n in self.nodes.values() if n.node_type == "skill_active")
        n_skill_p = sum(1 for n in self.nodes.values() if n.node_type == "skill_pending")
        n_edges = sum(len(v) for v in self.edges.values())
        return {
            "n_segments": n_seg,
            "n_skills_active": n_skill_a,
            "n_skills_pending": n_skill_p,
            "n_edges": n_edges,
            "n_embedded": sum(bool(n.embedding) for n in self.nodes.values()),
        }


# ── Light-weight node converters ───────────────────────────────────────────


@dataclass
class SegmentNode:
    """A group of trace steps used as one graph node."""

    segment_id: str                      # e.g. "<task_id>::seg<idx>"
    text: str                            # condensed obs+code+result
    tools: Set[str] = field(default_factory=set)
    source_task_id: str = ""
    embedding: Optional[List[float]] = field(default=None, repr=False)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _segment_to_node(seg: Any, current_round: int) -> Optional[GraphNode]:
    if isinstance(seg, GraphNode) and seg.node_type == "segment":
        if seg.extracted_at_round < 0:
            seg.extracted_at_round = current_round
        return seg
    if isinstance(seg, SegmentNode):
        return GraphNode(
            id=f"seg::{seg.segment_id}",
            node_type="segment",
            text=seg.text or "",
            embedding=seg.embedding,
            tools=set(seg.tools or set()),
            extracted_at_round=current_round,
            source_task_id=seg.source_task_id or "",
            metadata=dict(seg.metadata or {}),
        )
    if isinstance(seg, dict):
        sid = str(seg.get("segment_id") or seg.get("id") or "")
        if not sid:
            return None
        return GraphNode(
            id=f"seg::{sid}",
            node_type="segment",
            text=str(seg.get("text") or ""),
            embedding=list(seg.get("embedding") or []) or None,
            tools=set(seg.get("tools") or []),
            extracted_at_round=current_round,
            source_task_id=str(seg.get("source_task_id") or ""),
            metadata=dict(seg.get("metadata") or {}),
        )
    return None


def _skill_to_node(sk: Any, current_round: int) -> Optional[GraphNode]:
    if sk is None:
        return None
    name = getattr(sk, "name", None)
    if not name:
        return None
    status = getattr(sk, "status", "active")
    if status not in ("active", "pending"):
        return None
    node_type = "skill_active" if status == "active" else "skill_pending"
    text = " ".join([
        str(getattr(sk, "name", "") or ""),
        str(getattr(sk, "description", "") or ""),
        str(getattr(sk, "code", "") or "")[:1000],
    ])
    return GraphNode(
        id=f"sk::{name}",
        node_type=node_type,
        text=text,
        embedding=list(getattr(sk, "embedding", None) or []) or None,
        tools=_extract_tools_from_skill(sk),
        extracted_at_round=int(getattr(sk, "extracted_at_round", current_round) or current_round),
        source_task_id=str(getattr(sk, "source_task_id", "") or ""),
        metadata={"version": getattr(sk, "version", 1), "status": status},
    )


def _extract_tools_from_skill(sk: Any) -> Set[str]:
    """Heuristic: pick out controller.<tool>(... and known mc-API symbols
    from the skill body. Used for the clique purity check."""
    code = str(getattr(sk, "code", "") or "")
    tools: Set[str] = set()
    for m in re.finditer(r"controller\.(\w+)\s*\(", code):
        tools.add(m.group(1))
    # also pick a few keywords from description
    desc = str(getattr(sk, "description", "") or "").lower()
    for kw in ("craft", "mine", "smelt", "place", "equip", "navigate",
               "harvest", "find", "chop", "search", "detect"):
        if kw in desc:
            tools.add(kw)
    return tools


__all__ = [
    "OverlapGraph",
    "GraphNode",
    "GraphEdge",
    "Clique",
    "SegmentNode",
]
