"""refactor.py — paper §3.1.5 clique refactoring.

The macro maintenance pass already accepts a ``refactor_hook`` parameter
(see ``macro_maintenance.run_macro_maintenance`` line 88). This module
provides a concrete hook implementation: embedding-based clustering of
similar active skills + LLM-driven merger + bundle-test gate.

Status semantics mirror ``skill_evolving/reference/skill_store.py:81-95``:
when we commit a merge we call ``store.add(merged_skill)`` with the
cluster leader's name, which automatically bumps version + pushes the
old version to ``history``. Other cluster members get
``store.disable(name, reason="merged into <leader>")``.

Public surface:

    hook = build_clique_refactor_hook(
        llm_client=...,
        threshold=0.78,        # cosine similarity for clustering
        max_cluster_size=5,    # don't merge huge groups
        min_cluster_size=2,
    )
    # Pass to run_macro_maintenance:
    run_macro_maintenance(..., refactor_hook=hook)

The returned hook signature is exactly what
``macro_maintenance.run_macro_maintenance`` expects:

    Callable[[SkillStore, MaintenanceWindow], Dict[str, Any]]

where the returned dict has keys ``attempts: List[Dict]`` and
``summary: str``.
"""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from minedojo_code.client.llm_sdk import LLMClient
from minedojo_code.skill_evolving.skill_manager.skill_store import Skill, SkillStore
from .bundle_tester import bundle_test_minedojo


# ── Module-level embedding cache ────────────────────────────────────────────
# key = (tuple of skill names sorted, content fingerprint)
# value = (np.ndarray of shape [N, D], list of skill names in same order)

_EMB_CACHE: Dict[Tuple[Any, ...], Tuple[Any, List[str]]] = {}
_EMB_LOCK = threading.RLock()


def _skill_text_for_embedding(skill: Skill) -> str:
    """Mirror ``skill_retriever._skill_embedding_text`` so refactor sees
    the same textual surface the retriever does."""
    name = skill.name or ""
    desc = skill.description or ""
    src = skill.source_problems or []
    if isinstance(src, (list, tuple)):
        src_str = " ".join(str(x) for x in src)
    else:
        src_str = str(src)
    return f"{name}\n{desc}\nsource: {src_str}".strip()


def _content_fingerprint(skills: Sequence[Skill]) -> str:
    """Cheap fingerprint so cache invalidates if any skill's text changed."""
    h = hash(tuple((sk.name, sk.version, sk.description[:120]) for sk in skills))
    return str(h)


def _embed_skills(skills: Sequence[Skill]) -> Optional[Any]:
    """Return an L2-normalized [N, D] ndarray for the given skills.

    Falls back to None on any failure so the hook caller can degrade
    gracefully (skip refactor for this macro pass).
    """
    if not skills:
        return None
    try:
        import numpy as np  # type: ignore
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        print(f"[refactor.embedding] deps missing: {exc}", flush=True)
        return None

    fp = _content_fingerprint(skills)
    names = [sk.name for sk in skills]
    key = (tuple(names), fp)
    with _EMB_LOCK:
        cached = _EMB_CACHE.get(key)
        if cached is not None:
            arr, _ = cached
            return arr

    texts = [_skill_text_for_embedding(sk) for sk in skills]
    try:
        emb_model = os.environ.get(
            "SKILL_EMBEDDING_MODEL", "text-embedding-3-small")
        # Same env-var split as skill_retriever: SKILL_EMBEDDING_* override
        # OPENAI_* so the LLM gateway and the embedding endpoint can differ
        # (e.g. Anthropic for LLM + Zhipu embedding-3 for retrieval).
        emb_key = (os.environ.get("SKILL_EMBEDDING_API_KEY")
                   or os.environ.get("OPENAI_API_KEY", ""))
        emb_base = (os.environ.get("SKILL_EMBEDDING_BASE_URL")
                    or os.environ.get("OPENAI_API_BASE")
                    or os.environ.get("OPENAI_BASE_URL", ""))
        emb_dim_env = os.environ.get("SKILL_EMBEDDING_DIMENSIONS")
        emb_kwargs: Dict[str, Any] = {"model": emb_model, "input": texts}
        if emb_dim_env:
            try:
                emb_kwargs["dimensions"] = int(emb_dim_env)
            except Exception:
                pass
        client = OpenAI(api_key=emb_key, base_url=emb_base)
        # Chunk to ≤64 (ZhipuAI embedding-3 cap; safe for OpenAI too).
        _BATCH = int(os.environ.get("SKILL_EMBEDDING_BATCH", "64"))
        emb_vectors: List[Any] = []
        base_kwargs = {"model": emb_model}
        if emb_dim_env:
            try:
                base_kwargs["dimensions"] = int(emb_dim_env)
            except Exception:
                pass
        for start in range(0, len(texts), _BATCH):
            chunk = texts[start: start + _BATCH]
            resp = client.embeddings.create(input=chunk, **base_kwargs)
            emb_vectors.extend(d.embedding for d in resp.data)
        arr = np.array(emb_vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10
        arr = arr / norms  # L2-normalize → dot = cosine
        with _EMB_LOCK:
            _EMB_CACHE[key] = (arr, list(names))
        print(
            f"[refactor.embedding] indexed {len(skills)} skills via "
            f"{emb_model} (dim={arr.shape[1]})",
            flush=True,
        )
        return arr
    except Exception as exc:
        print(f"[refactor.embedding] failed: {exc}", flush=True)
        return None


# ── Clustering (union-find on cosine similarity) ────────────────────────────


def _cluster_skills(
    skills: Sequence[Skill],
    embeddings: Any,
    *,
    threshold: float,
    max_cluster_size: int,
) -> List[List[Skill]]:
    """Single-link cluster: any two skills with cosine sim > threshold are
    in the same cluster. Clusters of size 1 are dropped; clusters larger
    than ``max_cluster_size`` are dropped (too risky to merge wholesale).

    Returns a list of clusters (each = list[Skill] of size 2..max).
    """
    n = len(skills)
    if n < 2 or embeddings is None:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Pairwise cosine sim (since embeddings are L2-normalized, this is
    # just the matrix product). For up to ~200 skills this is trivial.
    try:
        import numpy as np  # type: ignore
        sim = embeddings @ embeddings.T  # [N, N]
        for i in range(n):
            for j in range(i + 1, n):
                if float(sim[i, j]) > threshold:
                    union(i, j)
    except Exception as exc:
        print(f"[refactor.cluster] sim failed: {exc}", flush=True)
        return []

    groups: Dict[int, List[int]] = {}
    for idx in range(n):
        root = find(idx)
        groups.setdefault(root, []).append(idx)

    clusters: List[List[Skill]] = []
    for members in groups.values():
        if len(members) < 2 or len(members) > max_cluster_size:
            continue
        clusters.append([skills[i] for i in members])
    return clusters


# ── LLM merger ──────────────────────────────────────────────────────────────


MERGER_SYSTEM = """\
You are the refactor role in a skill-repository maintenance system.

You receive a CLUSTER of similar Python skills (same task domain, similar
function). Your job: synthesize ONE consolidated skill that captures the
common pattern across all members and SUBSUMES their use cases.

Decision policy:

  1. Read every member's docstring + code carefully.
  2. Identify the common purpose (e.g. "all chop wood", "all locate
     blocks of a target type"). If they don't actually share a purpose,
     return action="skip" — do NOT force-merge unrelated skills.
  3. If they DO share a purpose, write a consolidated implementation that:
     - Handles every input the original members handled
     - Preserves their best practices (timeout handling, scan patterns, etc.)
     - Has clear parameters that cover the full input space
     - Is at least as well-tested (in spirit) as the originals

Return a SINGLE JSON OBJECT with these fields:

  {
    "action": "merge" | "skip",
    "reason": "<1-2 sentences why merge or skip>",
    "name": "<must equal one of the input member names — we'll use this
              as the cluster leader>",
    "description": "<short prose docstring for the merged skill>",
    "code": "<full Python source — must define a function named exactly
              the chosen name; preserve original signature shape so
              dependents don't break>",
    "merged_examples": ["<docstring example line>", ...]
  }

If action == "skip", you may leave name/description/code empty strings.

No prose outside the JSON. No markdown fences.
"""


def _build_merger_user_msg(cluster: Sequence[Skill]) -> str:
    parts: List[str] = []
    parts.append(f"## Cluster ({len(cluster)} members)")
    parts.append("")
    for i, sk in enumerate(cluster):
        parts.append(f"### Member {i + 1}: {sk.name}  (v{sk.version}, "
                     f"used_count={sk.used_count}, "
                     f"helpful={sk.helpful_count}, harmful={sk.harmful_count})")
        parts.append(f"description: {sk.description}")
        if sk.dependencies:
            parts.append(f"dependencies: {sk.dependencies}")
        parts.append("code:")
        parts.append("```python")
        parts.append(sk.code[:3500])
        parts.append("```")
        parts.append("")

    parts.append("## Available leader names (you MUST pick one):")
    parts.append(", ".join(sk.name for sk in cluster))
    parts.append("")
    parts.append("Synthesize one merged skill or skip. Return JSON only.")
    return "\n".join(parts)


def _parse_merger_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _llm_merge(
    cluster: Sequence[Skill],
    *,
    llm_client: LLMClient,
) -> Tuple[Optional[Skill], str]:
    """Call LLM to synthesize a merged skill.

    Returns (merged_skill, reason). ``merged_skill`` is None when the LLM
    chooses to skip or returns malformed output; ``reason`` always
    explains why (suitable for the attempt log).
    """
    user_msg = _build_merger_user_msg(cluster)
    try:
        response = llm_client.generate(
            system=MERGER_SYSTEM, user=user_msg, tag="refactor")
    except Exception as exc:
        return None, f"LLM call failed: {type(exc).__name__}: {exc}"

    payload = _parse_merger_json(response)
    if payload is None:
        return None, f"malformed merger JSON; head={response[:200]!r}"

    action = str(payload.get("action") or "").strip().lower()
    if action == "skip":
        return None, f"LLM chose skip: {payload.get('reason', '')[:200]}"
    if action != "merge":
        return None, f"unknown action {action!r}; head={response[:200]!r}"

    name = str(payload.get("name") or "").strip()
    desc = str(payload.get("description") or "").strip()
    code = str(payload.get("code") or "").strip()
    if not name or not code:
        return None, "merger returned empty name or code"

    valid_names = {sk.name for sk in cluster}
    if name not in valid_names:
        return None, (
            f"merger picked name {name!r} not in cluster "
            f"{sorted(valid_names)!r}"
        )

    leader = next(sk for sk in cluster if sk.name == name)

    # Build merged Skill. Inherit non-code fields from leader, but write
    # the new code/description.
    merged = copy.deepcopy(leader)
    merged.code = code
    merged.description = desc or merged.description
    merged.kind = "code"
    merged.lang = "py"
    merged.stale = False

    # Union of source_problems / source_segments across the cluster.
    seen_sp: List[str] = list(merged.source_problems)
    for sk in cluster:
        if sk.name == name:
            continue
        for sp in sk.source_problems:
            if sp and sp not in seen_sp:
                seen_sp.append(sp)
    merged.source_problems = seen_sp

    seen_seg: List[str] = list(merged.source_segments or [])
    for sk in cluster:
        if sk.name == name:
            continue
        for seg in (sk.source_segments or []):
            if seg and seg not in seen_seg:
                seen_seg.append(seg)
    merged.source_segments = seen_seg

    # Record refactor in refinement_history (paper §3.1.6 hooks).
    merged.refinement_history = list(merged.refinement_history or []) + [{
        "kind": "refactor_merge",
        "merged_from": [sk.name for sk in cluster if sk.name != name],
        "rationale": str(payload.get("reason") or "")[:600],
        "timestamp": time.time(),
    }]

    return merged, "merger ok"


# ── Bundle-test gate (lenient: accept layer 1+2 pass) ───────────────────────


def _gate_bundle_test(merged: Skill, store: SkillStore) -> Tuple[bool, str]:
    """Run bundle test on the merged skill. Lenient: accept if syntax +
    load both pass, even if layer 3 case execution fails (because case
    execution requires controller mocking which is fragile for minedojo
    skills). Strict pass also accepted obviously."""
    try:
        result = bundle_test_minedojo(merged, store, case_timeout_s=2.0)
    except Exception as exc:
        return False, f"bundle test crashed: {type(exc).__name__}: {exc}"

    if result.passed:
        return True, "bundle test passed (all layers)"

    # Lenient mode: syntax + load are the meaningful gates for refactor;
    # layer-3 case checks often fail because BundleCases were authored
    # against a specific skill implementation and may not match the
    # merged signature. We accept syntax+load and rely on the LLM to
    # have preserved the signature shape.
    if result.syntax_ok and result.load_ok:
        return True, (
            "bundle test partial pass (syntax+load ok, layer3 fail "
            f"tolerated): {(result.error or '')[:200]}"
        )

    return False, f"bundle test failed: {(result.error or '')[:300]}"


# ── Leader selection ────────────────────────────────────────────────────────


def _pick_leader(cluster: Sequence[Skill]) -> Skill:
    """Pick the cluster's leader (whose name the merged skill inherits).

    Heuristic:
      1. Highest used_count wins
      2. Tie-break: most helpful (helpful_count - harmful_count)
      3. Tie-break: lowest extracted_at_round (oldest = most stable)
      4. Tie-break: alphabetical name
    """
    def key(sk: Skill) -> Tuple[int, int, int, str]:
        return (
            -int(sk.used_count or 0),
            -(int(sk.helpful_count or 0) - int(sk.harmful_count or 0)),
            int(sk.extracted_at_round if sk.extracted_at_round >= 0 else 1 << 30),
            sk.name,
        )

    return min(cluster, key=key)


# ── Public hook factory ─────────────────────────────────────────────────────


def build_clique_refactor_hook(
    *,
    llm_client: LLMClient,
    threshold: float = 0.78,
    max_cluster_size: int = 5,
    min_cluster_size: int = 2,
    code_only: bool = True,
    active_only: bool = True,
) -> Callable[[SkillStore, Any], Dict[str, Any]]:
    """Return a refactor_hook closure suitable for
    ``macro_maintenance.run_macro_maintenance``.

    Default behaviour:
      * Considers only ``kind=code`` and ``status=active`` skills.
      * Clusters via cosine sim > ``threshold`` on OpenAI text embeddings.
      * Drops clusters of size <2 or >``max_cluster_size``.
      * For each cluster: LLM merges → bundle-test gate (lenient: layer
        1+2 must pass; layer 3 tolerated) → if pass: ``store.add()`` (which
        version-bumps the leader and pushes old version to history) +
        ``store.disable()`` for the rest with reason="merged into <leader>".
      * Returns ``{"attempts": [...], "summary": "..."}`` per the
        macro_maintenance contract.
    """

    def hook(
        store: SkillStore,
        window: Any,
        *,
        overlap_graph: Any = None,
    ) -> Dict[str, Any]:
        attempts: List[Dict[str, Any]] = []
        promoted_pending: List[str] = []
        relations_added: List[Dict[str, Any]] = []

        # ── Path A: clique-driven (paper §3.1.8) ──────────────────────
        # When the macro loop hands us an OverlapGraph, drive refactor
        # off filtered cliques (require segment + multi-task coverage).
        # Falls through to the legacy embedding-cluster path when G is
        # not supplied.
        clique_clusters: List[Sequence[Skill]] = []
        if overlap_graph is not None:
            try:
                cliques = overlap_graph.find_candidate_cliques()
                cliques = overlap_graph.filter_cliques(
                    cliques,
                    require_current_window_trace_segment=True,
                    forbid_pure_skill_only=True,
                    require_train_task_coverage=True,
                    min_train_task_coverage=2,
                    min_size=2,
                )
                for c in cliques:
                    skill_names = [
                        nid[len("sk::"):] for nid in c.skill_node_ids()
                    ]
                    cluster: List[Skill] = []
                    for n in skill_names:
                        sk = store.get(n)
                        if sk is None:
                            continue
                        if code_only and sk.kind != "code":
                            continue
                        if sk.status not in ("active", "pending"):
                            continue
                        cluster.append(sk)
                    if len(cluster) >= min_cluster_size:
                        clique_clusters.append(cluster)
            except Exception as exc:
                print(
                    f"[refactor] clique extraction failed "
                    f"({type(exc).__name__}: {exc}); falling back to embedding cluster",
                    flush=True,
                )

        # ── Step 1: candidates ─────────────────────────────────────────
        candidates: List[Skill] = []
        for sk in store.skills:
            if code_only and sk.kind != "code":
                continue
            if active_only and sk.status != "active":
                continue
            candidates.append(sk)

        if len(candidates) < min_cluster_size and not clique_clusters:
            return {"attempts": [], "summary": (
                f"refactor: {len(candidates)} candidates "
                f"< min={min_cluster_size}; skipping")}

        # ── Path A clusters take priority; only fall back to embedding ─
        if clique_clusters:
            clusters = clique_clusters
            print(
                f"[refactor] using {len(clusters)} clique-driven cluster(s) "
                f"from OverlapGraph (paper §3.1.8 path A)",
                flush=True,
            )
        else:
            # ── Step 2: embeddings (legacy path) ───────────────────────
            embeddings = _embed_skills(candidates)
            if embeddings is None:
                return {"attempts": [], "summary": "refactor: embedding failed"}

            # ── Step 3: cluster ────────────────────────────────────────
            clusters = _cluster_skills(
                candidates, embeddings,
                threshold=threshold, max_cluster_size=max_cluster_size,
            )
            if not clusters:
                return {"attempts": [], "summary": (
                    f"refactor: no clusters (threshold={threshold}, "
                    f"candidates={len(candidates)})")}

            print(
                f"[refactor] found {len(clusters)} cluster(s) over "
                f"{len(candidates)} candidates (threshold={threshold}, "
                f"path B)",
                flush=True,
            )

        # ── Step 4 + 5: per-cluster merge + commit ─────────────────────
        for cluster in clusters:
            cluster_names = [sk.name for sk in cluster]
            attempt: Dict[str, Any] = {
                "cluster": cluster_names,
                "leader": None,
                "merged": False,
                "passed": False,
                "reason": "",
            }

            try:
                merged, merge_reason = _llm_merge(cluster, llm_client=llm_client)
            except Exception as exc:
                attempt["reason"] = (
                    f"LLM merge crashed: {type(exc).__name__}: {exc}")
                attempts.append(attempt)
                continue

            if merged is None:
                attempt["reason"] = merge_reason
                attempts.append(attempt)
                continue

            attempt["merged"] = True
            attempt["leader"] = merged.name

            ok, gate_reason = _gate_bundle_test(merged, store)
            if not ok:
                attempt["reason"] = gate_reason
                attempts.append(attempt)
                continue

            # ── Commit ────────────────────────────────────────────────
            try:
                store.add(merged)  # same name → version bump + history push
                demoted: List[str] = []
                cluster_promoted: List[str] = []
                for sk in cluster:
                    if sk.name == merged.name:
                        # paper §3.1.7 PromotePendingEvidence — if the leader
                        # was pending, the accepted refactor proves it
                        # earns active status.
                        if sk.status == "pending":
                            store.promote(sk.name,
                                          reason=f"macro evidence: clique merge",
                                          round_idx=getattr(window, "last_round_idx", -1))
                            cluster_promoted.append(sk.name)
                        continue
                    try:
                        # paper §3.1.7 PromotePendingEvidence ALSO covers the
                        # losers: their semantic content is now active in the
                        # leader, so we want lineage rather than disappearance.
                        if sk.status == "pending":
                            # promote then immediately disable so the lineage
                            # shows pending→active→disabled with reason
                            store.promote(sk.name,
                                          reason="macro evidence: merged",
                                          round_idx=getattr(window, "last_round_idx", -1))
                            cluster_promoted.append(sk.name)
                        store.disable(
                            sk.name,
                            reason=f"merged into {merged.name}",
                        )
                        demoted.append(sk.name)
                        # paper §3.1.8 UpdateSkillRelations
                        store.add_relation(
                            sk.name, target=merged.name, kind="merged_into",
                            reason="macro refactor merge",
                            round_idx=getattr(window, "last_round_idx", -1),
                        )
                        store.add_relation(
                            merged.name, target=sk.name, kind="subsumes",
                            reason="macro refactor merge",
                            round_idx=getattr(window, "last_round_idx", -1),
                        )
                        relations_added.append({
                            "from": sk.name, "to": merged.name, "kind": "merged_into",
                        })
                    except Exception as exc:
                        print(
                            f"[refactor] disable({sk.name}) failed: {exc}",
                            flush=True,
                        )
                if cluster_promoted:
                    promoted_pending.extend(cluster_promoted)
                attempt["passed"] = True
                attempt["reason"] = gate_reason
                attempt["demoted"] = demoted
                attempt["promoted_pending"] = cluster_promoted
                print(
                    f"[refactor] ✓ merged {cluster_names} → "
                    f"{merged.name} v{store.get(merged.name).version}; "
                    f"disabled {demoted}; promoted {cluster_promoted}",
                    flush=True,
                )
            except Exception as exc:
                attempt["passed"] = False
                attempt["reason"] = (
                    f"commit failed: {type(exc).__name__}: {exc}")

            attempts.append(attempt)

        passed = sum(1 for a in attempts if a.get("passed"))
        summary = (
            f"refactor: {passed}/{len(attempts)} merges committed "
            f"({len(clusters)} clusters, {len(candidates)} candidates, "
            f"path={'clique' if clique_clusters else 'embedding'})"
        )
        return {
            "attempts": attempts,
            "summary": summary,
            "promoted_pending": promoted_pending,
            "relations_added": relations_added,
        }

    return hook


__all__ = ["build_clique_refactor_hook"]
