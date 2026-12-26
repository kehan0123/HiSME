from __future__ import annotations

import os
from .embedding_config import embedding_credentials
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RetrievedSkill:
    skill_id: int
    group_id: int
    name: str
    version: str
    docstring: str
    code: str

    def prompt_block(self) -> str:
        header = f"# Retrieved skill: {self.name} ({self.version})"
        if self.docstring:
            header += f"\n# {self.docstring.strip()}"
        return f"{header}\n{self.code.strip()}"


class SkillEvolvingRetriever:
    """Retriever over the local JSON SkillStore built from MineDojo traces."""

    def __init__(
        self,
        *,
        root: Optional[str] = None,
        db_url: Optional[str] = None,
        local_store_path: Optional[str] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> None:
        default_root = Path(__file__).resolve().parents[1]
        self.root = Path(
            root or os.environ.get("SKILL_EVOLVING_ROOT", str(default_root))
        )
        self.db_url = db_url or os.environ.get("SKILL_DB_URL", "")
        self.local_store_path = Path(
            local_store_path
            or os.environ.get(
                "SKILL_LOCAL_STORE_JSON",
                str(default_root / "run" / "skills_store.json"),
            )
        )
        self.top_k = int(os.environ.get("SKILL_RETRIEVAL_TOP_K", top_k or 3))
        self.similarity_threshold = float(
            os.environ.get("SKILL_RETRIEVAL_SIMILARITY", 0.5 if similarity_threshold is None else similarity_threshold)
        )
        self._local_store_cache = None
        self._local_store_mtime: Optional[float] = None

    @property
    def enabled(self) -> bool:
        return self.local_store_path.exists()

    def build_query(self, *, task: str, subtask: str = "", obs_text: str = "") -> str:
        parts = [f"Task: {task}"]
        if subtask and subtask != task:
            parts.append(f"Current subtask: {subtask}")
        if obs_text:
            parts.append("Observation summary:\n" + obs_text[:1200])
        return "\n\n".join(parts)

    def retrieve_for_context(
        self,
        *,
        task: str,
        subtask: str = "",
        obs_text: str = "",
        top_k: Optional[int] = None,
    ) -> List[RetrievedSkill]:
        if not self.enabled:
            return []
        query = self.build_query(task=task, subtask=subtask, obs_text=obs_text)
        return self.retrieve(query=query, top_k=top_k)

    def retrieve(self, *, query: str, top_k: Optional[int] = None) -> List[RetrievedSkill]:
        if not self.enabled:
            return []

        local_skills = self._retrieve_local(query=query, top_k=top_k or self.top_k)
        if local_skills:
            return local_skills

        return []

    def _retrieve_local(self, *, query: str, top_k: int) -> List[RetrievedSkill]:
        if not self.local_store_path.exists():
            return []
        try:
            store = self._load_local_store()

            # The held-out runner explicitly selects active-only retrieval.
            active_only = os.environ.get(
                "SKILL_RETRIEVE_ACTIVE_ONLY", "0"
            ).strip() == "1"
            if hasattr(store, "active_skills") and active_only:
                candidates = store.active_skills()
            elif hasattr(store, "active_and_pending"):
                candidates = store.active_and_pending()
            else:
                candidates = list(getattr(store, "skills", []))

            task_id = os.getenv("DYNAMIC_TASK_ID", "")
            candidates = [sk for sk in candidates if not sk.stale and
                          task_id not in (sk.retrieval_guard or {}).get("harmful_task_ids", [])]
            # Backend dispatch: SKILL_RETRIEVER_BACKEND ∈
            #   "embedding"  → OpenAI embeddings via the configured gateway
            #                  (text-embedding-3-small by default), with a
            #                  graceful fall-through to bow on API failure.
            #   "bow" → bag-of-words TF cosine
            #                  through SkillStore.retrieve()
            backend = os.environ.get(
                "SKILL_RETRIEVER_BACKEND", "embedding"
            ).strip().lower()
            embedding_key, _ = embedding_credentials()
            if backend == "embedding" and embedding_key and not embedding_key.startswith("sk-ant-"):
                emb_skills = self._retrieve_local_embedding(
                    query=query, top_k=top_k,
                    candidates=candidates,
                    active_only=active_only,
                )
                if emb_skills is not None:
                    return emb_skills
                # Embedding API failed → fall through to BoW.

            # `retrieve()` accepts a `candidates` kwarg in our v4 store; older
            # stores (e.g. skill_evolving's) may not, in which case we fall
            # back to plain retrieve and trust the result.
            try:
                retrieved = store.retrieve(query, top_k=top_k, candidates=candidates)
            except TypeError:
                retrieved = store.retrieve(query, top_k=top_k)

            skills: List[RetrievedSkill] = []
            for idx, skill in enumerate(retrieved, start=1):
                # Defensive: drop disabled/archived even if a custom store
                # surfaces them somehow.
                status = getattr(skill, "status", "active")
                if status in {"disabled", "archived"}:
                    continue
                if active_only and status != "active":
                    continue
                skills.append(
                    RetrievedSkill(
                        skill_id=idx,
                        group_id=0,
                        name=skill.name,
                        version=f"v{skill.version}",
                        docstring=skill.description or "",
                        code=skill.code,
                    )
                )
            return skills
        except Exception as exc:
            print(f"[SkillRetrieval] local store retrieval failed: {exc}")
            return []


    _EMB_LOCK = threading.Lock()
    # Per-process cache, keyed by (store_path, store_mtime, active_only):
    #   value = (skills_list, np.ndarray of shape [n, dim], embedding_text_list)
    _emb_cache: Dict[Tuple[str, float, bool], Tuple[List[Any], Any, List[str]]] = {}

    @staticmethod
    def _skill_embedding_text(skill: Any) -> str:
        """Build the document text we encode for retrieval.

        Mirrors what `skill_manager.skill_store.retrieve()` already feeds the
        BoW tokenizer (description + name + source_problems), so the corpus
        view is identical — we only swap the similarity metric.
        """
        desc = getattr(skill, "description", "") or ""
        name = getattr(skill, "name", "") or ""
        src = getattr(skill, "source_problems", None) or []
        if isinstance(src, (list, tuple)):
            src_str = " ".join(str(x) for x in src)
        else:
            src_str = str(src)
        return f"{name}\n{desc}\nsource: {src_str}".strip()

    def _retrieve_local_embedding(
        self,
        *,
        query: str,
        top_k: int,
        candidates: List[Any],
        active_only: bool,
    ) -> Optional[List[RetrievedSkill]]:
        """Return RetrievedSkill[] using OpenAI-compatible embeddings.

        Returns None on hard failure so the caller can fall through to BoW.
        """
        if not candidates:
            return []
        try:
            import numpy as np  # type: ignore
            from openai import OpenAI  # type: ignore
        except Exception as exc:
            print(f"[SkillRetrieval.embedding] deps missing: {exc}; falling back to BoW",
                  flush=True)
            return None

        # Lazy / mtime-keyed cache so subsequent retrieves on the same store
        # don't re-embed the corpus.
        key = (str(self.local_store_path),
               self._local_store_mtime or 0.0,
               bool(active_only), tuple(s.name for s in candidates))
        with self._EMB_LOCK:
            cached = self._emb_cache.get(key)
            if cached is not None:
                cached_skills, corpus_emb, _ = cached
                # If candidate set has changed (caller may filter further),
                # we trust the cached corpus which used the same active_only
                # flag. If skills-list size differs, invalidate cache.
                if len(cached_skills) != len(candidates):
                    cached = None
                    self._emb_cache.pop(key, None)

        if cached is None:
            corpus_texts = [self._skill_embedding_text(s) for s in candidates]
            try:
                emb_model = os.environ.get(
                    "SKILL_EMBEDDING_MODEL", "text-embedding-3-small")
                # Embedding endpoint can be decoupled from the LLM gateway:
                # SKILL_EMBEDDING_API_KEY / SKILL_EMBEDDING_BASE_URL win, then
                # fall back to OPENAI_API_*. This lets parent process use an
                # Anthropic key for LLM and a Zhipu (or other) key for
                # embeddings simultaneously.
                emb_key, emb_base = embedding_credentials()
                emb_dim_env = os.environ.get("SKILL_EMBEDDING_DIMENSIONS")
                emb_kwargs: Dict[str, Any] = {
                    "model": emb_model, "input": corpus_texts}
                if emb_dim_env:
                    try:
                        emb_kwargs["dimensions"] = int(emb_dim_env)
                    except Exception:
                        pass
                client = OpenAI(api_key=emb_key, base_url=emb_base)
                # Chunk into ≤64-item batches: ZhipuAI embedding-3 caps batch
                # at 64; OpenAI text-embedding-3 has a much higher limit but
                # also tolerates 64. Safe default for both backends.
                _BATCH = int(os.environ.get("SKILL_EMBEDDING_BATCH", "64"))
                emb_vectors: List[Any] = []
                base_kwargs = {"model": emb_model}
                if emb_dim_env:
                    try:
                        base_kwargs["dimensions"] = int(emb_dim_env)
                    except Exception:
                        pass
                for start in range(0, len(corpus_texts), _BATCH):
                    chunk = corpus_texts[start: start + _BATCH]
                    resp = client.embeddings.create(input=chunk, **base_kwargs)
                    emb_vectors.extend(d.embedding for d in resp.data)
                corpus_emb = np.array(emb_vectors, dtype=np.float32)
                # L2-normalize so dot product = cosine similarity
                norms = np.linalg.norm(corpus_emb, axis=1, keepdims=True) + 1e-10
                corpus_emb = corpus_emb / norms
                with self._EMB_LOCK:
                    self._emb_cache[key] = (
                        list(candidates), corpus_emb, corpus_texts)
                print(f"[SkillRetrieval.embedding] indexed {len(candidates)} "
                      f"skills via {emb_model} (dim={corpus_emb.shape[1]})",
                      flush=True)
            except Exception as exc:
                print(f"[SkillRetrieval.embedding] corpus encode failed: {exc}; "
                      f"falling back to BoW", flush=True)
                return None
            cached_skills = list(candidates)

        # Encode query
        try:
            emb_key, emb_base = embedding_credentials()
            emb_dim_env = os.environ.get("SKILL_EMBEDDING_DIMENSIONS")
            emb_kwargs: Dict[str, Any] = {
                "model": os.environ.get(
                    "SKILL_EMBEDDING_MODEL", "text-embedding-3-small"),
                "input": [query],
            }
            if emb_dim_env:
                try:
                    emb_kwargs["dimensions"] = int(emb_dim_env)
                except Exception:
                    pass
            client = OpenAI(api_key=emb_key, base_url=emb_base)
            q_resp = client.embeddings.create(**emb_kwargs)
            q_emb = np.array(q_resp.data[0].embedding, dtype=np.float32)
            q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-10)
        except Exception as exc:
            print(f"[SkillRetrieval.embedding] query encode failed: {exc}; "
                  f"falling back to BoW", flush=True)
            return None

        # Blend cosine similarity with lexical and controller-call evidence.
        from .skill_manager.skill_store import _cosine, _tokenize
        from .overlap_graph import _extract_tools_from_skill
        query_tokens = _tokenize(query)
        lexical = [_cosine(query_tokens, _tokenize(self._skill_embedding_text(s))) for s in cached_skills]
        compatible = [bool(set(query_tokens) & _extract_tools_from_skill(s)) for s in cached_skills]
        sims = 0.75 * (corpus_emb @ q_emb) + 0.15 * np.array(lexical) + 0.10 * np.array(compatible)
        sims -= np.array([0.05 if s.status == "pending" else 0.0 for s in cached_skills])
        order = np.argsort(-sims)[: top_k * 2]   # over-fetch then filter

        skills: List[RetrievedSkill] = []
        for idx_pos, idx in enumerate(order, start=1):
            sk = cached_skills[int(idx)]
            status = getattr(sk, "status", "active")
            if status in {"disabled", "archived"}:
                continue
            if active_only and status != "active":
                continue
            sim = float(sims[int(idx)])
            if sim < self.similarity_threshold:
                break
            skills.append(
                RetrievedSkill(
                    skill_id=idx_pos,
                    group_id=0,
                    name=sk.name,
                    version=f"v{sk.version}",
                    docstring=sk.description or "",
                    code=sk.code,
                )
            )
            if len(skills) >= top_k:
                break
        return skills

    def _load_local_store(self):
        from minedojo_code.skill_evolving.skill_manager.skill_store import SkillStore  # type: ignore

        mtime = self.local_store_path.stat().st_mtime
        if self._local_store_cache is not None and self._local_store_mtime == mtime:
            return self._local_store_cache

        store = SkillStore.load(self.local_store_path)
        self._local_store_cache = store
        self._local_store_mtime = mtime
        return store
