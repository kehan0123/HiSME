"""Maintain role-specific feedback and prompt rules."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence


# ── Tunables ───────────────────────────────────────────────────────────────


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except Exception:
        return default


# ── Statistical M (always on) ──────────────────────────────────────────────


@dataclass
class FeedbackRow:
    """One runtime-feedback row produced by maintenance."""

    action: str             # "revoked" | "disabled" | "promoted"
    skill_name: str
    reason: str = ""
    at_round: int = -1
    description: str = ""   # cached from Skill.description for LLM use
    code_preview: str = ""  # first ~600 chars of skill.code, LLM use


# ── LLM TRL prompt (port of reference EXTRACTOR_RULE_UPDATE_SYSTEM) ─────────


_TRL_SYSTEM_PROMPT = """\
You maintain a compact runtime-informed rulebook for the Skill Extractor.

You receive:
- the current extractor rules of thumb (from previous macro windows)
- objective runtime evidence about skills the system recently revoked,
  disabled, or promoted, including: skill name, action, brief reason,
  and (when available) a short description and code preview

Your job:
1. First write a free-form `analysis` field interpreting WHY the revoked
   skills failed and WHY the promoted skills succeeded. Compare them
   structurally — what did the survivors do differently?
2. Then infer a SMALL set of reusable rules that improve future
   extraction quality.
3. Prefer rules about scope control, local contract precision,
   anti-pollution, and reusable/generalizable skill boundaries.
4. Keep at most {max_rules} active rules. Merge duplicates aggressively.
5. Remove stale or weak rules if stronger replacements exist.
6. Rules must be CONCISE, IMPERATIVE, and ACTIONABLE. Each rule is read
   verbatim by the next extractor LLM call, so phrase them as commands
   like "Prefer ..." / "Avoid ..." / "Require ...".
7. Do NOT emit role-management advice ("look at the evidence carefully").
   Emit concrete extraction behavior rules.
8. Skill counts of zero use cannot prove anything; only ground claims in
   actions explicitly listed in the evidence.

Return EXACTLY this delimiter format (no JSON, no markdown):

=== ANALYSIS ===
<free-form interpretation, 100-300 words>
=== SUMMARY ===
<one-line update rationale>
=== RULES ===
[scope] one concise actionable rule
[contract] another concise actionable rule
[anti-pollution] another rule
=== END ===

Tag each rule with one of: [scope] [contract] [anti-pollution]
[reusability] [naming]. The tag goes in square brackets at the start.
"""


# ── Main class ─────────────────────────────────────────────────────────────


@dataclass
class ExtractorFeedbackRules:
    """Recent outcomes and learned rules for one role."""

    role: str = "extractor"
    replay: List[Dict[str, Any]] = field(default_factory=list)
    max_rules: int = 8
    recently_revoked: List[str] = field(default_factory=list)
    recently_disabled: List[str] = field(default_factory=list)
    recently_promoted: List[str] = field(default_factory=list)

    llm_rules: List[Dict[str, str]] = field(default_factory=list)
    llm_analysis: str = ""
    llm_summary: str = ""
    llm_last_updated_at: float = 0.0
    llm_call_count: int = 0
    llm_max_rules: int = 5

    # ── Update from runtime feedback ──────────────────────────────────────

    def update(self, runtime_feedback_rows: Sequence[Dict[str, Any]]) -> None:
        """Append rows to the sliding window. Each row is at minimum
        ``{"action": str, "skill_name": str}`` — extra keys preserved for the
        LLM path."""
        for row in runtime_feedback_rows or []:
            action = str(row.get("action") or "").strip().lower()
            name = str(row.get("skill_name") or "").strip()
            if not name:
                continue
            if action == "revoked":
                self.recently_revoked.append(name)
            elif action == "disabled":
                self.recently_disabled.append(name)
            elif action == "promoted":
                self.recently_promoted.append(name)
        # bound to the most recent N
        if len(self.recently_revoked) > self.max_rules:
            self.recently_revoked = self.recently_revoked[-self.max_rules:]
        if len(self.recently_disabled) > self.max_rules:
            self.recently_disabled = self.recently_disabled[-self.max_rules:]
        if len(self.recently_promoted) > self.max_rules:
            self.recently_promoted = self.recently_promoted[-self.max_rules:]


    @property
    def llm_enabled(self) -> bool:
        return _env_bool("EVOLVE_TRL_LLM_ENABLED", True)

    def refresh_llm_rules(
        self,
        runtime_feedback_rows: Sequence[Dict[str, Any]],
        *,
        llm_client: Any = None,
        max_rules: Optional[int] = None,
        audit_log_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synthesize new structured rules from the supplied runtime feedback.

        Mirrors reference ``update_role_rules_from_feedback_llm``. Empty
        feedback → no-op. Errors → fall back to current ``llm_rules`` (no
        change) and return ``{"summary": "trl_failed: ..."}``.
        """
        if not runtime_feedback_rows:
            return {"summary": "no_feedback_rows", "rules": list(self.llm_rules)}
        if llm_client is None:
            return {"summary": "no_llm_client", "rules": list(self.llm_rules)}

        n_rules_cap = int(max_rules or _env_int("EVOLVE_TRL_MAX_RULES", self.llm_max_rules))
        n_rules_cap = min(5, max(1, n_rules_cap))
        self.llm_max_rules = n_rules_cap

        system = _TRL_SYSTEM_PROMPT.replace("{max_rules}", str(n_rules_cap))
        if self.role != "extractor":
            focus = {"refiner": "when to change a trigger, interface or implementation",
                     "refactorer": "which cross-task evidence supports merging or separating skills"}
            system = (
                f"Update rules for the {self.role} only. Infer {focus[self.role]} from "
                f"later evidence about its outputs. Keep at most {n_rules_cap} concise, "
                "actionable rules. Preserve useful existing rules.\nReturn EXACTLY "
                + system.split("Return EXACTLY ", 1)[1]
            )
        user_blocks: List[str] = []
        user_blocks.append(f"## Current {self.role} rules")
        if self.llm_rules:
            user_blocks.append(json.dumps(self.llm_rules, ensure_ascii=False, indent=2))
        else:
            user_blocks.append("(none yet — initial run)")
        user_blocks.append("\n## Runtime Feedback Evidence (this macro window)")
        user_blocks.append(json.dumps(
            list(runtime_feedback_rows), ensure_ascii=False, indent=2,
        ))
        user_text = "\n".join(user_blocks)
        # cap user prompt size
        user_text = _trim_text(user_text, limit=12000)

        t0 = time.time()
        try:
            reply = llm_client.generate(system=system, user=user_text, tag="trl")
        except Exception as exc:
            return {
                "summary": f"trl_failed: {type(exc).__name__}: {exc}",
                "rules": list(self.llm_rules),
            }
        elapsed_ms = int((time.time() - t0) * 1000)

        parsed = _parse_trl_text(reply, max_rules=n_rules_cap)
        # commit
        new_rules = parsed.get("rules") or []
        if new_rules and all(str(parsed.get(k) or "").strip() for k in ("analysis", "summary")):
            for i, rule in enumerate(new_rules, 1):
                rule["rule_id"] = f"{self.role}_rule_{i}"
            self.llm_rules = new_rules
            self.llm_analysis = str(parsed.get("analysis") or "")
            self.llm_summary = str(parsed.get("summary") or "")
            self.llm_last_updated_at = time.time()
            self.llm_call_count += 1

        # audit
        if audit_log_path is None:
            audit_log_path = os.environ.get("EVOLVE_TRL_AUDIT_LOG", "")
        if audit_log_path:
            try:
                with open(audit_log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "timestamp": time.time(),
                        "elapsed_ms": elapsed_ms,
                        "n_feedback_rows": len(runtime_feedback_rows),
                        "n_rules_after": len(self.llm_rules),
                        "summary": self.llm_summary,
                        "rules": list(self.llm_rules),
                    }, ensure_ascii=False) + "\n")
            except Exception:
                pass

        return {
            "summary": self.llm_summary or parsed.get("summary") or "ok",
            "rules": list(self.llm_rules),
            "elapsed_ms": elapsed_ms,
            "n_feedback_rows": len(runtime_feedback_rows),
            "raw_reply": reply[:600] if not new_rules else "",
        }

    # ── Render for extractor prompt ───────────────────────────────────────

    def render_for_extractor_prompt(self) -> str:
        """Render a short instruction block. Returns "" when there is nothing
        to feed back. Combines stat window + LLM rules when both present."""
        out: List[str] = []

        if self.llm_rules:
            out.append("[runtime feedback rules — synthesized from recent macro windows]")
            for rule in self.llm_rules[: self.llm_max_rules]:
                focus = str(rule.get("focus") or "evidence").strip().lower()
                text = str(rule.get("text") or "").strip()
                if not text:
                    continue
                out.append(f"  [{focus}] {text}")
            out.append("")

        if self.recently_revoked or self.recently_disabled or self.recently_promoted:
            out.append("[runtime feedback — recent skill outcomes]")
            if self.recently_promoted:
                preview = ", ".join(self.recently_promoted[-self.max_rules:])
                out.append(f"Recently promoted (proven reusable): {preview}")
            if self.recently_revoked:
                preview = ", ".join(self.recently_revoked[-self.max_rules:])
                out.append(f"Recently revoked (pending skills nobody reused): {preview}")
            if self.recently_disabled:
                preview = ", ".join(self.recently_disabled[-self.max_rules:])
                out.append(f"Recently disabled (active skills the macro filter rejected): {preview}")
            out.append(
                "Avoid proposing skills that look similar to the rejected ones. "
                "Prefer abstractions that generalize across multiple tasks."
            )

        return "\n".join(out).strip()

    def current(self) -> "ExtractorFeedbackRules":
        return self

    # ── Persistence helpers ───────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "replay": self.replay,
            "max_rules": self.max_rules,
            "recently_revoked": list(self.recently_revoked),
            "recently_disabled": list(self.recently_disabled),
            "recently_promoted": list(self.recently_promoted),
            "llm_rules": list(self.llm_rules),
            "llm_analysis": self.llm_analysis,
            "llm_summary": self.llm_summary,
            "llm_last_updated_at": self.llm_last_updated_at,
            "llm_call_count": self.llm_call_count,
            "llm_max_rules": self.llm_max_rules,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any] | None) -> "ExtractorFeedbackRules":
        payload = payload or {}
        return cls(
            role=payload.get("role", "extractor"),
            replay=list(payload.get("replay") or [])[-32:],
            max_rules=int(payload.get("max_rules") or 8),
            recently_revoked=list(payload.get("recently_revoked") or []),
            recently_disabled=list(payload.get("recently_disabled") or []),
            recently_promoted=list(payload.get("recently_promoted") or []),
            llm_rules=list(payload.get("llm_rules") or [])[:5],
            llm_analysis=str(payload.get("llm_analysis") or ""),
            llm_summary=str(payload.get("llm_summary") or ""),
            llm_last_updated_at=float(payload.get("llm_last_updated_at") or 0.0),
            llm_call_count=int(payload.get("llm_call_count") or 0),
            llm_max_rules=int(payload.get("llm_max_rules") or 5),
        )


# ── Parsing helpers (port of reference _parse_role_rule_update_text) ────────


def _trim_text(text: str, limit: int) -> str:
    if not text or len(text) <= limit:
        return text or ""
    return text[: limit - 80] + "\n\n[...trimmed...]\n"


def _parse_trl_text(text: str, *, max_rules: int) -> Dict[str, Any]:
    """Parse the delimiter-style TRL reply. Tolerant — falls back to JSON if
    the model decided to ignore our instruction and dumped JSON."""
    raw = (text or "").strip()
    if not raw:
        return {"analysis": "", "summary": "", "rules": []}

    # JSON fast-path (some models return JSON despite the delimiter system)
    try:
        json_text = _extract_json_text(raw)
        if json_text:
            parsed = json.loads(json_text)
            if isinstance(parsed, dict) and parsed.get("rules") is not None:
                rules = _normalize_rules(parsed.get("rules"), max_rules=max_rules)
                return {
                    "analysis": str(parsed.get("analysis") or ""),
                    "summary": str(parsed.get("summary") or ""),
                    "rules": rules,
                }
    except Exception:
        pass

    def section(name: str) -> str:
        pattern = rf"===\s*{re.escape(name)}\s*===\s*(.*?)(?=\n===\s*[A-Z_ ]+\s*===|\Z)"
        match = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
        return match.group(1).strip() if match else ""

    analysis = section("ANALYSIS")
    summary = section("SUMMARY")
    rules_text = section("RULES")
    rules: List[Dict[str, str]] = []
    for line in rules_text.splitlines():
        item = line.strip()
        if not item or item == "=== END ===":
            continue
        item = re.sub(r"^\s*[-*]\s*", "", item).strip()
        if not item:
            continue
        match = re.match(r"^\[([^\]]+)\]\s*(.+)$", item)
        if match:
            focus = match.group(1).strip().lower() or "evidence"
            text_value = match.group(2).strip()
        else:
            focus = "evidence"
            text_value = item
        text_value = text_value.strip().rstrip('",')
        if text_value:
            rules.append({"focus": focus, "text": text_value})
    return {
        "analysis": analysis,
        "summary": summary,
        "rules": _normalize_rules(rules, max_rules=max_rules),
    }


def _normalize_rules(
    raw_rules: Iterable[Dict[str, Any]] | None,
    *,
    max_rules: int = 5,
) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    seen: set[str] = set()
    for item in raw_rules or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        dedupe_key = re.sub(r"\s+", " ", text).strip().lower()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        focus = str(item.get("focus") or "evidence").strip().lower() or "evidence"
        out.append({
            "rule_id": f"extractor_rule_{len(out) + 1}",
            "focus": focus,
            "text": text,
        })
        if len(out) >= max_rules:
            break
    return out


def _extract_json_text(text: str) -> str:
    """Strip ```json fences and find the first balanced { ... } object."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    if not s.startswith("{"):
        first = s.find("{")
        if first == -1:
            return ""
        s = s[first:]
    # find matching close brace
    depth = 0
    for i, ch in enumerate(s):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[: i + 1]
    return ""


__all__ = [
    "ExtractorFeedbackRules",
    "FeedbackRow",
]
