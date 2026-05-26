#!/usr/bin/env python3
"""Dynamic CodeAct client for a remote persistent MineDojo API.

Single-stage loop per round:
    observe → LLM (query or code) → execute → record → next round

The LLM can issue knowledge queries (recipe/info/search) or write a
run(controller, obs) function executed server-side via /execute.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minedojo_code.client.llm_sdk import LLMClient, GLOBAL_TOKEN_STATS
from minedojo_code.skill_evolving.skill_retriever import SkillEvolvingRetriever
from minedojo_code.client import knowledge_api

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    from minedojo.sim.mc_meta import mc as MC
except Exception:
    MC = None


# ── Utilities ────────────────────────────────────────────────────────────────

def load_prompt(name: str) -> str:
    path = Path(__file__).parent / "prompts" / f"{name}.txt"
    return path.read_text(encoding="utf-8")


@contextlib.contextmanager
def create_env_lock():
    lock_path = os.environ.get("DYNAMIC_CREATE_ENV_LOCK", "/tmp/minedojo_create_env.lock").strip()
    if not lock_path or lock_path.lower() in {"0", "false", "none"} or fcntl is None:
        yield
        return
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        print(f"[Client] Waiting for create_env lock {lock_path}", flush=True)
        fcntl.flock(fd, fcntl.LOCK_EX)
        print(f"[Client] Acquired create_env lock {lock_path}", flush=True)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        print(f"[Client] Released create_env lock {lock_path}", flush=True)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def truncate(text: str, limit: int) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def normalize_name(name: Any) -> str:
    return str(name).strip().lower().replace("_", " ")


def scalar(value: Any, default: float = 0.0) -> float:
    try:
        if isinstance(value, list):
            return float(value[0]) if value else default
        return float(value)
    except Exception:
        return default


def inventory_items(obs: Dict[str, Any]) -> List[Tuple[str, float]]:
    inv = obs.get("inventory", {})
    result: List[Tuple[str, float]] = []
    for name, qty in zip(inv.get("name", []), inv.get("quantity", [])):
        clean = str(name).strip()
        amount = float(qty)
        if clean and clean.lower() != "air" and amount > 0:
            result.append((clean, amount))
    return result


# ── done=True sanity check (paper §3.1.5 — guard against MineDojo's `done`
#    conflating `_is_successful` with `is_terminated`) ─────────────────────
#
# MineDojo's `MetaTaskBase.step` returns `done = is_terminated OR _is_successful`.
# `is_terminated` includes death / server timeout / internal aborts. The env
# server only forwards `done`, so dynamic_client used to count an `is_terminated`
# event as a task success. Concrete fakes seen in the historical run:
#     leather_leggings learn ep00_010 → done=True at round 48,
#         final_inventory=[('dirt', 4)]  ← agent died, no leggings crafted.
# This helper re-checks the inventory against the task's expected target item
# before accepting done=True as a success.

# Mapping conventions:
#   * Task IDs encode the target item in plain English (e.g. "harvest_1_log_*"
#     → 1× log; "techtree_from_X_to_<item>" → 1× <item>).
#   * MineDojo inventory uses Minecraft block/item names, sometimes differing
#     from task-id tokens ("wood_sword" → "wooden_sword", "wood" → "log").
_TASKID_TO_INVENTORY_ALIAS: Dict[str, List[str]] = {
    # task-id token  → list of inventory names that satisfy it
    "wood_sword": ["wooden_sword"],
    "wood_pickaxe": ["wooden_pickaxe"],
    "wood_axe": ["wooden_axe"],
    "wood_shovel": ["wooden_shovel"],
    "wood_hoe": ["wooden_hoe"],
    "wood": ["log", "wooden_planks", "planks"],
    "planks": ["planks", "wooden_planks", "oak_planks", "spruce_planks",
               "birch_planks", "jungle_planks", "acacia_planks",
               "dark_oak_planks"],
    "log": ["log", "log2"],
    "leggings": ["leather_leggings", "iron_leggings", "diamond_leggings",
                 "chainmail_leggings", "golden_leggings"],
    "boots": ["leather_boots", "iron_boots", "diamond_boots",
              "chainmail_boots", "golden_boots"],
    "helmet": ["leather_helmet", "iron_helmet", "diamond_helmet",
               "chainmail_helmet", "golden_helmet"],
    "chestplate": ["leather_chestplate", "iron_chestplate", "diamond_chestplate",
                   "chainmail_chestplate", "golden_chestplate"],
}


def _parse_task_target(task_id: str) -> Optional[Tuple[List[str], int]]:
    """Heuristic: extract (acceptable_inventory_names, qty) from a task_id.

    Returns None if we can't tell — caller should NOT block on done=True
    in that case (we'd rather false-positive than false-negative when our
    parser doesn't know the task).
    """
    if not task_id:
        return None
    tid = task_id.lower()

    # harvest_<qty>_<item-tokens...>_<biome>
    #   e.g. harvest_1_log_plains          → (log, 1)
    #        harvest_1_planks_forest       → (planks, 1)
    #        harvest_1_apple_forest        → (apple, 1)
    #        harvest_1_iron_pickaxe_forest → (iron_pickaxe, 1)
    m = re.match(r"^harvest_(\d+)_(.+?)_([a-z_]+?)$", tid)
    if m:
        qty = int(m.group(1))
        # The middle group is greedy — strip the biome suffix. Common biomes:
        biomes = {
            "plains", "forest", "taiga", "swampland", "jungle",
            "extreme_hills", "savanna", "desert", "mesa",
            "ice_plains", "ice_mountains", "snowy_taiga",
            "birch_forest", "roofed_forest", "cold_taiga",
            "mushroom_island", "stone_beach", "deep_ocean",
            "ocean", "river", "frozen_ocean", "frozen_river", "beach",
            "mega_taiga", "savanna_plateau", "mesa_plateau",
            "flower_forest", "sunflower_plains",
        }
        # Try to peel a biome off the right
        parts = tid.split("_")
        # find the longest known biome suffix
        for cut in range(1, min(4, len(parts) - 2)):
            cand = "_".join(parts[-cut:])
            if cand in biomes:
                item_tokens = "_".join(parts[2:-cut])
                return _resolve_target_aliases(item_tokens, qty)
        # fall back to using m.group(2) directly
        return _resolve_target_aliases(m.group(2), qty)

    # techtree_from_<src>_to_<item-tokens...>[_<biome>]
    #   e.g. techtree_from_wood_to_stone_sword            → (stone_sword, 1)
    #        techtree_from_stone_to_iron_pickaxe          → (iron_pickaxe, 1)
    #        techtree_from_barehand_to_leather_leggings   → (leather_leggings, 1)
    m = re.match(r"^techtree_from_[a-z_]+?_to_(.+?)$", tid)
    if m:
        rest = m.group(1)
        parts = rest.split("_")
        # peel biome suffix if present
        biomes = {
            "plains", "forest", "taiga", "swampland", "jungle",
            "extreme_hills", "savanna", "desert", "mesa",
        }
        for cut in range(1, min(3, len(parts))):
            cand = "_".join(parts[-cut:])
            if cand in biomes:
                rest = "_".join(parts[:-cut])
                break
        return _resolve_target_aliases(rest, 1)

    return None


def _resolve_target_aliases(item_token: str,
                             qty: int) -> Tuple[List[str], int]:
    """Expand a task-id item token into the inventory names that satisfy it."""
    item_token = item_token.strip("_")
    candidates = [item_token]
    # Also accept common aliases (wood_sword ↔ wooden_sword, etc.)
    if item_token in _TASKID_TO_INVENTORY_ALIAS:
        candidates.extend(_TASKID_TO_INVENTORY_ALIAS[item_token])
    # Compound: 'iron_pickaxe' is already canonical; 'wood_pickaxe' aliases
    #           'wooden_pickaxe' via the table above.
    return candidates, qty


def _life_value(obs: Dict[str, Any]) -> Optional[float]:
    """Extract current health from an obs dict; return None if not present."""
    ls = obs.get("life_stats") if isinstance(obs, dict) else None
    if not isinstance(ls, dict):
        return None
    life = ls.get("life")
    if isinstance(life, list):
        life = life[0] if life else None
    try:
        return float(life)
    except (TypeError, ValueError):
        return None


def verify_done_true(
    obs: Dict[str, Any],
    *,
    task_id: str,
) -> Tuple[bool, str]:
    """Decide whether an env-side done=True actually means task success.

    Returns (is_real_success, explanation).
      * (True, why)  → MineDojo's done=True path was `_is_successful`
      * (False, why) → done=True was likely `is_terminated` (death / abort).

    Logic:
      1. Hard-fail if life_stats.life <= 0 (agent dead → can never succeed).
      2. If we know the task target, check inventory.
      3. Otherwise (unknown task_id), trust env.
    """
    if not isinstance(obs, dict):
        return True, "obs unavailable, trusting env done"

    life = _life_value(obs)
    if life is not None and life <= 0.0:
        return False, f"agent dead (life={life})"

    target = _parse_task_target(task_id)
    if target is None:
        return True, f"unknown task '{task_id}', trusting env done"

    accepted_names, qty_needed = target
    inv_pairs = inventory_items(obs)
    if not inv_pairs:
        return False, (f"target {accepted_names[0]}>={qty_needed} required "
                       f"but inventory is empty")

    # Sum quantities for any matching name
    total = 0.0
    matched: List[str] = []
    for inv_name, inv_qty in inv_pairs:
        if any(_name_matches(inv_name, accept) for accept in accepted_names):
            total += inv_qty
            matched.append(f"{inv_name}:{inv_qty}")
    if total >= qty_needed:
        return True, (f"target verified: have "
                      f"{','.join(matched) or '(?)'} "
                      f">= {accepted_names[0]}>={qty_needed}")
    return False, (f"target {accepted_names[0]}>={qty_needed} not in "
                   f"inventory={[f'{n}:{q}' for n,q in inv_pairs[:6]]}")


def _name_matches(inv_name: str, target: str) -> bool:
    """Inventory names are case-sensitive Minecraft IDs; a few normalize.

    Minecraft IDs come in both ``snake_case`` (e.g. ``crafting_table``) and
    space-separated display form (e.g. ``crafting table``); ``minecraft:``
    prefix is also sometimes attached. Normalize both before matching."""
    def _norm(s: str) -> str:
        n = s.lower().strip()
        if n.startswith("minecraft:"):
            n = n[len("minecraft:"):]
        # Treat space and underscore as equivalent
        return n.replace("_", " ")

    a = _norm(inv_name)
    b = _norm(target)
    if a == b:
        return True
    # Allow target to be a substring (e.g. accept 'oak_log' for 'log')
    if b in a:
        return True
    return False


def top_lidar_blocks(obs: Dict[str, Any], limit: int = 16) -> List[Dict[str, Any]]:
    rays = obs.get("rays", {})
    seen: Dict[str, Dict[str, Any]] = {}
    for i, name in enumerate(rays.get("block_name", [])):
        lowered = normalize_name(name)
        if not lowered or lowered in {"air", "none", "null"}:
            continue
        try:
            item = {
                "name": str(name),
                "distance": round(float(rays.get("block_distance", [])[i]), 1),
                "x": float(rays.get("traced_block_x", [])[i]),
                "y": float(rays.get("traced_block_y", [])[i]),
                "z": float(rays.get("traced_block_z", [])[i]),
            }
        except Exception:
            continue
        old = seen.get(lowered)
        if old is None or item["distance"] < old["distance"]:
            seen[lowered] = item
    return sorted(seen.values(), key=lambda x: x["distance"])[:limit]


def top_lidar_entities(obs: Dict[str, Any], limit: int = 10) -> List[Dict[str, Any]]:
    rays = obs.get("rays", {})
    seen: Dict[str, Dict[str, Any]] = {}
    for i, name in enumerate(rays.get("entity_name", [])):
        lowered = normalize_name(name)
        if not lowered or lowered in {"air", "none", "null"}:
            continue
        try:
            item = {"name": str(name), "distance": round(float(rays.get("entity_distance", [])[i]), 1)}
        except Exception:
            continue
        old = seen.get(lowered)
        if old is None or item["distance"] < old["distance"]:
            seen[lowered] = item
    return sorted(seen.values(), key=lambda x: x["distance"])[:limit]


def voxel_names(obs: Dict[str, Any], limit: int = 24) -> List[str]:
    names: List[str] = []
    def walk(v: Any) -> None:
        if isinstance(v, list):
            for item in v:
                walk(item)
        else:
            lowered = normalize_name(v)
            if lowered and lowered not in {"air", "none", "null"} and lowered not in names:
                names.append(lowered)
    walk(obs.get("voxels", {}).get("block_name", []))
    return names[:limit]


def compact_observation(payload: Dict[str, Any]) -> Dict[str, Any]:
    obs = payload.get("observation", {})
    loc = obs.get("location_stats", {})
    pos = loc.get("pos", [0, 0, 0])
    return {
        "pos": [round(float(pos[i]), 1) for i in range(min(3, len(pos)))],
        "yaw": round(scalar(loc.get("yaw")), 1),
        "pitch": round(scalar(loc.get("pitch")), 1),
        "nearby_tools": obs.get("nearby_tools", {}),
        "inventory": inventory_items(obs),
        "nearby_voxels": voxel_names(obs),
        "lidar_blocks": top_lidar_blocks(obs),
        "lidar_entities": top_lidar_entities(obs),
    }


def obs_text(payload: Dict[str, Any]) -> str:
    base = str(payload.get("observation_text", ""))[:2200]
    # 补充 lidar 坐标（observation_text 只有名称+距离）
    blocks = top_lidar_blocks(payload.get("observation", {}), limit=8)
    if blocks:
        coords = ", ".join(
            f"{b['name']}({b['distance']}m @{b['x']:.0f},{b['y']:.0f},{b['z']:.0f})"
            for b in blocks
        )
        base += f"\nBlocks with coordinates: {coords}"
    return base


def parse_code_block(reply: str) -> Optional[str]:
    if not reply:
        return None
    matches = re.findall(r"```(?:python)?\s*(.*?)```", reply, flags=re.DOTALL)
    if not matches:
        return None
    code = "\n\n".join(m.strip() for m in matches if m.strip()).strip()
    return code or None


def write_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(jsonable(payload), ensure_ascii=False) + "\n")


def write_human_log(path: Path, text: str) -> None:
    """Append a human-readable block to the .log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def build_craft_index() -> Dict[str, int]:
    if MC is not None:
        result: Dict[str, int] = {}
        for idx, name in enumerate(MC.ALL_CRAFT_SMELT_ITEMS):
            result[normalize_name(name)] = idx
            result[str(name)] = idx
        return result
    fallback = knowledge_api.craft_index_map()
    if fallback:
        print(f"[Client] Using knowledge_api shim for craft index ({len(set(fallback.values()))} items).", flush=True)
    return fallback


# ── Observation validation ───────────────────────────────────────────────────

REQUIRED_OBS_PATHS = (
    ("inventory", "name"), ("inventory", "quantity"),
    ("location_stats", "pos"), ("location_stats", "yaw"), ("location_stats", "pitch"),
    ("nearby_tools", "table"), ("nearby_tools", "furnace"),
    ("voxels", "block_name"),
    ("rays", "block_name"), ("rays", "block_distance"),
    ("rays", "traced_block_x"), ("rays", "traced_block_y"), ("rays", "traced_block_z"),
    ("rays", "entity_name"), ("rays", "entity_distance"),
)


def validate_observation_payload(payload: Dict[str, Any]) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f"API payload is not a dict: {payload}")
    if payload.get("ok") is False:
        raise ValueError(f"API payload ok=false: {payload.get('error', '')}")
    obs = payload.get("observation")
    if not isinstance(obs, dict):
        raise ValueError("API payload has no observation dict")
    missing = []
    for path in REQUIRED_OBS_PATHS:
        v = obs
        for key in path:
            if not isinstance(v, dict) or key not in v:
                missing.append(".".join(path))
                break
            v = v[key]
    if missing:
        raise ValueError("observation missing fields: " + ", ".join(missing))


# ── Remote env client ────────────────────────────────────────────────────────

class RemoteEnvClient:
    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.env_id: Optional[str] = None
        # Saved create params so we can auto-recreate env on 404
        self._task_id: str = ""
        self._seed: int = 0
        self._auto_start: bool = True
        self._recreate_count: int = 0
        self._max_recreates: int = 3

    def _url(self, path: str) -> str:
        if self.env_id and not path.startswith(("/health", "/envs", "/tasks")):
            return f"{self.base_url}/envs/{self.env_id}{path}"
        return self.base_url + path

    def get(self, path: str) -> Dict[str, Any]:
        return self._http_with_retry(
            lambda: urllib.request.urlopen(self._url(path), timeout=self.timeout),
            f"GET {path}",
        )

    def post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self._url(path),
            data=data,
            headers={"Content-Type": "application/json"},
        )
        return self._http_with_retry(
            lambda: urllib.request.urlopen(req, timeout=self.timeout),
            f"POST {path}",
        )

    def delete(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(self._url(path), method="DELETE")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def _http_with_retry(self, fn, label: str, *, max_attempts: int = 3, base_delay: float = 2.0) -> Dict[str, Any]:
        """Run fn() (which returns an HTTP response) with bounded retry on
        transient errors (timeouts, 5xx, urlopen errors).  4xx other than
        408/429 fail fast since they signal a real client-side problem."""
        last_err: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                with fn() as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                # Retry on 408 / 429 / 5xx; let other 4xx bubble up immediately
                if e.code in (408, 429) or e.code >= 500:
                    last_err = e
                else:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last_err = e

            if attempt < max_attempts:
                delay = base_delay * (2 ** (attempt - 1))
                print(f"[EnvClient] {label} transient error: {last_err} — retry {attempt}/{max_attempts - 1} in {delay:.1f}s", flush=True)
                time.sleep(delay)

        raise RuntimeError(f"{label} failed after {max_attempts} attempts: {last_err}")

    def wait_until_ready(self, timeout_s: float) -> None:
        deadline = time.time() + timeout_s
        last_err = ""
        while time.time() < deadline:
            try:
                if self.get("/health").get("ok"):
                    return
            except Exception as e:
                last_err = str(e)
            time.sleep(2)
        raise RuntimeError(f"API not ready within {timeout_s}s: {last_err}")

    def create_env(self, *, task_id: str = "", seed: int = 0, auto_start: bool = True) -> Dict[str, Any]:
        body: Dict[str, Any] = {"auto_start": auto_start, "seed": seed}
        if task_id:
            body["task_id"] = task_id
        data = json.dumps(body).encode()
        req = urllib.request.Request(f"{self.base_url}/envs", data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout, 300)) as r:
                payload = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            # urllib normally swallows the 4xx body; print it so we can see
            # *why* the server rejected the request (env limit reached,
            # task_id unknown, image dim invalid, etc.).
            try:
                body_bytes = e.read()
                body_text = body_bytes.decode("utf-8", errors="replace")
            except Exception:
                body_text = "<could not read body>"
            print(
                f"[EnvClient] create_env failed: HTTP {e.code} {e.reason}\n"
                f"  request body : {json.dumps(body, ensure_ascii=False)}\n"
                f"  server reply : {body_text}",
                flush=True,
            )
            raise
        self.env_id = str(payload.get("env_id", ""))
        # Save params for potential auto-recreate on 404
        self._task_id = task_id
        self._seed = seed
        self._auto_start = auto_start
        print(f"[EnvClient] created env {self.env_id} (task={task_id})", flush=True)
        return payload

    def _try_recover_404(self, label: str) -> bool:
        """Recreate env when server returned 404 (env_id invalid/dropped).
        Returns True if recovery succeeded so caller can retry the operation."""
        if self._recreate_count >= self._max_recreates:
            print(f"[EnvClient] {label}: env recreate limit ({self._max_recreates}) "
                  f"reached, giving up", flush=True)
            # Treat the environment as permanently dead and exit fast so the
            # parallel runner can record the failed case instead of spinning.
            print("[EnvClient] FATAL: env permanently dead, exiting code 42",
                  flush=True)
            import os as _os, sys as _sys
            _sys.stdout.flush(); _sys.stderr.flush()
            _os._exit(42)
            return False  # unreachable, keeps mypy happy
        self._recreate_count += 1
        old_env = self.env_id
        self.env_id = None
        print(f"[EnvClient] {label}: env {old_env} returned 404, attempting "
              f"recreate {self._recreate_count}/{self._max_recreates}...",
              flush=True)
        try:
            self.create_env(task_id=self._task_id, seed=self._seed,
                            auto_start=self._auto_start)
            print(f"[EnvClient] {label}: recreated as {self.env_id}", flush=True)
            return True
        except Exception as exc:
            print(f"[EnvClient] {label}: recreate failed: {exc}", flush=True)
            return False

    def delete_env(self) -> None:
        if not self.env_id:
            return
        try:
            req = urllib.request.Request(f"{self.base_url}/envs/{self.env_id}", method="DELETE")
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                json.loads(r.read().decode())
            print(f"[EnvClient] deleted env {self.env_id}", flush=True)
        except Exception as e:
            print(f"[EnvClient] failed to delete env {self.env_id}: {e}", flush=True)
        self.env_id = None

    def observe(self) -> Dict[str, Any]:
        for try_idx in range(2):
            try:
                p = self.get("/observe")
                validate_observation_payload(p)
                return p
            except urllib.error.HTTPError as e:
                if e.code == 404 and try_idx == 0:
                    if self._try_recover_404("observe"):
                        continue
                print(f"[EnvClient] observe failed: {e}", flush=True)
                return {
                    "observation": {},
                    "observation_text": f"[observe error] {e}",
                    "task_prompt": "",
                    "task_guidance": "",
                    "_observe_error": str(e),
                }
            except Exception as e:
                print(f"[EnvClient] observe failed: {e}", flush=True)
                return {
                    "observation": {},
                    "observation_text": f"[observe error] {e}",
                    "task_prompt": "",
                    "task_guidance": "",
                    "_observe_error": str(e),
                }

    def reset(self, max_attempts: int = 3) -> Dict[str, Any]:
        p = self.post("/reset", {"max_attempts": max_attempts})
        validate_observation_payload(p)
        return p

    def execute(self, code: str, *, timeout_s: float = 45.0, max_steps: Optional[int] = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {"code": code, "timeout_s": timeout_s}
        if max_steps is not None:
            body["max_steps"] = max_steps
        try:
            return self.post("/execute", body)
        except Exception as e:
            # Don't let a transport-level failure tear down the entire task.
            # Return a synthetic error response that main loop will treat as
            # a normal round failure (status=failed) and continue.
            print(f"[EnvClient] /execute transport error: {e}", flush=True)
            return {
                "result": {
                    "status": "failed",
                    "summary": f"transport error: {e}",
                },
                "error": f"transport error: {e}",
                "logs": [],
                "steps_used": 0,
                "wall_time_s": 0.0,
                "timed_out": False,
                "max_steps_exceeded": False,
                "_transport_error": True,
            }


# ── LLM client ───────────────────────────────────────────────────────────────
# Implementation lives in ``llm_sdk.client.LLMClient``; we re-export above.


# ── Envelope parsing ─────────────────────────────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_envelope(reply: str) -> Optional[Dict[str, Any]]:
    """Extract {action: query|code, ...} from LLM reply."""
    # Try fenced json blocks
    for m in _JSON_FENCE_RE.finditer(reply):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("action") in ("query", "code"):
                return obj
        except Exception:
            continue
    # Try raw JSON
    stripped = reply.strip()
    first, last = stripped.find("{"), stripped.rfind("}")
    if 0 <= first < last:
        try:
            obj = json.loads(stripped[first:last+1])
            if isinstance(obj, dict) and obj.get("action") in ("query", "code"):
                return obj
        except Exception:
            pass
    # Fallback: if there's a python code block, treat as action=code
    code = parse_code_block(reply)
    if code and "def run(" in code:
        return {"action": "code", "code": code, "analysis": "", "status": "continue"}
    return None


# ── Knowledge query dispatch ─────────────────────────────────────────────────

def dispatch_queries(queries: List[str], query_cache: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run queries like ["recipe:planks", "search:sword"]. Results also added to cache."""
    results = []
    for entry in (queries or [])[:6]:
        parts = str(entry).split(":", 1)
        if len(parts) != 2:
            continue
        api, arg = parts[0].strip(), parts[1].strip()
        cache_key = f"{api}:{arg}"
        if cache_key in query_cache:
            results.append({"api": api, "args": arg, "result": query_cache[cache_key], "cached": True})
            continue
        result = knowledge_api.dispatch(api, {"item": arg, "name": arg, "substr": arg})
        query_cache[cache_key] = result
        results.append({"api": api, "args": arg, "result": result, "cached": False})
    # Cap cache
    if len(query_cache) > 24:
        keys = list(query_cache.keys())
        for k in keys[:-24]:
            del query_cache[k]
    return results


# ── User message construction ────────────────────────────────────────────────

def render_user_message(
    *,
    task: str,
    task_guidance: str,
    round_index: int,
    obs_text_str: str,
    last_code: str,
    last_result: Optional[Dict[str, Any]],
    last_error: str,
    last_exec_log: str,
    last_steps_used: int,
    analysis_history: List[str],
    query_cache: Dict[str, Any],
    retrieved_skills: List[Any],
    extra_context: str = "",
) -> str:
    # Skills
    skills_text = "(none)"
    if retrieved_skills:
        parts = []
        for sk in retrieved_skills:
            if hasattr(sk, "prompt_block"):
                parts.append(sk.prompt_block())
        if parts:
            skills_text = "\n\n".join(parts)

    # Query cache
    cache_text = "(none)"
    if query_cache:
        items = list(query_cache.items())[-12:]
        cache_text = "\n".join(f"  {k}: {truncate(json.dumps(v, ensure_ascii=False), 400)}" for k, v in items)

    # Lessons
    analysis_text = "(none)"
    if analysis_history:
        analysis_text = "\n".join(f"- {a}" for a in analysis_history[-10:])

    # Last round
    if last_result is not None:
        last_block = (
            f"status: {last_result.get('status', '?')}\n"
            f"summary: {last_result.get('summary', '?')}\n"
            f"error: {truncate(last_error, 800) if last_error else '(none)'}\n"
            f"exec_log:\n{truncate(last_exec_log, 1200) if last_exec_log else '(none)'}\n"
            f"steps_used: {last_steps_used}\n"
            f"code:\n```python\n{truncate(last_code, 1500)}\n```"
        )
    else:
        last_block = "(first round, no previous result)"

    sections = [
        f"Task: {task}",
        f"Guidance: {task_guidance}" if task_guidance else "",
        f"Round: {round_index}",
        f"Last round result:\n{last_block}",
        f"Your analysis from previous rounds:\n{analysis_text}",
        f"Knowledge cache:\n{cache_text}",
        f"Retrieved skills:\n{skills_text}",
        f"Current observation:\n{obs_text_str}",
    ]
    if extra_context:
        sections.append(extra_context)
    return "\n\n".join(s for s in sections if s)


# ── Main loop ────────────────────────────────────────────────────────────────

def main() -> int:
    args = parse_args()
    client = RemoteEnvClient(args.api_url, timeout=args.http_timeout)
    client.wait_until_ready(args.wait_api_timeout)

    # Connect to env
    if args.env_id:
        client.env_id = args.env_id
        print(f"[Client] Attaching to env {args.env_id}", flush=True)
        payload = client.observe()
        # Fetch task metadata from env list
        try:
            envs_resp = client.get("/envs")
            for e in envs_resp.get("envs", []):
                if e.get("env_id") == args.env_id:
                    payload.setdefault("task_prompt", e.get("task_prompt"))
                    payload.setdefault("task_guidance", e.get("task_guidance"))
                    break
        except Exception:
            pass
    else:
        task_id_arg = args.task_id or ""
        print(f"[Client] Creating env (task_id={task_id_arg or '(default)'}) ...", flush=True)
        with create_env_lock():
            resp = client.create_env(task_id=task_id_arg, auto_start=True)
        payload = resp if resp.get("observation") else client.observe()

    task = args.task or payload.get("task_prompt") or "Make progress in the current MineDojo task."
    task_guidance = str(payload.get("task_guidance", ""))

    # Generic retriever plug-point: swap the retriever via env var
    # SKILL_RETRIEVER_MODULE without changing dynamic_client. Default is the
    # built-in SkillEvolvingRetriever used by HiSME.
    if args.no_skills:
        retriever = None
    else:
        retriever_module = os.environ.get("SKILL_RETRIEVER_MODULE", "").strip()
        if retriever_module:
            import importlib
            try:
                mod = importlib.import_module(retriever_module)
            except Exception as exc:
                print(f"[dynamic_client] failed to import SKILL_RETRIEVER_MODULE="
                      f"{retriever_module!r}: {exc}; falling back to default", flush=True)
                retriever = SkillEvolvingRetriever()
            else:
                retriever_cls = getattr(mod, "SkillEvolvingRetriever", None)
                if retriever_cls is None:
                    print(f"[dynamic_client] {retriever_module} has no SkillEvolvingRetriever "
                          "class; falling back to default", flush=True)
                    retriever = SkillEvolvingRetriever()
                else:
                    print(f"[dynamic_client] using retriever from {retriever_module}", flush=True)
                    retriever = retriever_cls()
        else:
            retriever = SkillEvolvingRetriever()
    system_prompt = load_prompt("main")
    output_budget_hint = os.environ.get("DYNAMIC_OUTPUT_BUDGET_HINT", "").strip()
    if output_budget_hint:
        system_prompt = f"{system_prompt.rstrip()}\n\n{output_budget_hint}\n"
        print(
            f"[dynamic_client] appended DYNAMIC_OUTPUT_BUDGET_HINT "
            f"({len(output_budget_hint)} chars)",
            flush=True,
        )
    # vendor-aware client: Anthropic native keys (sk-ant-...) get
    # AnthropicClient; everything else stays on the OpenAI-compatible
    # gateway via LLMClient. Both expose the same generate() surface.
    from minedojo_code.client.llm_sdk import build_llm_client
    llm = build_llm_client(
        model=args.model, base_url=args.api_base, api_key=args.api_key,
        temperature=args.temperature, timeout=args.llm_timeout,
        max_retries=args.llm_max_retries,
        retry_initial_delay=args.llm_retry_initial_delay,
        retry_max_delay=args.llm_retry_max_delay,
        stream=args.stream,
    )

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    jsonl_path = Path(args.log_dir) / f"dynamic_run_{timestamp}.jsonl"
    trace_path = Path(args.trace_dir) / f"agent_trace_{timestamp}.json"
    human_log_path = Path(args.log_dir) / f"run_{timestamp}.log"

    # State
    analysis_history: List[str] = []
    query_cache: Dict[str, Any] = {}
    last_code = ""
    last_result: Optional[Dict[str, Any]] = None
    last_error = ""
    last_exec_log = ""
    last_steps_used = 0
    trace_steps: List[Dict[str, Any]] = []
    status = "continue"
    # paper §3.1.4 Algo 2: track skills already injected this task so the
    # retriever doesn't re-inject the same skill block every round.
    injected_skill_names: Set[str] = set()

    try:
        for round_index in range(1, args.max_rounds + 1):
            print(f"\n{'='*60}\n[Client] Round {round_index}/{args.max_rounds}\n{'='*60}", flush=True)

            obs_text_str = obs_text(payload)
            obs_human = str(payload.get("observation_text", ""))[:800] or truncate(obs_text_str, 600)
            print(f"[Obs] {obs_human}", flush=True)

            # Retrieve skills unless running without skills.
            skills = []
            if retriever is not None:
                # paper §3.1.4 retrieval query: use the LLM's most recent
                # analysis as the "subtask" / current intent. Round 1 has
                # no prior analysis → subtask stays "" and query falls back
                # to task description alone (existing behavior). Round 2+
                # uses the agent's latest reasoning to retrieve skills
                # matching its actual current goal — much better signal
                # than raw obs alone.
                last_analysis = (
                    analysis_history[-1].strip() if analysis_history else ""
                )
                skills = retriever.retrieve_for_context(
                    task=task,
                    subtask=last_analysis[:500],
                    obs_text=obs_text_str,
                )
            skill_names = [s.name for s in skills]
            # paper §3.1.4 Algo 2: only inject skills not yet injected this task.
            new_skill_names = [n for n in skill_names if n not in injected_skill_names]
            new_skills_for_prompt = [s for s in skills if s.name in set(new_skill_names)]
            if new_skill_names:
                injected_skill_names.update(new_skill_names)
                trace_steps.append({
                    "step_id": f"round_{round_index}.prompt_context_update",
                    "event": "prompt_context_update",
                    "step_retrieved_skills": list(skill_names),
                    "step_injected_skills":  list(new_skill_names),
                })
            if skill_names:
                already = [n for n in skill_names if n not in set(new_skill_names)]
                summary = f"new={new_skill_names}"
                if already:
                    summary += f", already_injected={already}"
                print(f"[Retrieve] {summary}", flush=True)

            # Query loop: LLM can query up to 3 times before writing code
            queries_this_round: List[Dict[str, Any]] = []
            extra_context = ""
            consec_queries = 0
            max_consec_queries = 3

            while True:
                user_msg = render_user_message(
                    task=task, task_guidance=task_guidance, round_index=round_index,
                    obs_text_str=obs_text_str,
                    last_code=last_code, last_result=last_result,
                    last_error=last_error, last_exec_log=last_exec_log,
                    last_steps_used=last_steps_used,
                    analysis_history=analysis_history, query_cache=query_cache,
                    retrieved_skills=skills, extra_context=extra_context,
                )
                reply = llm.generate(system=system_prompt, user=user_msg, tag="LLM")
                envelope = parse_envelope(reply)

                if envelope is None:
                    print("[Client] No valid envelope in reply. Treating as failed round.", flush=True)
                    last_code = ""
                    last_result = {"status": "failed", "summary": "no valid output from LLM"}
                    last_error = "LLM did not produce a valid query or code envelope"
                    last_exec_log = ""
                    last_steps_used = 0
                    break

                action = str(envelope.get("action", "")).lower()

                # ── Query ────────────────────────────────────────────────
                if action == "query" and consec_queries < max_consec_queries:
                    raw_queries = envelope.get("queries") or []
                    results = dispatch_queries(raw_queries, query_cache)
                    queries_this_round.extend(results)
                    consec_queries += 1
                    # Feed results back as extra context for next LLM call
                    extra_context = (
                        f"Query results (round {round_index}, call {consec_queries}):\n"
                        + json.dumps(results, ensure_ascii=False, indent=2)[:3000]
                        + "\n\nNow write code (action=code) or query again."
                    )
                    print(f"[Query] {consec_queries}/{max_consec_queries}: {[r['api']+':'+r['args'] for r in results]}", flush=True)
                    continue

                # Force code if query cap reached
                if action == "query":
                    print(f"[Client] Query cap ({max_consec_queries}) reached, forcing code.", flush=True)
                    # One more LLM call with instruction to write code
                    extra_context = "You have used all query calls this round. You MUST output action=code now."
                    continue

                # ── Code ─────────────────────────────────────────────────
                if action == "code":
                    code = envelope.get("code") or ""
                    if not code:
                        code = parse_code_block(reply) or ""
                    if not code or "def run(" not in code:
                        print("[Client] No valid code in envelope.", flush=True)
                        last_result = {"status": "failed", "summary": "no code produced"}
                        last_error = "envelope had action=code but no def run()"
                        last_code = ""
                        last_exec_log = ""
                        last_steps_used = 0
                        break

                    # Execute with retry on code bugs
                    max_code_retries = 2
                    for code_attempt in range(1, max_code_retries + 2):
                        print(f"[Execute] attempt {code_attempt}/{max_code_retries + 1}", flush=True)
                        t0 = time.time()
                        exec_resp = client.execute(
                            code, timeout_s=args.max_wall_time_s,
                            max_steps=args.max_steps_per_round if args.max_steps_per_round > 0 else None,
                        )
                        rtt = time.time() - t0

                        result = exec_resp.get("result") or {}
                        if not isinstance(result, dict):
                            result = {"status": "continue", "summary": str(result)}
                        error = str(exec_resp.get("error") or "")
                        logs = exec_resp.get("logs") or []
                        exec_log = "\n".join(str(l) for l in logs) if logs else ""
                        steps_used = int(exec_resp.get("steps_used", 0))
                        wall_s = exec_resp.get("wall_time_s", rtt)

                        # Code bug → retry (not timeout/step limit)
                        is_code_bug = error and not exec_resp.get("timed_out") and not exec_resp.get("max_steps_exceeded")
                        if is_code_bug and code_attempt <= max_code_retries:
                            print(f"[Execute] code error, asking LLM to fix:\n{truncate(error, 300)}", flush=True)
                            # Get fresh obs
                            try:
                                payload = client.observe()
                                obs_text_str = obs_text(payload)
                            except Exception:
                                pass
                            # Ask LLM to fix
                            fix_context = (
                                f"Your code FAILED with error:\n{truncate(error, 800)}\n\n"
                                f"Exec log:\n{truncate(exec_log, 500)}\n\n"
                                "Fix the error and output action=code again."
                            )
                            fix_msg = render_user_message(
                                task=task, task_guidance=task_guidance, round_index=round_index,
                                obs_text_str=obs_text_str,
                                last_code=code, last_result=result,
                                last_error=error, last_exec_log=exec_log,
                                last_steps_used=steps_used,
                                analysis_history=analysis_history, query_cache=query_cache,
                                retrieved_skills=skills, extra_context=fix_context,
                            )
                            fix_reply = llm.generate(system=system_prompt, user=fix_msg, tag="Fix")
                            fix_env = parse_envelope(fix_reply)
                            if fix_env and fix_env.get("action") == "code":
                                code = fix_env.get("code") or parse_code_block(fix_reply) or ""
                                # Collect analysis from fix attempt too
                                fix_analysis = str(fix_env.get("analysis") or "").strip()
                                if fix_analysis:
                                    analysis_history.append(fix_analysis)
                                if code and "def run(" in code:
                                    continue
                            # Fix failed, break with error
                            break
                        else:
                            break

                    # Update payload
                    if exec_resp.get("observation"):
                        payload = exec_resp

                    # Check env done. MineDojo's done flag is set whenever
                    # _is_successful OR is_terminated; we have to disambiguate
                    # here so a death/abort doesn't silently get logged as a
                    # task success. See verify_done_true() for the rules.
                    if exec_resp.get("done") and result.get("status") != "success":
                        verify_obs = (exec_resp.get("observation") or {}) \
                            if isinstance(exec_resp.get("observation"), dict) \
                            else (payload.get("observation") or {})
                        is_real, why = verify_done_true(
                            verify_obs, task_id=args.task_id or "")
                        if is_real:
                            result["status"] = "success"
                            result["summary"] = (
                                (result.get("summary") or "")
                                + f" (env done=True; verified: {why})"
                            )
                        else:
                            result["status"] = "failed"
                            result["summary"] = (
                                (result.get("summary") or "")
                                + f" (env done=True but FALSE-POSITIVE: {why})"
                            )
                            print(
                                f"[Client] env done=True rejected as fake: {why}",
                                flush=True,
                            )
                            # Try to recover: env is stuck in done=True state, but
                            # the verifier confirmed the task is NOT actually done.
                            # Recreate the env so subsequent rounds don't all hit
                            # `RuntimeError: Attempted to step an environment
                            # server with done=True`. We mark the round failed
                            # but DO NOT abort the rest of the case.
                            try:
                                if client._try_recover_404("fake-done-recover"):
                                    print(
                                        f"[Client] recreated env after fake done "
                                        f"({client.env_id}); continuing case",
                                        flush=True,
                                    )
                                    # Treat exec_resp.done as cleared so the
                                    # outer abort branch (line ~1167) doesn't
                                    # trigger.
                                    if isinstance(exec_resp, dict):
                                        exec_resp["done"] = False
                            except Exception as _exc:
                                print(
                                    f"[Client] fake-done recover failed: {_exc}; "
                                    "case will abort next round",
                                    flush=True,
                                )

                    status = str(result.get("status", "continue")).lower()
                    if status not in {"success", "failed", "continue"}:
                        status = "continue"

                    last_code = code
                    last_result = dict(result)
                    last_error = error
                    last_exec_log = exec_log
                    last_steps_used = steps_used

                    # Collect analysis
                    analysis = str(envelope.get("analysis") or "").strip()
                    if analysis:
                        analysis_history.append(analysis)
                    if len(analysis_history) > 10:
                        analysis_history = analysis_history[-10:]

                    # LLM-declared status
                    llm_status = str(envelope.get("status", "")).lower()
                    if llm_status == "success" and status != "success":
                        status = "success"
                        result["status"] = "success"

                    print(
                        f"[Execute] status={status} steps={steps_used} wall={wall_s:.1f}s "
                        f"summary={truncate(str(result.get('summary','')), 120)}",
                        flush=True,
                    )
                    if error:
                        print(f"[Execute] error:\n{truncate(error, 600)}", flush=True)
                    break

                # Unknown action
                print(f"[Client] Unknown action: {action}", flush=True)
                last_result = {"status": "failed", "summary": f"unknown action: {action}"}
                last_error = f"unknown action: {action}"
                last_code = ""
                last_exec_log = ""
                last_steps_used = 0
                break

            # ── Record trace step ────────────────────────────────────────
            trace_steps.append({
                "step_id": f"round_{round_index}",
                "obs_text": truncate(obs_text_str, 3000),
                "queries": queries_this_round,
                "retrieved_skills": skill_names,
                # paper §3.1.4 Algo 2 fields. step_retrieved_skills mirrors
                # `retrieved_skills` (kept for compat) and step_injected_skills
                # holds only the names first-injected this round (skipped if
                # the same skill was already injected on a previous round).
                "step_retrieved_skills": list(skill_names),
                "step_injected_skills": list(new_skill_names),
                "llm_output": jsonable(envelope) if envelope else None,
                "execution": {
                    "code": last_code,
                    "result": last_result,
                    "exec_log": truncate(last_exec_log, 3000),
                    "error": truncate(last_error, 2000),
                    "steps_used": last_steps_used,
                },
                "analysis_history": list(analysis_history),
            })
            write_jsonl(jsonl_path, {
                "round": round_index, "status": status, "task": task,
                "steps_used": last_steps_used, "result": last_result, "error": last_error,
            })

            # ── Human-readable log ──────────────────────────────────────
            hr_sections = [f"{'='*60}", f"Round {round_index}  |  status={status}  |  steps={last_steps_used}"]
            new_analysis = str(envelope.get("analysis", "")) if envelope else ""
            new_subtask = str(envelope.get("subtask", "")) if envelope else ""
            if new_analysis.strip():
                hr_sections.append(f"Analysis: {new_analysis.strip()}")
            if new_subtask.strip():
                hr_sections.append(f"Subtask: {new_subtask.strip()}")
            hr_sections.append(f"Obs:\n{obs_human}")
            if queries_this_round:
                hr_sections.append(f"Queries: {[r['api']+':'+r['args'] for r in queries_this_round]}")
            if last_code:
                hr_sections.append(f"Code:\n{last_code}")
            if last_exec_log:
                hr_sections.append(f"Controller log:\n{last_exec_log}")
            if last_error:
                hr_sections.append(f"Error:\n{last_error}")
            if last_result:
                hr_sections.append(f"Result: {last_result.get('summary', '')}")
            hr_sections.append("")
            write_human_log(human_log_path, "\n".join(hr_sections))

            if status == "success":
                print(f"\n[Client] SUCCESS at round {round_index}!", flush=True)
                break

            # Env terminated (done=True) but not a real success → can't recover.
            # Continuing would just hit "Attempted to step an environment
            # server with done=True" each subsequent round and burn LLM
            # budget for no progress. Break here, mark task failed.
            # Use locals() guard since exec_resp is only defined when an
            # exec action ran in this round (LLM-only query rounds skip).
            if "exec_resp" in locals() and exec_resp.get("done") and status != "success":
                print(
                    f"\n[Client] env done=True (terminated, not success) at "
                    f"round {round_index}; aborting remaining rounds",
                    flush=True,
                )
                status = "failed"
                break

    except KeyboardInterrupt:
        print("\n[Client] Interrupted.", flush=True)
        status = "interrupted"
    except Exception as exc:
        print(f"\n[Client] Fatal: {exc}", flush=True)
        status = "error"
    finally:
        if not args.env_id:
            client.delete_env()
        token_usage_snapshot = GLOBAL_TOKEN_STATS.snapshot()
        trace = {
            "query": task,
            "task_guidance": task_guidance,
            "trace_format": "codeact_v3",
            "steps": trace_steps,
            "analysis_history": analysis_history,
            "query_cache": jsonable(query_cache),
            "final_status": status,
            "final_inventory": jsonable(inventory_items(payload.get("observation", {}))),
            "token_usage": token_usage_snapshot,
            "skills_disabled": bool(args.no_skills),
        }
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(json.dumps(jsonable(trace), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Append a final ``token_usage`` event to the jsonl log too, so the
        # log viewer can pick it up without re-reading the trace.
        try:
            write_jsonl(jsonl_path, {"event": "token_usage", **token_usage_snapshot})
        except Exception:
            pass
        print(f"[Client] Trace: {trace_path}", flush=True)
        print(f"[Client] JSONL: {jsonl_path}", flush=True)
        print(f"[Client] Log:   {human_log_path}", flush=True)
        print(f"[Client] Status: {status}", flush=True)
        print("[token-usage] " + GLOBAL_TOKEN_STATS.format(), flush=True)
    return 0 if status == "success" else 1


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MineDojo CodeAct client (single-stage)")
    p.add_argument("--api-url", dest="api_url", default=os.environ.get("MINEDOJO_API_URL", "http://127.0.0.1:10000"))
    p.add_argument("--task", default=os.environ.get("DYNAMIC_TASK", ""))
    p.add_argument("--task-id", dest="task_id", default=os.environ.get("DYNAMIC_TASK_ID", ""))
    p.add_argument("--env-id", dest="env_id", default=os.environ.get("DYNAMIC_ENV_ID", ""))
    p.add_argument("--max-rounds", type=int, default=int(os.environ.get("DYNAMIC_MAX_ROUNDS", "25")))
    p.add_argument("--max-steps-per-round", type=int, default=int(os.environ.get("DYNAMIC_MAX_STEPS_PER_ROUND", "0")))
    p.add_argument("--max-wall-time-s", type=float, default=float(os.environ.get("DYNAMIC_MAX_WALL_TIME_S", "45")))
    p.add_argument("--trace-dir", default=os.environ.get("AGENT_TRACE_DIR", "agent_traces"))
    p.add_argument("--log-dir", default=os.environ.get("DYNAMIC_LOG_DIR", "dynamic_logs"))
    p.add_argument("--wait-api-timeout", dest="wait_api_timeout", type=float, default=float(os.environ.get("MINEDOJO_API_WAIT_TIMEOUT", "360")))
    p.add_argument("--http-timeout", type=float, default=float(os.environ.get("MINEDOJO_API_HTTP_TIMEOUT", "90")))
    p.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "z-ai/glm-5"))
    p.add_argument("--api-base", default=os.environ.get("OPENAI_API_BASE", ""))
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p.add_argument("--temperature", type=float, default=float(os.environ.get("OPENAI_TEMPERATURE", "0.3")))
    p.add_argument("--llm-timeout", type=int, default=int(os.environ.get("OPENAI_TIMEOUT", "240")))
    p.add_argument("--llm-max-retries", type=int, default=int(os.environ.get("OPENAI_MAX_RETRIES", "5")))
    p.add_argument("--llm-retry-initial-delay", type=float, default=float(os.environ.get("OPENAI_RETRY_INITIAL_DELAY", "2.0")))
    p.add_argument("--llm-retry-max-delay", type=float, default=float(os.environ.get("OPENAI_RETRY_MAX_DELAY", "30.0")))
    p.add_argument("--stream", action="store_true", default=os.environ.get("OPENAI_STREAM", "0").lower() in {"1", "true", "yes", "on"})
    p.add_argument("--no-skills", action="store_true", default=os.environ.get("DYNAMIC_NO_SKILLS", "0").lower() in {"1", "true", "yes", "on"})
    args = p.parse_args()
    if not args.api_base:
        raise SystemExit("OPENAI_API_BASE or --api-base is required")
    if not args.api_key:
        raise SystemExit("OPENAI_API_KEY or --api-key is required")
    return args


if __name__ == "__main__":
    raise SystemExit(main())
