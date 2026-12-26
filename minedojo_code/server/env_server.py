#!/usr/bin/env python3
"""
Multi-environment MineDojo HTTP server.

This server keeps a backward-compatible "default" environment for legacy
clients, while also exposing env_id-based endpoints so one HTTP port can manage
multiple MineDojo environments concurrently.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import io
import json
import math
import os
import sys
import threading
import time
import traceback
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import minedojo.tasks as minedojo_tasks
from minedojo.sim.inventory import InventoryItem

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from minedojo_code.server.env_wrapper import (
    make_env,
    obs_to_text,
    obs_without_rgb,
    reset_env_safely,
)


SERVER_VERSION = "2026-05-16-spawn-safe"
DEFAULT_ENV_ID = "default"
DEFAULT_ACTION_SPACE_NVEC = [3, 3, 4, 25, 25, 8, 244, 36]
DEFAULT_ACTION_SPACE_NOOP = [0, 0, 0, 12, 12, 0, 0, 0]


ALL_PROGRAMMATIC_TASK_IDS = list(minedojo_tasks.ALL_PROGRAMMATIC_TASK_IDS)
ALL_CREATIVE_TASK_IDS = list(minedojo_tasks.ALL_CREATIVE_TASK_IDS)
ALL_TASK_IDS = list(minedojo_tasks.ALL_TASK_IDS)
ALL_TASK_INSTRUCTIONS = dict(minedojo_tasks.ALL_TASK_INSTRUCTIONS)
ALL_TASKS_SPECS = dict(minedojo_tasks.ALL_TASKS_SPECS)
PLAYTHROUGH_TASK_ID = "playthrough"
OPEN_ENDED_TASK_IDS = ("open-ended", "Open-Ended")
OPEN_ENDED_CANONICAL_TASK_ID = "open-ended"
OPEN_ENDED_TASK_PROMPT = "Open-ended Minecraft simulation."
OPEN_ENDED_TASK_GUIDANCE = (
    "Sandbox mode without a benchmark task reward. "
    "Use environment customization APIs such as inventory, teleport, blocks, mobs, time, and weather to build your own test scene."
)


class ExecutionTimeoutError(RuntimeError):
    pass


class StepLimitExceededError(RuntimeError):
    pass


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _reward_scalar(value: Any) -> float:
    try:
        arr = np.asarray(value).reshape(-1)
        return float(arr[0])
    except Exception:
        return float(value)


def _first_query_value(query: Dict[str, List[str]], key: str, default: Optional[str] = None) -> Optional[str]:
    values = query.get(key)
    if not values:
        return default
    return values[0]


def _query_int(query: Dict[str, List[str]], key: str, default: int) -> int:
    raw = _first_query_value(query, key)
    if raw in (None, ""):
        return default
    return int(raw)


def _query_bool(query: Dict[str, List[str]], key: str, default: bool = False) -> bool:
    raw = _first_query_value(query, key)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def _normalize_action(action: Any) -> List[int]:
    if not isinstance(action, (list, tuple)):
        raise ValueError("action must be a list of 8 integers")
    normalized = [int(x) for x in action]
    if len(normalized) != len(DEFAULT_ACTION_SPACE_NVEC):
        raise ValueError(f"action must have {len(DEFAULT_ACTION_SPACE_NVEC)} integers")
    return normalized


def _task_kind(task_id: str) -> str:
    if task_id in OPEN_ENDED_TASK_IDS:
        return "open_ended"
    if task_id == PLAYTHROUGH_TASK_ID:
        return "playthrough"
    if task_id.startswith("creative:") or task_id in ALL_CREATIVE_TASK_IDS:
        return "creative"
    if task_id in ALL_PROGRAMMATIC_TASK_IDS:
        return "programmatic"
    return "unknown"


def _task_instruction_parts(task_id: str) -> Tuple[Optional[str], Optional[str]]:
    if task_id in OPEN_ENDED_TASK_IDS:
        return OPEN_ENDED_TASK_PROMPT, OPEN_ENDED_TASK_GUIDANCE
    raw = ALL_TASK_INSTRUCTIONS.get(task_id)
    if raw is None:
        return None, None
    if isinstance(raw, (list, tuple)):
        prompt = raw[0] if len(raw) >= 1 else None
        guidance = raw[1] if len(raw) >= 2 else None
        return prompt, guidance
    return str(raw), None


def _task_metadata(task_id: str, *, include_guidance: bool = True, include_spec: bool = False) -> Dict[str, Any]:
    prompt, guidance = _task_instruction_parts(task_id)
    payload = {
        "task_id": task_id,
        "task_kind": _task_kind(task_id),
        "task_prompt": prompt,
        "task_guidance": guidance if include_guidance else None,
    }
    if include_spec:
        if task_id in OPEN_ENDED_TASK_IDS:
            payload["task_spec"] = {
                "__cls__": "open_ended",
                "prompt": OPEN_ENDED_TASK_PROMPT,
            }
        else:
            payload["task_spec"] = _jsonable(ALL_TASKS_SPECS.get(task_id))
    return payload


def _validate_task_id(task_id: str) -> str:
    if task_id not in ALL_TASK_IDS and task_id not in OPEN_ENDED_TASK_IDS:
        raise ValueError(f"unknown task_id: {task_id}")
    return task_id


def _task_list_payload(
    *,
    kind: str = "all",
    query_text: Optional[str] = None,
    offset: int = 0,
    limit: int = 50,
    include_guidance: bool = False,
    include_spec: bool = False,
) -> Dict[str, Any]:
    kind = (kind or "all").strip().lower()
    if kind == "open-ended":
        kind = "open_ended"
    if kind not in {"all", "programmatic", "creative", "playthrough", "open_ended"}:
        raise ValueError("kind must be one of: all, programmatic, creative, playthrough, open_ended")

    if kind == "programmatic":
        source_ids = ALL_PROGRAMMATIC_TASK_IDS
    elif kind == "creative":
        source_ids = ALL_CREATIVE_TASK_IDS
    elif kind == "playthrough":
        source_ids = [PLAYTHROUGH_TASK_ID]
    elif kind == "open_ended":
        source_ids = [OPEN_ENDED_CANONICAL_TASK_ID]
    else:
        source_ids = ALL_TASK_IDS + [OPEN_ENDED_CANONICAL_TASK_ID]

    query_text_norm = (query_text or "").strip().lower()
    items = []
    for task_id in source_ids:
        prompt, guidance = _task_instruction_parts(task_id)
        haystack = " ".join(
            str(part or "")
            for part in (task_id, prompt, guidance)
        ).lower()
        if query_text_norm and query_text_norm not in haystack:
            continue
        items.append(
            _task_metadata(
                task_id,
                include_guidance=include_guidance,
                include_spec=include_spec,
            )
        )

    limit = max(0, min(int(limit), 500))
    offset = max(0, int(offset))
    page = items[offset : offset + limit] if limit else []
    return {
        "kind": kind,
        "query": query_text,
        "offset": offset,
        "limit": limit,
        "task_counts": {
            "programmatic": len(ALL_PROGRAMMATIC_TASK_IDS),
            "creative": len(ALL_CREATIVE_TASK_IDS),
            "playthrough": 1,
            "open_ended": 1,
            "all": len(ALL_TASK_IDS) + 1,
        },
        "total_matched": len(items),
        "items": page,
    }


def _observation_bundle(obs: Dict[str, Any], detail: str = "standard") -> Dict[str, Any]:
    return {
        "observation": obs_without_rgb(obs),
        "observation_text": obs_to_text(obs, detail=detail),
    }


def _scalar_exec(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        arr = np.asarray(value).reshape(-1)
        return float(arr[0])
    except Exception:
        return default


VIDEO_DIR = Path(os.environ.get("MINEDOJO_VIDEO_DIR", "videos")).resolve()
VIDEO_FPS = int(os.environ.get("MINEDOJO_VIDEO_FPS", "20"))


def _extract_rgb_frame(obs: Any) -> Optional[np.ndarray]:
    """Pull an HxWx3 uint8 frame out of a MineDojo obs (which stores rgb as 3xHxW)."""
    if not isinstance(obs, dict):
        return None
    rgb = obs.get("rgb")
    if rgb is None:
        return None
    arr = np.asarray(rgb)
    if arr.ndim != 3:
        return None
    if arr.shape[0] == 3:           # (3, H, W) -> (H, W, 3)
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] != 3:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _save_frames_as_video(
    frames: List[np.ndarray],
    *,
    task_id: str,
    status_tag: str,
    steps_used: int,
) -> Optional[str]:
    """Write frames to videos/<task_id>/<task_id>_<ts>_<status>_<steps>steps.mp4.

    Returns path string on success, None if no frames or write failed.
    """
    if not frames:
        return None
    safe_task = (str(task_id) or "default").replace("/", "_")
    out_dir = VIDEO_DIR / safe_task
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = f"{safe_task}_{ts}_{status_tag}_{int(steps_used)}steps.mp4"
    fpath = out_dir / fname
    try:
        import imageio
        with imageio.get_writer(str(fpath), fps=VIDEO_FPS, codec="libx264", quality=8) as writer:
            for f in frames:
                writer.append_data(f)
        return str(fpath)
    except Exception as exc:
        print(f"[video] failed to write {fpath}: {exc}", flush=True)
        return None


class _ServerExecutionController:
    def __init__(
        self,
        *,
        state: "MineDojoEnvState",
        detail: str,
        max_steps: Optional[int],
        deadline: float,
    ) -> None:
        self.state = state
        self.detail = detail
        self.max_steps = None if max_steps is None else int(max_steps)
        self.deadline = float(deadline)
        self.steps_used = 0
        self.logs: List[str] = []
        self.frames: List[np.ndarray] = []
        # capture initial obs as first frame
        f0 = _extract_rgb_frame(self.state.obs)
        if f0 is not None:
            self.frames.append(f0)

    def _check_limits(self) -> None:
        if time.time() > self.deadline:
            raise ExecutionTimeoutError("execution timed out")
        if self.max_steps is not None and self.steps_used >= self.max_steps:
            raise StepLimitExceededError(f"execution step limit exceeded: max_steps={self.max_steps}")

    def no_op(self) -> List[int]:
        if self.state.env is None:
            return list(DEFAULT_ACTION_SPACE_NOOP)
        return [int(x) for x in np.asarray(self.state.env.action_space.no_op()).reshape(-1).tolist()]

    def step(self, action: List[int]) -> Dict[str, Any]:
        self._check_limits()
        normalized_action = _normalize_action(action)
        obs, reward, done, info = self.state.env.step(normalized_action)
        self.state.obs = obs
        self.state.last_reward = _reward_scalar(reward)
        self.state.last_done = bool(done)
        self.state.last_info = _jsonable(info)
        self.state.last_error = None
        self.state.step_index += 1
        self.state._touch()
        self.steps_used += 1
        frame = _extract_rgb_frame(obs)
        if frame is not None:
            self.frames.append(frame)
        return obs

    def observe(self) -> Dict[str, Any]:
        self._check_limits()
        return self.state.obs

    def log(self, *parts: Any) -> None:
        self._check_limits()
        message = " ".join(str(part) for part in parts)
        self.logs.append(message)
        print(message)

    def inventory_count(self, obs: Optional[Dict[str, Any]], item_name: str) -> int:
        if not isinstance(obs, dict):
            return 0
        inventory = obs.get("inventory", {})
        names = inventory.get("name", [])
        quantities = inventory.get("quantity", [])
        target = str(item_name or "").strip().lower().replace(" ", "_")
        total = 0
        for name, quantity in zip(names, quantities):
            normalized_name = str(name).strip().lower().replace(" ", "_")
            if not target:
                continue
            if target in normalized_name:
                total += int(quantity)
        return total

    def find_slot(self, obs: Optional[Dict[str, Any]], item_name: str) -> int:
        """Return the first inventory slot index holding item_name, or -1."""
        if not isinstance(obs, dict):
            return -1
        inventory = obs.get("inventory", {})
        names = inventory.get("name", [])
        quantities = inventory.get("quantity", [])
        target = str(item_name or "").strip().lower().replace(" ", "_")
        for slot, (name, qty) in enumerate(zip(names, quantities)):
            if int(qty) > 0 and target in str(name).strip().lower().replace(" ", "_"):
                return slot
        return -1

    def craft_index(self, item_name: str) -> int:
        """Return the craft/smelt index for item_name. Raises KeyError if unknown."""
        from minedojo.sim.mc_meta import mc as MC
        target = str(item_name or "").strip().lower().replace(" ", "_")
        for idx, name in enumerate(MC.ALL_CRAFT_SMELT_ITEMS):
            if str(name).lower().replace(" ", "_") == target:
                return idx
            if str(name).lower() == target.replace("_", " "):
                return idx
        raise KeyError(f"unknown craft item: {item_name}")

    @property
    def last_reward(self) -> float:
        return self.state.last_reward

    @property
    def last_done(self) -> bool:
        return self.state.last_done

    @property
    def last_info(self) -> Any:
        return self.state.last_info


class MineDojoEnvState:
    def __init__(
        self,
        *,
        env_id: str,
        task_id: str,
        seed: int,
        image_height: int,
        image_width: int,
        reset_attempts: int,
        startup_lock: Optional[threading.Lock] = None,
    ) -> None:
        self.env_id = env_id
        self.task_id = _validate_task_id(task_id)
        self.seed = int(seed)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.reset_attempts = int(reset_attempts)
        self.startup_lock = startup_lock

        self.lock = threading.RLock()
        self.env = None
        self.obs = None
        self.reset_index = 0
        self.step_index = 0
        self.last_error = None
        self.last_reward = 0.0
        self.last_done = False
        self.last_info = None
        self.created_at = time.time()
        self.updated_at = self.created_at

    def _touch(self) -> None:
        self.updated_at = time.time()

    def _task_payload(self, *, include_spec: bool = False) -> Dict[str, Any]:
        return _task_metadata(self.task_id, include_guidance=True, include_spec=include_spec)

    def summary_payload(self, *, include_spec: bool = False) -> Dict[str, Any]:
        payload = {
            "env_id": self.env_id,
            "running": self.env is not None,
            "has_observation": self.obs is not None,
            "seed": self.seed,
            "image_size": [self.image_height, self.image_width],
            "reset_attempts": self.reset_attempts,
            "reset_index": self.reset_index,
            "step_index": self.step_index,
            "last_reward": self.last_reward,
            "last_done": self.last_done,
            "last_error": self.last_error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        payload.update(self._task_payload(include_spec=include_spec))
        return payload

    def _create_env_locked(self) -> None:
        startup_context = self.startup_lock if self.startup_lock is not None else nullcontext()
        with startup_context:
            print(
                "[env_server] Creating MineDojo env "
                f"env_id={self.env_id}, task_id={self.task_id}, "
                f"image_size=({self.image_height}, {self.image_width}), seed={self.seed}"
            )
            self.env = make_env(
                task_id=self.task_id,
                image_size=(self.image_height, self.image_width),
                seed=self.seed,
            )

    def _ensure_started_locked(self, *, max_attempts: Optional[int] = None, force_reset: bool = False) -> Dict[str, Any]:
        if self.env is None:
            self._create_env_locked()
            force_reset = True
        if self.obs is None or force_reset:
            attempts = int(max_attempts or self.reset_attempts)
            self.obs = reset_env_safely(self.env, max_attempts=attempts, verbose=True)
            self.reset_index += 1
            self.step_index = 0
            self.last_reward = 0.0
            self.last_done = False
            self.last_info = None
        self.last_error = None
        self._touch()
        return self.obs

    def start(self, *, reset: bool = True, max_attempts: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            return self._ensure_started_locked(max_attempts=max_attempts, force_reset=reset)

    def close(self) -> Dict[str, Any]:
        with self.lock:
            env = self.env
            self.env = None
            self.obs = None
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
            self.last_error = None
            self.last_done = False
            self.last_info = None
            self._touch()
            return self.summary_payload()

    def recreate(self, *, max_attempts: Optional[int] = None, auto_reset: bool = True) -> Dict[str, Any]:
        with self.lock:
            self.close()
            if auto_reset:
                self._ensure_started_locked(max_attempts=max_attempts, force_reset=True)
            self._touch()
            return self.summary_payload()

    def update_config(
        self,
        *,
        task_id: Optional[str] = None,
        seed: Optional[int] = None,
        image_height: Optional[int] = None,
        image_width: Optional[int] = None,
        reset_attempts: Optional[int] = None,
        recreate: bool = False,
        auto_start: bool = False,
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            config_changed = False
            if task_id is not None and task_id != self.task_id:
                self.task_id = _validate_task_id(str(task_id))
                config_changed = True
            if seed is not None and int(seed) != self.seed:
                self.seed = int(seed)
                config_changed = True
            if image_height is not None and int(image_height) != self.image_height:
                self.image_height = int(image_height)
                config_changed = True
            if image_width is not None and int(image_width) != self.image_width:
                self.image_width = int(image_width)
                config_changed = True
            if reset_attempts is not None and int(reset_attempts) != self.reset_attempts:
                self.reset_attempts = int(reset_attempts)

            should_recreate = bool(recreate or config_changed)
            if should_recreate:
                self.close()
            if auto_start:
                self._ensure_started_locked(max_attempts=max_attempts, force_reset=True)
            self.last_error = None
            self._touch()
            payload = self.summary_payload()
            payload["config_changed"] = config_changed
            payload["recreated"] = should_recreate
            return payload

    def _transition_payload(
        self,
        *,
        obs: Dict[str, Any],
        reward: Any,
        done: bool,
        info: Any,
        detail: str = "standard",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.obs = obs
        self.last_reward = _reward_scalar(reward)
        self.last_done = bool(done)
        self.last_info = _jsonable(info)
        self.step_index += 1
        self.last_error = None
        self._touch()

        payload = {
            "env_id": self.env_id,
            "reward": self.last_reward,
            "done": self.last_done,
            "info": self.last_info,
            "step_index": self.step_index,
            "reset_index": self.reset_index,
        }
        payload.update(_observation_bundle(obs, detail=detail))
        if extra:
            payload.update(extra)
        return payload

    def observe(self, *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            obs = self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            payload = {
                "env_id": self.env_id,
                "step_index": self.step_index,
                "reset_index": self.reset_index,
            }
            payload.update(_observation_bundle(obs, detail=detail))
            return payload

    def action_space_payload(self) -> Dict[str, Any]:
        with self.lock:
            if self.env is None:
                nvec = DEFAULT_ACTION_SPACE_NVEC
                no_op = DEFAULT_ACTION_SPACE_NOOP
            else:
                nvec = _jsonable(getattr(self.env.action_space, "nvec", DEFAULT_ACTION_SPACE_NVEC))
                no_op = _jsonable(self.env.action_space.no_op())
            return {
                "env_id": self.env_id,
                "nvec": nvec,
                "no_op": no_op,
            }

    def step(self, action: List[int], *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        normalized_action = _normalize_action(action)
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.step(normalized_action)
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={"action": normalized_action},
            )

    def execute_cmd(self, cmd: str, *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        normalized_cmd = str(cmd or "").strip()
        if not normalized_cmd:
            raise ValueError("cmd is required")
        normalized_cmd = normalized_cmd.lstrip("/")
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.execute_cmd(normalized_cmd)
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={
                    "command": normalized_cmd,
                    "command_note": "MineDojo only accepts a whitelist of built-in commands such as tp, setblock, summon, clear, replaceitem, weather, time, kill, spreadplayers.",
                },
            )

    def clear_inventory(self, *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.clear_inventory()
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={"command": "clear_inventory"},
            )

    def set_inventory(self, items: List[Dict[str, Any]], *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        inventory_items = []
        for idx, item in enumerate(items or []):
            if not isinstance(item, dict):
                raise ValueError(f"inventory item at index {idx} must be an object")
            if "slot" not in item or "name" not in item:
                raise ValueError(f"inventory item at index {idx} requires slot and name")
            inventory_items.append(
                InventoryItem(
                    slot=int(item["slot"]),
                    name=str(item["name"]),
                    variant=None if item.get("variant") is None else int(item["variant"]),
                    quantity=None if item.get("quantity") is None else int(item["quantity"]),
                )
            )
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.set_inventory(inventory_items)
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={
                    "command": "set_inventory",
                    "items": _jsonable(items),
                },
            )

    def teleport(
        self,
        *,
        x: float,
        y: float,
        z: float,
        yaw: float = 0.0,
        pitch: float = 0.0,
        detail: str = "standard",
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.teleport_agent(float(x), float(y), float(z), float(yaw), float(pitch))
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={
                    "command": "teleport_agent",
                    "target": {"x": float(x), "y": float(y), "z": float(z), "yaw": float(yaw), "pitch": float(pitch)},
                },
            )

    def set_blocks(
        self,
        *,
        blocks: Any,
        rel_positions: Any,
        detail: str = "standard",
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.set_block(blocks, rel_positions)
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={
                    "command": "set_block",
                    "blocks": _jsonable(blocks),
                    "rel_positions": _jsonable(rel_positions),
                },
            )

    def spawn_mobs(
        self,
        *,
        mobs: Any,
        rel_positions: Any,
        detail: str = "standard",
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.spawn_mobs(mobs, rel_positions)
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={
                    "command": "spawn_mobs",
                    "mobs": _jsonable(mobs),
                    "rel_positions": _jsonable(rel_positions),
                },
            )

    def set_time(self, value: int, *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.set_time(int(value))
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={"command": "set_time", "time": int(value)},
            )

    def set_weather(self, value: str, *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.set_weather(str(value))
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={"command": "set_weather", "weather": str(value)},
            )

    def random_teleport(self, max_range: int, *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.random_teleport(int(max_range))
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={"command": "random_teleport", "max_range": int(max_range)},
            )

    def kill_agent(self, *, detail: str = "standard", max_attempts: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            obs, reward, done, info = self.env.kill_agent()
            return self._transition_payload(
                obs=obs,
                reward=reward,
                done=done,
                info=info,
                detail=detail,
                extra={"command": "kill_agent"},
            )

    def execute_code(
        self,
        code: str,
        *,
        detail: str = "standard",
        max_attempts: Optional[int] = None,
        timeout_s: float = 45.0,
        max_steps: Optional[int] = None,
        memory: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        normalized_code = str(code or "")
        if not normalized_code.strip():
            raise ValueError("code is required")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")

        memory_in = copy.deepcopy(memory or {})
        if not isinstance(memory_in, dict):
            raise ValueError("memory must be a JSON object")

        with self.lock:
            obs = self._ensure_started_locked(max_attempts=max_attempts, force_reset=False)
            controller = _ServerExecutionController(
                state=self,
                detail=detail,
                max_steps=max_steps,
                deadline=time.time() + float(timeout_s),
            )
            namespace: Dict[str, Any] = {
                "__builtins__": __builtins__,
                "np": np,
                "numpy": np,
                "math": math,
                "json": json,
                "time": time,
                "scalar": _scalar_exec,
            }

            stdout_buffer = io.StringIO()
            stderr_buffer = io.StringIO()
            wall_time_start = time.time()
            result = None
            error = None
            exception_type = None
            timed_out = False
            max_steps_exceeded = False

            def trace_fn(frame, event, arg):
                if time.time() > controller.deadline:
                    raise ExecutionTimeoutError("execution timed out")
                return trace_fn

            previous_trace = sys.gettrace()
            try:
                compiled = compile(normalized_code, "<env_execute>", "exec")
                sys.settrace(trace_fn)
                with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
                    exec(compiled, namespace, namespace)
                    run_fn = namespace.get("run")
                    if run_fn is None or not callable(run_fn):
                        raise ValueError("code must define a callable run(...)")
                    params = inspect.signature(run_fn).parameters
                    if len(params) >= 3:
                        result = run_fn(controller, self.obs, memory_in)
                    elif len(params) == 2:
                        result = run_fn(controller, self.obs)
                    elif len(params) == 1:
                        result = run_fn(controller)
                    else:
                        result = run_fn()
            except ExecutionTimeoutError as exc:
                error = str(exc)
                exception_type = exc.__class__.__name__
                timed_out = True
                self.last_error = error
            except StepLimitExceededError as exc:
                error = str(exc)
                exception_type = exc.__class__.__name__
                max_steps_exceeded = True
                self.last_error = error
            except Exception as exc:
                error = "".join(traceback.format_exception_only(exc.__class__, exc)).strip()
                exception_type = exc.__class__.__name__
                stderr_existing = stderr_buffer.getvalue()
                stderr_buffer = io.StringIO()
                stderr_buffer.write(stderr_existing)
                stderr_buffer.write(traceback.format_exc())
                self.last_error = error
            finally:
                sys.settrace(previous_trace)
                self._touch()

            memory_out = memory_in
            if isinstance(result, dict) and "memory" in result and isinstance(result["memory"], dict):
                memory_out = result["memory"]

            # Save video of this execute call (success / timeout / error all saved)
            if timed_out:
                status_tag = "timeout"
            elif max_steps_exceeded:
                status_tag = "step_limit"
            elif error is not None:
                status_tag = "error"
            else:
                status_tag = "ok"
            video_path = _save_frames_as_video(
                controller.frames,
                task_id=self.task_id,
                status_tag=status_tag,
                steps_used=controller.steps_used,
            )

            payload = {
                "ok": error is None,
                "env_id": self.env_id,
                "result": _jsonable(result),
                "memory": _jsonable(memory_out),
                "exec_log": stdout_buffer.getvalue(),
                "stdout": stdout_buffer.getvalue(),
                "stderr": stderr_buffer.getvalue(),
                "logs": controller.logs,
                "error": error,
                "exception_type": exception_type,
                "timed_out": timed_out,
                "max_steps_exceeded": max_steps_exceeded,
                "steps_used": controller.steps_used,
                "wall_time_s": round(time.time() - wall_time_start, 4),
                "step_index": self.step_index,
                "reset_index": self.reset_index,
                "reward": self.last_reward,
                "done": self.last_done,
                "task_success": (bool(self.env.is_successful)
                                 if hasattr(self.env, "is_successful") else None),
                "info": self.last_info,
                "video_path": video_path,
                "video_frames": len(controller.frames),
            }
            if self.obs is not None:
                payload.update(_observation_bundle(self.obs, detail=detail))
            return payload


class EnvManager:
    def __init__(
        self,
        *,
        max_envs: int,
        default_task_id: str,
        default_seed: int,
        default_image_height: int,
        default_image_width: int,
        default_reset_attempts: int,
    ) -> None:
        self.max_envs = int(max_envs)
        self.startup_lock = threading.Lock()
        self.lock = threading.RLock()
        self.envs: Dict[str, MineDojoEnvState] = {}
        self.next_env_index = 1
        self.envs[DEFAULT_ENV_ID] = MineDojoEnvState(
            env_id=DEFAULT_ENV_ID,
            task_id=default_task_id,
            seed=default_seed,
            image_height=default_image_height,
            image_width=default_image_width,
            reset_attempts=default_reset_attempts,
            startup_lock=self.startup_lock,
        )

    def get_default_env(self) -> MineDojoEnvState:
        return self.envs[DEFAULT_ENV_ID]

    def get_env(self, env_id: str) -> MineDojoEnvState:
        with self.lock:
            if env_id not in self.envs:
                raise KeyError(f"unknown env_id: {env_id}")
            return self.envs[env_id]

    def list_envs(self, *, include_spec: bool = False) -> List[Dict[str, Any]]:
        with self.lock:
            env_ids = [DEFAULT_ENV_ID] + sorted([env_id for env_id in self.envs if env_id != DEFAULT_ENV_ID])
            return [self.envs[env_id].summary_payload(include_spec=include_spec) for env_id in env_ids]

    def manager_payload(self, *, include_spec: bool = False) -> Dict[str, Any]:
        envs = self.list_envs(include_spec=include_spec)
        return {
            "max_envs": self.max_envs,
            "env_count": len(envs),
            "running_env_count": sum(1 for item in envs if item["running"]),
            "env_ids": [item["env_id"] for item in envs],
            "envs": envs,
        }

    def create_env(
        self,
        *,
        env_id: Optional[str],
        task_id: str,
        seed: int,
        image_height: int,
        image_width: int,
        reset_attempts: int,
        auto_start: bool = False,
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            # Cap concurrent envs at `max_envs`. If at capacity, evict the
            # oldest non-default env (by updated_at, fallback created_at).
            # Typical evolve workload only needs default + 1 learn + 1 verify
            # = 3 slots; older envs are leaks from killed clients.
            while len(self.envs) >= self.max_envs:
                victims = [
                    (eid, st)
                    for eid, st in self.envs.items()
                    if eid != DEFAULT_ENV_ID
                ]
                if not victims:
                    raise ValueError(
                        f"env limit reached: max_envs={self.max_envs} "
                        f"(only default env left, refusing to evict)"
                    )
                victims.sort(
                    key=lambda kv: float(
                        kv[1].updated_at or kv[1].created_at or 0.0
                    )
                )
                old_id, old_state = victims[0]
                print(
                    f"[env_server] evicting oldest env {old_id} "
                    f"(task={old_state.task_id}) to free slot for new env",
                    flush=True,
                )
                try:
                    old_state.close()
                except Exception as exc:
                    print(f"[env_server] error closing {old_id}: {exc}", flush=True)
                self.envs.pop(old_id, None)
            if env_id is None:
                while True:
                    candidate = f"env_{self.next_env_index:04d}"
                    self.next_env_index += 1
                    if candidate not in self.envs:
                        env_id = candidate
                        break
            env_id = str(env_id)
            if env_id in self.envs:
                raise ValueError(f"env_id already exists: {env_id}")
            state = MineDojoEnvState(
                env_id=env_id,
                task_id=task_id,
                seed=seed,
                image_height=image_height,
                image_width=image_width,
                reset_attempts=reset_attempts,
                startup_lock=self.startup_lock,
            )
            self.envs[env_id] = state

        if auto_start:
            try:
                state.start(reset=True, max_attempts=max_attempts)
            except Exception:
                # auto_start failed (Minecraft crashed, spawn failure, etc.).
                # Without rollback, `state` would stay in self.envs forever
                # and the slot would be permanently occupied — the next
                # POST /envs would then hit a spurious "env limit reached"
                # 400 once max_envs slots have been leaked this way. Close
                # whatever was partially started and remove the entry.
                try:
                    state.close()
                except Exception:
                    pass
                with self.lock:
                    self.envs.pop(env_id, None)
                raise

        payload = state.summary_payload()
        payload["created"] = True
        return payload

    def delete_env(self, env_id: str) -> Dict[str, Any]:
        if env_id == DEFAULT_ENV_ID:
            raise ValueError("default env cannot be deleted")
        with self.lock:
            state = self.get_env(env_id)
            state.close()
            del self.envs[env_id]
            return {
                "deleted": True,
                "env_id": env_id,
                "env_count": len(self.envs),
                "max_envs": self.max_envs,
            }

    def close_all(self) -> None:
        with self.lock:
            envs = list(self.envs.values())
        for state in envs:
            try:
                state.close()
            except Exception:
                pass


class MineDojoHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], handler_cls, *, manager: EnvManager) -> None:
        super().__init__(server_address, handler_cls)
        self.manager = manager

    def initiate_shutdown(self) -> None:
        try:
            self.manager.close_all()
        finally:
            self.shutdown()


class MineDojoRequestHandler(BaseHTTPRequestHandler):
    server_version = "MineDojoEnvServer/" + SERVER_VERSION

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[env_server] {self.address_string()} - " + format % args)

    @property
    def manager(self) -> EnvManager:
        return self.server.manager

    def _parse_request(self) -> Tuple[List[str], Dict[str, List[str]]]:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        if not path:
            path = "/"
        segments = [unquote(part) for part in path.split("/") if part]
        query = parse_qs(parsed.query)
        return segments, query

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc
        if payload is None:
            return {}
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _set_common_headers(self, *, status_code: int, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        self._set_common_headers(status_code=status_code)
        self.wfile.write(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2).encode("utf-8"))

    def _send_error_json(self, status_code: int, exc: Exception) -> None:
        payload = {
            "ok": False,
            "error_type": exc.__class__.__name__,
            "error": str(exc),
        }
        if status_code >= 500:
            payload["traceback"] = traceback.format_exc()
        self._send_json(status_code, payload)

    def _detail_from(self, query: Dict[str, List[str]], body: Dict[str, Any]) -> str:
        return str(body.get("detail") or _first_query_value(query, "detail", "standard"))

    def _max_attempts_from(self, query: Dict[str, List[str]], body: Dict[str, Any]) -> Optional[int]:
        raw = body.get("max_attempts")
        if raw is None:
            raw = _first_query_value(query, "max_attempts")
        return None if raw in (None, "") else int(raw)

    def _timeout_s_from(self, query: Dict[str, List[str]], body: Dict[str, Any], default: float = 45.0) -> float:
        raw = body.get("timeout_s")
        if raw is None:
            raw = body.get("timeout")
        if raw is None:
            raw = _first_query_value(query, "timeout_s")
        if raw is None:
            raw = _first_query_value(query, "timeout")
        return default if raw in (None, "") else float(raw)

    def _max_steps_limit_from(self, query: Dict[str, List[str]], body: Dict[str, Any]) -> Optional[int]:
        raw = body.get("max_steps")
        if raw is None:
            raw = _first_query_value(query, "max_steps")
        return None if raw in (None, "") else int(raw)

    def _env_from_id(self, env_id: str) -> MineDojoEnvState:
        return self.manager.get_env(env_id)

    def do_OPTIONS(self) -> None:
        self._set_common_headers(status_code=204, content_type="text/plain; charset=utf-8")

    def do_GET(self) -> None:
        try:
            segments, query = self._parse_request()

            if not segments:
                payload = {
                    "ok": True,
                    "server_version": SERVER_VERSION,
                    "message": "MineDojo env server is running",
                    "manager": self.manager.manager_payload(),
                }
                self._send_json(200, payload)
                return

            if segments == ["health"]:
                default_env = self.manager.get_default_env()
                payload = {
                    "ok": True,
                    "server_version": SERVER_VERSION,
                }
                payload.update(default_env.summary_payload())
                payload["manager"] = self.manager.manager_payload()
                self._send_json(200, payload)
                return

            if segments == ["config"]:
                include_spec = _query_bool(query, "include_spec", False)
                payload = self.manager.get_default_env().summary_payload(include_spec=include_spec)
                self._send_json(200, payload)
                return

            if segments == ["observe"]:
                detail = _first_query_value(query, "detail", "standard")
                max_attempts = _query_int(query, "max_attempts", 0) or None
                payload = self.manager.get_default_env().observe(detail=detail, max_attempts=max_attempts)
                self._send_json(200, payload)
                return

            if segments == ["action_space"]:
                payload = self.manager.get_default_env().action_space_payload()
                self._send_json(200, payload)
                return

            if segments == ["tasks"]:
                payload = _task_list_payload(
                    kind=_first_query_value(query, "kind", "all"),
                    query_text=_first_query_value(query, "q"),
                    offset=_query_int(query, "offset", 0),
                    limit=_query_int(query, "limit", 50),
                    include_guidance=_query_bool(query, "include_guidance", False),
                    include_spec=_query_bool(query, "include_spec", False),
                )
                self._send_json(200, payload)
                return

            if segments and segments[0] == "tasks" and len(segments) == 2:
                task_id = segments[1]
                _validate_task_id(task_id)
                payload = _task_metadata(
                    task_id,
                    include_guidance=True,
                    include_spec=_query_bool(query, "include_spec", False),
                )
                self._send_json(200, payload)
                return

            if segments == ["envs"]:
                include_spec = _query_bool(query, "include_spec", False)
                self._send_json(200, self.manager.manager_payload(include_spec=include_spec))
                return

            if segments and segments[0] == "envs":
                if len(segments) < 2:
                    raise ValueError("env_id is required")
                env_id = segments[1]
                state = self._env_from_id(env_id)
                include_spec = _query_bool(query, "include_spec", False)

                if len(segments) == 2:
                    self._send_json(200, state.summary_payload(include_spec=include_spec))
                    return
                if segments[2:] == ["health"]:
                    payload = state.summary_payload(include_spec=include_spec)
                    payload["ok"] = True
                    self._send_json(200, payload)
                    return
                if segments[2:] == ["config"]:
                    self._send_json(200, state.summary_payload(include_spec=include_spec))
                    return
                if segments[2:] == ["observe"]:
                    detail = _first_query_value(query, "detail", "standard")
                    max_attempts = _query_int(query, "max_attempts", 0) or None
                    self._send_json(200, state.observe(detail=detail, max_attempts=max_attempts))
                    return
                if segments[2:] == ["action_space"]:
                    self._send_json(200, state.action_space_payload())
                    return

            self._send_json(404, {"ok": False, "error": f"unknown GET endpoint: {self.path}"})
        except KeyError as exc:
            self._send_error_json(404, exc)
        except ValueError as exc:
            self._send_error_json(400, exc)
        except Exception as exc:
            self._send_error_json(500, exc)

    def do_POST(self) -> None:
        try:
            segments, query = self._parse_request()
            body = self._read_json_body()
            detail = self._detail_from(query, body)
            max_attempts = self._max_attempts_from(query, body)
            timeout_s = self._timeout_s_from(query, body)
            max_steps_limit = self._max_steps_limit_from(query, body)

            if segments == ["start"]:
                reset = bool(body.get("reset", True))
                payload = self.manager.get_default_env().start(reset=reset, max_attempts=max_attempts)
                response = self.manager.get_default_env().observe(detail=detail, max_attempts=max_attempts)
                response["started"] = True
                self._send_json(200, response)
                return

            if segments == ["reset"]:
                state = self.manager.get_default_env()
                state.start(reset=True, max_attempts=max_attempts)
                response = state.observe(detail=detail, max_attempts=max_attempts)
                response["reset"] = True
                self._send_json(200, response)
                return

            if segments == ["step"]:
                action = _normalize_action(body.get("action"))
                payload = self.manager.get_default_env().step(action, detail=detail, max_attempts=max_attempts)
                self._send_json(200, payload)
                return

            if segments == ["execute"]:
                payload = self.manager.get_default_env().execute_code(
                    str(body.get("code", "")),
                    detail=detail,
                    max_attempts=max_attempts,
                    timeout_s=timeout_s,
                    max_steps=max_steps_limit,
                    memory=body.get("memory"),
                )
                self._send_json(200, payload)
                return

            if segments == ["config"]:
                payload = self.manager.get_default_env().update_config(
                    task_id=body.get("task_id"),
                    seed=body.get("seed"),
                    image_height=body.get("image_height"),
                    image_width=body.get("image_width"),
                    reset_attempts=body.get("reset_attempts"),
                    recreate=bool(body.get("recreate", False)),
                    auto_start=bool(body.get("auto_start", False)),
                    max_attempts=max_attempts,
                )
                self._send_json(200, payload)
                return

            if segments == ["switch_task"]:
                task_id = body.get("task_id")
                if not task_id:
                    raise ValueError("task_id is required")
                payload = self.manager.get_default_env().update_config(
                    task_id=str(task_id),
                    recreate=True,
                    auto_start=bool(body.get("auto_start", True)),
                    max_attempts=max_attempts,
                )
                self._send_json(200, payload)
                return

            if segments == ["recreate"]:
                payload = self.manager.get_default_env().recreate(
                    max_attempts=max_attempts,
                    auto_reset=bool(body.get("auto_reset", True)),
                )
                self._send_json(200, payload)
                return

            if segments == ["close"]:
                payload = self.manager.get_default_env().close()
                self._send_json(200, payload)
                return

            if segments == ["shutdown"]:
                self._send_json(200, {"ok": True, "message": "server shutdown scheduled"})
                threading.Thread(target=self.server.initiate_shutdown, daemon=True).start()
                return

            if segments == ["envs"]:
                payload = self.manager.create_env(
                    env_id=body.get("env_id"),
                    task_id=_validate_task_id(str(body.get("task_id", self.manager.get_default_env().task_id))),
                    seed=int(body.get("seed", self.manager.get_default_env().seed)),
                    image_height=int(body.get("image_height", self.manager.get_default_env().image_height)),
                    image_width=int(body.get("image_width", self.manager.get_default_env().image_width)),
                    reset_attempts=int(body.get("reset_attempts", self.manager.get_default_env().reset_attempts)),
                    auto_start=bool(body.get("auto_start", False)),
                    max_attempts=max_attempts,
                )
                self._send_json(200, payload)
                return

            if segments and segments[0] == "envs":
                if len(segments) < 2:
                    raise ValueError("env_id is required")
                env_id = segments[1]
                state = self._env_from_id(env_id)

                if segments[2:] == ["start"]:
                    reset = bool(body.get("reset", True))
                    state.start(reset=reset, max_attempts=max_attempts)
                    response = state.observe(detail=detail, max_attempts=max_attempts)
                    response["started"] = True
                    self._send_json(200, response)
                    return

                if segments[2:] == ["reset"]:
                    state.start(reset=True, max_attempts=max_attempts)
                    response = state.observe(detail=detail, max_attempts=max_attempts)
                    response["reset"] = True
                    self._send_json(200, response)
                    return

                if segments[2:] == ["step"]:
                    action = _normalize_action(body.get("action"))
                    payload = state.step(action, detail=detail, max_attempts=max_attempts)
                    self._send_json(200, payload)
                    return

                if segments[2:] == ["execute"]:
                    payload = state.execute_code(
                        str(body.get("code", "")),
                        detail=detail,
                        max_attempts=max_attempts,
                        timeout_s=timeout_s,
                        max_steps=max_steps_limit,
                        memory=body.get("memory"),
                    )
                    self._send_json(200, payload)
                    return

                if segments[2:] == ["config"]:
                    payload = state.update_config(
                        task_id=body.get("task_id"),
                        seed=body.get("seed"),
                        image_height=body.get("image_height"),
                        image_width=body.get("image_width"),
                        reset_attempts=body.get("reset_attempts"),
                        recreate=bool(body.get("recreate", False)),
                        auto_start=bool(body.get("auto_start", False)),
                        max_attempts=max_attempts,
                    )
                    self._send_json(200, payload)
                    return

                if segments[2:] == ["recreate"]:
                    payload = state.recreate(
                        max_attempts=max_attempts,
                        auto_reset=bool(body.get("auto_reset", True)),
                    )
                    self._send_json(200, payload)
                    return

                if segments[2:] == ["close"]:
                    self._send_json(200, state.close())
                    return

                if segments[2:] == ["delete"]:
                    self._send_json(200, self.manager.delete_env(env_id))
                    return

                if segments[2:] == ["commands", "execute"]:
                    self._send_json(200, state.execute_cmd(str(body.get("cmd", "")), detail=detail, max_attempts=max_attempts))
                    return

                if segments[2:] == ["commands", "inventory", "set"]:
                    items = body.get("items", body.get("inventory", []))
                    if not isinstance(items, list):
                        raise ValueError("items must be a list")
                    self._send_json(200, state.set_inventory(items, detail=detail, max_attempts=max_attempts))
                    return

                if segments[2:] == ["commands", "inventory", "clear"]:
                    self._send_json(200, state.clear_inventory(detail=detail, max_attempts=max_attempts))
                    return

                if segments[2:] == ["commands", "teleport"]:
                    self._send_json(
                        200,
                        state.teleport(
                            x=float(body["x"]),
                            y=float(body["y"]),
                            z=float(body["z"]),
                            yaw=float(body.get("yaw", 0.0)),
                            pitch=float(body.get("pitch", 0.0)),
                            detail=detail,
                            max_attempts=max_attempts,
                        ),
                    )
                    return

                if segments[2:] == ["commands", "blocks", "set"]:
                    self._send_json(
                        200,
                        state.set_blocks(
                            blocks=body.get("blocks"),
                            rel_positions=body.get("rel_positions", body.get("positions")),
                            detail=detail,
                            max_attempts=max_attempts,
                        ),
                    )
                    return

                if segments[2:] == ["commands", "mobs", "spawn"]:
                    self._send_json(
                        200,
                        state.spawn_mobs(
                            mobs=body.get("mobs"),
                            rel_positions=body.get("rel_positions", body.get("positions")),
                            detail=detail,
                            max_attempts=max_attempts,
                        ),
                    )
                    return

                if segments[2:] == ["commands", "time"]:
                    self._send_json(200, state.set_time(int(body["time"]), detail=detail, max_attempts=max_attempts))
                    return

                if segments[2:] == ["commands", "weather"]:
                    self._send_json(200, state.set_weather(str(body["weather"]), detail=detail, max_attempts=max_attempts))
                    return

                if segments[2:] == ["commands", "random_teleport"]:
                    self._send_json(200, state.random_teleport(int(body["max_range"]), detail=detail, max_attempts=max_attempts))
                    return

                if segments[2:] == ["commands", "kill"]:
                    self._send_json(200, state.kill_agent(detail=detail, max_attempts=max_attempts))
                    return

            self._send_json(404, {"ok": False, "error": f"unknown POST endpoint: {self.path}"})
        except KeyError as exc:
            self._send_error_json(404, exc)
        except ValueError as exc:
            self._send_error_json(400, exc)
        except Exception as exc:
            self._send_error_json(500, exc)

    def do_DELETE(self) -> None:
        try:
            segments, _query = self._parse_request()
            if len(segments) == 2 and segments[0] == "envs":
                env_id = segments[1]
                payload = self.manager.delete_env(env_id)
                self._send_json(200, payload)
                return
            self._send_json(404, {"ok": False, "error": f"unknown DELETE endpoint: {self.path}"})
        except KeyError as exc:
            self._send_error_json(404, exc)
        except ValueError as exc:
            self._send_error_json(400, exc)
        except Exception as exc:
            self._send_error_json(500, exc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MineDojo multi-env HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10000)
    parser.add_argument("--task-id", default="harvest_1_planks_plains")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-height", type=int, default=160)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--reset-attempts", type=int, default=16)
    parser.add_argument("--max-envs", type=int, default=4)
    parser.add_argument("--lazy-start", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manager = EnvManager(
        max_envs=args.max_envs,
        default_task_id=_validate_task_id(args.task_id),
        default_seed=args.seed,
        default_image_height=args.image_height,
        default_image_width=args.image_width,
        default_reset_attempts=args.reset_attempts,
    )

    if not args.lazy_start:
        manager.get_default_env().start(reset=True, max_attempts=args.reset_attempts)

    server = MineDojoHTTPServer((args.host, args.port), MineDojoRequestHandler, manager=manager)
    print(f"[env_server] Listening on http://{args.host}:{args.port}")
    print(f"[env_server] max_envs={args.max_envs} (includes the default env)")
    print(f"[env_server] Try: curl http://127.0.0.1:{args.port}/health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[env_server] KeyboardInterrupt received, shutting down...")
    finally:
        try:
            server.server_close()
        finally:
            manager.close_all()


if __name__ == "__main__":
    main()
