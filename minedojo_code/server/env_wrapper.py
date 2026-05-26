"""
MineDojo 环境封装：创建带 LiDAR 的环境，提供 obs→文本 转换。
"""

import os

import numpy as np
import minedojo


# A symmetric forward-facing LiDAR fan works better for the current LLM control
# pipeline than the previous very long-range 120-ray setup. We keep enough
# angular coverage to find trees and tables, but cut noise from far-away hits.
LIDAR_PITCH_DEGS = (-24, -12, 0, 12, 24)
LIDAR_YAW_DEGS = (-60, -45, -30, -15, 0, 15, 30, 45, 60)
LIDAR_MAX_DISTANCE = 64
NOOP_ACTION = [0, 0, 0, 12, 12, 0, 0, 0]


def _float_stat(stats, *names, default=0.0):
    """Read a scalar stat while tolerating MineDojo key/name differences."""
    for name in names:
        if name in stats:
            return float(np.asarray(stats[name]).reshape(-1)[0])
    return default


def _scalar(value, default=None):
    try:
        arr = np.asarray(value)
        return arr.reshape(-1)[0].item()
    except Exception:
        return default


def _to_serializable(value):
    """Convert MineDojo observations to JSON-serializable Python values."""
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _is_empty_name(name):
    return str(name).strip().lower() in ("", "air", "minecraft:air", "none", "null")


def _iter_wrapped_envs(env):
    current = env
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = getattr(current, "env", None)


def _configure_fast_reset_random_teleport(env, radius):
    """
    Best-effort patch for FastResetWrapper when task constructors do not expose
    `fast_reset_random_teleport_range`.
    """
    for wrapped in _iter_wrapped_envs(env):
        if wrapped.__class__.__name__ != "FastResetWrapper":
            continue
        cmds = getattr(wrapped, "_reset_cmds", None)
        if not isinstance(cmds, list):
            return False
        spread_cmd = f"/spreadplayers ~ ~ 0 {int(radius)} false @p"
        new_cmds = [cmd for cmd in cmds if not cmd.startswith("/spreadplayers ")]
        new_cmds.insert(1, spread_cmd)
        wrapped._reset_cmds = new_cmds
        return True
    return False


def make_env(task_id="harvest_1_beef_plains", image_size=(160, 256), seed=0):
    env = minedojo.make(
        task_id=task_id,
        image_size=image_size,
        seed=seed,
        fast_reset=True,
        use_lidar=True,
        lidar_rays=[
            (np.deg2rad(pitch), np.deg2rad(yaw), LIDAR_MAX_DISTANCE)
            for pitch in LIDAR_PITCH_DEGS
            for yaw in LIDAR_YAW_DEGS
        ],
    )
    _configure_fast_reset_random_teleport(env, radius=600)
    return env


def _has_liquid_name(name):
    text = str(name).strip().lower()
    return "water" in text or "lava" in text


def _is_solid_spawn_block(name):
    text = str(name).strip().lower()
    if text in ("", "air", "minecraft:air", "none", "null"):
        return False
    return not _has_liquid_name(text)


def _voxel_block(obs, y, x=1, z=1, default=""):
    try:
        return obs.get("voxels", {}).get("block_name", [])[y][x][z]
    except Exception:
        return default


def _spawn_quality(obs):
    """Return (ok, reason) for a freshly reset/teleported observation."""
    if not isinstance(obs, dict):
        return False, "missing observation"

    center = _voxel_block(obs, 1)
    below = _voxel_block(obs, 0)
    if _has_liquid_name(center):
        return False, f"body in liquid ({center})"
    if _has_liquid_name(below):
        return False, f"standing on liquid ({below})"
    if not _is_solid_spawn_block(below):
        return False, f"no solid block below ({below})"
    return True, "safe"


def _settle_spawn_if_falling(env, obs, max_ticks=20):
    """Let random-teleport spawns fall onto nearby ground before judging them."""
    for _ in range(max(0, int(max_ticks))):
        ok, reason = _spawn_quality(obs)
        if ok or "liquid" in reason:
            return obs
        try:
            obs, _reward, done, _info = env.step(NOOP_ACTION)
        except Exception:
            return obs
        if done:
            return obs
    return obs


def reset_env_safely(env, max_attempts=8, verbose=True):
    """Reset and, if needed, random-teleport until spawn is not in water/lava.

    MineDojo's deterministic programmatic resets can put several techtree tasks
    in the same underwater spawn. Keep the original reset, then use the
    built-in random teleport as a lightweight spawn-quality retry.
    """
    obs = env.reset()
    if str(os.environ.get("MINEDOJO_SPAWN_CHECK", "1")).lower() in {"0", "false", "no", "off"}:
        return obs

    attempts = max(1, int(max_attempts or 1))
    teleport_range = int(os.environ.get("MINEDOJO_SPAWN_RANDOM_TELEPORT_RANGE", "600"))
    settle_ticks = int(os.environ.get("MINEDOJO_SPAWN_SETTLE_TICKS", "20"))

    obs = _settle_spawn_if_falling(env, obs, max_ticks=settle_ticks)
    ok, reason = _spawn_quality(obs)
    if ok:
        if verbose:
            print("[env_wrapper] spawn ok after reset", flush=True)
        return obs

    if verbose:
        print(f"[env_wrapper] rejecting reset spawn: {reason}", flush=True)

    for attempt in range(2, attempts + 1):
        try:
            obs, _reward, _done, _info = env.random_teleport(teleport_range)
        except Exception as exc:
            if verbose:
                print(f"[env_wrapper] random_teleport failed on attempt {attempt}: {exc}", flush=True)
            break

        obs = _settle_spawn_if_falling(env, obs, max_ticks=settle_ticks)
        ok, reason = _spawn_quality(obs)
        if ok:
            if verbose:
                print(f"[env_wrapper] spawn ok after random_teleport attempt {attempt}", flush=True)
            return obs
        if verbose:
            print(f"[env_wrapper] rejecting random spawn attempt {attempt}: {reason}", flush=True)

    if verbose:
        print(f"[env_wrapper] using last spawn after {attempts} attempts: {reason}", flush=True)
    return obs


def obs_without_rgb(obs):
    """Return a JSON-serializable observation copy with rgb removed."""
    if not isinstance(obs, dict):
        return _to_serializable(obs)
    return {
        key: _to_serializable(value)
        for key, value in obs.items()
        if key != "rgb"
    }


def trajectory_observation(obs):
    """Return a compact trajectory snapshot focused on visible LiDAR entities."""
    if not isinstance(obs, dict):
        return _to_serializable(obs)

    result = {}

    location_stats = obs.get("location_stats", {})
    pos = location_stats.get("pos")
    if pos is not None:
        pos_arr = np.asarray(pos).reshape(-1)
        if pos_arr.size >= 3:
            result["position"] = [float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2])]

    yaw = _scalar(location_stats.get("yaw"), default=None)
    pitch = _scalar(location_stats.get("pitch"), default=None)
    orientation = {}
    if yaw is not None:
        orientation["yaw"] = float(yaw)
    if pitch is not None:
        orientation["pitch"] = float(pitch)
    if orientation:
        result["orientation"] = orientation

    lidar_entities = []
    if "rays" in obs:
        seen_entities = {}
        for name, dist, ray_yaw, ray_pitch in zip(
            obs["rays"].get("entity_name", []),
            obs["rays"].get("entity_distance", []),
            obs["rays"].get("ray_yaw", []),
            obs["rays"].get("ray_pitch", []),
        ):
            if _is_empty_name(name):
                continue
            clean_name = str(name)
            distance = float(dist)
            current = seen_entities.get(clean_name)
            if current is None or distance < current["distance"]:
                seen_entities[clean_name] = {
                    "name": clean_name,
                    "distance": distance,
                    "yaw": float(ray_yaw),
                    "pitch": float(ray_pitch),
                }
        lidar_entities = sorted(seen_entities.values(), key=lambda item: item["distance"])
    result["lidar_entities"] = lidar_entities
    return result


def _inventory_slot_lines(obs, max_items=12):
    lines = []
    inventory = obs.get("inventory", {})
    names = inventory.get("name", [])
    quantities = inventory.get("quantity", [])
    variants = inventory.get("variant", [])
    max_len = min(len(names), len(quantities))
    for idx in range(max_len):
        name = names[idx]
        qty = int(quantities[idx])
        if qty <= 0 or _is_empty_name(name):
            continue
        variant = ""
        if idx < len(variants):
            variant_value = _scalar(variants[idx], default=0)
            if variant_value not in (None, 0):
                variant = f", variant={variant_value}"
        lines.append(f"slot={idx}: {name}x{qty}{variant}")
        if len(lines) >= max_items:
            break
    return lines


def _mask_summary_lines(obs, max_items=10):
    masks = obs.get("masks", {})
    summaries = []
    if not isinstance(masks, dict):
        return summaries
    for key, value in masks.items():
        try:
            arr = np.asarray(value)
        except Exception:
            continue
        if arr.size == 0:
            continue
        flat = arr.reshape(-1)
        enabled = np.where(flat > 0)[0].tolist()
        if not enabled:
            continue
        if len(enabled) <= 10:
            summaries.append(f"{key}: enabled={enabled}")
        else:
            preview = enabled[:10]
            summaries.append(f"{key}: enabled_count={len(enabled)}, first={preview}")
        if len(summaries) >= max_items:
            break
    return summaries


def _rich_obs_lines(obs, *, life_stats, location_stats):
    rich_lines = []

    oxygen = _float_stat(life_stats, "oxygen", default=300.0)
    armor = _float_stat(life_stats, "armor", default=0.0)
    saturation = _float_stat(life_stats, "saturation", default=0.0)
    xp = _float_stat(life_stats, "xp", default=0.0)
    rich_lines.append(
        "Life stats raw: "
        f"oxygen={oxygen:.1f}, armor={armor:.1f}, saturation={saturation:.1f}, xp={xp:.1f}"
    )

    slot_lines = _inventory_slot_lines(obs)
    rich_lines.append(
        f"Inventory slots: {'; '.join(slot_lines) if slot_lines else 'none'}"
    )

    mask_lines = _mask_summary_lines(obs)
    rich_lines.append(
        f"Action masks summary: {'; '.join(mask_lines) if mask_lines else 'none'}"
    )

    extra_loc_parts = []
    for key in ("pitch", "yaw", "biome_id", "light_level", "can_see_sky"):
        if key in location_stats:
            extra_loc_parts.append(f"{key}={_scalar(location_stats.get(key), default=location_stats.get(key))}")
    if extra_loc_parts:
        rich_lines.append("Location stats raw: " + ", ".join(extra_loc_parts))

    if "rays" in obs:
        entity_hits = []
        for name, dist, yaw, pitch in zip(
            obs["rays"].get("entity_name", []),
            obs["rays"].get("entity_distance", []),
            obs["rays"].get("ray_yaw", []),
            obs["rays"].get("ray_pitch", []),
        ):
            if _is_empty_name(name):
                continue
            entity_hits.append(
                f"{name}(dist={float(dist):.2f}, yaw={float(yaw):.3f}, pitch={float(pitch):.3f})"
            )
            if len(entity_hits) >= 12:
                break
        rich_lines.append(
            f"Raw LiDAR entity hits: {', '.join(entity_hits) if entity_hits else 'none'}"
        )

        block_hits = []
        for name, dist, yaw, pitch in zip(
            obs["rays"].get("block_name", []),
            obs["rays"].get("block_distance", []),
            obs["rays"].get("ray_yaw", []),
            obs["rays"].get("ray_pitch", []),
        ):
            if _is_empty_name(name):
                continue
            block_hits.append(
                f"{name}(dist={float(dist):.2f}, yaw={float(yaw):.3f}, pitch={float(pitch):.3f})"
            )
            if len(block_hits) >= 12:
                break
        rich_lines.append(
            f"Raw LiDAR block hits: {', '.join(block_hits) if block_hits else 'none'}"
        )

    return rich_lines


def obs_to_text(obs, detail="standard"):
    """将 MineDojo obs dict 转换为 LLM 可读的文本。"""
    pos    = obs["location_stats"]["pos"]
    life_stats = obs.get("life_stats", {})
    health = _float_stat(life_stats, "life", "health", default=20.0)
    food   = _float_stat(life_stats, "food", default=20.0)

    # 背包
    inv_items = []
    for name, qty in zip(obs["inventory"]["name"], obs["inventory"]["quantity"]):
        qty = int(qty)
        if qty > 0 and not _is_empty_name(name):
            inv_items.append(f"{name}x{qty}")

    # 装备（主手、护甲、副手）
    equip_items = []
    equip_labels = ["main_hand", "feet", "legs", "body", "head", "off_hand"]
    if "equipment" in obs:
        for label, name, qty in zip(
            equip_labels,
            obs["equipment"].get("name", []),
            obs["equipment"].get("quantity", []),
        ):
            qty = int(qty)
            if qty > 0 and not _is_empty_name(name):
                equip_items.append(f"{label}:{name}x{qty}")

    # 最近一次背包变化
    delta_items = []
    if "delta_inv" in obs:
        for prefix in ("inc", "dec"):
            for reason in ("craft", "other"):
                name_key = f"{prefix}_name_by_{reason}"
                qty_key = f"{prefix}_quantity_by_{reason}"
                for name, qty in zip(
                    obs["delta_inv"].get(name_key, []),
                    obs["delta_inv"].get(qty_key, []),
                ):
                    qty = int(qty)
                    if qty > 0 and not _is_empty_name(name):
                        sign = "+" if prefix == "inc" else "-"
                        delta_items.append(f"{sign}{name}x{qty}({reason})")

    # LiDAR 实体（按距离排序，去重取最近）
    entities_in_sight = []
    if "rays" in obs:
        seen_ents = {}
        for name, dist, yaw, pitch in zip(
            obs["rays"]["entity_name"],
            obs["rays"]["entity_distance"],
            obs["rays"]["ray_yaw"],
            obs["rays"]["ray_pitch"],
        ):
            if not _is_empty_name(name):
                d = float(dist)
                if name not in seen_ents or d < seen_ents[name][0]:
                    seen_ents[name] = (d, float(yaw), float(pitch))
        for name, (d, y, p) in sorted(seen_ents.items(), key=lambda x: x[1][0]):
            entities_in_sight.append(
                f"{name}(dist={d:.1f}m, yaw={y:.2f}, pitch={p:.2f})"
            )

    # LiDAR 方块
    blocks_in_sight = []
    if "rays" in obs:
        seen_blks = {}
        for name, dist in zip(obs["rays"]["block_name"], obs["rays"]["block_distance"]):
            if not _is_empty_name(name):
                d = float(dist)
                if name not in seen_blks or d < seen_blks[name]:
                    seen_blks[name] = d
        for name, d in sorted(seen_blks.items(), key=lambda x: x[1])[:8]:
            blocks_in_sight.append(f"{name}({d:.1f}m)")

    # Voxel 方块
    if "voxels" in obs:
        voxel_names = obs["voxels"]["block_name"].flatten().tolist()
        nearby_blocks = sorted({n for n in voxel_names if not _is_empty_name(n)})
    else:
        nearby_blocks = []

    location_stats = obs.get("location_stats", {})
    yaw = _scalar(location_stats.get("yaw"), default=None)
    pitch = _scalar(location_stats.get("pitch"), default=None)
    biome_id = _scalar(location_stats.get("biome_id"), default=None)
    light = _scalar(location_stats.get("light_level"), default=None)
    can_see_sky = _scalar(location_stats.get("can_see_sky"), default=None)

    nearby_tools = []
    if "nearby_tools" in obs:
        for name, value in obs["nearby_tools"].items():
            if bool(_scalar(value, default=False)):
                nearby_tools.append(name)

    lines = [
        f"Observation detail level: {detail}",
        f"Position: x={pos[0]:.1f}, y={pos[1]:.1f}, z={pos[2]:.1f}",
        "Orientation: "
        + ", ".join(
            part for part in [
                f"yaw={float(yaw):.1f}" if yaw is not None else "",
                f"pitch={float(pitch):.1f}" if pitch is not None else "",
                f"biome_id={biome_id}" if biome_id is not None else "",
                f"light={float(light):.1f}" if light is not None else "",
                f"can_see_sky={bool(can_see_sky)}" if can_see_sky is not None else "",
            ] if part
        ),
        f"Health: {health:.0f}/20  Food: {food:.0f}/20",
        f"Equipment: {', '.join(equip_items) if equip_items else 'empty'}",
        f"Inventory: {', '.join(inv_items) if inv_items else 'empty'}",
        f"Delta inventory: {', '.join(delta_items) if delta_items else 'none'}",
        f"Nearby tools: {', '.join(nearby_tools) if nearby_tools else 'none'}",
        f"Nearby blocks (voxel): {', '.join(nearby_blocks) if nearby_blocks else 'none'}",
        f"Entities in LiDAR: {', '.join(entities_in_sight) if entities_in_sight else 'none'}",
        f"Blocks in LiDAR: {', '.join(blocks_in_sight) if blocks_in_sight else 'none'}",
    ]
    if detail == "rich":
        lines.extend(_rich_obs_lines(obs, life_stats=life_stats, location_stats=location_stats))
    return "\n".join(lines)
