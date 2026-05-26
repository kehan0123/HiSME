"""Static MineDojo knowledge lookup for the dynamic client.

Exposes three query APIs callable by the LLM in "query" rounds:

    recipe(item)    → list of recipes (craft + smelt variants) producing `item`
    info(name)      → raw item/block fields from mc_constants.json
    search(substr)  → fuzzy match across items / blocks / craftable names

The data comes entirely from minedojo.sim.mc_meta.mc and the shipped
mc_constants.json. Nothing touches the running environment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from minedojo.sim.mc_meta import mc as MC  # type: ignore
except Exception:  # pragma: no cover - fall back to raw json if mc.py unavailable
    MC = None


_MAX_SEARCH_RESULTS = 30


class _RawMCShim:
    """Minimal MC namespace built from mc_constants.json alone.

    Used when the full minedojo.sim.mc_meta.mc module cannot be imported
    (for example on machines that only have the dataset files). Exposes
    the subset of fields this module needs.
    """

    def __init__(self, raw: Dict[str, Any]):
        self.all_data = raw
        self._build_recipe_indexes()
        self._build_item_lists()

    def _build_recipe_indexes(self) -> None:
        self.CRAFTING_RECIPES_BY_OUTPUT: Dict[str, List[Dict[str, Any]]] = {}
        self.SMELTING_RECIPES_BY_OUTPUT: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.all_data.get("craftingRecipes", []):
            if not r.get("ingredients"):
                continue
            if r.get("outputItemName") in r["ingredients"]:
                continue  # circular
            self.CRAFTING_RECIPES_BY_OUTPUT.setdefault(r["outputItemName"], []).append(r)
        for r in self.all_data.get("smeltingRecipes", []):
            if not r.get("ingredients"):
                continue
            self.SMELTING_RECIPES_BY_OUTPUT.setdefault(r["outputItemName"], []).append(r)

    def _build_item_lists(self) -> None:
        items_with_crafts = [
            it["type"]
            for it in self.all_data.get("items", [])
            if it.get("type") in self.CRAFTING_RECIPES_BY_OUTPUT
            and self.CRAFTING_RECIPES_BY_OUTPUT[it["type"]]
        ]
        self.ALL_PERSONAL_CRAFTING_ITEMS = sorted([
            x for x in items_with_crafts
            if all(
                (r.get("recipeSize", 0) in (0, 1, 2, 4))
                for r in self.CRAFTING_RECIPES_BY_OUTPUT[x]
            )
        ])
        self.ALL_CRAFTING_TABLE_ITEMS = sorted([
            x for x in items_with_crafts
            if any(
                (r.get("recipeSize", 0) <= 9)
                for r in self.CRAFTING_RECIPES_BY_OUTPUT[x]
            )
        ])
        self.ALL_CRAFTING_TABLE_ONLY_ITEMS = sorted(
            [x for x in self.ALL_CRAFTING_TABLE_ITEMS if x not in self.ALL_PERSONAL_CRAFTING_ITEMS]
        )
        self.ALL_SMELTING_ITEMS = sorted([
            it["type"]
            for it in self.all_data.get("items", [])
            if it.get("type") in self.SMELTING_RECIPES_BY_OUTPUT
            and self.SMELTING_RECIPES_BY_OUTPUT[it["type"]]
        ])
        hand_nn = [
            x for x in self.ALL_PERSONAL_CRAFTING_ITEMS
            if x not in ("coal", "diamond", "emerald", "gold_ingot", "iron_ingot", "redstone", "stone")
        ]
        table_only_nn = [
            x for x in self.ALL_CRAFTING_TABLE_ONLY_ITEMS
            if x not in ("iron_ingot", "gold_ingot")
        ]
        smelt_nn = [
            x for x in self.ALL_SMELTING_ITEMS
            if x not in ("iron_nugget", "dye", "gold_nugget")
        ]
        self.ALL_CRAFT_SMELT_ITEMS = tuple(hand_nn + table_only_nn + smelt_nn)


def _try_shim() -> Optional[_RawMCShim]:
    """Locate mc_constants.json next to a minedojo install and build a shim."""
    candidates = []
    if os.environ.get("MINEDOJO_MC_CONSTANTS"):
        candidates.append(Path(os.environ["MINEDOJO_MC_CONSTANTS"]))
    candidates.append(
        Path(__file__).resolve().parents[2]
        / "vendor" / "minedojo" / "sim" / "mc_meta" / "mc_constants.json"
    )
    for p in candidates:
        try:
            if p.exists():
                return _RawMCShim(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return None


if MC is None:
    MC = _try_shim()


def _norm(name: Any) -> str:
    return str(name).strip().lower().replace(" ", "_")


def _build_craft_index_map() -> Dict[str, int]:
    result: Dict[str, int] = {}
    if MC is None:
        return result
    for idx, name in enumerate(MC.ALL_CRAFT_SMELT_ITEMS):
        result[_norm(name)] = idx
    return result


_CRAFT_INDEX: Dict[str, int] = _build_craft_index_map()


def craft_index_map() -> Dict[str, int]:
    """Expose the name→index map so dynamic_client can reuse it when the full
    minedojo package is not importable. Includes both normalized-lowercase keys
    and the original (often underscored) names."""
    if MC is None:
        return {}
    out: Dict[str, int] = {}
    for idx, name in enumerate(MC.ALL_CRAFT_SMELT_ITEMS):
        out[_norm(name)] = idx
        out[str(name)] = idx
    return out


def _table_only() -> set:
    if MC is None:
        return set()
    return set(_norm(x) for x in MC.ALL_CRAFTING_TABLE_ONLY_ITEMS)


def _personal() -> set:
    if MC is None:
        return set()
    return set(_norm(x) for x in MC.ALL_PERSONAL_CRAFTING_ITEMS)


def _all_items() -> List[str]:
    if MC is None:
        return []
    return [str(it.get("type", "")) for it in MC.all_data.get("items", []) if it.get("type")]


def _all_blocks() -> List[str]:
    if MC is None:
        return []
    return [str(bk.get("name", "")) for bk in MC.all_data.get("blocks", []) if bk.get("name")]


def _all_craftable() -> List[str]:
    if MC is None:
        return []
    return [str(n) for n in MC.ALL_CRAFT_SMELT_ITEMS]


def _find_item_entry(name: str) -> Optional[Dict[str, Any]]:
    if MC is None:
        return None
    key = _norm(name)
    for it in MC.all_data.get("items", []):
        if _norm(it.get("type", "")) == key:
            return dict(it)
    return None


def _find_block_entry(name: str) -> Optional[Dict[str, Any]]:
    if MC is None:
        return None
    key = _norm(name)
    for bk in MC.all_data.get("blocks", []):
        if _norm(bk.get("name", "")) == key:
            return dict(bk)
    return None


# --- Public APIs --------------------------------------------------------------


def recipe(item: str) -> Dict[str, Any]:
    """Return all recipes that produce `item` (craft + smelt variants).

    Output:
        {
          "item": "<normalized item name>",
          "recipes": [
             {"type": "craft"|"smelt",
              "ingredients": {"log": 1, ...},
              "output_count": int,
              "recipe_size": int,           # craft-only; 0/1/2/4 means hand-craftable
              "needs_table": bool,          # craft-only
              "needs_furnace": bool,        # smelt is always True
              "craft_index": int|None}     # index for action[6]; None if not listed
          ],
          "notes": [ ... hints, eg "planks has multiple wood-variant recipes" ]
        }
    """
    if MC is None:
        return {"item": _norm(item), "recipes": [], "notes": ["minedojo.sim.mc_meta not importable"]}

    key = _norm(item)
    craft_variants = list(MC.CRAFTING_RECIPES_BY_OUTPUT.get(key, []))
    smelt_variants = list(MC.SMELTING_RECIPES_BY_OUTPUT.get(key, []))

    table_only = _table_only()
    personal = _personal()
    craft_idx = _CRAFT_INDEX.get(key)

    out_recipes: List[Dict[str, Any]] = []
    seen_sigs: set = set()

    def _sig(r: Dict[str, Any]) -> tuple:
        # Dedupe by (type, sorted ingredients, output_count, needs_table, needs_furnace)
        ing = tuple(sorted((k, int(v)) for k, v in r["ingredients"].items()))
        return (r["type"], ing, r["output_count"], r["needs_table"], r["needs_furnace"])

    for r in craft_variants:
        ingredients = dict(r.get("ingredients", {}))
        recipe_size = int(r.get("recipeSize", 0) or 0)
        # A recipe is hand-craftable if its size fits a 2x2 grid (0/1/2/4).
        hand_craftable = recipe_size in (0, 1, 2, 4)
        # If the item has any hand-craftable variant at all we mark needs_table
        # false; otherwise require a table.
        needs_table = (key in table_only) or (not hand_craftable and key not in personal)
        entry = {
            "type": "craft",
            "ingredients": ingredients,
            "output_count": int(r.get("outputCount", 1) or 1),
            "recipe_size": recipe_size,
            "needs_table": bool(needs_table),
            "needs_furnace": False,
            "craft_index": craft_idx,
        }
        sig = _sig(entry)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            out_recipes.append(entry)

    for r in smelt_variants:
        ingredients = dict(r.get("ingredients", {}))
        out_recipes.append({
            "type": "smelt",
            "ingredients": ingredients,
            "output_count": int(r.get("out", r.get("outputCount", 1)) or 1),
            "recipe_size": None,
            "needs_table": False,
            "needs_furnace": True,
            "craft_index": craft_idx,
        })

    notes: List[str] = []
    if not out_recipes:
        notes.append(
            f"No recipe found for {key!r}. Either the item is not craft/smelt, "
            f"or the name differs. Try search({key!r})."
        )
    if len(out_recipes) > 1:
        notes.append(
            "Multiple variants exist. Pick the one whose ingredients you actually have in inventory."
        )
    if craft_idx is None and out_recipes:
        notes.append(
            f"{key!r} has a recipe but is not in ALL_CRAFT_SMELT_ITEMS (action[6] list). "
            "The env may not accept a craft action for this item."
        )

    return {"item": key, "recipes": out_recipes, "notes": notes}


def info(name: str) -> Dict[str, Any]:
    """Return raw item/block fields from mc_constants.json.

    Output:
        {
          "name": "<normalized>",
          "kind": "item" | "block" | "both" | "unknown",
          "item": {...raw item entry...} | None,
          "block": {...raw block entry...} | None,
          "notes": [...]
        }
    """
    key = _norm(name)
    item = _find_item_entry(key)
    block = _find_block_entry(key)

    kind = "unknown"
    if item and block:
        kind = "both"
    elif item:
        kind = "item"
    elif block:
        kind = "block"

    notes: List[str] = []
    if kind == "unknown":
        # Try to suggest close names.
        candidates = []
        for src, pool in (("item", _all_items()), ("block", _all_blocks())):
            for n in pool:
                if key in _norm(n):
                    candidates.append(f"{n} ({src})")
                if len(candidates) >= 8:
                    break
            if len(candidates) >= 8:
                break
        notes.append(
            f"{key!r} not found in mc_constants.json items or blocks."
        )
        if candidates:
            notes.append("Candidates (substring match): " + ", ".join(candidates))
    else:
        notes.append(
            "mc_constants.json does not record block drop items. "
            "If you break a block, verify the dropped item by diffing inventory."
        )
        # Useful hint when block-name differs from canonical inv name.
        if kind == "block" and item is None:
            # e.g., the ray block "wood" has no block entry (canonical is "log").
            pass

    return {
        "name": key,
        "kind": kind,
        "item": item,
        "block": block,
        "notes": notes,
    }


def search(substr: str) -> Dict[str, Any]:
    """Fuzzy substring search across item names, block names, and craftables.

    Output:
        {
          "query": "<normalized>",
          "items":     [...up to 30...],
          "blocks":    [...up to 30...],
          "craftable": [...up to 30...],
          "truncated": {"items": bool, "blocks": bool, "craftable": bool}
        }
    """
    key = _norm(substr)

    def _match(pool: List[str]) -> List[str]:
        if not key:
            return []
        return [n for n in pool if key in _norm(n)]

    items_all = _match(_all_items())
    blocks_all = _match(_all_blocks())
    crafts_all = _match(_all_craftable())

    def _cap(xs: List[str]):
        truncated = len(xs) > _MAX_SEARCH_RESULTS
        return xs[:_MAX_SEARCH_RESULTS], truncated

    items, items_t = _cap(sorted(set(items_all)))
    blocks, blocks_t = _cap(sorted(set(blocks_all)))
    crafts, crafts_t = _cap(sorted(set(crafts_all)))

    return {
        "query": key,
        "items": items,
        "blocks": blocks,
        "craftable": crafts,
        "truncated": {"items": items_t, "blocks": blocks_t, "craftable": crafts_t},
    }


# --- Dispatcher ---------------------------------------------------------------


_API_TABLE = {
    "recipe": ("item",),
    "info":   ("name",),
    "search": ("substr",),
}


def dispatch(api: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Route a {api, args} request to the correct function.

    Returns the API result on success, or {"error": "..."} on bad input.
    Never raises.
    """
    if not isinstance(api, str) or api not in _API_TABLE:
        return {
            "error": f"unknown api {api!r}",
            "available": list(_API_TABLE.keys()),
        }
    if not isinstance(args, dict):
        args = {}
    expected = _API_TABLE[api]
    try:
        if api == "recipe":
            val = args.get("item", args.get("name", ""))
            if not val:
                return {"error": "recipe(item) requires 'item' (or 'name') in args"}
            return recipe(str(val))
        if api == "info":
            val = args.get("name", args.get("item", args.get("block", "")))
            if not val:
                return {"error": "info(name) requires 'name' in args"}
            return info(str(val))
        if api == "search":
            val = args.get("substr", args.get("query", args.get("q", "")))
            if not val:
                return {"error": "search(substr) requires 'substr' in args"}
            return search(str(val))
    except Exception as exc:  # pragma: no cover - belt and suspenders
        return {"error": f"{api} raised: {type(exc).__name__}: {exc}"}
    return {"error": f"api {api!r} expected args {expected}"}
