"""
programmatic_tasks_curated_terrain_v3.py — 30-task v3 evaluation set.

Built on the v2 28-task set (programmatic_tasks_curated_terrain.HARVEST +
TECHTREE) with 2 iron-armor tasks added so the parallel runner can split
cleanly into 3 waves of 10 (was 10+10+8 before).

Added (both pulled from V1 superset programmatic_tasks_curated.TECHTREE):
  * techtree_from_stone_to_iron_chestplate  (8 iron ingots → chestplate)
  * techtree_from_stone_to_iron_helmet      (5 iron ingots → helmet)

These extend the existing T4_stone_iron_tool tier (sword/pickaxe/axe/hoe/
shovel) into iron *armor*, which uses the same skill chain (mine iron →
smelt → craft) but with a different recipe. Same difficulty class as the
existing iron tools.

Per-tier breakdown:
  T1_collect              7  (log_plains, log_forest, log_taiga,
                              apple_forest, reeds_swampland, planks_plains,
                              stick_plains)
  T1_barehand_wood_tool   5  (barehand → wooden sword/pickaxe/axe/hoe/shovel)
  T2_wood_stone_tool      5  (wood → stone sword/pickaxe/axe/hoe/shovel)
  T4_stone_iron_tool      5  (stone → iron sword/pickaxe/axe/hoe/shovel)
  T4_stone_iron_armor     2  (stone → iron chestplate/helmet)  ← NEW
  T5_stress_terrain       6  (8x log/iron_ingot/gold_ingot/glass/brick
                              across hard biomes)
  TOTAL                  30
"""
from __future__ import annotations

# Reuse the v2 set verbatim, then append.
from minedojo_code.run.programmatic_tasks_curated_terrain import (
    HARVEST as _V2_HARVEST,
    TECHTREE as _V2_TECHTREE,
)


# Two new T4 iron-armor tasks. Pulled from V1 superset (programmatic_tasks_curated)
# and tagged with a new tier label "T4_stone_iron_armor" so analytics can
# tell them apart from the 5 iron-tool tasks already at T4.
_EXTRA_TECHTREE = [
    {
        "task_id": "techtree_from_stone_to_iron_chestplate",
        "tier": "T4_stone_iron_armor",
        "prompt": "starting from stone tools, craft and use a iron chestplate",
        "guidance": (
            "1. With a stone pickaxe, mine iron ore. // "
            "2. Smelt 8 iron ore into iron ingots in a furnace. // "
            "3. Craft an iron chestplate (8 iron ingots in U-shape on a "
            "crafting table). // "
            "4. Equip the chestplate to complete the task."
        ),
    },
    {
        "task_id": "techtree_from_stone_to_iron_helmet",
        "tier": "T4_stone_iron_armor",
        "prompt": "starting from stone tools, craft and use a iron helmet",
        "guidance": (
            "1. With a stone pickaxe, mine iron ore. // "
            "2. Smelt 5 iron ore into iron ingots in a furnace. // "
            "3. Craft an iron helmet (5 iron ingots arranged as the top "
            "row + sides on a crafting table). // "
            "4. Equip the helmet to complete the task."
        ),
    },
]


HARVEST = list(_V2_HARVEST)              # 13 tasks
TECHTREE = list(_V2_TECHTREE) + _EXTRA_TECHTREE  # 15 + 2 = 17 tasks

CATEGORIES = {
    "harvest": HARVEST,
    "techtree": TECHTREE,
    "all": HARVEST + TECHTREE,           # 30 total
}

assert len(CATEGORIES["all"]) == 30, (
    f"v3 set should have exactly 30 tasks, got {len(CATEGORIES['all'])}"
)
