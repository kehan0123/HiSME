"""
Dep-ordered 25-task train_v2 subset used by the TRL/no-TRL dependency runs.

This is the exact order observed in:
  results/evolve_train_v2_with_TRL_dep.json
  results/evolve_train_v2_no_TRL_dep.json

The order puts wood prerequisites before dependent crafts, then stone/tool
tasks.  It intentionally drops the five qty=8 natural collection tasks from
programmatic_tasks_train_v2.py.
"""
from __future__ import annotations

from minedojo_code.run.programmatic_tasks_train_v2 import _ALL_TASKS_BY_ID


_DEP_SPEC = [
    ("harvest_1_log_plains", "TA_collect_natural"),
    ("harvest_1_log_forest", "TA_collect_natural"),
    ("harvest_1_log_taiga", "TA_collect_natural"),
    ("harvest_1_planks_plains", "TB_craft_wood"),
    ("harvest_1_planks_swampland", "TB_craft_wood"),
    ("harvest_1_stick_plains", "TB_craft_wood"),
    ("harvest_1_stick_swampland", "TB_craft_wood"),
    ("harvest_1_crafting_table_jungle", "TB_craft_wood"),
    ("harvest_1_crafting_table_taiga", "TB_craft_wood"),
    ("harvest_1_crafting_table_swampland", "TB_craft_wood"),
    ("harvest_1_apple_forest", "TA_collect_natural"),
    ("harvest_1_reeds_swampland", "TA_collect_natural"),
    ("harvest_1_chest_jungle", "TB_craft_wood"),
    ("harvest_1_chest_taiga", "TB_craft_wood"),
    ("harvest_1_chest_swampland", "TB_craft_wood"),
    ("techtree_from_wood_to_stone_pickaxe", "TC_mine_stone"),
    ("techtree_from_wood_to_stone_sword", "TC_mine_stone"),
    ("techtree_from_wood_to_stone_axe", "TC_mine_stone"),
    ("techtree_from_wood_to_stone_hoe", "TC_mine_stone"),
    ("techtree_from_wood_to_stone_shovel", "TC_mine_stone"),
    ("harvest_1_stone_button", "TC_mine_stone"),
    ("harvest_1_stone_pressure_plate", "TC_mine_stone"),
    ("harvest_1_stone_slab", "TC_mine_stone"),
    ("harvest_1_furnace_with_crafting_table", "TC_mine_stone"),
    ("harvest_8_cobblestone_with_wooden_pickaxe", "TC_mine_stone"),
]


TRAIN_TASKS = []
for task_id, tier in _DEP_SPEC:
    if task_id not in _ALL_TASKS_BY_ID:
        raise ValueError(f"task_id {task_id} not found in programmatic_tasks")
    task = _ALL_TASKS_BY_ID[task_id].copy()
    task["tier"] = tier
    TRAIN_TASKS.append(task)


assert len(TRAIN_TASKS) == 25, f"Expected 25 tasks, got {len(TRAIN_TASKS)}"

HARVEST = [t for t in TRAIN_TASKS if t["task_id"].startswith("harvest_")]
TECHTREE = [t for t in TRAIN_TASKS if t["task_id"].startswith("techtree_")]

CATEGORIES = {
    "all": TRAIN_TASKS,
    "harvest": HARVEST,
    "techtree": TECHTREE,
}
