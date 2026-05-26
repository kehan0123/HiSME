"""
programmatic_tasks_test_v2.py — 30-task TEST evaluation set.

Designed to evaluate skill transfer across difficulty tiers that match what the
training set mastered. No overlap with the 25-task dep-ordered training set.

Tier breakdown:
  Tier A (2):  barehand → natural log (different biomes from train)
  Tier B (13): barehand → wood crafts (planks/stick/table/chest + 8_stick)
  Tier C (10): wood → stone (mine cobblestone, craft furnace/stone items)
  Tier D (5):  techtree barehand → wooden tools (multi-step craft chains)
"""
from __future__ import annotations

from minedojo_code.run.programmatic_tasks import HARVEST as _ALL_HARVEST, TECHTREE as _ALL_TECHTREE

_ALL_TASKS_BY_ID = {t["task_id"]: t for t in _ALL_HARVEST + _ALL_TECHTREE}

_TEST_SPEC = [
    # ── Tier A: barehand → natural log (2) ─────────────────────────────────
    ("harvest_1_log_jungle",                "TA_collect_natural"),
    ("harvest_1_log_swampland",             "TA_collect_natural"),
    # ── Tier B: barehand → wood crafts (13) ────────────────────────────────
    ("harvest_1_planks_forest",             "TB_craft_wood"),
    ("harvest_1_planks_jungle",             "TB_craft_wood"),
    ("harvest_1_planks_taiga",              "TB_craft_wood"),
    ("harvest_1_stick_forest",              "TB_craft_wood"),
    ("harvest_1_stick_jungle",              "TB_craft_wood"),
    ("harvest_1_stick_taiga",               "TB_craft_wood"),
    ("harvest_1_crafting_table_plains",     "TB_craft_wood"),
    ("harvest_1_crafting_table_forest",     "TB_craft_wood"),
    ("harvest_1_chest_plains",              "TB_craft_wood"),
    ("harvest_1_chest_forest",              "TB_craft_wood"),
    ("harvest_8_stick_plains",              "TB_craft_wood"),
    ("harvest_8_stick_jungle",              "TB_craft_wood"),
    ("harvest_8_stick_taiga",               "TB_craft_wood"),
    # ── Tier C: wood → stone (10) ──────────────────────────────────────────
    ("harvest_1_stone_plains",              "TC_mine_stone"),
    ("harvest_1_stone_jungle",              "TC_mine_stone"),
    ("harvest_1_stone_taiga",               "TC_mine_stone"),
    ("harvest_1_stone_forest",              "TC_mine_stone"),
    ("harvest_1_stone_swampland",           "TC_mine_stone"),
    ("harvest_1_furnace_plains",            "TC_mine_stone"),
    ("harvest_1_furnace_forest",            "TC_mine_stone"),
    ("harvest_1_furnace_taiga",             "TC_mine_stone"),
    ("harvest_1_furnace_jungle",            "TC_mine_stone"),
    ("harvest_1_furnace_swampland",         "TC_mine_stone"),
    # ── Tier D: techtree barehand → wooden tools (5) ──────────────────────
    ("techtree_from_barehand_to_wooden_sword",   "TD_techtree_wood"),
    ("techtree_from_barehand_to_wooden_pickaxe", "TD_techtree_wood"),
    ("techtree_from_barehand_to_wooden_axe",     "TD_techtree_wood"),
    ("techtree_from_barehand_to_wooden_hoe",     "TD_techtree_wood"),
    ("techtree_from_barehand_to_wooden_shovel",  "TD_techtree_wood"),
]

# Build with tier metadata
TEST_TASKS = []
for task_id, tier in _TEST_SPEC:
    t = _ALL_TASKS_BY_ID[task_id].copy()
    t["tier"] = tier
    TEST_TASKS.append(t)

assert len(TEST_TASKS) == 30, f"Expected 30 tasks, got {len(TEST_TASKS)}"

HARVEST = [t for t in TEST_TASKS if t["task_id"].startswith("harvest_")]
TECHTREE = [t for t in TEST_TASKS if t["task_id"].startswith("techtree_")]

CATEGORIES = {
    "all": TEST_TASKS,
    "harvest": HARVEST,
    "techtree": TECHTREE,
}
