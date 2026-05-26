"""
programmatic_tasks_train_v2.py — 30-task TRAIN set, mirrors test_v2 difficulty.

Pairs with `programmatic_tasks_test_v2.py`. Same 3-tier T1-T2 structure,
zero task-id overlap with test, so success transfer is genuine and not
trivial memorization.

Design principles:
  * **Same difficulty class as test_v2** — no T4/T5 / iron / diamond / armor
    tasks (the v3 curated_terrain set was too hard; agents barely learned
    skills above the wood→stone tier).
  * **Same 3-tier breakdown as test (10/10/10)**:
      - TA_collect_natural (10): barehand → natural items (no crafting)
      - TB_craft_wood     (10): barehand → wood crafts (planks/stick/etc.)
      - TC_mine_stone     (10): wood → stone (need wooden pickaxe to mine)
  * **Zero overlap with test_v2** — different (item, biome) combinations
    where possible; for stone tier we use a different *item* set since
    test took all 5 biomes for stone/furnace already.

Tier breakdown:
  TA_collect_natural (10):
    log    × 3  (plains, forest, taiga)        ← test took jungle, swampland
    apple  × 4  (forest qty=1; plains/taiga/jungle qty=8) ← qty=8 differs from
                                                            test's qty=1 in
                                                            those biomes
    reeds  × 3  (swampland qty=1; plains/forest qty=8)    ← same idea

  TB_craft_wood (10):
    planks         × 2  (plains, swampland)
    stick          × 2  (plains, swampland)
    crafting_table × 3  (jungle, taiga, swampland)
    chest          × 3  (jungle, taiga, swampland)

  TC_mine_stone (10):
    techtree wood→stone tools × 5  (sword/pickaxe/axe/hoe/shovel)
    stone-craft items         × 3  (button/pressure_plate/slab)
    cobblestone (qty=8)       × 1  (with_wooden_pickaxe — given pickaxe)
    furnace_with_crafting_table × 1
    All TC tasks need: get logs → planks/sticks → crafting_table → wooden_pickaxe → mine cobblestone → final craft.
    Same difficulty class as test's stone/furnace tasks.
"""
from __future__ import annotations

from minedojo_code.run.programmatic_tasks import HARVEST as _ALL_HARVEST, TECHTREE as _ALL_TECHTREE

_ALL_TASKS_BY_ID = {t["task_id"]: t for t in _ALL_HARVEST + _ALL_TECHTREE}

_TRAIN_SPEC = [
    # ── TA_collect_natural (10) — barehand → natural items ───────────────
    ("harvest_1_log_plains",                "TA_collect_natural"),
    ("harvest_1_log_forest",                "TA_collect_natural"),
    ("harvest_1_log_taiga",                 "TA_collect_natural"),
    ("harvest_1_apple_forest",              "TA_collect_natural"),
    ("harvest_1_reeds_swampland",           "TA_collect_natural"),
    ("harvest_8_apple_plains",              "TA_collect_natural"),
    ("harvest_8_apple_taiga",               "TA_collect_natural"),
    ("harvest_8_apple_jungle",              "TA_collect_natural"),
    ("harvest_8_reeds_plains",              "TA_collect_natural"),
    ("harvest_8_reeds_forest",              "TA_collect_natural"),
    # ── TB_craft_wood (10) — barehand → wood crafts ─────────────────────
    ("harvest_1_planks_plains",             "TB_craft_wood"),
    ("harvest_1_planks_swampland",          "TB_craft_wood"),
    ("harvest_1_stick_plains",              "TB_craft_wood"),
    ("harvest_1_stick_swampland",           "TB_craft_wood"),
    ("harvest_1_crafting_table_jungle",     "TB_craft_wood"),
    ("harvest_1_crafting_table_taiga",      "TB_craft_wood"),
    ("harvest_1_crafting_table_swampland",  "TB_craft_wood"),
    ("harvest_1_chest_jungle",              "TB_craft_wood"),
    ("harvest_1_chest_taiga",               "TB_craft_wood"),
    ("harvest_1_chest_swampland",           "TB_craft_wood"),
    # ── TC_mine_stone (10) — wood → stone ───────────────────────────────
    ("techtree_from_wood_to_stone_sword",        "TC_mine_stone"),
    ("techtree_from_wood_to_stone_pickaxe",      "TC_mine_stone"),
    ("techtree_from_wood_to_stone_axe",          "TC_mine_stone"),
    ("techtree_from_wood_to_stone_hoe",          "TC_mine_stone"),
    ("techtree_from_wood_to_stone_shovel",       "TC_mine_stone"),
    ("harvest_1_stone_button",                   "TC_mine_stone"),
    ("harvest_1_stone_pressure_plate",           "TC_mine_stone"),
    ("harvest_1_stone_slab",                     "TC_mine_stone"),
    ("harvest_1_furnace_with_crafting_table",    "TC_mine_stone"),
    ("harvest_8_cobblestone_with_wooden_pickaxe","TC_mine_stone"),
]

# Build with tier metadata
TRAIN_TASKS = []
for task_id, tier in _TRAIN_SPEC:
    if task_id not in _ALL_TASKS_BY_ID:
        raise ValueError(f"task_id {task_id} not found in programmatic_tasks")
    t = _ALL_TASKS_BY_ID[task_id].copy()
    t["tier"] = tier
    TRAIN_TASKS.append(t)

assert len(TRAIN_TASKS) == 30, f"Expected 30 tasks, got {len(TRAIN_TASKS)}"

# Verify zero overlap with test_v2 (defensive — caught at import time so a
# bad refactor of either file fails loudly).
try:
    from minedojo_code.run.programmatic_tasks_test_v2 import TEST_TASKS as _TEST_TASKS
    _train_ids = {t["task_id"] for t in TRAIN_TASKS}
    _test_ids = {t["task_id"] for t in _TEST_TASKS}
    _overlap = _train_ids & _test_ids
    assert not _overlap, f"train/test overlap: {_overlap}"
except ImportError:
    pass  # test_v2 not installed; skip the check

# Convention shared with other task files
HARVEST = [t for t in TRAIN_TASKS if t["task_id"].startswith("harvest_")]
TECHTREE = [t for t in TRAIN_TASKS if t["task_id"].startswith("techtree_")]

CATEGORIES = {
    "all": TRAIN_TASKS,
    "harvest": HARVEST,
    "techtree": TECHTREE,
}
