"""
programmatic_tasks_curated_terrain.py — Curated **28-task** evaluation set,
**no animals, no animal products** (paper §3 evolve target set, v2).

Filtered down from the 50-task v1 to focus on a clean tier ladder:
  HARVEST (13): T1_collect (×7) + T5_stress_terrain (×6, no cooked_beef)
  TECHTREE (15): T1 wooden (×5) + T2 stone (×5) + T4 iron (×5)

Removed compared to v1:
  * T3_simple_craft / T4_smelt harvest tasks (overlapped with TECHTREE
    crafting steps; reduce noise)
  * TECHTREE T6 gold / T8 diamond / T10 redstone (too hard, sparse data)
  * Anything with animal/leather/wool/string/feather/bone/etc.

Tier-ordered easy → hard for natural curriculum (§3.1.7 promote needs
≥2 reuse, so we want lots of overlapping skill demand on the easy tail).

Use via: `from minedojo_code.run.programmatic_tasks_curated_terrain import HARVEST, TECHTREE, CATEGORIES`
"""

HARVEST = [
    # ── T1_collect ── (7 tasks: woodcutting + simple gathering)
    {"task_id": "harvest_1_log_plains", "tier": "T1_collect", "prompt": "obtain log in plains", "guidance": "1. Find a tree. // 2. Cut the tree down with an axe. // 3. Collect the logs that appear."},
    {"task_id": "harvest_1_log_forest", "tier": "T1_collect", "prompt": "obtain log in forest", "guidance": "1. Find a tree. // 2. Cut the tree down with an axe. // 3. Collect the logs that appear."},
    {"task_id": "harvest_1_log_taiga", "tier": "T1_collect", "prompt": "obtain log in taiga", "guidance": "1. Find a tree. // 2. Cut the tree down with an axe. // 3. Collect the logs that appear."},
    {"task_id": "harvest_1_apple_forest", "tier": "T1_collect", "prompt": "obtain apple in forest", "guidance": "1. Find a tree. // 2. Cut it down. // 3. Collect the apples."},
    {"task_id": "harvest_1_reeds_swampland", "tier": "T1_collect", "prompt": "obtain reeds in swampland", "guidance": "1. Look for a body of water. // 2. Find a reed plant growing near the water. // 3. Break the reed plant to get the reeds."},
    {"task_id": "harvest_1_planks_plains", "tier": "T1_collect", "prompt": "find material and craft to obtain planks in plains", "guidance": "1. Find a tree. // 2. Cut it down with an axe. // 3. Collect the wood. // 4. Use the wood to create planks."},
    {"task_id": "harvest_1_stick_plains", "tier": "T1_collect", "prompt": "find material and craft to obtain stick in plains", "guidance": "1. Look for a tree. // 2. Cut the tree down with an axe. // 3. Collect some wood. // 4. Craft the wood into planks. // 5. Craft sticks from planks."},
    # ── T5_stress_terrain ── (6 tasks: harder biomes / multi-item, no animals)
    {"task_id": "harvest_8_log_jungle", "tier": "T5_stress_terrain", "prompt": "obtain 8 log in jungle", "guidance": "1. Find a tree. // 2. Cut the tree down with an axe. // 3. Collect the logs that appear."},
    {"task_id": "harvest_8_log_swampland", "tier": "T5_stress_terrain", "prompt": "obtain 8 log in swampland", "guidance": "1. Find a tree. // 2. Cut the tree down with an axe. // 3. Collect the logs that appear."},
    {"task_id": "harvest_8_iron_ingot_taiga", "tier": "T5_stress_terrain", "prompt": "find material and smelt to obtain 8 iron ingot in taiga", "guidance": "1. Find a mine. // 2. Mine iron ore using a stone pickaxe. // 3. Smelt the iron ore in a furnace to create iron ingots."},
    {"task_id": "harvest_8_gold_ingot_taiga", "tier": "T5_stress_terrain", "prompt": "find material and smelt to obtain 8 gold ingot in taiga", "guidance": "1. Find a gold ore block.  // 2. Mine the block with an iron pickaxe or higher.  // 3. Smelt the gold ore in a furnace.  // 4. Congratulations, you now have a gold ingot!"},
    {"task_id": "harvest_8_glass_jungle", "tier": "T5_stress_terrain", "prompt": "find material and smelt to obtain 8 glass in jungle", "guidance": "1. Find sand near water. // 2. Mine sand with a shovel. // 3. Smelt sand in a furnace to obtain glass."},
    {"task_id": "harvest_8_brick_jungle", "tier": "T5_stress_terrain", "prompt": "find material and smelt to obtain 8 brick in jungle", "guidance": "1. Find a clay deposit. These can be found near water sources in most biomes. // 2. Mine the clay with a shovel. // 3. Place the clay in a furnace and smelt it to get bricks."},
]  # 13 harvest tasks, no animals

TECHTREE = [
    # ── T1_barehand_wood_tool ── (5 tasks: full wooden tool set)
    {"task_id": "techtree_from_barehand_to_wooden_sword", "tier": "T1_barehand_wood_tool", "prompt": "find material and craft a wooden sword", "guidance": "1. Find a tree. // 2. Cut down the tree. // 3. Collect the wood. // 4. Craft a crafting table. // 5. Craft planks and sticks. // 6. Craft a wooden sword (2 planks + 1 stick)."},
    {"task_id": "techtree_from_barehand_to_wooden_pickaxe", "tier": "T1_barehand_wood_tool", "prompt": "find material and craft a wooden pickaxe", "guidance": "1. Find a tree. // 2. Cut down the tree with your bare hands. // 3. Craft planks. // 4. Craft a crafting table. // 5. Craft sticks. // 6. Craft a wooden pickaxe (3 planks on top, 2 sticks below)."},
    {"task_id": "techtree_from_barehand_to_wooden_axe", "tier": "T1_barehand_wood_tool", "prompt": "find material and craft a wooden axe", "guidance": "1. Cut down a tree. // 2. Craft planks. // 3. Craft sticks. // 4. Craft a wooden axe (3 planks + 2 sticks in axe pattern)."},
    {"task_id": "techtree_from_barehand_to_wooden_hoe", "tier": "T1_barehand_wood_tool", "prompt": "find material and craft a wooden hoe", "guidance": "1. Cut down a tree. // 2. Craft planks and a crafting table. // 3. Craft sticks. // 4. Craft a wooden hoe (2 planks on top, 2 sticks below)."},
    {"task_id": "techtree_from_barehand_to_wooden_shovel", "tier": "T1_barehand_wood_tool", "prompt": "find material and craft a wooden shovel", "guidance": "1. Cut down a tree. // 2. Craft planks and sticks. // 3. Craft a wooden shovel (1 plank + 2 sticks vertical)."},
    # ── T2_wood_stone_tool ── (5 tasks)
    {"task_id": "techtree_from_wood_to_stone_sword", "tier": "T2_wood_stone_tool", "prompt": "starting from wood tools, craft and use a stone sword", "guidance": "1. With a wooden pickaxe, mine cobblestone. // 2. Craft a stone sword (2 cobblestone + 1 stick)."},
    {"task_id": "techtree_from_wood_to_stone_pickaxe", "tier": "T2_wood_stone_tool", "prompt": "starting from wood tools, craft and use a stone pickaxe", "guidance": "1. With a wooden pickaxe, mine cobblestone. // 2. Craft a stone pickaxe (3 cobblestone on top, 2 sticks below)."},
    {"task_id": "techtree_from_wood_to_stone_axe", "tier": "T2_wood_stone_tool", "prompt": "starting from wood tools, craft and use a stone axe", "guidance": "1. With a wooden pickaxe, mine cobblestone. // 2. Craft a stone axe (3 cobblestone + 2 sticks in axe pattern)."},
    {"task_id": "techtree_from_wood_to_stone_hoe", "tier": "T2_wood_stone_tool", "prompt": "starting from wood tools, craft and use a stone hoe", "guidance": "1. With a wooden pickaxe, mine cobblestone. // 2. Craft a stone hoe (2 cobblestone + 2 sticks)."},
    {"task_id": "techtree_from_wood_to_stone_shovel", "tier": "T2_wood_stone_tool", "prompt": "starting from wood tools, craft and use a stone shovel", "guidance": "1. With a wooden pickaxe, mine cobblestone. // 2. Craft a stone shovel (1 cobblestone + 2 sticks vertical)."},
    # ── T4_stone_iron_tool ── (5 tasks)
    {"task_id": "techtree_from_stone_to_iron_sword", "tier": "T4_stone_iron_tool", "prompt": "starting from stone tools, craft and use a iron sword", "guidance": "1. With a stone pickaxe, mine iron ore. // 2. Smelt iron ore in a furnace to get iron ingots. // 3. Craft an iron sword (2 iron ingots + 1 stick)."},
    {"task_id": "techtree_from_stone_to_iron_pickaxe", "tier": "T4_stone_iron_tool", "prompt": "starting from stone tools, craft and use a iron pickaxe", "guidance": "1. With a stone pickaxe, mine iron ore. // 2. Smelt iron ore. // 3. Craft an iron pickaxe (3 iron ingots on top, 2 sticks below)."},
    {"task_id": "techtree_from_stone_to_iron_axe", "tier": "T4_stone_iron_tool", "prompt": "starting from stone tools, craft and use a iron axe", "guidance": "1. With a stone pickaxe, mine iron ore. // 2. Smelt iron ore. // 3. Craft an iron axe (3 iron ingots + 2 sticks in axe pattern)."},
    {"task_id": "techtree_from_stone_to_iron_hoe", "tier": "T4_stone_iron_tool", "prompt": "starting from stone tools, craft and use a iron hoe", "guidance": "1. With a stone pickaxe, mine iron ore. // 2. Smelt iron ore. // 3. Craft an iron hoe (2 iron ingots + 2 sticks)."},
    {"task_id": "techtree_from_stone_to_iron_shovel", "tier": "T4_stone_iron_tool", "prompt": "starting from stone tools, craft and use a iron shovel", "guidance": "1. With a stone pickaxe, mine iron ore. // 2. Smelt iron ore. // 3. Craft an iron shovel (1 iron ingot + 2 sticks vertical)."},
]  # 15 techtree tasks, no animals

CATEGORIES = {
    "harvest": HARVEST,
    "techtree": TECHTREE,
    # 'all' = the unified 28-task no-animal set, ordered easy → hard
    "all": HARVEST + TECHTREE,
}
