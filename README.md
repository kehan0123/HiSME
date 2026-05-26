# HiSME

This repository contains the HiSME experiment code for AIME, BFCL, and MineDojo.

## Layout

```text
common/   # shared config and runtime helpers
aime/     # AIME 2024 -> 2025 experiment
bfcl/     # BFCL experiment
minedojo_code/
  server/          # MineDojo HTTP environment server
  client/          # CodeAct client and LLM adapters
  skill_evolving/  # HiSME skill extraction, retrieval, and maintenance
  run/             # train/eval task lists and runners
```

The primary command is:

```bash
python -m bfcl --help
```

`python -m bfcl.experiment ...` is equivalent.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional pgvector-backed retrieval dependencies:

```bash
pip install -e '.[pgvector]'
```

## LLM Configuration

The experiment supports OpenAI-compatible and Anthropic tool-call endpoints.

```bash
export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-4o-mini
```

For Anthropic, use the same variables with a Claude model:

```bash
export ANTHROPIC_API_KEY=...
export ANTHROPIC_MODEL=claude-sonnet-4-6
```

Optional runtime overrides:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:4000/v1
export OPENAI_MAX_TOKENS=4096
export TE_RESULTS_DIR=/path/to/results
export TE_PROJECT_ROOT=/path/to/this/repo
export TE_GRADING_DIR=/path/to/grading   # optional AIME grader override
```

If `TE_RESULTS_DIR` is not set, runs write to `results/`. Downloaded BFCL data
and generated manifests are written under `data/`.

## Sanity Checks

```bash
python -m bfcl --help
python -m aime.run --help
python -m minedojo_code.run.run_evolve --help
python -c "import aime.run; import bfcl.experiment; import bfcl.manifest; import bfcl.segment_index"
```

## Run AIME

```bash
python -m aime.run --n_train 5 --n_test 5 --tag smoke
```

Full AIME setting:

```bash
python -m aime.run --n_train 30 --n_test 30 --tag aime30
```

The AIME loader uses HuggingFace datasets `AI-MO/aimo-validation-aime` for
training and `yentinglin/aime_2025` for testing.

## Official BFCL Bundle

For the official BFCL bundle path, unpack `bfcl-eval` and point the code at it:

```bash
export BFCL_OFFICIAL_UNPACK=/tmp/bfcl_pkg/unpack
python -m bfcl --mode validate-config
```

By default the experiment uses:

```text
data/manifests/bfcl_case_lists/curated_related_manifest_50_50.json
```

If the manifest does not exist, `build-manifest` creates it from BFCL tasks:

```bash
python -m bfcl \
  --mode build-manifest \
  --expected-train-size 50 \
  --expected-test-size 50
```

## Run Baseline

```bash
python -m bfcl \
  --mode baseline \
  --data-source bfcl_eval_bundle \
  --execution-backend official \
  --tag baseline_related50_50
```

For a HuggingFace-data smoke run without the official execution backend:

```bash
python -m bfcl \
  --mode baseline \
  --data-source hf_v3 \
  --execution-backend local_mock \
  --expected-train-size 5 \
  --expected-test-size 5 \
  --manifest data/manifests/bfcl_related_5_5.json \
  --tag smoke_baseline
```

## Run HiSME

```bash
python -m bfcl \
  --mode evolve \
  --data-source bfcl_eval_bundle \
  --execution-backend official \
  --epochs 1 \
  --micro-maintenance-step 1 \
  --macro-maintenance-step 10 \
  --skill-injection-mode prompt_only \
  --top-k-skills 2 \
  --tag hisme_related50_50
```

The evolve run performs online skill extraction and maintenance on the train
split, then evaluates the maintained skill store on the held-out test split.

## Run MineDojo

MineDojo requires the external MineDojo/Minecraft runtime in addition to this
package.

Start one environment server:

```bash
cd minedojo_code/server
./serve_env.sh
```

Run one client rollout:

```bash
cd minedojo_code/run
export OPENAI_API_KEY=...
export OPENAI_MODEL=claude-sonnet-4-5
./run.sh --task-id harvest_1_planks_plains --rounds 25 --api-url http://127.0.0.1:10000
```

Run the HiSME MineDojo training loop:

```bash
python -m minedojo_code.run.run_evolve_parallel_train_v2_dep \
  --category all \
  --task-set v3 \
  --epochs 1 \
  --rounds 100 \
  --wall-time 60 \
  --workers 1 \
  --keys "$OPENAI_API_KEY" \
  --api-url http://127.0.0.1:10000 \
  --experiment hisme_minedojo_train \
  --store-path minedojo_code/run/skills_store.json \
  --fresh \
  --spawn-stagger-s 0
```

Evaluate with a frozen skill store:

```bash
python -m minedojo_code.run.run_test_eval \
  --mode evolve \
  --category all \
  --rounds 50 \
  --wall-time 45 \
  --workers 1 \
  --keys "$OPENAI_API_KEY" \
  --api-url http://127.0.0.1:10000 \
  --store-path minedojo_code/run/skills_store.json \
  --experiment hisme_minedojo_eval
```

## Analyze Results

```bash
python -m bfcl \
  --mode analyze \
  --baseline-result results/bfcl_related_baseline_<tag>.json \
  --evolve-result results/bfcl_related_evolve_<tag>.json \
  --output results/bfcl_related_analysis.json
```
