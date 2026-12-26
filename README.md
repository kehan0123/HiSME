# HiSME

[You Live More Than Once: Towards Hierarchical Skill Meta-Evolving](https://arxiv.org/abs/2605.28390)

## Install

Run from the repository root with Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Configure the model

Anthropic

```bash
export ANTHROPIC_API_KEY="<api-key>"
export ANTHROPIC_MODEL=claude-sonnet-4-6
```

Or use an OpenAI-compatible endpoint.

```bash
export OPENAI_API_TYPE=openai
export OPENAI_API_BASE="<base-url>"
export OPENAI_API_KEY="<api-key>"
export OPENAI_MODEL="<model>"
```

## BFCL-v4

[Prepare the BFCL data and evaluator](bfcl/README.md), then run training and evaluation.

```bash
python -m bfcl --mode baseline --tag run1
python -m bfcl --mode evolve --tag run1 --save-skills results/run1-skills.json
python -m bfcl --mode analyze --tag run1 \
  --baseline-result results/bfcl_run1_baseline.json \
  --evolve-result results/bfcl_run1_evolve.json
```

## MineDojo

[Start the simulator in a separate terminal](runtime/README.md), then run the client.

```bash
export MINEDOJO_API_URL=http://127.0.0.1:10000
python -m minedojo_code.run.train --category all --experiment train-1 \
  --store-path results/minedojo/train-1/skills_store.json
python -m minedojo_code.run.test --mode noskill --category all --experiment baseline-1
python -m minedojo_code.run.test --mode evolve --category all --experiment eval-1 \
  --store-path results/minedojo/train-1/skills_store.json
```
