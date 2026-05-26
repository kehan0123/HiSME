#!/usr/bin/env bash
# Launch one MineDojo CodeAct rollout.

set -euo pipefail

RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_ROOT="$(cd "$RUN_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$CODE_ROOT/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON:-python}"

load_env_file() {
  local env_file="$1"
  [[ -f "$env_file" ]] || return 0

  local saved_key="${OPENAI_API_KEY:-}"
  local saved_base="${OPENAI_API_BASE:-}"
  local saved_model="${OPENAI_MODEL:-}"

  set -a
  # shellcheck disable=SC1090
  source "$env_file"
  set +a

  [[ -n "$saved_key" ]] && export OPENAI_API_KEY="$saved_key"
  [[ -n "$saved_base" ]] && export OPENAI_API_BASE="$saved_base"
  [[ -n "$saved_model" ]] && export OPENAI_MODEL="$saved_model"
}

load_env_file "$CODE_ROOT/.env"
load_env_file "$RUN_DIR/.env"

export OPENAI_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY in the environment}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-}"
export OPENAI_MODEL="${OPENAI_MODEL:-claude-sonnet-4-5}"
export OPENAI_TEMPERATURE="${OPENAI_TEMPERATURE:-0}"
export OPENAI_TIMEOUT="${OPENAI_TIMEOUT:-240}"
export OPENAI_MAX_RETRIES="${OPENAI_MAX_RETRIES:-5}"
export OPENAI_RETRY_INITIAL_DELAY="${OPENAI_RETRY_INITIAL_DELAY:-2.0}"
export OPENAI_RETRY_MAX_DELAY="${OPENAI_RETRY_MAX_DELAY:-30.0}"
export OPENAI_PREFLIGHT="${OPENAI_PREFLIGHT:-0}"
export OPENAI_STREAM="${OPENAI_STREAM:-0}"

export MINEDOJO_API_URL="${MINEDOJO_API_URL:-http://127.0.0.1:10000}"
export MINEDOJO_API_WAIT_TIMEOUT="${MINEDOJO_API_WAIT_TIMEOUT:-420}"
export MINEDOJO_API_HTTP_TIMEOUT="${MINEDOJO_API_HTTP_TIMEOUT:-90}"

export SKILL_LOCAL_STORE_JSON="${SKILL_LOCAL_STORE_JSON:-$RUN_DIR/skills_store.json}"
export SKILL_EVOLVING_ROOT="${SKILL_EVOLVING_ROOT:-$CODE_ROOT}"
export SKILL_RETRIEVAL_TOP_K="${SKILL_RETRIEVAL_TOP_K:-5}"

export DYNAMIC_TASK="${DYNAMIC_TASK:-}"
export DYNAMIC_TASK_ID="${DYNAMIC_TASK_ID:-}"
export DYNAMIC_MAX_ROUNDS="${DYNAMIC_MAX_ROUNDS:-200}"
export DYNAMIC_MAX_STEPS_PER_ROUND="${DYNAMIC_MAX_STEPS_PER_ROUND:-0}"
export DYNAMIC_MAX_WALL_TIME_S="${DYNAMIC_MAX_WALL_TIME_S:-45}"
export DYNAMIC_STOP_ON_FAILED_ROUND="${DYNAMIC_STOP_ON_FAILED_ROUND:-0}"
export AGENT_TRACE_DIR="${AGENT_TRACE_DIR:-agent_traces}"
export DYNAMIC_LOG_DIR="${DYNAMIC_LOG_DIR:-dynamic_logs}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)      export DYNAMIC_TASK="$2"; shift 2 ;;
    --task-id)   export DYNAMIC_TASK_ID="$2"; shift 2 ;;
    --env-id)    export DYNAMIC_ENV_ID="$2"; shift 2 ;;
    --rounds)    export DYNAMIC_MAX_ROUNDS="$2"; shift 2 ;;
    --wall-time) export DYNAMIC_MAX_WALL_TIME_S="$2"; shift 2 ;;
    --api-url)   export MINEDOJO_API_URL="$2"; shift 2 ;;
    --trace-dir) export AGENT_TRACE_DIR="$2"; shift 2 ;;
    --log-dir)   export DYNAMIC_LOG_DIR="$2"; shift 2 ;;
    --model)     export OPENAI_MODEL="$2"; shift 2 ;;
    --no-skills) export DYNAMIC_NO_SKILLS=1; shift ;;
    --stream)    export OPENAI_STREAM=1; shift ;;
    -h|--help)
      sed -n '1,80p' "$0"
      exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

cd "$RUN_DIR"

echo "[run.sh] task    = $DYNAMIC_TASK"
echo "[run.sh] task_id = ${DYNAMIC_TASK_ID:-(server default)}"
echo "[run.sh] rounds  = $DYNAMIC_MAX_ROUNDS (steps/round=$DYNAMIC_MAX_STEPS_PER_ROUND, wall=$DYNAMIC_MAX_WALL_TIME_S s)"
echo "[run.sh] api     = $MINEDOJO_API_URL"
if [[ "$OPENAI_API_KEY" == sk-ant-* ]]; then vendor="anthropic"; else vendor="openai"; fi
echo "[run.sh] model   = $OPENAI_MODEL (vendor=$vendor)"
echo "[run.sh] skills  = ${DYNAMIC_NO_SKILLS:-0}"
echo

"$PYTHON_BIN" "$CODE_ROOT/client/dynamic_client.py"
