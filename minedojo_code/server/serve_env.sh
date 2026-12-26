#!/usr/bin/env bash
# Start a MineDojo HTTP environment server.

set -euo pipefail

SERVER_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_ROOT="$(cd "$SERVER_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$CODE_ROOT/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON:-python}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: ./serve_env.sh

Environment variables:
  ENV_SERVER_BIND_HOST      default 127.0.0.1
  ENV_SERVER_PORT           default 10000
  ENV_TASK_ID               default harvest_1_planks_plains
  ENV_SERVER_MAX_ENVS       default 3
  ENV_SERVER_LAZY_START     default 1
  PYTHON                    Python executable to use
EOF
  exit 0
fi

export ENV_TASK_ID="${ENV_TASK_ID:-harvest_1_planks_plains}"
export ENV_SERVER_BIND_HOST="${ENV_SERVER_BIND_HOST:-127.0.0.1}"
export ENV_SERVER_PORT="${ENV_SERVER_PORT:-10000}"
export ENV_IMAGE_HEIGHT="${ENV_IMAGE_HEIGHT:-160}"
export ENV_IMAGE_WIDTH="${ENV_IMAGE_WIDTH:-256}"
export ENV_SEED="${ENV_SEED:-0}"
export ENV_RESET_ATTEMPTS="${ENV_RESET_ATTEMPTS:-16}"
export ENV_SERVER_MAX_ENVS="${ENV_SERVER_MAX_ENVS:-3}"
export ENV_SERVER_LAZY_START="${ENV_SERVER_LAZY_START:-1}"
export MINEDOJO_HEADLESS="${MINEDOJO_HEADLESS:-1}"
export MINEDOJO_SPAWN_CHECK="${MINEDOJO_SPAWN_CHECK:-1}"
export MINEDOJO_SPAWN_RANDOM_TELEPORT_RANGE="${MINEDOJO_SPAWN_RANDOM_TELEPORT_RANGE:-600}"
export MINEDOJO_SPAWN_SETTLE_TICKS="${MINEDOJO_SPAWN_SETTLE_TICKS:-20}"

ARGS=(
  --host "${ENV_SERVER_BIND_HOST}"
  --port "${ENV_SERVER_PORT}"
  --task-id "${ENV_TASK_ID}"
  --seed "${ENV_SEED}"
  --image-height "${ENV_IMAGE_HEIGHT}"
  --image-width "${ENV_IMAGE_WIDTH}"
  --reset-attempts "${ENV_RESET_ATTEMPTS}"
  --max-envs "${ENV_SERVER_MAX_ENVS}"
)

if [[ "${ENV_SERVER_LAZY_START}" = "1" ]]; then
  ARGS+=(--lazy-start)
fi

exec "$PYTHON_BIN" "$SERVER_DIR/env_server.py" "${ARGS[@]}"
