#!/usr/bin/env bash
# One-command local start for roughcv: venv, install, API key, server on 127.0.0.1.
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8000}"
export ROUGHCV_DB="${ROUGHCV_DB:-$PWD/keys.sqlite3}"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q -r server/requirements.txt -e ".[client]"
if [ ! -s API_KEY.txt ]; then
  python -m server.keys create owner pro > API_KEY.txt
  chmod 600 API_KEY.txt
  echo "Created an API key in API_KEY.txt"
fi
echo "roughcv running: http://127.0.0.1:$PORT (playground), http://127.0.0.1:$PORT/docs (API)"
exec uvicorn server.app:app --host 127.0.0.1 --port "$PORT"
