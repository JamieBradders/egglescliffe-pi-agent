#!/usr/bin/env bash
# Launch Be More Agent on macOS. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
if ! curl -fsS http://localhost:11434/api/version >/dev/null 2>&1; then
  echo "Starting Ollama server..."
  (nohup ollama serve >/tmp/ollama-serve.log 2>&1 &)
  sleep 3
fi
export PATH="$PWD/mac_shims:$PATH"
source venv/bin/activate
exec python agent.py
