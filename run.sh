#!/usr/bin/env bash
# Run the comparison loop.
#   ./run.sh "prompt"                  both backends (default)
#   ./run.sh --local "prompt"          Groq (Llama) only
#   ./run.sh --cloud prompts.txt       Claude only
#   ./run.sh --both --judge "prompt"   both, then rank them
# Reads API keys from .env (copy .env.example to .env and fill it in).
set -euo pipefail
cd "$(dirname "$0")"

[ -f .env ] && { set -a; . ./.env; set +a; }

if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi

exec .venv/bin/python loop.py "$@"
