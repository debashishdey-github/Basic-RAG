#!/usr/bin/env bash
# Start the RAG app. Creates the venv and installs dependencies on first run.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate

# Reinstall only when requirements.txt changes.
if ! cmp -s requirements.txt .venv/.requirements.installed 2>/dev/null; then
  echo "Installing dependencies..."
  pip install -q -r requirements.txt
  cp requirements.txt .venv/.requirements.installed
fi

[ -f .env ] || echo "Note: no .env file found (copy .env.example to .env to set ANTHROPIC_API_KEY)."

exec streamlit run app.py "$@"
