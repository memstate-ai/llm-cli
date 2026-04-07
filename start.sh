#!/usr/bin/env bash
# ─── llm-cli start script ─────────────────────────────────────────────────────
# Installs the package in development mode and verifies the `llm` command works.
# Usage: bash start.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "═══════════════════════════════════════════════════════"
echo "  llm-cli — install & launch"
echo "═══════════════════════════════════════════════════════"
echo

# ── Install dependencies ────────────────────────────────────────────────────
echo "→ Installing llm-cli in development mode..."
pip install -e . --quiet

echo
echo "✓ Installation complete."
echo

# ── Smoke test ──────────────────────────────────────────────────────────────
echo "→ Running quick smoke test against local Ollama (glm-5:cloud)..."
echo
llm --preset ollama --model glm-5:cloud --no-stream --prompt "Say 'llm-cli works!' and nothing else."
echo
echo "✓ Smoke test passed!"
echo

# ── Show usage ──────────────────────────────────────────────────────────────
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Usage examples:"
echo
echo "  Single-shot:"
echo "    llm --prompt 'How long do bees live?'"
echo "    llm --preset ollama --model glm-5:cloud --prompt 'Hello'"
echo "    llm --system 'You are a pirate' --prompt 'Greet me'"
echo
echo "  Interactive shell:"
echo "    llm"
echo "    llm --preset ollama"
echo
echo "  Direct URL (no preset needed):"
echo "    llm --url http://localhost:11434 --api-type ollama --model glm-5:cloud --prompt 'Hi'"
echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "→ Launching interactive shell (Ctrl-C or /exit to quit)..."
echo
exec llm
