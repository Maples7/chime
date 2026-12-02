#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1

echo "=== [Bootstrap] GPU & Environment ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pip install -q --no-input qwen-asr datasets soundfile safetensors scipy

echo "=== [Bootstrap] Launching run_wave14_s2_and_pro17b.py ==="
exec python3 -u /content/chime_asr/run_wave14_s2_and_pro17b.py
