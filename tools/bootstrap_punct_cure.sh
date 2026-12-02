#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1

echo "=== [Punct-Cure Bootstrap] GPU & Memory ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
free -h || true

if [ -f /content/chime_asr/.hf_token ]; then
  mkdir -p /root/.cache/huggingface
  mv /content/chime_asr/.hf_token /root/.cache/huggingface/token
  chmod 600 /root/.cache/huggingface/token
fi

ln -sf /content/chime_asr/train_asr_wave5_deliver.py /content/chime_asr/train_asr_wave8_deliver.py
pip install -q --no-input qwen-asr datasets soundfile safetensors scipy librosa

python3 - <<'PY'
import os, shutil, tarfile, json
from pathlib import Path
from huggingface_hub import hf_hub_download

os.environ["HF_HUB_DISABLE_XET"] = "1"
work = Path("/content/chime_asr")
work.mkdir(parents=True, exist_ok=True)
for repo_p, dst_name in [
    ("voice/vocab_map.json", "vocab_map.json"),
    ("voice/datasets/chime_text_datasets_v13.tar.gz", "chime_text_datasets_v13.tar.gz"),
]:
    dst = work / dst_name
    if not dst.is_file():
        src = hf_hub_download("mlpupil/chime-models", repo_p, repo_type="model")
        shutil.copy2(src, dst)
        print(f"[HF Pull] {repo_p} -> {dst}", flush=True)

with tarfile.open(work / "chime_text_datasets_v13.tar.gz", "r:gz") as tf:
    tf.extractall(work)
vm = json.loads((work / "vocab_map.json").read_text("utf-8"))
assert vm["new_vocab_size"] == 120384, f"Unexpected vocab_map size: {vm['new_vocab_size']}"
print(f"[Bootstrap Preflight OK] vocab_map={vm['new_vocab_size']}", flush=True)
PY

if [ ! -f /content/chime_asr/wave14_combined_audio_manifest.jsonl ]; then
  python3 -u /content/chime_asr/gen_wave14_ascend_and_pauses.py --work-dir /content/chime_asr --skip-punct-llm
fi

echo "=== [Punct-Cure] Launching Pro 1.7B S2.1 + Wave 16 0.6B Joint Punctuation Cure ==="
exec python3 -u /content/chime_asr/train_asr_punct_cure.py \
  --work-dir /content/chime_asr \
  --pro-steps 360 \
  --w16-steps 480
