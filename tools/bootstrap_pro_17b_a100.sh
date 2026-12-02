#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1

echo "=== [Pro-1.7B A100 Bootstrap] GPU & Memory ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
free -h || true

# 1. Hydrate HF token cleanly
if [ -f /content/chime_asr/.hf_token ]; then
  mkdir -p /root/.cache/huggingface
  mv /content/chime_asr/.hf_token /root/.cache/huggingface/token
  chmod 600 /root/.cache/huggingface/token
fi

# 2. Symlink wave8 -> wave5 deliver helper
ln -sf /content/chime_asr/train_asr_wave5_deliver.py /content/chime_asr/train_asr_wave8_deliver.py

# 3. Install dependencies in clean process before launching Python training
pip install -q --no-input qwen-asr datasets soundfile safetensors scipy

# 4. Pull vocab_map (120,384) + datasets from mlpupil/chime-models (cloud-to-cloud, ~5s)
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
print(f"[Step 0 Preflight OK] vocab_map={vm['new_vocab_size']}", flush=True)
PY

# 5. Hydrate 1,600 real-human CAiRE/ASCEND clips + 2,400 pause rows
if [ ! -f /content/chime_asr/wave14_combined_audio_manifest.jsonl ]; then
  python3 -u /content/chime_asr/gen_wave14_ascend_and_pauses.py --work-dir /content/chime_asr --skip-punct-llm
fi

echo "=== [Pro-1.7B A100] Launching Full 3-Stage Training + Official Eval ==="
exec python3 -u /content/chime_asr/train_asr_pro_17b.py \
  --work-dir /content/chime_asr \
  --lora-steps 1000 \
  --qat-steps 400 \
  --dpo-steps 80
