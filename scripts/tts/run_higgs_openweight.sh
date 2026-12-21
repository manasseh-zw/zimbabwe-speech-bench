#!/usr/bin/env bash
# Open-weight Higgs TTS 3 run for Zimbabwe Speech Bench release 20261220a.
#
# New run prefix / root: keeps the completed 20261220a run immutable. Reuses
# the unchanged system predictions/scores from the previous run by exact S3
# object copy and runs only the pinned open-weight Higgs TTS 3 system through
# synthesis, frozen Inzwa ASR, frozen scoring, and the combined paired analysis.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

RUN_ID="${RUN_ID:-zimbabwe-tts-bench-20261221a}"
ROOT="${ROOT:-/home/ubuntu/zimbabwe-speech-bench/tts/$RUN_ID}"
S3_BUCKET="${S3_BUCKET:-teleagents-research-102431378819-us-east-1}"
S3_PREFIX="${S3_PREFIX:-benchmarks/tts/zimbabwe-speech-bench-20261221a}"
OLD_S3_PREFIX="${OLD_S3_PREFIX:-benchmarks/tts/zimbabwe-speech-bench-20261220a}"

BASE="${BASE:-/home/ubuntu/zim-tts-base-env}"
INZWA="${INZWA:-/home/ubuntu/zim-tts-inzwa-env}"
VLLM="${VLLM:-/home/ubuntu/zim-tts-vllm-env}"
REPLICATES="${BOOTSTRAP_REPLICATES:-10000}"

export RUN_ID S3_BUCKET S3_PREFIX
export HF_HOME="${HF_HOME:-/home/ubuntu/hf-cache}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
# vLLM/FlashInfer JIT discovery needs the env's ninja and the system nvcc on PATH.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$VLLM/bin:/usr/local/cuda/bin:$PATH"
# The base image leaves CUDA_VISIBLE_DEVICES empty in non-login shells; pin the
# single A10G so the parent process can run the reference-audio codec encoder.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [ -f /home/ubuntu/.cache/huggingface/token ]; then
  export HF_TOKEN="$(cat /home/ubuntu/.cache/huggingface/token)"
fi

# Idempotent vLLM-Omni environment for the pinned open-weight Higgs checkpoint.
if ! test -x "$VLLM/bin/python"; then
  command -v uv >/dev/null || pip install -q uv
  uv venv --python 3.12 "$VLLM"
  uv pip install --python "$VLLM/bin/python" vllm==0.32.0 --torch-backend=cu130
  uv pip install --python "$VLLM/bin/python" vllm-omni==0.32.0 soundfile
fi

mkdir -p "$ROOT"

publish_base() {
  "$BASE/bin/python" -m zimbabwe_speech_bench.cli tts publish --root "$ROOT" "$@"
}

on_exit() {
  local code=$?
  if [ "$code" -ne 0 ]; then
    "$BASE/bin/python" -m zimbabwe_speech_bench.cli tts publish --root "$ROOT" --no-audio >/dev/null 2>&1 || true
  fi
  exit "$code"
}
trap on_exit EXIT

"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase started \
  --message "open-weight Higgs run; reuse unchanged 20261220a predictions"
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts hydrate --root "$ROOT"
publish_base --no-audio

# Copy byte-identical unchanged predictions/scores from the completed prior run.
"$BASE/bin/python" - "$ROOT" "$S3_BUCKET" "$OLD_S3_PREFIX" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import boto3

root = Path(sys.argv[1])
bucket = sys.argv[2]
prefix = sys.argv[3].strip('/')
s3 = boto3.client('s3', region_name='us-east-1')
unchanged = [
    'taura_tts_0_6b', 'omnivoice_base', 'africa_tts',
    'omnivoice_africa', 'mms_tts_sna', 'human',
]
copied = []
for target in unchanged:
    for relative in (f'predictions/{target}.jsonl', f'scores/{target}.json'):
        key = f'{prefix}/{relative}'
        try:
            payload = s3.get_object(Bucket=bucket, Key=key)['Body'].read()
        except Exception as exc:
            if relative.startswith('scores/'):
                continue
            raise RuntimeError(f'missing reused object s3://{bucket}/{key}: {exc}') from exc
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        copied.append({
            'relative_path': relative,
            'source_key': key,
            'sha256': hashlib.sha256(payload).hexdigest(),
            'bytes': len(payload),
        })
receipt = {
    'event': 'reuse_previous_run_artifacts',
    'source_bucket': bucket,
    'source_prefix': prefix,
    'note': (
        'Unchanged systems and the human baseline are byte-identical copies of '
        'the completed 20261220a run for the same immutable dataset release; '
        'only higgs_tts_3 is newly synthesized with pinned open weights.'
    ),
    'copied': copied,
}
(root / 'reused-from-20261220a.json').write_text(
    json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'event': 'reused_previous_artifacts', 'files': len(copied)}), flush=True)
PY

"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase full_start \
  --message "open-weight Higgs TTS 3 reference-conditioned vLLM-Omni"
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase synthesis_start \
  --extra '{"system": "higgs_tts_3"}'

echo "=== stage synthesize system=higgs_tts_3 (open weights) ==="
"$VLLM/bin/python" -m zimbabwe_speech_bench.cli tts synthesize --root "$ROOT" --system higgs_tts_3 --publish
publish_base

"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase synthesis_complete \
  --extra '{"system": "higgs_tts_3"}'

echo "=== stage asr target=higgs_tts_3 ==="
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase asr_start \
  --extra '{"target": "higgs_tts_3"}'
"$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts asr --root "$ROOT" --target higgs_tts_3 --publish
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase asr_complete \
  --extra '{"target": "higgs_tts_3"}'

echo "=== stage score target=higgs_tts_3 ==="
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase score_start \
  --extra '{"target": "higgs_tts_3"}'
"$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts score --root "$ROOT" --target higgs_tts_3 --force --publish
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase score_complete \
  --extra '{"target": "higgs_tts_3"}'

echo "=== stage analyze replicates=$REPLICATES ==="
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase analysis_start \
  --extra "{\"replicates\": $REPLICATES}"
"$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts analyze --root "$ROOT" --replicates "$REPLICATES" --force --publish
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase full_complete \
  --message "open-weight Higgs run complete; unchanged 20261220a predictions reused"
publish_base
echo "=== done root=$ROOT ==="
