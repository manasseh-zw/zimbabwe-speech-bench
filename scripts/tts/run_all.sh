#!/usr/bin/env bash
# Orchestrate smoke then full Zimbabwe Speech Bench TTS evaluation on one
# fresh on-demand A10G. Each system is synthesized and scored in the virtual
# environment that can import it. Artifacts are uploaded after each stage.
# The completed 20261220a run prefix is historical and immutable; runs default
# to the current 20261221a prefix.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

RUN_ID="${RUN_ID:-zimbabwe-tts-bench-20261221a}"
ROOT="${ROOT:-/home/ubuntu/zimbabwe-speech-bench/tts/$RUN_ID}"
BASE="${BASE:-/home/ubuntu/zim-tts-base-env}"
AFRICA="${AFRICA:-/home/ubuntu/zim-tts-africa-env}"
OMNI="${OMNI:-/home/ubuntu/zim-tts-omni-africa-env}"
MMS="${MMS:-/home/ubuntu/zim-tts-mms-env}"
INZWA="${INZWA:-/home/ubuntu/zim-tts-inzwa-env}"
VLLM="${VLLM:-/home/ubuntu/zim-tts-vllm-env}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$VLLM/bin:/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
REPLICATES="${BOOTSTRAP_REPLICATES:-10000}"
export HF_HOME="${HF_HOME:-/home/ubuntu/hf-cache}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

if [ -f /home/ubuntu/.cache/huggingface/token ]; then
  export HF_TOKEN="$(cat /home/ubuntu/.cache/huggingface/token)"
fi

mkdir -p "$ROOT"

publish() {
  "$BASE/bin/python" -m zimbabwe_speech_bench.cli tts publish --root "$ROOT" "$@"
}

# Publish failure receipts/status if any stage aborts. Never mask the exit code.
on_exit() {
  local code=$?
  if [ "$code" -ne 0 ]; then
    "$BASE/bin/python" -m zimbabwe_speech_bench.cli tts publish --root "$ROOT" --no-audio >/dev/null 2>&1 || true
  fi
  exit "$code"
}
trap on_exit EXIT

run_system() {
  local system="$1"
  local envdir="$2"
  local smoke_flag="${3:-}"
  echo "=== stage synthesize system=$system smoke=${smoke_flag:-false} ==="
  "$envdir/bin/python" -m zimbabwe_speech_bench.cli tts synthesize --root "$ROOT" --system "$system" $smoke_flag --publish
  echo "=== stage asr target=$system smoke=${smoke_flag:-false} ==="
  "$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts asr --root "$ROOT" --target "$system" $smoke_flag --publish
  echo "=== stage score target=$system smoke=${smoke_flag:-false} ==="
  "$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts score --root "$ROOT" --target "$system" $smoke_flag --publish
}

run_human() {
  local smoke_flag="${1:-}"
  echo "=== stage asr target=human smoke=${smoke_flag:-false} ==="
  "$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts asr --root "$ROOT" --target human $smoke_flag --publish
  echo "=== stage score target=human smoke=${smoke_flag:-false} ==="
  "$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts score --root "$ROOT" --target human $smoke_flag --publish
}

analyse() {
  local smoke_flag="${1:-}"
  local reps="$2"
  echo "=== stage analyze smoke=${smoke_flag:-false} replicates=$reps ==="
  "$INZWA/bin/python" -m zimbabwe_speech_bench.cli tts analyze --root "$ROOT" $smoke_flag \
    --replicates "$reps" --publish
}

"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase started --message "hydrate"
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts hydrate --root "$ROOT"
publish

echo "=== smoke stage ==="
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase smoke_start
# One system at a time, each in its own environment.
run_system taura_tts_0_6b "$BASE" --smoke
run_system omnivoice_base "$BASE" --smoke
run_system africa_tts "$AFRICA" --smoke
run_system omnivoice_africa "$OMNI" --smoke
run_system higgs_tts_3 "$VLLM" --smoke
run_system mms_tts_sna "$MMS" --smoke
run_human --smoke
analyse --smoke 200
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase smoke_complete

echo "=== full stage ==="
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase full_start
run_human
run_system taura_tts_0_6b "$BASE"
run_system omnivoice_base "$BASE"
run_system africa_tts "$AFRICA"
run_system omnivoice_africa "$OMNI"
run_system higgs_tts_3 "$VLLM"
run_system mms_tts_sna "$MMS"
analyse "" "$REPLICATES"
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts status --root "$ROOT" --phase full_complete
"$BASE/bin/python" -m zimbabwe_speech_bench.cli tts publish --root "$ROOT"
echo "=== done root=$ROOT ==="
