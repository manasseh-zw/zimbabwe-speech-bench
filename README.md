# Zimbabwe Speech Bench

Frozen, test-only **automatic speech recognition (ASR)** evaluation for
**Shona (`sna`)**, **Zimbabwean Ndebele (`nde`)** and **English (`eng`)`,
maintained by Teleagents. This repository contains the public benchmark
contract, the reproducible ASR harness, the pinned evaluation specifications,
and run receipts/results.

- **Dataset:** [Teleagents/zimbabwe-speech-bench](https://huggingface.co/datasets/Teleagents/zimbabwe-speech-bench)
  — release `20261220a`, immutable revision
  `ed47fc1cfb134e050e18bec3c3d96432ee5d7871`.
- **Docs:** [ASR harness](docs/ASR.md)
- **Results site:** <https://zimbabwe-speech-bench.dev-manasseh.chatgpt.site/>

See [docs/ASR.md](docs/ASR.md) for the frozen ASR configs, results, methodology,
CLI usage and release pins. ASR primary scores are equal-config means of WER
within each language; curated-150 and Ndebele Bible are supplemental. The
frozen 3,429 ASR clips / 12.249 hours are carried unchanged into release
`20261220a` with `asr_*` config names.

## Repository layout

- `src/zimbabwe_speech_bench/asr/` — frozen ASR runner, audio/metrics,
  backends, development probe and CLI.
- `configs/` — pinned model identities and frozen inference settings.
- `scripts/deploy_workers.py` — reference Modal deployment for standardized
  ASR runs.
- `results/` — historical run receipts and verification metadata.
- `tests/` — contract tests (test-set isolation, scoring, resampling).

Local audio, manifests, predictions and weights are never committed (`data/`,
`runs/` are ignored).

## Quick start

```bash
uv sync
uv run pytest
uv run python -m compileall -q src
uv run zsb asr --help
```

Full test evaluation downloads the frozen release snapshot, verifies the
manifest hashes, and runs frozen inference on an A100-class GPU with the
per-model remote images shown in `scripts/deploy_workers.py`. Heavy model
libraries (NeMo, Transformers, fairseq2) belong in those separate images, not
in the local environment.

## Maintainer

Teleagents. The bench dataset, this runner and the Inzwa model family are
maintained together; external model results use the same scoring contract and
frozen rows.
