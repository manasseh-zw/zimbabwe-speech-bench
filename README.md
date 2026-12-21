# Zimbabwe Speech Bench

Frozen, test-only **automatic speech recognition (ASR)** and **text-to-speech
(TTS)** evaluation for **Shona (`sna`)**, **Zimbabwean Ndebele (`nde`)** and
**English (`eng`)**, maintained by Teleagents. This repository contains the
public benchmark contract, the reproducible ASR and TTS harnesses, the pinned
evaluation specifications, and run receipts/results.

- **Dataset:** [Teleagents/zimbabwe-speech-bench](https://huggingface.co/datasets/Teleagents/zimbabwe-speech-bench)
  — release `20261220a`, immutable revision
  `ed47fc1cfb134e050e18bec3c3d96432ee5d7871` — 4,147 rows across 18 configs
  (3,429 ASR clips / 12.249 h, 600 TTS human-reference clips / 2.845 h, 117
  text-only TTS challenge prompts, 1 TTS clone reference row). The dataset is
  test-only: never train, tune, select checkpoints or pseudo-label on it.
- **Docs:** [ASR harness](docs/ASR.md) · [TTS harness](docs/TTS.md) ·
  [Dataset composition and contract](docs/DATASET.md)
- **Results site:** <https://zimbabwe-speech-bench.dev-manasseh.chatgpt.site/>

## ASR results

Primary ASR scores are equal-config means of WER within each language (Shona:
`asr_sna_fleurs` + `asr_sna_waxal`; Ndebele: `asr_nde_education` +
`asr_nde_health`; English: equal mean of `asr_en_salt`, `asr_en_ami` and
`asr_en_afrispeech_regional`). Lower is better. `asr_sna_curated_150` and
`asr_nde_bible` are supplemental. Scores were measured on the frozen 3,429
ASR clips that were carried unchanged into release `20261220a` (renamed with
the `asr_` prefix); per-config details and historical config names are in
`results/asr/` and [docs/ASR.md](docs/ASR.md).

| Model | Shona | Ndebele | English |
|---|---:|---:|---:|
| Inzwa CTC (Teleagents) | **17.70** | **15.38** | 12.44 |
| Inzwa Parakeet (Teleagents) | 24.55 | 21.22 | **7.83** |
| SunflowerASR (Sunbird AI) | 18.18 | — (not evaluated) | 11.39 |
| OmniASR LLM 7B v2 (Meta, zero-shot) | 17.77 | 23.71 | 14.44 |
| Scribe v3 (ElevenLabs API) | **16.98** | 25.91 | 8.65 |
| OmniASR CTC 1B fine-tune (Teleagents) † | 18.22 | 16.42 | 9.85 |

SunflowerASR was not evaluated on the Ndebele configs because its Zimbabwean
Ndebele token is unverified. †Measured on an NVIDIA A10G (accuracy protocol
identical; see `results/omni-ctc-finetune-zsb.json`); all other rows on NVIDIA
A100-SXM4-80GB. No model was tuned on the test split; settings were frozen on
separate development audio first.

## TTS results

TTS rows are scored with the **same frozen Inzwa ASR**
(`Teleagents/inzwa-asr-0.6b` @ `28d2f3f9525e9854411089a5d25968560e4c681e`) for
every system and the embedded human-reference recordings. The table reports
frozen-Inzwa WER (%) as an **intelligibility diagnostic only** — not
naturalness, pronunciation, speaker similarity, accent or nativeness quality.
Human rows are the same panel evaluated by the same frozen recognizer; they
are **not a human performance ceiling**. Full CIs, CER, language-mode
breakdowns, challenge diagnostics and paired comparisons are in
[docs/TTS.md](docs/TTS.md) and `results/tts/`.

| System (run `zimbabwe-tts-bench-20261221a`) | Shona human-reference WER % | Ndebele human-reference WER % |
|---|---:|---:|
| Taura TTS 0.6B (native `sna`/`nde`) | 11.84 | 8.02 |
| Higgs TTS 3 — open weights (`bosonai/higgs-tts-3-4b`) | 12.57 | 11.67 |
| OmniVoice base | 14.47 | 25.40 |
| Africa-TTS | 15.54 | 60.30 |
| Human-reference recordings | 17.59 | 12.89 |
| OmniVoice-Africa | 23.32 | 52.53 |
| MMS-TTS Shona | 25.92 | 94.45 |

All numbers are frozen-Inzwa diagnostics, not listener ratings. Open-weight
Higgs TTS 3 has **no benchmark language selector**: every Shona, Ndebele and
English row is generated from the same shared Shona clone reference
conditioning and raw target text, and is labelled
`reference_conditioned_no_language_control` (`native_language_rows=0`). Its
scores therefore measure that fixed reference-conditioned configuration and do
not establish native Ndebele or English support. Base OmniVoice, Africa-TTS and
OmniVoice-Africa use non-native fallbacks for Ndebele; MMS uses its fixed
Shona voice for every prompt.

The 117 text-only challenge prompts are **provisional diagnostics**: 77
sourced/edited rows are `llm_reviewed_no_native_review` and 40 drafted rows are
`llm_drafted_no_native_review`. Independent native-speaker review has not been
performed; challenge scores are never averaged into the human-reference
headline and there is no combined cross-language headline. The earlier hosted
API Higgs row from the immutable `zimbabwe-tts-bench-20261220a` run is
superseded by the pinned open-weight Higgs row.

## Evaluation contract

- **Frozen rows:** one hypothesis per stable ID, including empty hypotheses for
  explicit failures. Missing, extra or duplicate IDs fail coverage checks.
- **Scoring:** the frozen `score.py` applies Unicode NFKC, casefold, Unicode
  punctuation → spaces, whitespace collapse (apostrophes become separators,
  symbols retained) and reports corpus WER/CER via `jiwer==4.0.0`. The verbatim
  scorer and contract are bundled at `src/zimbabwe_speech_bench/frozen/`
  (hashes pinned by the TTS protocol and available inside the dataset package).
- **ASR:** local models decode contiguous 30-second non-overlapping segments
  joined by original clip ID (14 clips exceed 30 s); API models receive whole
  files. FP32 and greedy decoding unless a model's frozen config states
  otherwise. Hardware standard for local speed comparisons is
  NVIDIA A100-SXM4-80GB; deviations are labelled and excluded from standardized
  speed rankings.
- **TTS:** every system gets the same 717 prompt rows, the same shared clone
  reference WAV/transcript, and the same frozen ASR/scoring pipeline. Primary
  panels are the separate Shona and Ndebele human-reference configs; challenge
  configs and domains are reported separately. Paired utterance-bootstrap CIs
  use 10,000 replicates with frozen seeds.

## Repository layout

```text
src/zimbabwe_speech_bench/
  cli.py                 unified `zsb` CLI (lazy model imports)
  asr/                   frozen ASR runner, audio/metrics, backends, dev probe
  tts/                   frozen TTS harness (hydrate → synthesize → ASR → score → analyze → publish)
  frozen/                verbatim frozen score.py and contract.py
configs/                 pinned model identities and frozen inference settings
scripts/deploy_workers.py reference Modal deployment for standardized ASR runs
scripts/tts/             SkyPilot A10G specs and orchestration scripts for TTS
docs/                    ASR, TTS and dataset documentation
licenses/                model license texts (open-weight Higgs TTS 3)
results/                 release metadata and historical/current run receipts
tests/                   contract, frozen-scorer and protocol tests
```

Local audio, manifests, predictions, generated WAVs and weights are never
committed (`data/`, `runs/` are ignored). Results belong in separate S3
evaluation prefixes, never in the dataset release package.

## Quick start

```bash
uv sync
uv run pytest
uv run python -m compileall -q src
uv run zsb --help
uv run zsb asr --help
uv run zsb tts --help
```

ASR staging and frozen evaluation (heavy model libraries are installed only in
the per-model remote images; see [docs/ASR.md](docs/ASR.md)):

```bash
uv run zsb asr stage --root data/release-20261220a
uv run zsb asr evaluate \
  --root data/release-20261220a \
  --output runs/asr/ctc \
  --config configs/full-benchmark.json --backend ctc
uv run zsb asr summarize --root data/release-20261220a --output runs/asr/ctc
```

Development probes accept **dev/validation audio only** and refuse test splits:

```bash
uv run zsb asr probe \
  --manifest path/to/dev-manifest.jsonl \
  --config configs/ctc.json \
  --output runs/my-probe
```

TTS stages are run on a single A10G via SkyPilot; see
[docs/TTS.md](docs/TTS.md) for the pinned remote environments, orchestration
and run history. Locally `uv run zsb tts plan` and `uv run zsb tts status`
are lightweight; synthesis, frozen-ASR decoding and scoring require their
model environments.

## Release pins and provenance

- Dataset release: `20261220a`, Hub revision
  `ed47fc1cfb134e050e18bec3c3d96432ee5d7871`, S3 release prefix
  `s3://teleagents-research-102431378819-us-east-1/datasets/evaluations/zimbabwe-speech-bench/releases/20261220a/`.
- Release metadata snapshot: `results/release-20261220a/` (`READY.json` SHA-256
  `16ee22fdea8936873e36e685462c6b28f6c84cf2f82a132bb145a0fe4802dc37`).
- Full manifest SHA-256:
  `dd8c51976437dc4f7103f3d91fdde0f63f261e47082f56cd12d4156b4c59b92c` (4,147
  rows). ASR-only manifest subset (config in `asr_*`, original order) SHA-256:
  `4da37754b45d75c0cdbb115287eccb4d243df50af212137d25f67121af774fbb` (3,429
  rows, 2,291,164 bytes, 12.2491842361 h).
- TTS evaluation runs: historical closed-API run
  `benchmarks/tts/zimbabwe-speech-bench-20261220a` (immutable); open-weight
  Higgs replacement run `benchmarks/tts/zimbabwe-speech-bench-20261221a`
  (reuses unchanged system predictions/scores byte-identically from `20261220a`
  by receipt). Snapshots are in `results/tts/`.
- Model licenses differ: Taura TTS, Africa-TTS, OmniVoice-Africa fork and MMS
  are CC-BY-NC-4.0; base OmniVoice is Apache-2.0; open-weight Higgs TTS 3 uses
  the Boson Higgs TTS 3 Research and Non-Commercial License
  (`licenses/higgs-tts-3-MODEL-LICENSE.txt`), which is **not** OSI open
  source. Source data terms are mixed (collection marked `other`); hosting does
  not grant new rights to redistribute or reuse source recordings or
  third-party article text.

## Maintainer

Teleagents. The benchmark dataset, harnesses and Inzwa model family are
maintained together; external model results use the same frozen rows and
scoring contract.
