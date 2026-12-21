# Zimbabwe Speech Bench — ASR harness

Frozen, test-only speech recognition evaluation for **Shona (`sna`)**,
**Zimbabwean Ndebele (`nde`)** and **English (`eng`)**, with a fixed scoring
contract and reproducible inference runner. The ASR rows are the exact 3,429
human clips / 12.249 hours frozen in release `20261206a`, carried unchanged
into release `20261220a` with config names prefixed `asr_` and every clip ID,
audio byte hash and reference preserved.

- **Dataset:** [Teleagents/zimbabwe-speech-bench](https://huggingface.co/datasets/Teleagents/zimbabwe-speech-bench)
  at immutable revision `ed47fc1cfb134e050e18bec3c3d96432ee5d7871`
  (release `20261220a`).
- **ASR manifest subset:** 3,429 rows filtered in original manifest order from
  the full release manifest (SHA-256
  `dd8c51976437dc4f7103f3d91fdde0f63f261e47082f56cd12d4156b4c59b92c`).
  The ASR-only manifest SHA-256 is
  `4da37754b45d75c0cdbb115287eccb4d243df50af212137d25f67121af774fbb`
  (2,291,164 bytes, 12.2491842361 h).
- **Results site:** <https://zimbabwe-speech-bench.dev-manasseh.chatgpt.site/>
- **Dataset composition:** [docs/DATASET.md](DATASET.md).

## ASR configs

| Config | Clips | Hours | Speakers | Role |
| --- | ---: | ---: | ---: | --- |
| `asr_sna_fleurs` (default) | 925 | 3.818 | n/a | benchmark |
| `asr_sna_waxal` | 778 | 3.998 | 46 | benchmark |
| `asr_sna_curated_150` | 150 | 0.248 | 1 | supplemental |
| `asr_en_salt` | 163 | 0.204 | 33 | benchmark |
| `asr_en_ami` | 642 | 0.740 | 4 | benchmark |
| `asr_en_afrispeech_regional` | 288 | 0.742 | 67 | benchmark |
| `asr_nde_education` | 165 | 1.000 | 5 | benchmark |
| `asr_nde_health` | 167 | 0.999 | 5 | benchmark |
| `asr_nde_bible` | 151 | 0.500 | 2 | supplemental |

Primary language scores are equal-config means of WER: Shona
FLEURS + WAXAL; Ndebele education + health; English equal mean of SALT + AMI +
regional AfriSpeech. Curated-150 (one private Shona speaker) and Ndebele Bible
are supplemental. Zimbabwean Ndebele is ISO `nde` (not South African Southern
Ndebele). The tables above and below match the frozen release labels; the
historical CSV/JSON in `results/asr/` uses the pre-rename config spellings
(`sna-fleurs`, etc.) for the same rows.

## Results

WER (%) on the frozen 3,429 clips; lower is better. No model was tuned on the
test split; settings were frozen on separate development audio first.

| Model | Shona | Ndebele | English |
|---|---:|---:|---:|
| Inzwa CTC (Teleagents) | **17.70** | **15.38** | 12.44 |
| Inzwa Parakeet (Teleagents) | 24.55 | 21.22 | **7.83** |
| SunflowerASR (Sunbird AI) | 18.18 | — (not evaluated) | 11.39 |
| OmniASR LLM 7B v2 (Meta, zero-shot) | 17.77 | 23.71 | 14.44 |
| Scribe v3 (ElevenLabs API) | **16.98** | 25.91 | 8.65 |
| OmniASR CTC 1B fine-tune (Teleagents) † | 18.22 | 16.42 | 9.85 |

SunflowerASR was not evaluated on the Ndebele configs (Zimbabwean Ndebele
token unverified). †Measured on an NVIDIA A10G (g5.xlarge; accuracy protocol
identical — FP32, batch 4, 30 s segmentation); all other rows on NVIDIA
A100-SXM4-80GB. The fine-tune checkpoint was frozen by broader-validation
selection before any test inference and is excluded from standardized A100
speed rankings.

Per-config WER/CER, timings and hardware scopes are in
`results/asr/benchmark-data-20261207.json` and
`results/asr/results-20261207.csv` (historical release naming), with the
fine-tune registration in `results/omni-ctc-finetune-zsb.json` and launch
provenance in `results/full-benchmark-launch.json`. Those receipts describe
the 2026-12-07 standardized run on the same clips; they remain unchanged for
provenance.

## Methodology

- **Dataset staging:** `zsb asr stage` downloads only the pinned release
  manifest and the nine `asr_*` Parquet configs, verifies the full manifest
  SHA-256 and the filtered ASR snapshot SHA-256, checks every Parquet row
  against the manifest, and reuses embedded FLAC bytes without re-encoding or
  audio sweeps.
- **Segmentation:** local models decode contiguous 30-second non-overlapping
  segments joined under the original clip ID (14 clips exceed 30 s); API
  models receive whole files. Failed/OOM segments remain explicit failures and
  score as empty hypotheses.
- **Decoding:** FP32, greedy, batch sizes in the frozen per-model config
  (`configs/full-benchmark.json`); no external language model except where a
  hosted API applies its own.
- **Scoring:** Unicode NFKC, case folding, Unicode punctuation to spaces,
  whitespace collapse (symbols retained); corpus WER/CER via Jiwer 4.0.0.
  Missing/duplicate prediction IDs fail coverage checks.
- **Language handling:** Inzwa models need no prompt. OmniASR and Scribe
  received explicit Shona/English hints where supported; Ndebele used
  automatic decoding (no confirmed Zimbabwean Ndebele code upstream).
  Sunflower used its published Shona/English tokens and was not evaluated on
  Ndebele.
- **Hardware standard:** NVIDIA A100-SXM4-80GB for local-model speed
  comparisons. Deviating runs (for example the Omni CTC fine-tune on A10G)
  are labelled wherever timings appear and excluded from standardized speed
  rankings.
- **No tuning on test:** the test rows never select checkpoints, prompts,
  decoding settings or pseudo-labels. Development probes only accept
  `dev`/`validation` manifests.

## CLI

The unified `zsb` CLI lazily imports model libraries, so `--help`, staging and
summary reporting work without PyTorch/NeMo/Transformers/fairseq2.

```bash
uv sync --group cloud
uv run pytest
uv run zsb asr --help
```

Stage the frozen ASR release:

```bash
uv run zsb asr stage --root data/release-20261220a
```

Run frozen test inference on a GPU machine with the target model environment
installed (`evaluate` resumes by stable ID and never changes frozen settings):

```bash
uv run zsb asr evaluate \
  --root data/release-20261220a \
  --output runs/asr/ctc \
  --config configs/full-benchmark.json --backend ctc
```

`--config` accepts either a multi-model config with `--backend <name>` (for
example `configs/full-benchmark.json`) or a single-model JSON config. If the
config has no fixed `batch_size`, pass `--batch-size`. Score complete
predictions:

```bash
uv run zsb asr summarize \
  --root data/release-20261220a \
  --output runs/asr/ctc
```

Development probes (dev/validation audio only — never the test split):

```bash
uv run zsb asr probe \
  --manifest path/to/dev-manifest.jsonl \
  --config configs/ctc.json \
  --output runs/my-probe
```

`scripts/deploy_workers.py` is the reference Modal deployment used for the
standardized full ASR run (A100-80GB, separate per-model images, CPU staging
and summarization, gated ElevenLabs API worker). Heavy model libraries (NeMo,
Transformers, fairseq2) belong in those separate remote images, not in the
local environment.

## Repository files

- `src/zimbabwe_speech_bench/asr/` — audio preparation/resampling, metrics,
  segmentation/overlap helpers, backends (`ctc`, `parakeet`, `sunflower`,
  `omni`), dev-panel probe, frozen runner (`benchmark.py`), API runner and CLI.
- `configs/` — pinned model identities and frozen inference settings per
  evaluated model; `full-benchmark.json` pins the multi-model A100 run.
- `scripts/deploy_workers.py` — reference Modal deployment.
- `results/asr/` — historical standardized run outputs; `results/` also holds
  the Omni CTC fine-tune registration and launch/verification receipts.
- `tests/test_contract.py` — contract tests for scoring/normalization,
  resampling, hardware validation, segmentation/resume/overlap, and release
  ASR manifest filtering/config names.

## Known limitations

- This is a repackaging of established test collections, not a new unseen
  benchmark. FLEURS is public and may overlap upstream pretraining; WAXAL may
  share speakers with training; curated-150 is one speaker; Ndebele panels
  have limited speaker diversity (5 speakers each for education/health, 2 for
  Bible).
- AMI and SALT are supplementary English domains, not evidence of Zimbabwean
  accent coverage; separate-language scores do not establish code-switching
  accuracy.
- Source terms are mixed and the collection is marked `other`; hosting does
  not grant new rights to redistribute or reuse source recordings.
