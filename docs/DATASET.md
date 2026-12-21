# Zimbabwe Speech Bench dataset (release `20261220a`)

Zimbabwe Speech Bench is a fixed, test-only evaluation collection for
**automatic speech recognition (ASR)** and **text-to-speech (TTS)** in Shona,
Zimbabwean Ndebele and English, maintained by Teleagents.

- **Hub:** [Teleagents/zimbabwe-speech-bench](https://huggingface.co/datasets/Teleagents/zimbabwe-speech-bench)
  at immutable revision `ed47fc1cfb134e050e18bec3c3d96432ee5d7871`
  (release `20261220a`).
- **S3 release prefix:**
  `s3://teleagents-research-102431378819-us-east-1/datasets/evaluations/zimbabwe-speech-bench/releases/20261220a/`
  (full package under `hub-package/`; metadata snapshot in
  `results/release-20261220a/`).
- Every row has a stable ID and every config has only a `test` split. Rows are
  for evaluation only: never train, fine-tune, pseudo-label, select
  checkpoints or tune prompts/decoding on them.

Release `20261220a` adds 40 LLM-drafted TTS challenge prompts (20 Shona, 20
Ndebele) and applies three multilingual-LLM review edits to the existing 77
sourced challenge prompts. The embedded Parquet schema remains the seven
model-neutral columns `id`, `audio`, `text`, `language`, `domain`,
`duration`, `speaker_id`; provenance and derived counts live in the
`manifest.jsonl` sidecar. The prior `20261219a` revision
(`1525fb56321bb0cc30dd301673271450138d2b5c`) and `20261206a` revision
(`643789dc5319267f5f191a72d8d18d1da46d95f4`) remain immutable and available.

## Composition

4,147 rows across 18 configs:

- 3,429 ASR human clips (12.249 h) — the exact clips frozen in release
  `20261206a`, renamed with the `asr_` prefix and retaining every clip ID,
  audio byte hash and reference.
- 600 TTS human-reference clips (2.845 h) selected from those ASR pools with
  distinct `tts-...human:...` IDs so ASR and TTS predictions never collide.
  Their embedded audio byte hashes match their ASR source rows.
- 117 text-only TTS challenge prompts (77 sourced/revised + 40 LLM-drafted),
  with `audio = null` and `duration = null`.
- 1 TTS clone reference recording (`references/matthew.wav` from
  `Teleagents/taura-tts-0.6b` revision `f1d9d9ae…` verbatim as 24 kHz mono
  float32 WAV, 5.994 s, SHA-256 `9b1a080c…`) with its Shona reference
  transcript.

### ASR configs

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

ASR selection is identical to `20261206a` (only config names gained the
`asr_` prefix). FLEURS retains its full 925-clip Shona test split; curated-150
is one private Shona speaker; WAXAL is a four-hour subset of the human-labeled
Shona test split. Ndebele education and health use approximately one hour each
from the existing Afrivoice `dev_test` pool; Ndebele Bible uses half an hour
from the held-out-book pool. SALT preserves combined studio and multispeaker
panels distinguished by `domain`; AMI and AfriSpeech retain their bounded test
panels. Capped panels use seed 42, proportional source-domain/speaker/duration
bin quotas, SHA-256 `seed:id` ordering and whole-clip fill.

### TTS configs

| Config | Role | Clips | Audio hours | Chars | Language |
| --- | --- | ---: | ---: | ---: | --- |
| `tts_sna_human_reference` | human_reference | 300 | 1.308 | 48,372 | sna |
| `tts_nde_human_reference` | human_reference | 300 | 1.537 | 57,370 | nde |
| `tts_sna_kwayedza` | sourced_challenge | 32 | 0 | 4,108 | sna |
| `tts_nde_umthunywa` | sourced_challenge | 11 | 0 | 1,698 | nde |
| `tts_sna_code_switch` | sourced_challenge | 10 | 0 | 998 | sna |
| `tts_eng_news` | supplemental_challenge | 24 | 0 | 2,747 | eng |
| `tts_sna_drafted_challenge` | drafted_challenge | 20 | 0 | 2,341 | sna |
| `tts_nde_drafted_challenge` | drafted_challenge | 20 | 0 | 2,152 | nde |
| `tts_sna_clone_reference` | reference | 1 | 0.002 | 58 | sna |

The 600 human-reference rows are stratified selections from the already-frozen
ASR human pools (Shona: FLEURS, WAXAL, curated-150; Ndebele: education, health,
Bible) with seed 42, source/speaker/duration-bin strata, SHA-256 ordering and
floor-proportional quotas then hashed fill. Natural durations are retained
(Shona mean 15.7 s, Ndebele mean 18.4 s; Shona has 40 counted speakers because
FLEURS rows carry no speaker ID; Ndebele has 7). The Shona human-reference
panel includes 23 curated-150 clips (7.7% of 300) from one private speaker;
report source-stratified breakdowns or exclude it only through a future
immutable release revision.

Challenge prompts are text only:

- `tts_sna_kwayedza` — 32 Shona prompts from Kwayedza articles on
  `heraldonline.co.zw`, covering news, narrative and numbers.
- `tts_nde_umthunywa` — 11 Zimbabwean Ndebele prompts from uMthunywa articles
  on `heraldonline.co.zw`, covering news, numbers and English names/loanwords.
- `tts_sna_code_switch` — 10 Shona–English code-switching utterances from
  Chapwanya & Hester Nel, *Lingua* 327 (2025).
- `tts_eng_news` — 24 supplemental English news/number prompts from BBC News
  and The Herald (`heraldonline.co.zw`).
- `tts_sna_drafted_challenge` — 20 Shona prompts drafted by a multilingual LLM.
- `tts_nde_drafted_challenge` — 20 Zimbabwean Ndebele prompts drafted by a
  multilingual LLM.

Per-row `source_citation` in `manifest.jsonl` documents extraction and light
normalization. Three sourced rows were edited after LLM review:
`tts-sna-kwayedza-10` (`Fomu yechishanu`), `tts-sna-kwayedza-11` (481,000
number wording) and `tts-sna-kwayedza-23` (spelled-out 2018). The 77 sourced
challenge rows are recorded as `llm_reviewed_no_native_review`; the 40 drafted
rows are `llm_drafted_no_native_review`. Independent native-speaker review has
**not** been performed; treat all challenge-panel metrics as LLM-reviewed or
LLM-drafted provisional diagnostics, never native-validated results. They are
reported separately from the human-reference panels and never averaged into a
headline.

`tts_sna_clone_reference` stores `references/matthew.wav` from
`Teleagents/taura-tts-0.6b` revision `f1d9d9ae222cb4f2d4a899b9b1d4e6e0ebc76364`
verbatim as 24 kHz mono float32 WAV (5.994 s; SHA-256
`9b1a080c6f9d516ac345f8d5bd75cede0087468b93bfc2fc40dbdea7c664b905`). All other
human audio is unchanged 16 kHz mono FLAC from the staged evaluation source.

## Schema and manifest

Each Parquet row has exactly:

| Column | Type | Notes |
| --- | --- | --- |
| `id` | string | Stable, globally unique across all configs |
| `audio` | Audio | Embedded bytes; 16 kHz mono FLAC for ASR/TTS human audio; 24 kHz mono float WAV for the clone reference; null for text-only TTS rows |
| `text` | string | Exact reference or TTS prompt text; never silently renormalized |
| `language` | string | ISO code (`sna`, `nde`, `eng`); challenge rows may carry the source's dominant language label |
| `domain` | string | Source/domain tag (e.g. `fleurs`, `waxal-human`, `education`, `news`, `numbers`, `names_loanwords`, `code_switch`, `clone_reference`) |
| `duration` | float64 nullable | Human-audio duration in seconds; null for text-only TTS rows |
| `speaker_id` | string nullable | Source speaker identifier when available; null otherwise |

`manifest.jsonl` holds the gold rows for `score.py` and complementary fields:
`id`, `config`, `text`, `language`, `domain`, `duration`, `speaker_id`,
`source_dataset`, `source_revision`, `audio_sha256`, `text_sha256`,
`char_count`, `word_count`, plus optional `source_id`, `source_url`,
`source_citation`, `review_status`. `text_sha256` is SHA-256 of the exact
UTF-8 text; `char_count` is Unicode code points; `word_count` is whitespace
tokens. `BENCHMARK.json` records source datasets, revisions, selection and
schema details; the Hub dataset card is rendered from the release package.

Release manifest pins (release `20261220a`):

- Full manifest SHA-256:
  `dd8c51976437dc4f7103f3d91fdde0f63f261e47082f56cd12d4156b4c59b92c`
  (4,147 rows).
- ASR-only subset (config in `asr_*`, original order) SHA-256:
  `4da37754b45d75c0cdbb115287eccb4d243df50af212137d25f67121af774fbb`
  (3,429 rows, 2,291,164 bytes, 12.2491842361 h).

## Sources and provenance

ASR / TTS human-reference sources: [FLEURS](https://huggingface.co/datasets/google/fleurs)
revision `70bb2e84…`; human-labeled Shona
[WAXAL](https://huggingface.co/datasets/manassehzw/sna-dataset-annotated)
revision `f91b1a79…`; private Teleagents curated Shona evaluation recordings
revision `4c72a535…`; [SALT](https://huggingface.co/datasets/Sunbird/salt)
revision `a0ffb52b…`; [AMI](https://huggingface.co/datasets/edinburghcstr/ami)
revision `46f28f25…`; regional English from
[Intron Health AfriSpeech-200](https://huggingface.co/datasets/intronhealth/afrispeech-200)
ingested through `Professor/afrispeech-200-16khz` revision `2b06673f…`;
Ndebele from `Teleagents/zimbabwe-all-speech` revision `8311f8a4…`.
Source terms are mixed; the collection is marked `other`. Hosting does not
grant new rights to redistribute or reuse source recordings or third-party
article text.

The source manifest is
`s3://teleagents-research-102431378819-us-east-1/models/asr/inzwa-w2v-trilingual/w2v-trilingual-full-20261204a/final-evaluation-20261206b/test-data/test.jsonl`
(SHA-256 `2138727c…`). Selection provenance is frozen in the release package
(`contract.py`, `selection.json`, `tts_panels.json`, `BENCHMARK.json`) and
never consults predictions or error rates.

## Evaluation

Use only for evaluation; never train, tune, select checkpoints or pseudo-label
on these rows. Store one hypothesis per stable ID (including empty hypotheses
for failed requests) and apply the same frozen recognizer, benchmark texts,
clone reference, generation/decoding settings and scoring pipeline to every
system. Generated audio, predictions, scores and latency/cost reports belong
in separate S3 evaluation prefixes, never in this dataset.

`score.py` computes corpus WER (primary) and CER (secondary) per config and
per `config/domain` after NFKC, casefold, Unicode punctuation→space and
whitespace collapse (apostrophes become separators; symbols remain). It
rejects missing/extra/duplicate IDs and reports failed requests and empty
outputs. ASR primary per-language scores are equal means of config WER:
Shona FLEURS+WAXAL; Ndebele education+health; English SALT+AMI+AfriSpeech.
Curated-150 and Ndebele Bible are supplemental. TTS primary scores are
separate human-reference configs per language; challenge configs/domains are
reported separately. No combined cross-language headline exists. Install
`jiwer==4.0.0`.

The verbatim frozen scorer and contract are also bundled in this repository at
`src/zimbabwe_speech_bench/frozen/` with pinned hashes:

- `score.py`: `8b7f8c4af4f6697caf96f6c6d24825f8369965b48ec054dae8885f855268ff4a`
- `contract.py`: `e41edf174586a4b680ae9d106a18de99a359d451c4631ff8cdf251e9810bf51e`

```bash
python score.py --gold manifest.jsonl --predictions predictions.jsonl --output scores.json
```

## Load a config

```python
from datasets import load_dataset

asr = load_dataset('Teleagents/zimbabwe-speech-bench', 'asr_sna_fleurs', split='test')
audio, reference = asr[0]['audio'], asr[0]['text']

tts = load_dataset('Teleagents/zimbabwe-speech-bench', 'tts_sna_kwayedza', split='test')
prompt = tts[0]['text']  # audio is None for text-only challenge rows
```

If the Hub repository is private, authenticate and pass the immutable Hub
commit as `revision=` for reproducible results.

## Release process and receipts

The release is built CPU-only from selected members of the existing S3
evaluation archives, verifies audio byte hashes/headers and the clone
reference hash, writes the simplified Parquet schema plus manifest sidecar,
round-trips every config, creates a new Hub commit and publishes the package
to the new S3 release prefix. `results/release-20261220a/` holds the verified
publication receipt metadata (`READY.json`, `BENCHMARK.json`, `STATUS.json`,
`upload-receipt.json`). The prior releases remain unchanged for history.

## Limits

This is a repackaging and expansion of established test collections, not a
new unseen benchmark. ASR sets appeared in prior development reports; FLEURS
is public and may overlap upstream pretraining; WAXAL may share speakers with
training; curated-150 is one speaker; Ndebele panels have limited speaker
diversity (5 speakers each for education/health, 2 for Bible). The 300+300 TTS
human-reference panels are drawn from the same pools and inherit these
limitations; they are not new recordings. Challenge panels are small, mostly
from December 2026 news or one code-switching publication, and have only LLM
editorial/drafting review, not independent native-speaker review. Neither
source-level diversity nor the panels establish population-wide performance.

`nde` is Zimbabwean Ndebele, not South African Southern Ndebele. AMI/SALT and
supplemental English news are supplementary coverage, not evidence of
Zimbabwean-accent coverage. Automatic ASR-judged intelligibility is a proxy,
not a naturalness, prosody or speaker-similarity judgment; report model
revisions, language hints, reference audio, generation/decoding settings,
runtime and cost alongside WER/CER.
