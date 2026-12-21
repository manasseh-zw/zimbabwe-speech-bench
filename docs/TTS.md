# Zimbabwe Speech Bench TTS evaluation harness

Remote, CPU-orchestrated / single-GPU scoring harness for the release
`20261220a` of
[`Teleagents/zimbabwe-speech-bench`](https://huggingface.co/datasets/Teleagents/zimbabwe-speech-bench)
at immutable revision `ed47fc1cfb134e050e18bec3c3d96432ee5d7871`.

The harness generates or reuses one fixed set of TTS predictions per system,
transcribes every generated WAV and every embedded human-reference clip with
the **same frozen recognizer**, and reports WER (primary) and CER (secondary)
with paired utterance-bootstrap intervals. All artifacts stay in a run root
and are published to a run-specific S3 evaluation prefix; the immutable
dataset package and Hub revision are never modified.

## Release and protocol pins

- Benchmark package: `Teleagents/zimbabwe-speech-bench` revision
  `ed47fc1cfb134e050e18bec3c3d96432ee5d7871`, S3 release prefix
  `datasets/evaluations/zimbabwe-speech-bench/releases/20261220a/`.
- `READY.json` pin (verified before hydration): SHA-256
  `16ee22fdea8936873e36e685462c6b28f6c84cf2f82a132bb145a0fe4802dc37`.
  The seven metadata files and all 11 TTS Parquet files are individually
  SHA-256 pinned in `protocol.py` and checked again at hydration.
- Composition: 4,147 manifest rows across 18 configs.
  - 718 TTS rows = 600 human-reference prompts (300 Shona, 300 Zimbabwean
    Ndebele; 2.845 h of human audio), 117 text-only challenge prompts
    (32 `tts_sna_kwayedza`, 11 `tts_nde_umthunywa`, 10
    `tts_sna_code_switch`, 24 `tts_eng_news`, 20
    `tts_sna_drafted_challenge`, 20 `tts_nde_drafted_challenge`) and one
    shared clone reference row.
  - 717 prompt rows are synthesized per system; the clone reference row is
    shared and never synthesized.
  - 3,429 ASR rows complete the release and are not scored here.
- Clone reference: `Teleagents/taura-tts-0.6b` `references/matthew.wav` at
  revision `f1d9d9ae222cb4f2d4a899b9b1d4e6e0ebc76364`, SHA-256
  `9b1a080c6f9d516ac345f8d5bd75cede0087468b93bfc2fc40dbdea7c664b905`
  (24 kHz mono float32 WAV, 143,866 frames, 5.994 s). The transcript
  (`Panguva iyoyo, Herodhi, mutongi weruwa, akanzwa nezvaJesu,`) is the
  dataset row transcript.
- Frozen recognizer: `Teleagents/inzwa-asr-0.6b` at
  `28d2f3f9525e9854411089a5d25968560e4c681e`. Model parameters are cast to
  FP32 (`model.float().cuda().eval()`), greedy CTC decoding
  (`argmax(-1)`), explicit resampling of source-rate audio to 16 kHz, and
  the benchmark's normalization: Unicode NFKC, casefold, Unicode
  punctuation to spaces, collapse whitespace, symbols retained.
- Scoring: the frozen `src/zimbabwe_speech_bench/frozen/score.py` (verbatim
  bundled copy; also shipped inside the dataset package) is loaded by path and
  applied to the filtered TTS gold rows. `ZIM_BENCH_SCORING_DIR` can override
  the resolved scorer directory. Coverage is exact: missing, extra or duplicate IDs fail;
  failed syntheses remain as empty hypotheses (all deletions).
- Seeds: per-row `int(sha256("42:" + id)[:8], "big") & ((1 << 63) - 1)`;
  MMS per-chunk seed `derive_seed(f"{row_id}:chunk:{chunk_index}")`;
  bootstrap seed `SHA-256("42:bootstrap:<config>")` first 8 bytes.
  Resampling is at the utterance level with 10,000 replicates; paired
  systems share the same resample indices per panel. Intervals are
  descriptive 95% percentile intervals.
- Reported panels:
  - Human-reference Shona and Ndebele: 300 clips each, paired comparisons
    against the `human` ASR baseline and Taura TTS 0.6B.
  - Challenge panels: reported separately per config and domain, never
    averaged into the human-reference headline.
  - Clone reference: single-row conditioning check, reported separately.
  - There is intentional **no** combined cross-language headline.

## Challenge-panel review status

The 77 sourced challenge rows are recorded as
`llm_reviewed_no_native_review` (three Shona edits applied) and the 40 new
LLM-drafted rows as `llm_drafted_no_native_review`. No independent
native-speaker review has been performed. Challenge-panel metrics
are therefore **LLM-reviewed/LLM-drafted diagnostics, not native-validated
benchmark results**, and must be labelled this way in reports.

## Systems, pins, licenses and language coverage

All systems use the same frozen clone reference, the same 717 prompt texts and
the same frozen scoring pipeline. Generation settings are model-specific and
recorded in each synthesis row and experiment configuration.

| System ID | Model / package pins | License | Trained language hints | Unsupported nde behaviour |
| --- | --- | --- | --- | --- |
| `taura_tts_0_6b` | `Teleagents/taura-tts-0.6b` @ `f1d9d9ae…`; OmniVoice code @ `08be0b4c…` | CC-BY-NC-4.0 | `sna`, `nde`, `eng` (Zimbabwean Ndebele registration added) | Native `nde` supported |
| `omnivoice_base` | `k2-fsa/OmniVoice` @ `c5fdb5cc…`; code @ `08be0b4c…` | Apache-2.0 | `sna`, `eng` | `language=None` auto mode; raw text; non-native fallback |
| `africa_tts` | `AfriSpeech/africa-tts` @ `794824d5…`; `africa-tts[torch]>=0.4.1,<0.5` (0.4.1); pocket-tts 4.0.1 | CC-BY-NC-4.0 | `sna`, `eng` | `africa_tts.frontend.to_ipa(text, "sna")`, `generate(lang="sna", ipa=True)`; non-native Shona-G2P fallback |
| `omnivoice_africa` | `AfriSpeech/omnivoice-africa` @ `a455ff46…`; fork `AfriSpeech/OmniVoice` @ `944e12b9…`; `africa-g2p[english]` | CC-BY-NC-4.0 | `sna`, `eng` | `language=None` with `use_ipa=False`, target text pre-converted by fork `_convert_text_to_ipa(text, "Shona")`, Shona-IPA clone prompt; non-native fallback |
| `higgs_tts_3` | Open weights `bosonai/higgs-tts-3-4b` @ `239f63fb7b02b1aa085f98d9efae5e35cc5523e8`; `vllm==0.32.0`, `vllm-omni==0.32.0` | Boson Higgs TTS 3 Research and Non-Commercial License (see `licenses/higgs-tts-3-MODEL-LICENSE.txt`); not OSI open source | No explicit language selector or per-language training claim; every row is reference-conditioned with the shared Shona clone reference + transcript and raw target text | No language argument is sent; `language_mode=reference_conditioned_no_language_control` on every prompt, including Shona, Ndebele and English; this is not evidence of native language support |
| `mms_tts_sna` | `facebook/mms-tts-sna` @ `129b8ba6…`; `transformers==4.57.1` VITS | CC-BY-NC-4.0 | `sna` only, fixed single speaker, no language input | Raw text through the same fixed Shona voice; labelled non-native cross-lingual control |

OmniVoice, Taura, Africa-TTS, OmniVoice-Africa and MMS are loaded in FP32 on
one A10G. Open-weight Higgs TTS 3 runs in BF16 through vLLM-Omni's two-stage
talker/code2wav deployment. Shared generation defaults for
OmniVoice/Taura/fork: `num_step=32`, `guidance_scale=2.0`, `t_shift=0.1`,
`layer_penalty_factor=5.0`, `position_temperature=5.0`, `class_temperature=0.0`,
`denoise=True`, `preprocess_prompt=True`, `postprocess_output=True`,
`audio_chunk_threshold=30.0`, `audio_chunk_duration=15.0`, 24 kHz sampling,
`load_asr=False`; Taura/base speed 1.0, OmniVoice-Africa speed 0.85. Taura
registers `ndebele`/`zimbabwean ndebele` → `nde` because its older snapshot
predates the repository helper. Africa-TTS patches
`pocket_tts.models.tts_model.audio_read` to
`pocket_tts.data.audio._audio_read_with_soundfile` so the float32 clone WAV is
accepted. MMS is fixed-voice VITS, uses `noise_scale=0.667`,
`noise_scale_duration=0.8`, `speaking_rate=1.0`, and deterministic
sentence-aware chunks (≤200 chars, 0.08 s silence between chunks) at 16 kHz.
Open-weight Higgs TTS 3 uses the pinned vLLM-Omni deployment config derived
from `vllm_omni/deploy/higgs_multimodal_qwen3.yaml`: `TRITON_ATTN` on stage 0,
`max_model_len=2048`, `max_num_seqs=4`, stage GPU memory utilization 0.55 and
0.20, `temperature=0.7`, `top_p=0.95`, `top_k=-1`, `max_tokens=1024`,
`seed=42`, `async_chunk=false`, BF16 talker and float32 codec, 24 kHz output.
The shared clone WAV (24 kHz mono float32) is encoded with the pinned vLLM-Omni
reference codec and the shared clone transcript; each batch of up to four rows
is built from the exact target text with `HiggsAudioV3TokenizerAdapter`.
No hosted API, API key or `HIGGS_TTS_MODEL` alias is used. Synthesis rows
record the weight repository/revision, runtime package pins, deployment config
path, reference audio SHA-256 and complete generation settings.

Every generated row records `language_requested`, `language_argument`,
`language_mode`, `g2p_language`, `text_frontend`, seed, settings and model
pins. Analysis reports per-system `language_modes`, `native_language_rows`
and `fallback_or_unnative_rows` per panel. Rows produced by auto/fallback
modes are non-native behaviour evidence, not evidence of native Ndebele or
English support.

## Pipeline and run layout

1. `zsb tts hydrate` downloads and SHA-checks the pinned release metadata and 11
   TTS Parquet files into the run root, extracts the 717+1 TTS rows and 601
   human gold rows, writes `gold_tts.jsonl`/`gold_human.jsonl` plus a
   deterministic smoke subset (`smoke/gold_*.jsonl`: 17 TTS rows / 16 prompts
   + clone, 5 human rows), and writes embedded human audio to `human/`.
2. For each system, `zsb tts synthesize --system <id> [--smoke]` writes float32
   WAVs under `audio/<system>/` (or `smoke/audio/<system>/`) and a full-coverage
   `synthesis/<system>.jsonl`. Synthesis is resumable; compatible `ok` rows are
   reused. If every pending attempt fails after model load, the stage aborts
   rather than emitting an all-failed score; model-load failures abort with
   receipts.
3. `zsb tts asr --target <system|human>` runs frozen Inzwa on each generated or
   embedded clip (batch ASR is possible on one GPU; the reference orchestrator
   invokes this stage per target) and writes `predictions/<target>.jsonl` with
   exact gold coverage. The clone reference transcript is decoded once and
   reused as the shared `reference` prediction.
4. `zsb tts score --target <target>` applies the frozen `score.py` and writes
   `scores/<target>.json`.
5. `zsb tts analyze [--smoke] --replicates 10000` computes per-panel WER/CER,
   paired WER/CER deltas and intervals, and writes `analysis.json` (or
   `smoke/analysis.json`).
6. `zsb tts publish` uploads new/changed run artifacts to S3 with SHA-256
   metadata. `source/` and `human/` inputs are excluded by default because
   they remain in the release package.

Run artifacts stay under `--root` (default
`/home/ubuntu/zimbabwe-speech-bench/tts/<RUN_ID>`; override with `ZSB_TTS_ROOT`
or `--root`). Historical closed-API completed run:
`benchmarks/tts/zimbabwe-speech-bench-20261220a/` (immutable). Open-weight
Higgs TTS 3 replacement run:
`benchmarks/tts/zimbabwe-speech-bench-20261221a/` in bucket
`teleagents-research-102431378819-us-east-1`. Never write results under the
release prefix or upload them to the dataset repo.

## Open-weight result (run `zimbabwe-tts-bench-20261221a`)

Open-weight Higgs TTS 3 (`bosonai/higgs-tts-3-4b` @
`239f63fb7b02b1aa085f98d9efae5e35cc5523e8`, `vllm==0.32.0`,
`vllm-omni==0.32.0`) completed the full 717-prompt evaluation on 2026-12-21
under run ID `zimbabwe-tts-bench-20261221a` at
`s3://teleagents-research-102431378819-us-east-1/benchmarks/tts/zimbabwe-speech-bench-20261221a/`.
Synthesis produced 717/717 `ok` rows plus the shared reference row, with 0
failed requests and 0 empty hypotheses; frozen Inzwa ASR decoded all 718
generated/reference clips. The unchanged systems and human baseline are
byte-identical prediction/score copies of the completed
`zimbabwe-tts-bench-20261220a` run for the same release (receipt:
`reused-from-20261220a.json`), which remains immutable. The previous closed
hosted-API Higgs row is superseded and is not the headline open-weight row.
The new prefix contains the new Higgs audio/predictions/scores plus the copied
unchanged system predictions/scores; the unchanged systems' synthesized WAVs
remain in the immutable `20261220a` prefix.

All numbers below are frozen-Inzwa **intelligibility diagnostics only**, not
naturalness, pronunciation, speaker-similarity or accent/nativeness judgments.
The human rows are recordings of the same panel evaluated by the same frozen
recognizer; they are not a human performance ceiling.

| Human-reference panel | System | WER (95% CI) | CER (95% CI) | Language mode |
| --- | --- | ---: | ---: | --- |
| Shona (300 clips) | Taura TTS 0.6B | 11.84% (10.40–13.35) | 1.53% (1.33–1.73) | native `sna` |
| Shona (300 clips) | **Higgs TTS 3 open weights** | **12.57% (11.02–14.19)** | **1.56% (1.36–1.77)** | reference-conditioned, no language control |
| Shona (300 clips) | OmniVoice base | 14.47% (12.94–16.09) | 1.92% (1.71–2.14) | native `sna` |
| Shona (300 clips) | Africa-TTS | 15.54% (13.88–17.25) | 2.72% (2.34–3.12) | native `sna` |
| Shona (300 clips) | Human recordings | 17.59% (15.94–19.33) | 3.37% (2.67–4.47) | human reference |
| Shona (300 clips) | OmniVoice-Africa | 23.32% (21.47–25.19) | 6.99% (6.18–7.84) | native `sna` (IPA fine-tuned) |
| Shona (300 clips) | MMS-TTS Shona | 25.92% (24.09–27.84) | 5.15% (4.67–5.66) | fixed Shona voice |
| Ndebele (300 clips) | Taura TTS 0.6B | 8.02% (7.02–9.10) | 1.14% (0.95–1.34) | native `nde` |
| Ndebele (300 clips) | **Higgs TTS 3 open weights** | **11.67% (10.48–12.95)** | **1.66% (1.41–1.94)** | reference-conditioned, no language control |
| Ndebele (300 clips) | Human recordings | 12.89% (11.57–14.29) | 2.50% (2.05–3.11) | human reference |
| Ndebele (300 clips) | OmniVoice base | 25.40% (23.18–27.75) | 4.22% (3.79–4.67) | auto, non-native fallback |
| Ndebele (300 clips) | OmniVoice-Africa | 52.53% (50.58–54.43) | 14.57% (13.61–15.56) | Shona-IPA fallback |
| Ndebele (300 clips) | Africa-TTS | 60.30% (57.54–62.99) | 12.36% (11.67–13.08) | Shona-G2P fallback |
| Ndebele (300 clips) | MMS-TTS Shona | 94.45% (93.63–95.25) | 29.72% (29.04–30.41) | fixed Shona voice |

Paired bootstrap comparisons for open-weight Higgs TTS 3: versus Taura, WER is
+0.73 pp on Shona (95% CI −0.03 to +1.51; interval crosses zero) and +3.64 pp
on Ndebele (+2.56 to +4.75); versus human recordings it is −5.02 pp on Shona
(−6.62 to −3.49) and −1.22 pp on Ndebele (−2.77 to +0.33). These intervals use
10,000 paired utterance-bootstrap replicates with the frozen protocol seed.

Open-weight Higgs challenge diagnostics (all provisional, LLM-reviewed or
LLM-drafted only, never native-validated and never averaged into the
human-reference headline): Shona Kwayedza 6.25% WER (32 prompts), Ndebele
uMthunywa 16.22% (11), Shona–English code-switch 7.60% (10), English news
13.04% (24), Shona drafted 12.50% (20), Ndebele drafted 22.50% (20). The clone
reference is 0.00% WER for every system (single-row conditioning check).

Open-weight Higgs TTS 3 exposes no benchmark language selector. Every Shona,
Ndebele and English row was generated through the same shared Shona clone
reference conditioning and raw target text, and the analysis labels every row
`reference_conditioned_no_language_control` (`native_language_rows=0`,
`fallback_or_unnative_rows=717`). Its WER/CER therefore measure this
reference-conditioned configuration only and do not establish native Ndebele
or English support or validate Shona pronunciation/naturalness.

## Running remotely (SkyPilot, fresh on-demand A10G)

Local execution of model inference/scoring is not used. `scripts/tts/a10g.yaml`
requests a fresh on-demand `g5.xlarge` (A10G 1, 4 CPUs, 16 GB RAM, 150 GB disk)
in `aws/us-east-1` with `workdir: .` and runs `scripts/tts/run_all.sh` with
separate virtual environments for base OmniVoice, Africa-TTS,
OmniVoice-Africa, MMS, open-weight Higgs/vLLM-Omni, and frozen Inzwa scoring.
The repo-root `src/` checkout is on `PYTHONPATH` and supplies the bundled
frozen scorer; no external scorer mount is required.
The job performs a 17-row smoke pass across all systems, the human smoke
scoring, then the full pass and 10,000-replicate analysis, publishing after
each stage.

Do **not** use `--retry-until-up`, multi-region fan-out, or rapid provisioning
retries on this account. The open-weight Higgs run uses
`scripts/tts/run_higgs_openweight.sh` and
`scripts/tts/a10g_higgs_openweight.yaml`; it keeps the completed `20261220a` run
immutable by reusing byte-identical predictions/scores for unchanged systems
in a new `20261221a` run prefix and synthesizes only the pinned open-weight
Higgs checkpoint:

```bash
# Fresh full TTS run (defaults to run id/prefix 20261221a):
sky launch -c zim-tts-20261220a scripts/tts/a10g.yaml \
  --env RUN_ID=zimbabwe-tts-bench-20261221a \
  --env S3_PREFIX=benchmarks/tts/zimbabwe-speech-bench-20261221a

# Reuse the already-provisioned A10G cluster (or start a stopped one with `sky start`).
sky exec -d zim-tts-20261220a scripts/tts/a10g_higgs_openweight.yaml
```

The script creates `/home/ubuntu/zim-tts-vllm-env` with `vllm==0.32.0`
(`--torch-backend=cu130`) and `vllm-omni==0.32.0 soundfile`, hydrates release
`20261220a`, copies the unchanged `20261220a` prediction/score objects with a
SHA-256 receipt, synthesizes 717 prompts, runs frozen Inzwa ASR, scores, runs
the 10,000-replicate paired analysis and publishes to the new run prefix.
`CUDA_VISIBLE_DEVICES=0` and `/usr/local/cuda/bin` must be on PATH for the
vLLM/FlashInfer JIT and reference-codec path.

Tear down the cluster after verified publishing (`sky down zim-tts-20261220a
-y`). The harness imports the package from the repo-root `src/` checkout and
uses the bundled frozen scorer at `src/zimbabwe_speech_bench/frozen/`
(`ZIM_BENCH_SCORING_DIR` remains an optional override), together with the
pinned package metadata and scorer hashes.

### Runtime and cost expectations

- Fresh model setup (PyTorch CUDA wheels in separate virtual environments plus
  model snapshot downloads) is typically tens of minutes on a fresh instance;
  allow roughly 150 GB disk and a stable us-east-1 network path.
- Open-weight Higgs TTS 3 startup takes roughly 2.5 minutes on the A10G
  (model snapshot + vLLM-Omni two-stage init), then batches of four prompts at
  `max_new_tokens=1024`; the completed 717-prompt open-weight run took 41.9
  minutes for synthesis (including model load), 2.2 minutes for frozen Inzwa
  ASR, and 45.3 minutes end-to-end including hydrate/publish/analysis. The
  prior six-system closed-API run took 4h14m end-to-end and is retained
  immutable.
- A10G on-demand pricing in us-east-1 is roughly order US$1–1.5 per GPU-hour
  before EBS/S3 charges; verify current AWS pricing before launch. A bounded
  idle autostop (`-i 30`) prevents leaked clusters. Synthesis is resumable on
  the same cluster/run root; do not reuse a run root for a different release or
  configuration.

## Known limitations and reporting rules

- Automatic WER/CER measure intelligibility under one frozen ASR proxy, not
  naturalness, prosody, speaker similarity or human preference. Report the
  frozen ASR pin, normalization, generation settings and runtime/cost.
- Challenge prompts lack native-speaker review (LLM-reviewed/drafted only)
  and are small/non-random; treat their scores as diagnostics.
- Ndebele coverage is weak on external baselines: base OmniVoice,
  OmniVoice-Africa, Africa-TTS and open-weight Higgs TTS 3 have no explicit or
  validated native `nde` support; their auto/fallback/reference-conditioned
  rows must be reported as non-native controls. Open-weight Higgs has no
  per-row language argument at all: every row uses the same Shona clone
  reference conditioning and raw target text. MMS has no Ndebele and no
  language conditioning input at all. Taura TTS 0.6B is the only system in
  this matrix with an explicit Zimbabwean Ndebele training language.
- Human-reference panels reuse established test pools with limited speaker
  diversity and possible upstream overlap; they are not new recordings or a
  population sample. The Shona human-reference panel includes 23 curated-150
  clips (7.7% of 300) from one private speaker alongside FLEURS/WAXAL; report
  source-stratified breakdowns or exclude it only through a future immutable
  release revision.
- Codes and model licenses differ: local weights and Higgs outputs are
  research/non-commercial (CC-BY-NC-4.0 for Taura/Africa-TTS/Africa fork/MMS;
  Boson research/non-commercial license for open-weight Higgs; Apache-2.0 for
  base OmniVoice). Open-weight Higgs is not OSI open source. Respect each
  license and do not redistribute source recordings or model outputs beyond
  permitted use.
