# Results and receipts

These files are snapshots of completed runs or release publication metadata.
They are provenance records: do not edit historical outputs or mix config
naming from before release `20261220a`.

- **`release-20261220a/`** — verified publication metadata copied from
  `s3://teleagents-research-102431378819-us-east-1/datasets/evaluations/zimbabwe-speech-bench/releases/20261220a/`
  (`READY.json`, `BENCHMARK.json`, `STATUS.json`, `upload-receipt.json`).
  `READY.json` SHA-256:
  `16ee22fdea8936873e36e685462c6b28f6c84cf2f82a132bb145a0fe4802dc37`.
- **`asr/`** — historical standardized ASR run outputs (`results-20261207.csv`,
  `benchmark-data-20261207.json`) measured on the frozen 3,429 ASR clips
  (release `20261206a`). Those clips are carried byte-identically into release
  `20261220a` as `asr_*` configs; the historical files retain pre-rename config
  spellings (`sna-fleurs`, etc.).
- **`tts/`** — snapshots from open-weight run
  `zimbabwe-tts-bench-20261221a` (`analysis-20261221a.json`,
  `higgs_tts_3-score-20261221a.json`,
  `higgs_tts_3-synthesis-config-20261221a.json`, `STATUS-20261221a.json`).
  `analysis-20261221a.json` SHA-256:
  `3fc3092433787935fd50de6c190b8ecfca4917b7e14d15b5ee01a60408214fba`.
  Unchanged systems and the human baseline were reused byte-identically from
  the immutable `zimbabwe-tts-bench-20261220a` run by receipt
  (`reused-from-20261220a.json` in S3). Archived synthesis-config fields that
  mention the original run root or `src/tts/higgs3/MODEL-LICENSE.txt` describe
  the run environment at the time; in this repository the license is at
  `licenses/higgs-tts-3-MODEL-LICENSE.txt`.
- **Top-level receipts** — `full-benchmark-launch.json` and
  `inzwa-ctc-verification.json` document the 2026-12-07 ASR run/model
  verification; `omni-ctc-finetune-zsb.json` documents the A10G Omni CTC
  fine-tune registered against dataset revision `643789dc…`. These remained
  unchanged for provenance (the Modal resource names in the launch receipt and
  the internal registration path in the fine-tune receipt refer to the
  historical deployment/workspace).
