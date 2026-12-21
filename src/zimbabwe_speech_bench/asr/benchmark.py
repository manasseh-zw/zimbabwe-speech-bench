"""Frozen test inference. This module never selects or tunes model settings."""

import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

from .audio import load_audio
from .backends import load
from .hardware import validate_gpu
from .metrics import score

REPO = "Teleagents/zimbabwe-speech-bench"
REVISION = "ed47fc1cfb134e050e18bec3c3d96432ee5d7871"
FULL_MANIFEST_SHA256 = "dd8c51976437dc4f7103f3d91fdde0f63f261e47082f56cd12d4156b4c59b92c"
MANIFEST_SCOPE = "ASR rows (config in asr_*) filtered from the frozen release manifest"
MANIFEST_SHA256 = "4da37754b45d75c0cdbb115287eccb4d243df50af212137d25f67121af774fbb"
ASR_CONFIGS = (
    "asr_sna_fleurs",
    "asr_sna_waxal",
    "asr_sna_curated_150",
    "asr_nde_education",
    "asr_nde_health",
    "asr_nde_bible",
    "asr_en_salt",
    "asr_en_ami",
    "asr_en_afrispeech_regional",
)
PRIMARY = {
    "sna": ["asr_sna_fleurs", "asr_sna_waxal"],
    "nde": ["asr_nde_education", "asr_nde_health"],
    "eng": ["asr_en_salt", "asr_en_ami", "asr_en_afrispeech_regional"],
}


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def asr_manifest_bytes(manifest_bytes):
    """Keep ASR rows in manifest order so the subset hash is reproducible."""
    kept = []
    for line in manifest_bytes.splitlines(keepends=True):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("config") in ASR_CONFIGS:
            kept.append(line)
    return b"".join(kept)


def stage_data(root):
    """Reuse frozen embedded FLAC bytes; no re-curation or full audio sweep."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(root)
    ready = root / "READY.json"
    if ready.exists():
        receipt = json.loads(ready.read_text())
        if (
            receipt["revision"] != REVISION
            or receipt["manifest_sha256"] != MANIFEST_SHA256
        ):
            raise ValueError("Cached dataset revision mismatch")
        return receipt
    directory = Path(
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=["manifest.jsonl"]
            + [f"data/{config}/*.parquet" for config in ASR_CONFIGS],
        )
    )
    full_manifest = (directory / "manifest.jsonl").read_bytes()
    if hashlib.sha256(full_manifest).hexdigest() != FULL_MANIFEST_SHA256:
        raise ValueError("Frozen release manifest changed")
    manifest = asr_manifest_bytes(full_manifest)
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Frozen ASR manifest changed")
    rows = [json.loads(line) for line in manifest.splitlines()]
    gold = {row["id"]: row for row in rows}
    if len(gold) != 3429 or len(rows) != len(gold):
        raise ValueError("Unexpected frozen benchmark coverage")
    root.mkdir(parents=True, exist_ok=True)
    (root / "audio").mkdir(exist_ok=True)
    found = set()
    for parquet in sorted(directory.glob("data/*/*.parquet")):
        config = parquet.parent.name
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                record = gold[row["id"]]
                if record["config"] != config or record["text"] != row["text"]:
                    raise ValueError("Parquet/gold mismatch")
                path = root / "audio" / (record["audio_sha256"] + ".flac")
                if not path.exists():
                    path.write_bytes(row["audio"]["bytes"])
                found.add(row["id"])
    if found != gold.keys():
        raise ValueError("Incomplete dataset staging")
    (root / "manifest.jsonl").write_bytes(manifest)
    receipt = {
        "repo": REPO,
        "revision": REVISION,
        "full_manifest_sha256": FULL_MANIFEST_SHA256,
        "manifest_scope": MANIFEST_SCOPE,
        "manifest_sha256": MANIFEST_SHA256,
        "configs": list(ASR_CONFIGS),
        "clips": len(rows),
        "audio_seconds": sum(r["duration"] for r in rows),
    }
    write_json(ready, receipt)
    return receipt


def segments(waveform):
    # Common fixed policy for all models, frozen before full test predictions.
    return [waveform[i : i + 480000] for i in range(0, len(waveform), 480000)]


def pending_rows(rows, saved):
    ids = [r["id"] for r in saved]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate saved prediction IDs")
    if not set(ids) <= {r["id"] for r in rows}:
        raise ValueError("Unexpected saved prediction IDs")
    if any(not isinstance(r.get("hypothesis"), str) for r in saved):
        raise ValueError("Saved predictions require string hypotheses")
    return [r for r in rows if r["id"] not in set(ids)]


def evaluate(root, output, settings, progress, commit):
    import torch

    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    saved_path = output / "predictions.jsonl"
    saved = (
        [json.loads(line) for line in saved_path.read_text().splitlines()]
        if saved_path.exists()
        else []
    )
    previous_metadata = output / "metadata.json"
    if previous_metadata.exists():
        previous = json.loads(previous_metadata.read_text())
        if previous["settings"] != settings or previous["dataset_revision"] != REVISION:
            raise ValueError("Resume settings/dataset differ from the original run")
        backup = output / "metadata.before-resume.json"
        if not backup.exists():
            backup.write_bytes(previous_metadata.read_bytes())
    gpu = torch.cuda.get_device_properties(0)
    metadata = {
        "settings": settings,
        "resumed_from_clips": len(saved),
        "timing_scope": "resumed segment only; earlier timing incomplete" if saved else "full run",
        "gpu": torch.cuda.get_device_name(),
        "gpu_bytes": gpu.total_memory,
        "cuda": torch.version.cuda,
        "dataset_revision": REVISION,
        "full_manifest_sha256": FULL_MANIFEST_SHA256,
        "manifest_scope": MANIFEST_SCOPE,
        "manifest_sha256": MANIFEST_SHA256,
        "segmentation": "30s contiguous nonoverlapping chunks for every model; join by original ID",
        "timing": "synchronized inference includes backend preprocessing; excludes audio decode/load/warmup",
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "source_sha256": {
            str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.rglob("*.py")
        },
    }
    write_json(output / "metadata.json", metadata)
    validate_gpu(metadata["gpu"], metadata["gpu_bytes"], settings["expected_gpu"])
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    excluded = []
    if settings["backend"] == "sunflower":
        excluded = [r["id"] for r in rows if r["language"] == "nde"]
        rows = [r for r in rows if r["language"] != "nde"]
    write_json(
        output / "coverage.json",
        {
            "included_clips": len(rows),
            "excluded_ids": excluded,
            "reason": "Sunflower Zimbabwean Ndebele token unverified" if excluded else None,
        },
    )
    rows.sort(key=lambda r: (r["language"], r["duration"], r["id"]))
    total_clips = len(rows)
    rows = pending_rows(rows, saved)
    if not rows:
        progress({"phase": "decoded", "completed": total_clips, "total": total_clips})
        return str(output)
    progress({"phase": "loading_model", "completed": len(saved), "total": total_clips})
    start = time.perf_counter()
    backend = load(settings)
    torch.cuda.synchronize()
    metadata["model_load_seconds"] = time.perf_counter() - start
    first, _ = load_audio(root / "audio" / (rows[0]["audio_sha256"] + ".flac"))
    backend.transcribe([{**rows[0], "waveform": segments(first)[0]}], 1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    predictions = list(saved)
    elapsed = 0.0
    batch_size = settings["batch_size"]
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset : offset + batch_size]
        # Prevent batches from crossing language boundaries.
        chunks, owners = [], []
        for row in batch:
            waveform, _ = load_audio(root / "audio" / (row["audio_sha256"] + ".flac"))
            for chunk in segments(waveform):
                chunks.append({**row, "waveform": chunk})
                owners.append(row["id"])
        texts_by_id = {r["id"]: [] for r in batch}
        failures = set()
        for language in sorted({r["language"] for r in chunks}):
            indexes = [i for i, r in enumerate(chunks) if r["language"] == language]
            for j in range(0, len(indexes), batch_size):
                ix = indexes[j : j + batch_size]
                torch.cuda.synchronize()
                start = time.perf_counter()
                try:
                    texts = backend.transcribe([chunks[i] for i in ix], batch_size)
                    if len(texts) != len(ix) or any(not isinstance(t, str) for t in texts):
                        raise ValueError("Backend returned incomplete predictions")
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    texts = [""] * len(ix)
                    failures.update(owners[i] for i in ix)
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - start
                for i, text in zip(ix, texts):
                    texts_by_id[owners[i]].append(text)
        with (output / "predictions.jsonl").open("a") as f:
            for row in batch:
                item = {
                    "id": row["id"],
                    "hypothesis": " ".join(texts_by_id[row["id"]]),
                    "status": "ok",
                }
                if row["id"] in failures:
                    item.update(hypothesis="", status="failed")
                predictions.append(item)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        if offset == 0 or len(predictions) % 25 < batch_size or len(predictions) == total_clips:
            progress(
                {
                    "phase": "inference",
                    "completed": len(predictions),
                    "total": total_clips,
                    "inference_seconds": elapsed,
                    "timing_scope": metadata["timing_scope"],
                }
            )
            commit()
    metadata.update(
        inference_seconds=elapsed,
        audio_seconds=sum(r["duration"] for r in rows),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    metadata["rtf"] = elapsed / metadata["audio_seconds"]
    write_json(output / "metadata.json", metadata)
    progress({"phase": "decoded", "completed": len(predictions), "total": total_clips})
    commit()
    return str(output)


def summarize(root, output):
    """Run centrally under Jiwer 4, including failed requests as empty outputs."""
    output = Path(output)
    gold = [json.loads(s) for s in (Path(root) / "manifest.jsonl").read_text().splitlines()]
    rows = [json.loads(s) for s in (output / "predictions.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate predictions")
    predictions = {r["id"]: r for r in rows}
    coverage = json.loads((output / "coverage.json").read_text())
    expected = {r["id"] for r in gold} - set(coverage["excluded_ids"])
    if predictions.keys() != expected:
        raise ValueError("Incomplete or extra prediction coverage")
    per_config = {}
    for config in sorted({r["config"] for r in gold if r["id"] in expected}):
        pool = [r for r in gold if r["config"] == config]
        result = score(pool, [predictions[r["id"]]["hypothesis"] for r in pool])
        result.update(
            clips=len(pool),
            failed_requests=sum(predictions[r["id"]]["status"] != "ok" for r in pool),
        )
        per_config[config] = result
    means = {
        lang: sum(per_config[c]["wer"] for c in configs) / len(configs)
        for lang, configs in PRIMARY.items()
        if all(c in per_config for c in configs)
    }
    report = {
        "per_config": per_config,
        "primary_equal_config_wer_by_language": means,
        "cross_language_headline": None,
        "all_predictions_accounted_for": True,
        "normalization": "NFKC, casefold, Unicode punctuation to spaces, whitespace collapse; symbols retained",
        "scorer_jiwer_version": importlib.metadata.version("jiwer"),
    }
    write_json(output / "scores.json", report)
    return report
