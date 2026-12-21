"""Bounded development-only batch probes. Preserve every attempted configuration."""

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from .audio import load_audio
from .backends import load
from .hardware import EXPECTED_GPU, validate_gpu
from .metrics import score


def read_manifest(path):
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Require a nonempty manifest with unique IDs")
    for row in rows:
        if row.get("split") not in {"dev", "validation"}:
            raise ValueError("Probes accept development/validation audio only, never test")
        if not isinstance(row.get("text"), str):
            raise TypeError("Every probe row requires a reference transcript")
        audio_path = Path(row["audio_filepath"])
        row["audio_filepath"] = str(
            audio_path if audio_path.is_absolute() else path.parent / audio_path
        )
    return rows


def run(manifest, config, output):
    import torch

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    settings = json.loads(Path(config).read_text())
    gpu = torch.cuda.get_device_properties(0)
    hardware = {
        "gpu": torch.cuda.get_device_name(),
        "gpu_bytes": gpu.total_memory,
        "expected_gpu": settings.get("expected_gpu", EXPECTED_GPU),
    }
    (output / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")
    validate_gpu(hardware["gpu"], hardware["gpu_bytes"], hardware["expected_gpu"])
    rows = read_manifest(manifest)
    (output / "panel.jsonl").write_text(
        "\n".join(
            json.dumps({k: v for k, v in row.items() if k != "audio_filepath"}, ensure_ascii=False)
            for row in rows
        )
        + "\n"
    )
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for row in rows:
        row["waveform"], row["audio_info"] = load_audio(row["audio_filepath"])
        if row["audio_info"]["duration"] > settings.get("max_audio_seconds", 30):
            raise ValueError("Probe clip exceeds configured limit; never silently truncate")
    rows.sort(key=lambda r: (r["language"], r["audio_info"]["duration"], r["id"]))
    metadata = {
        "created_at": datetime.now(UTC).isoformat(),
        "seed": 42,
        "settings": settings,
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
        "python": platform.python_version(),
        "tf32": False,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "audio_preprocessing": "source-rate decode, mean channels, scipy resample_poly to 16kHz",
        "timing": "GPU synchronized, predecoded audio, excludes model load and warmup",
        "purpose": "development probe; no benchmark test scores",
        "runner_source_sha256": {
            str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.rglob("*.py")
        },
    }
    try:
        metadata["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except subprocess.CalledProcessError:
        metadata["git_revision"] = None
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start = time.perf_counter()
    backend = load(settings)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    results = []
    predictions_path = output / "predictions.jsonl"
    for batch_size in settings["batch_sizes"]:
        record = {"batch_size": batch_size, "model_load_seconds": load_seconds}
        try:
            backend.transcribe(rows[:1], 1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            predictions = []
            elapsed = 0.0
            batches = []
            effective_batch_sizes = []
            # Same-language, duration-sorted batches for padding efficiency.
            for language in sorted({r["language"] for r in rows}):
                pool = [r for r in rows if r["language"] == language]
                for i in range(0, len(pool), batch_size):
                    batch = pool[i : i + batch_size]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    texts = backend.transcribe(batch, batch_size)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    if len(texts) != len(batch) or any(not isinstance(t, str) for t in texts):
                        raise ValueError("Backend prediction coverage mismatch")
                    elapsed += seconds
                    batches.append(seconds)
                    effective_batch_sizes.append(len(batch))
                    predictions.extend(texts)
            seconds_audio = math.fsum(row["audio_info"]["duration"] for row in rows)
            record.update(
                status="ok",
                inference_seconds=elapsed,
                audio_seconds=seconds_audio,
                rtf=elapsed / seconds_audio,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                batches_seconds=batches,
                effective_batch_sizes=effective_batch_sizes,
                metrics=score(rows, predictions),
                per_language={
                    lang: score(
                        [r for r in rows if r["language"] == lang],
                        [p for r, p in zip(rows, predictions) if r["language"] == lang],
                    )
                    for lang in sorted({r["language"] for r in rows})
                },
            )
            with predictions_path.open("a") as f:
                for row, text in zip(rows, predictions):
                    f.write(
                        json.dumps(
                            {"id": row["id"], "batch_size": batch_size, "hypothesis": text},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        except torch.cuda.OutOfMemoryError:
            record.update(status="oom")
            torch.cuda.empty_cache()
            results.append(record)
            (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            break  # Higher batch sizes will not improve memory pressure.
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__)
            results.append(record)
            (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            raise
        results.append(record)
        (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
