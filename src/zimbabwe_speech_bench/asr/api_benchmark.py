"""Resumable file API benchmark with a durable submission receipt per clip."""

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import httpx
import soundfile as sf

from .audio import load_audio
from .benchmark import write_json


def run_api(root, output, progress, commit):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    receipts = output / "requests"
    receipts.mkdir(exist_ok=True)
    rows = [json.loads(s) for s in (root / "manifest.jsonl").read_text().splitlines()]
    if sum(r["duration"] for r in rows) / 3600 * 0.20 > 3:
        raise ValueError("Frozen suite exceeds the $3 nominal transcription budget")
    settings = {
        "model_id": "scribe_v3",
        "diarize": "false",
        "tag_audio_events": "false",
        "no_verbatim": "false",
        "seed": "42",
    }
    write_json(
        output / "metadata.json",
        {
            "settings": settings,
            "concurrency": 4,
            "language_hints": {"sna": "sna", "eng": "eng", "nde": None},
            "ndebele_coverage": "exploratory automatic detection; support unconfirmed",
            "nominal_cost_usd": sum(r["duration"] for r in rows) / 3600 * 0.20,
            "retry_policy": "No automatic retries; durable submitted receipts prevent duplicate paid requests",
        },
    )
    write_json(output / "coverage.json", {"included_clips": len(rows), "excluded_ids": []})

    receipt_lock = Lock()

    def transcribe(row):
        path = receipts / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
        if path.exists():
            old = json.loads(path.read_text())
            if old["status"] == "submitted":
                old.update(status="unknown", hypothesis="")
            return old
        audio, info = load_audio(root / "audio" / (row["audio_sha256"] + ".flac"))
        wav = io.BytesIO()
        sf.write(wav, audio, 16000, format="WAV", subtype="PCM_16")
        data = dict(settings)
        if row["language"] in {"sna", "eng"}:
            data["language_code"] = row["language"]
        item = {"id": row["id"], "status": "submitted", "hypothesis": "", "audio": info}
        with receipt_lock:
            write_json(path, item)
            commit()  # Persist the submission marker before sending paid audio.
        start = time.perf_counter()
        try:
            with httpx.Client(timeout=180) as client:
                response = client.post(
                    "https://api.elevenlabs.io/v1/speech-to-text",
                    headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
                    data=data,
                    files={"file": ("audio.wav", wav.getvalue(), "audio/wav")},
                )
            item.update(
                http_status=response.status_code, latency_seconds=time.perf_counter() - start
            )
            if response.status_code in {401, 402, 403, 429}:
                item.update(status="failed", stop_worker=True)
            elif response.is_success:
                body = response.json()
                item.update(status="ok", hypothesis=body["text"], response=body)
            else:
                item.update(status="failed")
        except (httpx.TransportError, ValueError, KeyError):
            item.update(status="unknown", latency_seconds=time.perf_counter() - start)
        with receipt_lock:
            write_json(path, item)
        return item

    # Bounded groups avoid submitting the whole corpus after an auth/quota failure.
    done = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(rows), 4):
            futures = [pool.submit(transcribe, r) for r in rows[offset : offset + 4]]
            group = [f.result() for f in as_completed(futures)]
            done.extend(group)
            commit()
            progress(
                {
                    "phase": "inference",
                    "completed": len(done),
                    "total": len(rows),
                    "failed": sum(r["status"] != "ok" for r in done),
                }
            )
            if any(r.get("stop_worker") for r in group):
                raise RuntimeError("API auth, quota or rate limit failure; stopped without retry")
    with (output / "predictions.jsonl").open("x") as f:
        for row in done:
            f.write(
                json.dumps({k: row[k] for k in ["id", "hypothesis", "status"]}, ensure_ascii=False)
                + "\n"
            )
    commit()
