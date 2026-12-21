"""Deploy persistent scheduled workers. No spawn, detach or client-side driver."""

import json
import os
from pathlib import Path

import modal
from huggingface_hub import get_token

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = os.environ.get("ASR_RECOVERY_DEPLOY") == "1"
app = modal.App("zimbabwe-speech-bench-local-recovery" if RECOVERY else "zimbabwe-speech-bench-full")
volume = modal.Volume.from_name("zimbabwe-speech-bench-models", create_if_missing=True)
state = modal.Dict.from_name("zimbabwe-speech-bench-full-state", create_if_missing=True)
credentials = {}
if get_token():
    credentials["HF_TOKEN"] = get_token()
key_path = Path("/tmp/zimbabwe-bench-elevenlabs-key")
if key_path.exists():
    credentials["ELEVENLABS_API_KEY"] = key_path.read_text().strip()
secrets = [modal.Secret.from_dict(credentials)] if credentials else []
base = modal.Image.debian_slim(python_version="3.11").apt_install("libsndfile1")
cpu_image = (
    base.pip_install(
        "huggingface-hub==0.34.4",
        "pyarrow==20.0.0",
        "numpy==1.26.4",
        "scipy==1.15.2",
        "soundfile==0.13.1",
        "jiwer==4.0.0",
        "httpx==0.28.1",
    )
    .env(
        {
            "HF_XET_CACHE": "/tmp/hf-xet",
            "ASR_RECOVERY_DEPLOY": "1" if RECOVERY else "0",
            "HF_HOME": "/cache/huggingface",
            "PYTHONPATH": "/root/src",
        }
    )
    .add_local_dir(ROOT / "src", remote_path="/root/src")
)
# Same pinned model dependencies as the successful probes.
requirements = {
    "parakeet": [
        "torch==2.10.0",
        "torchaudio==2.10.0",
        "nemo-toolkit[asr]==2.7.3",
        "numpy==1.26.4",
    ],
    "ctc": ["torch==2.9.1", "torchaudio==2.9.1", "transformers==4.57.1", "huggingface-hub==0.34.4"],
    "sunflower": [
        "torch==2.9.1",
        "torchaudio==2.9.1",
        "transformers==4.57.1",
        "huggingface-hub==0.34.4",
    ],
    "omni": ["omnilingual-asr==0.2.0", "torch==2.8.0", "torchaudio==2.8.0", "fairseq2==0.6.0"],
}
functions = {}


def evaluate_model(settings, run_id):
    from zimbabwe_speech_bench.asr.benchmark import evaluate as run

    def progress(value):
        state.put("local_progress", {"run_id": run_id, "model": settings["backend"], **value})
        if value["phase"] == "inference" and value["completed"]:
            state.put("local_inference_confirmed", True)

    return run(
        "/cache/benchmark-data",
        "/cache/full-runs/" + run_id + "/" + settings["backend"],
        settings,
        progress,
        volume.commit,
    )


def make_worker(backend):
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libsndfile1", "build-essential", "cmake", "git")
        .pip_install(
            *requirements[backend],
            "soundfile==0.13.1",
            "scipy",
            "jiwer==3.1.0" if backend == "parakeet" else "jiwer==4.0.0",
        )
        .pip_install("pyarrow==20.0.0")
        .env(
            {
                "HF_XET_CACHE": "/tmp/hf-xet",
                "ASR_RECOVERY_DEPLOY": "1" if RECOVERY else "0",
                "HF_HOME": "/cache/huggingface",
                "FAIRSEQ2_CACHE_DIR": "/cache/fairseq2",
            }
        )
        .env({"PYTHONPATH": "/root/src"})
        .add_local_dir(ROOT / "src", remote_path="/root/src")
    )

    return app.function(
        name="evaluate_" + backend,
        image=image,
        secrets=secrets,
        gpu="A100-80GB",
        volumes={"/cache": volume},
        cpu=4,
        memory=65536,
        timeout=4 * 3600,
        max_containers=1,
        retries=0,
        scaledown_window=2,
    )(evaluate_model)


for backend in requirements:
    functions[backend] = make_worker(backend)


@app.function(
    image=cpu_image,
    secrets=secrets,
    volumes={"/cache": volume},
    schedule=modal.Period(minutes=1),
    timeout=6 * 3600,
    nonpreemptible=True,
    cpu=2,
    memory=16384,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def local_worker():
    plan = state.get("plan", None)
    status = state.get("local_status", "idle")
    if not plan or status != ("recovery_queued" if RECOVERY else "queued"):
        return
    state.put("local_status", "running")
    try:
        from zimbabwe_speech_bench.asr.benchmark import stage_data, summarize

        state.put("local_progress", {"phase": "staging_dataset"})
        receipt = stage_data("/cache/benchmark-data")
        volume.commit()
        state.put("dataset", receipt)
        for settings in plan["models"]:
            path = "/cache/full-runs/" + plan["run_id"] + "/" + settings["backend"]
            predictions = Path(path) / "predictions.jsonl"
            coverage = Path(path) / "coverage.json"
            complete = (
                predictions.exists()
                and coverage.exists()
                and len(predictions.read_text().splitlines())
                == json.loads(coverage.read_text())["included_clips"]
            )
            if not complete:
                path = functions[settings["backend"]].remote(settings, plan["run_id"])
                volume.reload()
            # Reuse complete outputs and resume partial predictions by stable ID.
            summary = summarize("/cache/benchmark-data", path)
            volume.commit()
            state.put("result_" + settings["backend"], summary)
        state.put("local_status", "complete")
    except Exception as exc:
        state.put("local_status", "failed")
        state.put("local_error", {"type": type(exc).__name__, "message": str(exc)[:600]})
        raise


@app.function(
    image=cpu_image,
    secrets=secrets,
    volumes={"/cache": volume},
    schedule=None if RECOVERY else modal.Period(minutes=1),
    timeout=3 * 3600,
    cpu=2,
    memory=8192,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def elevenlabs_worker():
    plan = state.get("plan", None)
    if not plan or state.get("api_status", "idle") != "queued":
        return
    if not state.get("local_inference_confirmed", False):
        return
    state.put("api_status", "running")
    try:
        from zimbabwe_speech_bench.asr.api_benchmark import run_api
        from zimbabwe_speech_bench.asr.benchmark import summarize

        volume.reload()
        output = "/cache/full-runs/" + plan["run_id"] + "/elevenlabs"

        def progress(value):
            state.put("api_progress", value)

        run_api("/cache/benchmark-data", output, progress, volume.commit)
        summary = summarize("/cache/benchmark-data", output)
        volume.commit()
        state.put("result_elevenlabs", summary)
        state.put("api_status", "complete")
    except Exception as exc:
        state.put("api_status", "failed")
        state.put("api_error", {"type": type(exc).__name__, "message": str(exc)[:600]})
        raise
