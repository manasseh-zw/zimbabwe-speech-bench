"""NeMo adapter using the release's saved decoding configuration."""


class Parakeet:
    def __init__(self, settings):
        from pathlib import Path

        import nemo.collections.asr as nemo_asr
        import torch
        from huggingface_hub import snapshot_download

        directory = snapshot_download(
            settings["model"], revision=settings["revision"], allow_patterns=["*.nemo"]
        )
        checkpoints = list(Path(directory).glob("*.nemo"))
        if len(checkpoints) != 1:
            raise ValueError("Expected one release .nemo checkpoint")
        self.model = nemo_asr.models.ASRModel.restore_from(str(checkpoints[0]), map_location="cuda")
        self.model = self.model.to(dtype=getattr(torch, settings["precision"])).eval()

    def transcribe(self, rows, batch_size):
        results = self.model.transcribe(
            [r["waveform"] for r in rows], batch_size=batch_size, verbose=False
        )
        return [r if isinstance(r, str) else r.text for r in results]
