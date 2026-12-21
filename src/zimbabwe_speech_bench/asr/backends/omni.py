"""Meta's reference pipeline, with its default decoder preserved."""


class Omni:
    def __init__(self, settings):
        import torch
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        self.pipeline = ASRInferencePipeline(
            model_card=settings["model"],
            device="cuda",
            dtype=getattr(torch, settings["precision"]),
        )
        self.hints = settings.get("language_hints", {})

    def transcribe(self, rows, batch_size):
        inputs = [{"waveform": r["waveform"], "sample_rate": 16000} for r in rows]
        return self.pipeline.transcribe(
            inputs, lang=[self.hints.get(r["language"]) for r in rows], batch_size=batch_size
        )
