"""Utilities for stitching time-aligned Wav2Vec2-BERT chunk transcripts."""

from __future__ import annotations

from typing import Any


def stitch_timed_chunk_words(
    chunk_words: list[list[dict[str, Any]]],
    chunk_starts: list[float],
    chunk_durations: list[float],
) -> tuple[str, int]:
    """Choose words from each chunk on one side of every overlap midpoint.

    Word timestamps are relative to each chunk. Splitting the shared audio at
    its midpoint avoids text-based guesses when neighboring decodes differ.
    Returns the stitched transcript and the number of discarded overlap words.
    """
    if not (len(chunk_words) == len(chunk_starts) == len(chunk_durations)):
        raise ValueError("Chunk words, starts, and durations must have matching lengths.")

    transcript_words: list[str] = []
    discarded_words = 0

    for index, words in enumerate(chunk_words):
        chunk_start = chunk_starts[index]
        lower_bound = (
            0.0
            if index == 0
            else (chunk_starts[index - 1] + chunk_durations[index - 1] + chunk_start) / 2
            - chunk_start
        )
        upper_bound = (
            chunk_durations[index]
            if index == len(chunk_words) - 1
            else (chunk_start + chunk_durations[index] + chunk_starts[index + 1]) / 2 - chunk_start
        )

        for word in words:
            midpoint = (float(word["start_seconds"]) + float(word["end_seconds"])) / 2
            if lower_bound <= midpoint < upper_bound:
                text = str(word["word"]).strip()
                if text:
                    transcript_words.append(text)
            else:
                discarded_words += 1

    return " ".join(transcript_words), discarded_words


def overlapping_chunks(waveform):
    """Match the historical CTC benchmark's 30s windows and 25s stride."""
    starts = list(range(0, len(waveform), 400000))
    pairs = [(start, waveform[start : start + 480000]) for start in starts]
    return [(start / 16000, chunk) for start, chunk in pairs if start == 0 or len(chunk) >= 4000]


class CTCWordAligner:
    """Obtain times for model-generated words, without changing their text.

    This interface accepts hypotheses and audio only, never gold references.
    """

    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCTC, AutoProcessor

        self.repo = "Teleagents/inzwa-asr-ctc"
        self.revision = "28d2f3f9525e9854411089a5d25968560e4c681e"
        directory = snapshot_download(self.repo, revision=self.revision)
        kwargs = {"local_files_only": True}
        self.processor = AutoProcessor.from_pretrained(directory, **kwargs)
        self.model = (
            AutoModelForCTC.from_pretrained(directory, torch_dtype=torch.float32, **kwargs)
            .to("cuda")
            .eval()
        )
        self.vocab = self.processor.tokenizer.get_vocab()
        self.blank = self.model.config.pad_token_id

    def align(self, waveform, hypothesis):
        import torch
        import torchaudio.functional as F

        from .metrics import normalize

        words = hypothesis.split()
        if not words:
            return []
        tokens, owners, unknown = [], [], set()
        for index, word in enumerate(words):
            if tokens:
                tokens.append(self.vocab["|"])
                owners.append(None)
            for char in normalize(word).replace(" ", "|"):
                token = self.vocab.get(char, self.processor.tokenizer.unk_token_id)
                if char not in self.vocab:
                    unknown.add(char)
                tokens.append(token)
                owners.append(index)
        if not tokens:
            return []
        inputs = self.processor([waveform], sampling_rate=16000, padding=True, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits.float()
            emissions = logits.log_softmax(-1).cpu()
        targets = torch.tensor([tokens], dtype=torch.int64)
        path, scores = F.forced_align(emissions, targets, blank=self.blank)
        spans = F.merge_tokens(path[0], scores[0].exp(), blank=self.blank)
        if len(spans) != len(tokens) or [span.token for span in spans] != tokens:
            raise ValueError("Forced alignment did not preserve hypothesis token sequence")
        seconds_per_frame = len(waveform) / 16000 / logits.shape[1]
        result = []
        for index, word in enumerate(words):
            selected = [span for span, owner in zip(spans, owners) if owner == index]
            if selected:
                begin, end = selected[0].start, selected[-1].end
                confidence = sum(float(span.score) for span in selected) / len(selected)
                begin *= seconds_per_frame
                end *= seconds_per_frame
            else:
                begin = end = result[-1]["end_seconds"] if result else 0.0
                confidence = 0.0
            result.append(
                {
                    "word": word,
                    "start_seconds": begin,
                    "end_seconds": end,
                    "alignment_confidence": confidence,
                }
            )
        self.last_unknown_characters = sorted(unknown)
        return result
