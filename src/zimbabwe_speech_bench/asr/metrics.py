"""The frozen dataset's text normalization, without model-specific cleanup."""

import unicodedata

from jiwer import cer, process_words


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(
        "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split()
    )


def score(rows, predictions):
    refs = [normalize(r["text"]) for r in rows]
    hyps = [normalize(p) for p in predictions]
    words = process_words(refs, hyps)
    return {
        "wer": words.wer,
        "cer": cer(refs, hyps),
        "reference_words": words.hits + words.substitutions + words.deletions,
    }
