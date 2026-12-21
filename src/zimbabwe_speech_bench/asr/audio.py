"""Decode at the source rate, then explicitly resample and downmix."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path: str | Path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Audio must be nonempty and finite")
    audio = audio.mean(axis=1)
    source_rate = rate
    if rate != 16000:
        divisor = gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
    return audio, {
        "source_sample_rate": source_rate,
        "sample_rate": 16000,
        "duration": len(audio) / 16000,
    }
