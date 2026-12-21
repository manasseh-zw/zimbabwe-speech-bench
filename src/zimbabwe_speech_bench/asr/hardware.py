"""Require the same GPU variant before accepting inference measurements."""

EXPECTED_GPU = "NVIDIA A100-SXM4-80GB"


def validate_gpu(name, memory_bytes, expected=EXPECTED_GPU):
    if name != expected or memory_bytes < 79 * 1024**3:
        raise RuntimeError(
            f"GPU mismatch: expected {expected} with 80GB, received {name} "
            f"with {memory_bytes} bytes. Stop without inference; no automatic retry."
        )
