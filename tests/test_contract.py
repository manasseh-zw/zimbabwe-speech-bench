import json

import numpy as np
import pytest
import soundfile as sf

from zimbabwe_speech_bench.asr.audio import load_audio
from zimbabwe_speech_bench.asr.metrics import normalize, score
from zimbabwe_speech_bench.asr.probe import read_manifest


def test_normalization_preserves_symbols_and_matches_dataset():
    assert normalize("  HELLO, World’s！ + ５ ") == "hello world s + 5"


def test_empty_prediction_counts_as_deletions():
    result = score([{"text": "one two"}], [""])
    assert result["wer"] == 1
    assert result["reference_words"] == 2


def test_probe_refuses_benchmark_test_audio(tmp_path):
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps({"id": "x", "split": "test", "text": "hello"}))
    with pytest.raises(ValueError, match="never test"):
        read_manifest(path)


def test_explicit_resample_from_stereo_source(tmp_path):
    path = tmp_path / "audio.wav"
    sf.write(path, np.zeros((48000, 2)), 48000)
    audio, info = load_audio(path)
    assert audio.shape == (16000,)
    assert info["source_sample_rate"] == 48000
    assert info["sample_rate"] == 16000


def test_hardware_contract_rejects_pcie_and_accepts_sxm():
    from zimbabwe_speech_bench.asr.hardware import validate_gpu

    validate_gpu("NVIDIA A100-SXM4-80GB", 80 * 1024**3)
    with pytest.raises(RuntimeError, match="GPU mismatch"):
        validate_gpu("NVIDIA A100 80GB PCIe", 80 * 1024**3)


def test_long_audio_segmentation_keeps_every_sample():
    from zimbabwe_speech_bench.asr.benchmark import segments

    waveform = np.arange(535680, dtype=np.float32)
    parts = segments(waveform)
    assert [len(p) for p in parts] == [480000, 55680]
    np.testing.assert_array_equal(np.concatenate(parts), waveform)


def test_resume_skips_saved_ids_and_preserves_original_order():
    from zimbabwe_speech_bench.asr.benchmark import pending_rows

    rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    saved = [{"id": "b", "hypothesis": "saved"}]
    assert pending_rows(rows, saved) == [{"id": "a"}, {"id": "c"}]
    with pytest.raises(ValueError, match="Duplicate"):
        pending_rows(rows, saved + saved)
    with pytest.raises(ValueError, match="Unexpected"):
        pending_rows(rows, [{"id": "wrong", "hypothesis": ""}])


def test_overlap_windows_match_ctc_context_and_keep_tail():
    from zimbabwe_speech_bench.asr.overlap import overlapping_chunks

    waveform = np.zeros(2942781, dtype=np.float32)
    pairs = overlapping_chunks(waveform)
    assert [start for start, _ in pairs] == [0, 25, 50, 75, 100, 125, 150, 175]
    assert len(pairs[-1][1]) == 142781


def test_midpoint_stitch_preserves_real_repetition():
    from zimbabwe_speech_bench.asr.overlap import stitch_timed_chunk_words

    left = [
        {"word": "yes", "start_seconds": 26, "end_seconds": 27},
        {"word": "yes", "start_seconds": 28, "end_seconds": 29},
    ]
    right = [
        {"word": "yes", "start_seconds": 1, "end_seconds": 2},
        {"word": "yes", "start_seconds": 3, "end_seconds": 4},
    ]
    text, discarded = stitch_timed_chunk_words([left, right], [0, 25], [30, 30])
    assert text == "yes yes"
    assert discarded == 2


def test_asr_manifest_subset_keeps_asr_rows_in_order():
    from zimbabwe_speech_bench.asr import benchmark

    rows = [
        {"id": "a", "config": "asr_sna_fleurs", "text": "one"},
        {"id": "t", "config": "tts_sna_human_reference", "text": "two"},
        {"id": "b", "config": "asr_nde_health", "text": "three"},
        {"id": "c", "config": "tts_sna_clone_reference", "text": "four"},
    ]
    payload = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
    kept = benchmark.asr_manifest_bytes(payload)
    assert [json.loads(line)["id"] for line in kept.splitlines()] == ["a", "b"]


def test_asr_primary_configs_are_release_asr_names():
    from zimbabwe_speech_bench.asr import benchmark

    assert benchmark.REVISION == "ed47fc1cfb134e050e18bec3c3d96432ee5d7871"
    assert all(config in benchmark.ASR_CONFIGS for config in benchmark.PRIMARY["sna"])
    assert all(config in benchmark.ASR_CONFIGS for config in benchmark.PRIMARY["nde"])
    assert all(config in benchmark.ASR_CONFIGS for config in benchmark.PRIMARY["eng"])
    assert all(config.startswith("asr_") for config in benchmark.ASR_CONFIGS)
