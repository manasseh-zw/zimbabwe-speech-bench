"""Wrapper around the benchmark's frozen ``score.py`` for TTS predictions.

The scoring implementation and normalization are not reimplemented here: the
frozen scorer bundled at ``src/zimbabwe_speech_bench/frozen/score.py`` (also
shipped inside the dataset package) is loaded by path and applied to the
filtered TTS gold files. The scorer directory can still be overridden with
``ZIM_BENCH_SCORING_DIR``.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .protocol import sha256_file
from .release import (
    gold_paths,
    read_jsonl,
    work_root,
    write_json,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def frozen_scoring_dir() -> Path:
    """Locate the frozen benchmark scorer/contract, preferring explicit env."""
    candidates = []
    env_dir = os.environ.get('ZIM_BENCH_SCORING_DIR')
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path(__file__).resolve().parents[1] / 'frozen')
    candidates.append(Path('/home/ubuntu/zim-bench-scoring'))
    for candidate in candidates:
        if (candidate / 'score.py').exists() and (candidate / 'contract.py').exists():
            return candidate
    raise FileNotFoundError(
        'Could not locate frozen benchmark scorer; set ZIM_BENCH_SCORING_DIR '
        'to the directory containing score.py and contract.py'
    )


def load_frozen_scorer():
    path = frozen_scoring_dir() / 'score.py'
    directory = str(path.parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    spec = importlib.util.spec_from_file_location('zim_bench_frozen_score', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load frozen scorer from {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_target(root: Path, target: str, smoke: bool = False, force: bool = False,
                 scorer_module=None, progress=print) -> dict:
    """Score one target's full-coverage predictions against frozen gold rows."""
    root = Path(root)
    out_root = work_root(root, smoke)
    tts_gold, human_gold = gold_paths(root, smoke)
    gold_path = human_gold if target == 'human' else tts_gold
    pred_path = out_root / 'predictions' / f'{target}.jsonl'
    output_path = out_root / 'scores' / f'{target}.json'
    if not gold_path.exists():
        raise FileNotFoundError(f'Missing gold rows: {gold_path}')
    if not pred_path.exists():
        raise FileNotFoundError(f'Missing predictions: {pred_path}')
    gold = read_jsonl(gold_path)
    predictions = read_jsonl(pred_path)
    scorer_dir = frozen_scoring_dir()
    gold_sha = sha256_file(gold_path)
    pred_sha = sha256_file(pred_path)
    score_sha = sha256_file(scorer_dir / 'score.py')
    contract_sha = sha256_file(scorer_dir / 'contract.py')
    if output_path.exists() and not force:
        existing = json.loads(output_path.read_text())
        if (existing.get('scorer', {}).get('score_sha256') == score_sha
                and existing.get('scorer', {}).get('contract_sha256') == contract_sha
                and existing.get('gold', {}).get('sha256') == gold_sha
                and existing.get('predictions', {}).get('sha256') == pred_sha):
            if progress is not None:
                progress(json.dumps({
                    'event': 'score_reused', 'target': target,
                    'smoke': smoke, 'output': str(output_path),
                }, ensure_ascii=False))
            return existing
        raise FileExistsError(
            f'Preserve previous score output with different inputs, refusing overwrite: {output_path}')
    module = scorer_module or load_frozen_scorer()
    started = time.perf_counter()
    metrics = module.score(gold, predictions)
    elapsed = time.perf_counter() - started
    result = {
        'target': target,
        'smoke': smoke,
        'scored_at': _utc_now(),
        'elapsed_seconds': elapsed,
        'scorer': {
            'dir': str(scorer_dir),
            'score_sha256': score_sha,
            'contract_sha256': contract_sha,
        },
        'gold': {
            'path': str(gold_path.relative_to(root)),
            'sha256': gold_sha,
            'rows': len(gold),
        },
        'predictions': {
            'path': str(pred_path.relative_to(root)),
            'sha256': pred_sha,
            'rows': len(predictions),
        },
        'metrics': metrics,
        'primary_tts_wer_by_language': (
            metrics.get('by_task', {}).get('tts', {})
            .get('primary_equal_config_wer_by_language', {})
        ),
    }
    write_json(output_path, result)
    if progress is not None:
        progress(json.dumps({
            'event': 'score_complete',
            'target': target,
            'smoke': smoke,
            'rows': len(gold),
            'per_config_wer': {
                config: values.get('wer')
                for config, values in metrics.get('per_config', {}).items()
            },
            'output': str(output_path),
        }, ensure_ascii=False))
    return result


__all__ = ['frozen_scoring_dir', 'load_frozen_scorer', 'score_target']
