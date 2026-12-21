"""Paired utterance bootstrap analysis for Zimbabwe Speech Bench TTS.

Reported separately:
* human-reference Shona and Ndebele panels (primary) with paired resampling
  against the human-audio baseline and against Taura TTS 0.6B;
* text-only challenge panels (descriptive; provisional pending native review);
* the single shared clone-reference row (conditioning check, not synthesis).

No cross-language headline is computed. Failed synthesis rows remain in every
panel as empty hypotheses (all deletions), matching the frozen scorer.
"""
from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path

from .protocol import (
    BENCHMARK_REPO,
    BENCHMARK_REVISION,
    BOOTSTRAP_REPLICATES,
    CHALLENGE_CONFIGS,
    CLONE_REFERENCE_CONFIG,
    CLONE_REFERENCE_ID,
    HUMAN_REFERENCE_CONFIGS,
    NORMALIZATION_DESCRIPTION,
    RELEASE,
    SEED,
    TTS_CHALLENGE_ROWS,
    TTS_HUMAN_ROWS,
    bootstrap_seed,
    normalize_text,
    sha256_file,
)
from .release import (
    load_gold,
    read_jsonl,
    work_root,
    write_json,
)
from .systems import HUMAN_BASELINE_NAME, list_systems
from .inzwa import announced_asr_info


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _percentile_interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    low = ordered[min(n - 1, int(0.025 * n))]
    high = ordered[min(n - 1, int(0.975 * n))]
    return [float(low), float(high)]


def row_counts(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    """Return (WER numerator/denominator, CER numerator/denominator)."""
    from jiwer import process_characters, process_words

    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    words = process_words(ref, hyp)
    chars = process_characters(ref, hyp)
    return (
        words.substitutions + words.deletions + words.insertions,
        words.hits + words.substitutions + words.deletions,
        chars.substitutions + chars.deletions + chars.insertions,
        chars.hits + chars.substitutions + chars.deletions,
    )


def _rate(counts: list[tuple[int, int, int, int]], indices=None) -> dict:
    if indices is None:
        indices = range(len(counts))
    wer_num = wer_den = cer_num = cer_den = 0
    for index in indices:
        w_num, w_den, c_num, c_den = counts[index]
        wer_num += w_num
        wer_den += w_den
        cer_num += c_num
        cer_den += c_den
    return {
        'wer': (wer_num / wer_den) if wer_den else None,
        'cer': (cer_num / cer_den) if cer_den else None,
        'reference_words': wer_den,
        'reference_chars': cer_den,
        'word_errors': wer_num,
        'char_errors': cer_num,
    }


def _bootstrap(arrays: dict[str, list[tuple[int, int, int, int]]], n: int,
               replicates: int, seed: int) -> dict[str, dict[str, list[float]]]:
    if n <= 0:
        raise ValueError('Cannot bootstrap an empty panel')
    if replicates < 1:
        raise ValueError('replicates must be positive')
    rng = random.Random(seed)
    distributions = {
        system: {'wer': [], 'cer': []} for system in arrays
    }
    for _ in range(replicates):
        indices = rng.choices(range(n), k=n)
        for system, counts in arrays.items():
            rates = _rate(counts, indices)
            if rates['wer'] is not None:
                distributions[system]['wer'].append(rates['wer'])
            if rates['cer'] is not None:
                distributions[system]['cer'].append(rates['cer'])
    return distributions


def _metric_block(counts, distributions, system, **extra) -> dict:
    full = _rate(counts)
    result = {
        'estimate': {
            'wer': full['wer'],
            'cer': full['cer'],
            'reference_words': full['reference_words'],
            'reference_chars': full['reference_chars'],
        },
        'wer': {
            'estimate': full['wer'],
            'ci95': _percentile_interval(distributions[system]['wer']),
        },
        'cer': {
            'estimate': full['cer'],
            'ci95': _percentile_interval(distributions[system]['cer']),
        },
    }
    result.update(extra)
    return result


def _paired_delta(system: str, baseline: str,
                  distributions: dict[str, dict[str, list[float]]],
                  full_rates: dict[str, dict]) -> dict:
    # Positive delta means the system has higher (worse) error than the baseline.
    result = {}
    for metric in ('wer', 'cer'):
        values = [
            a - b for a, b in zip(
                distributions[system][metric], distributions[baseline][metric])
        ]
        result[metric] = {
            'estimate': (
                full_rates[system][metric] - full_rates[baseline][metric]
                if full_rates[system][metric] is not None
                and full_rates[baseline][metric] is not None else None
            ),
            'ci95': _percentile_interval(values),
            'sign': 'system_minus_baseline_positive_is_worse',
            'baseline': baseline,
        }
    return result


def _load_predictions(path: Path, gold_ids: set[str]) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f'Missing predictions: {path}')
    rows = read_jsonl(path)
    result = {}
    for row in rows:
        rid = row.get('id')
        if rid in result:
            raise ValueError(f'Duplicate prediction ID in {path}: {rid}')
        result[rid] = row
    if set(result) != gold_ids:
        raise ValueError(
            f'{path} coverage mismatch: missing={len(gold_ids - set(result))} '
            f'extra={len(set(result) - gold_ids)}'
        )
    return result


def _supported_language(system: str, language: str) -> bool:
    if system == HUMAN_BASELINE_NAME:
        return True
    from .systems import get_system

    return language in get_system(system)['supported_languages']


def _panel_arrays(gold_rows: list[dict], predictions: dict[str, dict[str, dict]],
                  systems: list[str]) -> tuple[list[str], dict[str, list[tuple]]]:
    ids = [row['id'] for row in sorted(gold_rows, key=lambda r: r['id'])]
    arrays = {}
    for system in systems:
        preds = predictions[system]
        counts = []
        for row in sorted(gold_rows, key=lambda r: r['id']):
            pred = preds[row['id']]
            hypothesis = pred.get('hypothesis')
            if not isinstance(hypothesis, str):
                raise ValueError(
                    f'Non-string hypothesis for {system}/{row["id"]}')
            counts.append(row_counts(row['text'], hypothesis))
        arrays[system] = counts
    return ids, arrays


def _panel_metadata(gold_rows: list[dict], predictions: dict[str, dict[str, dict]],
                    systems: list[str]) -> dict:
    language = gold_rows[0]['language'] if gold_rows else None
    result = {}
    for system in systems:
        preds = predictions[system]
        failed = sum(preds[row['id']].get('status') == 'failed' for row in gold_rows)
        empty = sum(
            not normalize_text(preds[row['id']].get('hypothesis') or '')
            for row in gold_rows
        )
        if system == HUMAN_BASELINE_NAME:
            modes = Counter('human_reference' for _ in gold_rows)
            native_rows = len(gold_rows)
        else:
            modes = Counter(
                preds[row['id']].get('language_mode') or 'unspecified'
                for row in gold_rows
            )
            native_rows = modes.get('native', 0)
        result[system] = {
            'rows': len(gold_rows),
            'supported_language': _supported_language(system, language),
            'language_modes': dict(sorted(modes.items())),
            'native_language_rows': native_rows,
            'fallback_or_unnative_rows': len(gold_rows) - native_rows,
            'failed_requests': failed,
            'empty_hypotheses': empty,
            'all_rows_failed': failed == len(gold_rows),
        }
    return result


def _analyze_panel(gold_rows: list[dict], predictions: dict[str, dict[str, dict]],
                   systems: list[str], replicates: int,
                   include_baselines: bool) -> dict:
    _, arrays = _panel_arrays(gold_rows, predictions, systems)
    seed = bootstrap_seed(gold_rows[0]['config'])
    distributions = _bootstrap(
        arrays, n=len(gold_rows), replicates=replicates, seed=seed)
    full_rates = {system: _rate(arrays[system]) for system in systems}
    metadata = _panel_metadata(gold_rows, predictions, systems)
    result = {
        'rows': len(gold_rows),
        'config': gold_rows[0]['config'],
        'language': gold_rows[0]['language'],
        'bootstrap_seed': seed,
        'bootstrap_replicates': replicates,
        'systems': {},
        'paired': {},
    }
    for system in systems:
        result['systems'][system] = _metric_block(
            arrays[system], distributions, system, **metadata[system])
    if include_baselines:
        paired = {}
        for system in systems:
            entry = {}
            if system != HUMAN_BASELINE_NAME and HUMAN_BASELINE_NAME in systems:
                entry['vs_human'] = _paired_delta(
                    system, HUMAN_BASELINE_NAME, distributions, full_rates)
            if system != 'taura_tts_0_6b' and 'taura_tts_0_6b' in systems:
                entry['vs_taura_tts_0_6b'] = _paired_delta(
                    system, 'taura_tts_0_6b', distributions, full_rates)
            if entry:
                paired[system] = entry
        result['paired'] = paired
    return result


def run(root: Path, smoke: bool = False, replicates: int = BOOTSTRAP_REPLICATES,
        targets: list[str] | None = None, force: bool = False,
        progress=print) -> dict:
    root = Path(root)
    out_root = work_root(root, smoke)
    output_path = out_root / 'analysis.json'
    gold_tts, gold_human = load_gold(root, smoke)
    if len(gold_tts) == 0 or len(gold_human) == 0:
        raise ValueError('Empty gold files')
    tts_by_id = {row['id']: row for row in gold_tts}
    human_by_id = {row['id']: row for row in gold_human}
    systems = (
        list(targets) if targets is not None
        else list(list_systems()) + [HUMAN_BASELINE_NAME]
    )
    if HUMAN_BASELINE_NAME not in systems:
        raise ValueError('Human baseline predictions are required for analysis')
    predictions = {}
    for target in systems:
        gold_ids = (set(human_by_id) if target == HUMAN_BASELINE_NAME
                    else set(tts_by_id))
        predictions[target] = _load_predictions(
            out_root / 'predictions' / f'{target}.jsonl', gold_ids)
    prediction_hashes = {
        target: sha256_file(out_root / 'predictions' / f'{target}.jsonl')
        for target in systems
    }
    gold_hashes = {
        'tts': sha256_file(root / ('smoke/gold_tts.jsonl' if smoke else 'gold_tts.jsonl')),
        'human': sha256_file(root / ('smoke/gold_human.jsonl' if smoke else 'gold_human.jsonl')),
    }
    if output_path.exists() and not force:
        existing = json.loads(output_path.read_text())
        if (existing.get('smoke') == smoke
                and existing.get('protocol', {}).get('bootstrap_replicates') == replicates
                and existing.get('predictions_sha256') == prediction_hashes
                and existing.get('gold_sha256') == gold_hashes):
            if progress is not None:
                progress(json.dumps({
                    'event': 'analysis_reused', 'smoke': smoke,
                    'output': str(output_path),
                }, ensure_ascii=False))
            return existing
        raise FileExistsError(
            f'Preserve previous analysis output with different inputs, refusing overwrite: {output_path}')

    started = time.perf_counter()
    human_reference = {}
    for config in HUMAN_REFERENCE_CONFIGS:
        rows = [row for row in gold_tts if row['config'] == config]
        if not rows:
            continue
        human_reference[config] = _analyze_panel(
            rows, predictions, systems, replicates, include_baselines=True)

    challenge_systems = [
        target for target in systems if target != HUMAN_BASELINE_NAME
    ]
    challenge = {}
    for config in CHALLENGE_CONFIGS:
        rows = [row for row in gold_tts if row['config'] == config]
        if not rows:
            continue
        challenge[config] = _analyze_panel(
            rows, predictions, challenge_systems, replicates,
            include_baselines=False)

    clone_rows = [row for row in gold_tts if row['config'] == CLONE_REFERENCE_CONFIG]
    clone_reference = {'rows': len(clone_rows)}
    if len(clone_rows) == 1 and clone_rows[0]['id'] == CLONE_REFERENCE_ID:
        row = clone_rows[0]
        clone_systems = {}
        for system in systems:
            pred = (predictions[system].get(row['id']) if system != HUMAN_BASELINE_NAME
                    else predictions[HUMAN_BASELINE_NAME].get(row['id']))
            if pred is None:
                raise ValueError(f'Missing clone prediction for {system}')
            counts = row_counts(row['text'], pred.get('hypothesis') or '')
            rates = _rate([counts])
            clone_systems[system] = {
                'status': pred.get('status'),
                'failure_kind': pred.get('failure_kind'),
                'hypothesis': pred.get('hypothesis'),
                'wer': rates['wer'],
                'cer': rates['cer'],
                'reference_words': rates['reference_words'],
                'reference_chars': rates['reference_chars'],
            }
        clone_reference.update({
            'id': row['id'],
            'text': row['text'],
            'systems': clone_systems,
        })

    notes = [
        'Human-reference Shona and Ndebele panels are reported separately; '
        'no combined cross-language headline is defined.',
        'Challenge panels are text-only prompts without human reference audio; '
        'source challenge rows were LLM-reviewed and drafted challenge rows were '
        'LLM-drafted, both without native-speaker review (llm_reviewed_no_native_'
        'review / llm_drafted_no_native_review), so these metrics are provisional '
        'diagnostics, not native-validated results.',
        'Rows a system explicitly refuses or fails are kept as empty '
        'hypotheses (all deletions), so all_rows_failed=true indicates no '
        'measured synthesis coverage for that panel.',
        'Paired bootstrap resamples the same sentence indices across systems '
        'within each panel; intervals are descriptive 95% percentile intervals.',
        'The clone-reference row is the shared conditioning reference audio, '
        'not a synthesized output; it is excluded from human-reference panels '
        'and reported separately.',
        'Unsupported-language rows are attempted only through each model\'s '
        'documented fallback/auto mode and every model prediction records language_mode, '
        'language_requested and text_frontend; native_language_rows counts only '
        'mode=native rows. Non-native/fallback rows are not native support evidence.',
        'WER/CER come from frozen Inzwa ASR on generated or human audio; they '
        'measure automatic intelligibility, not naturalness or speaker similarity.',
    ]
    analysis = {
        'event': 'analysis_complete',
        'smoke': smoke,
        'generated_at': _utc_now(),
        'elapsed_seconds': time.perf_counter() - started,
        'protocol': {
            'release': RELEASE,
            'benchmark_repo': BENCHMARK_REPO,
            'benchmark_revision': BENCHMARK_REVISION,
            'normalization': NORMALIZATION_DESCRIPTION,
            'seed': SEED,
            'bootstrap_replicates': replicates,
            'bootstrap_unit': 'utterance',
            'bootstrap_seed_rule': 'SHA-256("42:bootstrap:<config>") first 8 bytes',
            'paired_resampling': 'same bootstrap indices shared across systems within each config',
            'displayed_metrics': ['WER', 'CER'],
            'cross_language_headline': None,
            'asr': announced_asr_info(),
            'human_reference_rows': TTS_HUMAN_ROWS,
            'challenge_rows': TTS_CHALLENGE_ROWS,
            'clone_reference_rows': 1,
        },
        'human_reference': human_reference,
        'challenge': challenge,
        'clone_reference': clone_reference,
        'notes': notes,
        'predictions_sha256': prediction_hashes,
        'gold_sha256': gold_hashes,
    }
    write_json(output_path, analysis)
    if progress is not None:
        progress(json.dumps({
            'event': 'analysis_summary',
            'smoke': smoke,
            'output': str(output_path),
            'human_reference_wer': {
                config: {
                    system: values['estimate']['wer']
                    for system, values in panel['systems'].items()
                }
                for config, panel in human_reference.items()
            },
            'challenge_wer': {
                config: {
                    system: values['estimate']['wer']
                    for system, values in panel['systems'].items()
                }
                for config, panel in challenge.items()
            },
        }, ensure_ascii=False))
    return analysis


__all__ = ['row_counts', 'run']
