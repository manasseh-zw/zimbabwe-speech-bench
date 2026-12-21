"""Per-system TTS synthesis runner.

Writes one ``synthesis/<system>.jsonl`` covering every frozen TTS gold row
(717 prompt rows + the shared clone reference row) and one float32 WAV per
successful prompt. Failed rows are explicit, with an empty hypothesis left for
the scoring stage; model-load failures abort the run instead of silently
producing an all-failed score.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .adapters import (
    create_adapter,
    environment_metadata,
    failure_record,
    clone_record,
    ok_record,
    write_wav,
)
from .protocol import sha256_file, safe_filename
from .release import (
    load_audio_map,
    load_gold,
    read_jsonl,
    work_root,
    write_json,
    write_jsonl,
)
from .systems import (
    clone_row,
    get_system,
    plan_generation,
    prompt_rows,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_existing(path: Path) -> dict:
    if not path.exists():
        return {}
    rows = read_jsonl(path)
    return {row['id']: row for row in rows}


def _compatible_ok(old: dict | None, spec: dict) -> bool:
    if not old or old.get('status') != 'ok':
        return False
    model = old.get('model') or {}
    settings = old.get('settings') or {}
    generation = dict(spec.get('generation') or {})
    return (
        model.get('repo') == spec.get('model_repo')
        and model.get('revision') == spec.get('model_revision')
        and model.get('code_revision') == spec.get('code_revision')
        and all(settings.get(key) == value for key, value in generation.items())
    )


def _summary(system: str, spec: dict, plan: dict, records: list[dict]) -> dict:
    by_status = {}
    by_config = {}
    for row in records:
        status = row.get('status') or 'unknown'
        by_status[status] = by_status.get(status, 0) + 1
        bucket = by_config.setdefault(row['config'], {
            'rows': 0, 'ok': 0, 'reference': 0, 'failed': 0,
            'failed_blocked': 0, 'failed_unsupported_language': 0,
            'other_failed': 0,
        })
        bucket['rows'] += 1
        if status in ('ok', 'reference'):
            bucket[status] += 1
        else:
            bucket['failed'] += 1
            kind = row.get('failure_kind')
            if kind == 'blocked':
                bucket['failed_blocked'] += 1
            elif kind == 'unsupported_language':
                bucket['failed_unsupported_language'] += 1
            else:
                bucket['other_failed'] += 1
    return {
        'system': system,
        'display_name': spec['display_name'],
        'rows': len(records),
        'by_status': by_status,
        'by_config': by_config,
        'plan_counts': plan['counts'],
        'blocked': plan['blocked'],
        'higgs_configuration': plan.get('higgs_configuration'),
    }


def run(root: Path, system: str, smoke: bool = False, env: dict | None = None,
        adapter_factory=create_adapter, wav_writer=write_wav,
        publish_fn=None, progress=print) -> dict:
    """Synthesize all rows for one system; resumable and fail-closed.

    ``adapter_factory`` and ``wav_writer`` are injectable for CPU-only tests.
    ``publish_fn`` is called periodically when the caller wants incremental S3
    persistence. No dataset or prediction file is modified.
    """
    root = Path(root)
    env = dict(os.environ if env is None else env)
    spec = get_system(system)
    gold_tts, _ = load_gold(root, smoke)
    clone = clone_row(gold_tts)
    prompts = prompt_rows(gold_tts)
    plan = plan_generation(system, prompts, env)
    out_root = work_root(root, smoke)
    audio_dir = out_root / 'audio' / system
    synthesis_dir = out_root / 'synthesis'
    synthesis_path = synthesis_dir / f'{system}.jsonl'
    config_path = synthesis_dir / f'{system}-config.json'
    existing = _load_existing(synthesis_path)
    audio_map = load_audio_map(root)

    records: dict[str, dict] = {}
    records[clone['id']] = clone_record(system, spec, clone, audio_map, root)

    for item in plan['plans']:
        if item['failure'] is not None:
            row = item['row']
            records[row['id']] = failure_record(
                system, spec, row, item['failure']['failure_kind'],
                item['failure']['error'],
            )

    todo = []
    for item in plan['plans']:
        if item['status'] != 'pending':
            continue
        row = item['row']
        old = existing.get(row['id'])
        if _compatible_ok(old, spec):
            old_audio = old.get('audio')
            if old_audio and (root / old_audio).exists():
                records[row['id']] = old
                continue
        todo.append(row)

    started = time.perf_counter()
    started_at = _utc_now()
    adapter = None
    if todo:
        clone_entry = audio_map[clone['id']]
        clone_path = root / clone_entry['path']
        # A model that cannot load must never be converted into 717 empty
        # hypotheses that look like measured performance.
        adapter = adapter_factory(
            system, root, clone_path, clone['text'], env)
        adapter.load()
        try:
            batch_size = max(1, int(getattr(adapter, 'batch_size', 1) or 1))
            use_batch = batch_size > 1 and hasattr(adapter, 'generate_batch')
            index = 0
            for start in range(0, len(todo), batch_size if use_batch else 1):
                chunk = todo[start:start + (batch_size if use_batch else 1)]
                if use_batch:
                    try:
                        outcomes = list(adapter.generate_batch(chunk))
                        if len(outcomes) != len(chunk):
                            raise RuntimeError(
                                f'generate_batch returned {len(outcomes)} outcomes '
                                f'for {len(chunk)} rows')
                    except Exception as exc:
                        outcomes = [exc for _ in chunk]
                else:
                    outcomes = []
                    for row in chunk:
                        try:
                            outcomes.append(adapter.generate(row))
                        except Exception as exc:
                            outcomes.append(exc)
                for row, outcome in zip(chunk, outcomes):
                    index += 1
                    if isinstance(outcome, BaseException):
                        records[row['id']] = failure_record(
                            system, spec, row, 'generation_error',
                            f'{type(outcome).__name__}: {outcome}',
                        )
                    else:
                        try:
                            audio, sample_rate, info = outcome
                            path = audio_dir / f'{safe_filename(row["id"])}.wav'
                            wav_writer(path, audio, sample_rate)
                            records[row['id']] = ok_record(
                                system, spec, row, path, root, audio, sample_rate, info)
                        except Exception as exc:
                            records[row['id']] = failure_record(
                                system, spec, row, 'generation_error',
                                f'{type(exc).__name__}: {exc}',
                            )
                    ordered = sorted(
                        records.values(), key=lambda r: (r['config'], r['id']))
                    write_jsonl(synthesis_path, ordered)
                    if progress is not None and (index % 10 == 0 or index == len(todo)):
                        progress(json.dumps({
                            'event': 'synthesis_progress',
                            'system': system,
                            'smoke': smoke,
                            'done': index,
                            'todo': len(todo),
                            'ok': sum(r.get('status') == 'ok' for r in records.values()),
                            'failed': sum(r.get('status') == 'failed' for r in records.values()),
                        }, ensure_ascii=False))
                    if publish_fn is not None and index % 25 == 0:
                        publish_fn()
        finally:
            try:
                adapter.close()
            except Exception:
                pass

    expected = {row['id'] for row in gold_tts}
    if set(records) != expected:
        missing = sorted(expected - set(records))
        extra = sorted(set(records) - expected)
        raise ValueError(
            f'{system} synthesis coverage mismatch: missing={missing[:5]} '
            f'extra={extra[:5]}'
        )
    ordered = sorted(records.values(), key=lambda r: (r['config'], r['id']))
    write_jsonl(synthesis_path, ordered)
    elapsed = time.perf_counter() - started
    summary = _summary(system, spec, plan, ordered)
    summary.update({
        'event': 'synthesis_complete',
        'smoke': smoke,
        'started_at': started_at,
        'finished_at': _utc_now(),
        'elapsed_seconds': elapsed,
        'environment': environment_metadata(),
        'source_sha256': {
            'adapters.py': sha256_file(Path(__file__).with_name('adapters.py')),
            'synthesize.py': sha256_file(Path(__file__)),
            'systems.py': sha256_file(Path(__file__).with_name('systems.py')),
            'protocol.py': sha256_file(Path(__file__).with_name('protocol.py')),
        },
    })
    write_json(config_path, {
        **summary,
        'spec': spec,
        'generation': spec.get('generation'),
        'root': str(root),
        'synthesis_path': str(synthesis_path),
    })
    if todo and not any(records[row['id']].get('status') == 'ok' for row in todo):
        raise RuntimeError(
            f'{system}: every one of {len(todo)} pending generation attempts '
            'failed; refusing to present this as a measured system'
        )
    if publish_fn is not None:
        publish_fn()
    return summary


__all__ = ['run']
