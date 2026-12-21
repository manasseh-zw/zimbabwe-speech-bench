"""Frozen Inzwa ASR scoring for generated TTS audio and human references.

Recognizer: ``Teleagents/inzwa-asr-0.6b`` @ ``28d2f3f9525e9854411089a5d25968560e4c681e``
with FP32 weights, greedy CTC decoding (``argmax(-1)``), upstream audio
resampled explicitly to 16 kHz. The same recognizer and normalization score
every system, the 600 human-reference clips and the single shared clone row.

A failed synthesis row is scored as an empty hypothesis (all deletions), never
dropped. The clone reference row is a shared ASR prediction of the frozen
reference audio, cached once across systems; it is reported separately.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .adapters import environment_metadata
from .protocol import (
    ASR_DECODE,
    ASR_DTYPE,
    ASR_REPO,
    ASR_REVISION,
    ASR_SAMPLE_RATE,
    NORMALIZATION_DESCRIPTION,
    CLONE_REFERENCE_ID,
    sha256_file,
)
from .release import (
    load_audio_map,
    load_gold,
    read_jsonl,
    work_root,
    write_json,
    write_jsonl,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def announced_asr_info() -> dict:
    return {
        'repo': ASR_REPO,
        'revision': ASR_REVISION,
        'dtype': ASR_DTYPE,
        'decode': ASR_DECODE,
        'sample_rate': ASR_SAMPLE_RATE,
        'normalization': NORMALIZATION_DESCRIPTION,
    }


class InzwaScorer:
    """Frozen greedy CTC recognizer, FP32 parameters, CUDA inference."""

    def __init__(self, device: str = 'cuda'):
        import torch
        from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available for frozen Inzwa scoring')
        if self.device.type == 'cuda':
            # Frozen protocol is FP32 inference, not TF32 tensor-core math.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision('highest')
        self.processor = Wav2Vec2BertProcessor.from_pretrained(
            ASR_REPO, revision=ASR_REVISION)
        self.model = Wav2Vec2BertForCTC.from_pretrained(
            ASR_REPO, revision=ASR_REVISION, torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).float().to(self.device).eval()
        if any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise RuntimeError('Inzwa parameters are not float32')
        if getattr(self.processor.feature_extractor, 'sampling_rate', None) != ASR_SAMPLE_RATE:
            raise RuntimeError('Inzwa feature extractor sampling rate changed')
        tokenizer = self.processor.tokenizer
        if getattr(tokenizer, 'word_delimiter_token', None) != '|':
            raise RuntimeError('Inzwa tokenizer word delimiter changed')
        if type(self.model).__name__ != 'Wav2Vec2BertForCTC':
            raise RuntimeError('Inzwa model class changed')

    def info(self) -> dict:
        return {
            **announced_asr_info(),
            'model_class': type(self.model).__name__,
            'processor_class': type(self.processor).__name__,
            'torch_version': str(self.torch.__version__),
            'torch_cuda': self.torch.version.cuda,
            'device': str(self.device),
            'gpu': (self.torch.cuda.get_device_name(0)
                    if self.torch.cuda.is_available() else None),
        }

    def transcribe_file(self, path: Path) -> str:
        import numpy as np
        import soundfile as sf
        import torchaudio

        audio, rate = sf.read(str(path), dtype='float32', always_2d=True)
        audio = audio.mean(axis=1).astype('float32')
        if rate != ASR_SAMPLE_RATE:
            audio = torchaudio.functional.resample(
                self.torch.from_numpy(audio), int(rate), ASR_SAMPLE_RATE
            ).numpy().astype('float32')
        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError(f'Invalid audio for ASR: {path}')
        return self.transcribe_waveform(audio)

    def transcribe_waveform(self, waveform, sample_rate: int = ASR_SAMPLE_RATE) -> str:
        if sample_rate != ASR_SAMPLE_RATE:
            raise ValueError(f'Expected {ASR_SAMPLE_RATE} Hz audio, got {sample_rate}')
        import torch

        inputs = self.processor(
            waveform,
            sampling_rate=ASR_SAMPLE_RATE,
            return_tensors='pt',
            return_attention_mask=True,
        )
        inputs = {
            key: (value.to(self.device, dtype=torch.float32)
                  if value.is_floating_point() else value.to(self.device))
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        lengths = self.model._get_feat_extract_output_lengths(
            inputs['attention_mask'].sum(-1))
        length = int(lengths.reshape(-1)[0]) if hasattr(lengths, 'reshape') else int(lengths)
        ids = logits.argmax(-1).cpu()
        if length <= 0:
            return ''
        return self.processor.tokenizer.decode(ids[0, :length]).strip()


def _base_prediction(row: dict, asr_info: dict) -> dict:
    return {
        'id': row['id'],
        'config': row['config'],
        'language': row['language'],
        'domain': row.get('domain'),
        'text': row['text'],
        'hypothesis': '',
        'status': 'failed',
        'failure_kind': None,
        'error': None,
        'audio': None,
        'audio_sha256': None,
        'synthesis_status': None,
        'synthesis_failure_kind': None,
        'asr': asr_info,
        'normalization': NORMALIZATION_DESCRIPTION,
    }


SYNTHESIS_METADATA_KEYS = (
    'language_mode',
    'language_requested',
    'language_argument',
    'language_hint',
    'g2p_language',
    'text_frontend',
    'reference_text_mode',
    'settings',
)


def _synthesis_metadata(synthesis: dict | None) -> dict:
    if not synthesis:
        return {}
    return {key: synthesis.get(key) for key in SYNTHESIS_METADATA_KEYS
            if key in synthesis}


def _reference_prediction(row: dict, audio_entry: dict, transcript: str,
                          asr_info: dict) -> dict:
    record = _base_prediction(row, asr_info)
    record.update({
        'hypothesis': transcript,
        'status': 'reference',
        'audio': audio_entry['path'],
        'audio_sha256': audio_entry['sha256'],
        'synthesis_status': 'reference',
        'synthesis_failure_kind': None,
    })
    return record


def _failed_prediction(row: dict, asr_info: dict, failure_kind: str,
                       error: str, audio: str | None = None,
                       audio_sha256: str | None = None,
                       synthesis_status: str | None = None) -> dict:
    record = _base_prediction(row, asr_info)
    record.update({
        'failure_kind': failure_kind,
        'error': error,
        'audio': audio,
        'audio_sha256': audio_sha256,
        'synthesis_status': synthesis_status,
    })
    return record


def _reuse_existing(old: dict | None, asr_info: dict, audio_sha256: str | None,
                    allowed_status: tuple[str, ...]) -> str | None:
    if not old or old.get('status') not in allowed_status:
        return None
    if not isinstance(old.get('hypothesis'), str):
        return None
    old_asr = old.get('asr') or {}
    for key in ('repo', 'revision', 'dtype', 'decode', 'sample_rate'):
        if old_asr.get(key) != asr_info.get(key):
            return None
    if audio_sha256 is not None and old.get('audio_sha256') != audio_sha256:
        return None
    return old['hypothesis']


def assemble_predictions(gold_rows: list[dict], synthesis_by_id: dict,
                         clone_id: str, clone_transcript: str, transcribe,
                         root: Path, asr_info: dict,
                         existing_by_id: dict | None = None) -> list[dict]:
    """Assemble full-coverage system predictions from synthesis records.

    Every gold row appears exactly once. A missing/failed synthesis row is a
    ``failed`` prediction with an empty hypothesis. The clone reference row is a
    shared ``reference`` transcript, not a model synthesis.
    """
    root = Path(root)
    existing_by_id = existing_by_id or {}
    records = []
    for row in sorted(gold_rows, key=lambda r: (r['config'], r['id'])):
        rid = row['id']
        if rid == clone_id:
            audio_entry = row.get('_audio_entry')
            if audio_entry is None:
                raise ValueError('Clone reference prediction needs its audio entry')
            records.append(_reference_prediction(
                row, audio_entry, clone_transcript, asr_info))
            continue
        synthesis = synthesis_by_id.get(rid)
        old = existing_by_id.get(rid)
        if synthesis is None:
            records.append(_failed_prediction(
                row, asr_info, 'missing_synthesis',
                'No synthesis record for this gold row'))
            continue
        synthesis_status = synthesis.get('status')
        if synthesis_status != 'ok':
            failed = _failed_prediction(
                row, asr_info,
                synthesis.get('failure_kind') or 'synthesis_failed',
                synthesis.get('error') or f'Synthesis status {synthesis_status!r}',
                audio=synthesis.get('audio'),
                synthesis_status=synthesis_status,
            )
            failed.update(_synthesis_metadata(synthesis))
            records.append(failed)
            continue
        audio_rel = synthesis.get('audio')
        if not audio_rel:
            records.append(_failed_prediction(
                row, asr_info, 'missing_audio',
                'Synthesis status ok but no audio path was recorded',
                synthesis_status=synthesis_status,
            ))
            continue
        audio_path = root / audio_rel
        if not audio_path.exists():
            records.append(_failed_prediction(
                row, asr_info, 'missing_audio',
                f'Synthesized WAV missing: {audio_rel}',
                audio=audio_rel, synthesis_status=synthesis_status,
            ))
            continue
        audio_sha = sha256_file(audio_path)
        reused = _reuse_existing(old, asr_info, audio_sha, ('ok',))
        if reused is not None:
            record = _base_prediction(row, asr_info)
            record.update({
                'hypothesis': reused,
                'status': 'ok',
                'audio': audio_rel,
                'audio_sha256': audio_sha,
                'synthesis_status': synthesis_status,
                'synthesis_failure_kind': synthesis.get('failure_kind'),
            })
            record.update(_synthesis_metadata(synthesis))
            records.append(record)
            continue
        try:
            hypothesis = transcribe(audio_path)
            record = _base_prediction(row, asr_info)
            record.update({
                'hypothesis': str(hypothesis),
                'status': 'ok',
                'audio': audio_rel,
                'audio_sha256': audio_sha,
                'synthesis_status': synthesis_status,
                'synthesis_failure_kind': synthesis.get('failure_kind'),
            })
            record.update(_synthesis_metadata(synthesis))
            records.append(record)
        except Exception as exc:
            records.append(_failed_prediction(
                row, asr_info, 'asr_error',
                f'{type(exc).__name__}: {exc}',
                audio=audio_rel, audio_sha256=audio_sha,
                synthesis_status=synthesis_status,
            ))
    return records


def assemble_human_predictions(gold_rows: list[dict], audio_map: dict,
                               clone_id: str, clone_transcript: str,
                               transcribe, root: Path, asr_info: dict,
                               existing_by_id: dict | None = None) -> list[dict]:
    root = Path(root)
    existing_by_id = existing_by_id or {}
    records = []
    for row in sorted(gold_rows, key=lambda r: (r['config'], r['id'])):
        rid = row['id']
        entry = audio_map.get(rid)
        if entry is None:
            records.append(_failed_prediction(
                row, asr_info, 'missing_audio',
                'Gold human-reference row has no hydrated audio entry'))
            continue
        if rid == clone_id:
            records.append(_reference_prediction(
                row, entry, clone_transcript, asr_info))
            continue
        audio_path = root / entry['path']
        if not audio_path.exists():
            records.append(_failed_prediction(
                row, asr_info, 'missing_audio',
                f'Human-reference audio missing: {entry["path"]}',
                audio=entry['path'], audio_sha256=entry['sha256'],
                synthesis_status='human_reference',
            ))
            continue
        reused = _reuse_existing(
            existing_by_id.get(rid), asr_info, entry['sha256'], ('ok',))
        if reused is not None:
            record = _base_prediction(row, asr_info)
            record.update({
                'hypothesis': reused,
                'status': 'ok',
                'audio': entry['path'],
                'audio_sha256': entry['sha256'],
                'synthesis_status': 'human_reference',
            })
            records.append(record)
            continue
        try:
            hypothesis = transcribe(audio_path)
            record = _base_prediction(row, asr_info)
            record.update({
                'hypothesis': str(hypothesis),
                'status': 'ok',
                'audio': entry['path'],
                'audio_sha256': entry['sha256'],
                'synthesis_status': 'human_reference',
            })
            records.append(record)
        except Exception as exc:
            records.append(_failed_prediction(
                row, asr_info, 'asr_error',
                f'{type(exc).__name__}: {exc}',
                audio=entry['path'], audio_sha256=entry['sha256'],
                synthesis_status='human_reference',
            ))
    return records


def shared_clone_transcript(out_root: Path, audio_map: dict, clone_id: str,
                            transcribe, asr_info: dict, root: Path) -> tuple[str, dict]:
    """Transcribe the frozen clone reference once and cache across systems."""
    out_root = Path(out_root)
    cache_path = out_root / 'predictions' / '_shared_clone.json'
    entry = audio_map[clone_id]
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if (cached.get('id') == clone_id
                and cached.get('audio_sha256') == entry['sha256']
                and cached.get('asr', {}).get('repo') == asr_info['repo']
                and cached.get('asr', {}).get('revision') == asr_info['revision']
                and isinstance(cached.get('hypothesis'), str)):
            return cached['hypothesis'], cached
    clone_path = Path(root) / entry['path']
    hypothesis = transcribe(clone_path)
    payload = {
        'id': clone_id,
        'audio': entry['path'],
        'audio_sha256': entry['sha256'],
        'hypothesis': str(hypothesis),
        'asr': asr_info,
        'created_at': _utc_now(),
    }
    write_json(cache_path, payload)
    return payload['hypothesis'], payload


def _summary(target: str, records: list[dict], elapsed: float) -> dict:
    by_status = {}
    failures = {}
    for row in records:
        status = row['status']
        by_status[status] = by_status.get(status, 0) + 1
        if status == 'failed':
            kind = row.get('failure_kind') or 'unknown'
            failures[kind] = failures.get(kind, 0) + 1
    return {
        'target': target,
        'rows': len(records),
        'by_status': by_status,
        'failures': failures,
        'empty_hypotheses': sum(not row.get('hypothesis') for row in records),
        'elapsed_seconds': elapsed,
    }


def run(root: Path, target: str, smoke: bool = False, scorer=None,
        transcribe=None, env: dict | None = None, publish_fn=None,
        progress=print) -> dict:
    """Transcribe generated (system) or human-reference audio for one target."""
    root = Path(root)
    out_root = work_root(root, smoke)
    started = time.perf_counter()
    started_at = _utc_now()
    if scorer is None and transcribe is None:
        scorer = InzwaScorer()
        transcribe = scorer.transcribe_file
        asr_info = scorer.info()
    else:
        if scorer is not None:
            asr_info = scorer.info()
        else:
            asr_info = announced_asr_info()
    if transcribe is None:
        raise ValueError('A transcribe callable is required')

    audio_map = load_audio_map(root)
    clone_transcript, clone_cache = shared_clone_transcript(
        out_root, audio_map, CLONE_REFERENCE_ID, transcribe, asr_info, root)

    predictions_dir = out_root / 'predictions'
    predictions_path = predictions_dir / f'{target}.jsonl'
    existing = {}
    if predictions_path.exists():
        existing = {row['id']: row for row in read_jsonl(predictions_path)}

    if target == 'human':
        _, gold_rows = load_gold(root, smoke)
        missing_clone = [r for r in gold_rows if r['id'] == CLONE_REFERENCE_ID]
        if len(missing_clone) != 1:
            raise ValueError('gold_human must contain exactly one clone reference row')
        for row in gold_rows:
            if row['id'] == CLONE_REFERENCE_ID:
                row['_audio_entry'] = audio_map[row['id']]
        records = assemble_human_predictions(
            [r for r in gold_rows if r['id'] != CLONE_REFERENCE_ID],
            audio_map, CLONE_REFERENCE_ID, clone_transcript, transcribe,
            root, asr_info, existing,
        )
        # Insert the shared reference row using the same record shape.
        ref_row = missing_clone[0]
        reference = _reference_prediction(
            ref_row, audio_map[ref_row['id']], clone_transcript, asr_info)
        records.append(reference)
        records.sort(key=lambda r: (r['config'], r['id']))
    else:
        gold_tts, _ = load_gold(root, smoke)
        synthesis_path = out_root / 'synthesis' / f'{target}.jsonl'
        if not synthesis_path.exists():
            raise FileNotFoundError(
                f'Missing synthesis records for {target}: {synthesis_path}')
        synthesis_rows = read_jsonl(synthesis_path)
        synthesis_by_id = {}
        for row in synthesis_rows:
            if row['id'] in synthesis_by_id:
                raise ValueError('Duplicate synthesis ID: ' + row['id'])
            synthesis_by_id[row['id']] = row
        gold_ids = {r['id'] for r in gold_tts}
        if set(synthesis_by_id) != gold_ids:
            raise ValueError(
                f'Synthesis coverage mismatch for {target}: '
                f'missing={len(gold_ids - set(synthesis_by_id))} '
                f'extra={len(set(synthesis_by_id) - gold_ids)}')
        prepared = []
        for row in gold_tts:
            item = dict(row)
            if item['id'] == CLONE_REFERENCE_ID:
                item['_audio_entry'] = audio_map[item['id']]
            prepared.append(item)
        records = assemble_predictions(
            prepared, synthesis_by_id, CLONE_REFERENCE_ID, clone_transcript,
            transcribe, root, asr_info, existing,
        )

    gold_ids = ({r['id'] for r in load_gold(root, smoke)[1]} if target == 'human'
                else {r['id'] for r in load_gold(root, smoke)[0]})
    record_ids = {r['id'] for r in records}
    if record_ids != gold_ids:
        raise ValueError(
            f'{target} prediction coverage mismatch: '
            f'missing={sorted(gold_ids - record_ids)[:5]} '
            f'extra={sorted(record_ids - gold_ids)[:5]}')
    write_jsonl(predictions_path, records)
    elapsed = time.perf_counter() - started
    summary = _summary(target, records, elapsed)
    summary.update({
        'event': 'asr_complete',
        'smoke': smoke,
        'started_at': started_at,
        'finished_at': _utc_now(),
        'asr': asr_info,
        'clone_reference': {
            'id': CLONE_REFERENCE_ID,
            'hypothesis': clone_transcript,
            'cache': clone_cache,
        },
        'environment': environment_metadata(),
        'predictions': str(predictions_path),
    })
    config_path = out_root / 'asr' / f'{target}-config.json'
    write_json(config_path, summary)
    if publish_fn is not None:
        publish_fn()
    if progress is not None:
        progress(json.dumps({'event': 'asr_summary', **summary}, ensure_ascii=False))
    return summary


__all__ = [
    'InzwaScorer', 'announced_asr_info', 'assemble_human_predictions',
    'assemble_predictions', 'run', 'shared_clone_transcript',
]
