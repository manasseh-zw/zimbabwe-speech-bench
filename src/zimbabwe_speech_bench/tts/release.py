"""S3 hydration and integrity verification for Zimbabwe Speech Bench TTS release.

Only the pinned release metadata and the eleven TTS Parquet files are read from S3.
The immutable dataset/Hub package is never modified. All derived evaluation
artifacts stay under the local/remote evaluation run root.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

from .protocol import (
    BENCHMARK_REPO,
    BENCHMARK_REVISION,
    CHALLENGE_CONFIGS,
    CLONE_REFERENCE_CONFIG,
    CLONE_REFERENCE_ID,
    CLONE_REFERENCE_SAMPLE_RATE,
    CLONE_REFERENCE_SHA256,
    CLONE_REFERENCE_TEXT,
    CORE_COLUMNS,
    HUMAN_REFERENCE_CONFIGS,
    HUMAN_SOURCE_SAMPLE_RATE,
    PACKAGE_PREFIX,
    READY_KEY,
    READY_SHA256,
    RELEASE,
    RELEASE_FILE_PINS,
    S3_BUCKET,
    SMOKE_ROWS_PER_CONFIG,
    TOTAL_MANIFEST_ROWS,
    TTS_CHALLENGE_ROWS,
    TTS_CLONE_ROWS,
    TTS_CONFIG_SPECS,
    TTS_HUMAN_ROWS,
    TTS_PARQUET_PINS,
    TTS_TOTAL_ROWS,
    sha256_bytes,
    sha256_file,
    text_sha256,
)

PATH_TO_CONFIG = {
    path: config
    for config, spec in TTS_CONFIG_SPECS.items()
    for path in spec['files']
}
HUMAN_REFERENCE_IDS_PREFIX = ('tts-sna-human:', 'tts-nde-human:')
CHALLENGE_CONFIG_LANGUAGE = {
    'tts_sna_kwayedza': 'sna',
    'tts_nde_umthunywa': 'nde',
    'tts_sna_code_switch': 'sna',
    'tts_eng_news': 'eng',
    'tts_sna_drafted_challenge': 'sna',
    'tts_nde_drafted_challenge': 'nde',
}
HUMAN_CONFIG_LANGUAGE = {
    'tts_sna_human_reference': 'sna',
    'tts_nde_human_reference': 'nde',
}


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows)
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def verify_ready_bytes(payload: bytes) -> dict:
    """Verify READY.json against its pinned SHA and frozen release expectations."""
    actual = sha256_bytes(payload)
    if actual != READY_SHA256:
        raise ValueError(f'READY.json SHA mismatch: {actual} != {READY_SHA256}')
    ready = json.loads(payload.decode('utf-8'))
    if ready.get('release') != RELEASE or ready.get('schema_revision') != RELEASE:
        raise ValueError('Unexpected READY release/schema revision')
    expected_scalars = {
        'rows': TOTAL_MANIFEST_ROWS,
        'text_only_rows': TTS_CHALLENGE_ROWS,
        'asr_clips': 3429,
        'tts_human_clips': TTS_HUMAN_ROWS,
        'tts_human_hours': None,
        'manifest_sha256': RELEASE_FILE_PINS['manifest.jsonl'],
        'selection_sha256': RELEASE_FILE_PINS['selection.json'],
        'tts_panels_sha256': RELEASE_FILE_PINS['tts_panels.json'],
    }
    for key, value in expected_scalars.items():
        if key == 'tts_human_hours':
            actual_hours = ready.get(key)
            if not isinstance(actual_hours, (int, float)) or not math.isclose(
                actual_hours, 2.845205295138889, rel_tol=0, abs_tol=1e-9
            ):
                raise ValueError('Unexpected READY tts_human_hours')
            continue
        if ready.get(key) != value:
            raise ValueError(f'Unexpected READY {key}: {ready.get(key)!r}')
    if ready.get('audio_rows') != TOTAL_MANIFEST_ROWS - TTS_CHALLENGE_ROWS:
        raise ValueError('Unexpected READY audio_rows')
    if ready.get('cpu_only') is not True:
        raise ValueError('READY must record cpu_only=true packaging')
    files = ready.get('files')
    if not isinstance(files, dict):
        raise ValueError('READY files map missing')
    for name, digest in RELEASE_FILE_PINS.items():
        if files.get(name) != digest:
            raise ValueError(f'READY metadata pin mismatch for {name}')
    for path in TTS_PARQUET_PINS:
        if files.get(path) != TTS_PARQUET_PINS[path]:
            raise ValueError(f'READY TTS parquet pin mismatch for {path}')
    configs = ready.get('configs')
    if not isinstance(configs, dict):
        raise ValueError('READY configs map missing')
    for config, spec in TTS_CONFIG_SPECS.items():
        entry = configs.get(config)
        if not isinstance(entry, dict):
            raise ValueError(f'READY missing TTS config {config}')
        if entry.get('clips') != spec['rows']:
            raise ValueError(f'READY clip count mismatch for {config}')
        if entry.get('task') != 'tts':
            raise ValueError(f'READY task mismatch for {config}')
        if entry.get('role') != spec['role']:
            raise ValueError(f'READY role mismatch for {config}')
        if config == CLONE_REFERENCE_CONFIG:
            if not math.isclose(entry.get('hours', -1), 0.0016623, abs_tol=1e-5):
                raise ValueError('Unexpected READY clone-reference duration')
        elif spec['role'] in ('human_reference', 'sourced_challenge',
                              'supplemental_challenge', 'drafted_challenge'):
            if entry.get('clips', 0) <= 0:
                raise ValueError(f'Empty READY config {config}')
    return ready


def parse_manifest_bytes(payload: bytes) -> list[dict]:
    """Verify pinned manifest hash and basic structure, returning all rows."""
    actual = sha256_bytes(payload)
    if actual != RELEASE_FILE_PINS['manifest.jsonl']:
        raise ValueError(f'manifest.jsonl SHA mismatch: {actual}')
    rows = [json.loads(line) for line in payload.decode('utf-8').splitlines() if line]
    if len(rows) != TOTAL_MANIFEST_ROWS:
        raise ValueError(f'Unexpected manifest rows: {len(rows)}')
    seen = set()
    for row in rows:
        rid = row.get('id')
        if not isinstance(rid, str) or not rid:
            raise ValueError('Manifest row missing string id')
        if rid in seen:
            raise ValueError(f'Duplicate manifest ID: {rid}')
        seen.add(rid)
    return rows


def build_gold_rows(manifest_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Validate all TTS manifest rows, returning (gold_tts, gold_human) sorted."""
    tts_rows = [r for r in manifest_rows if r.get('config') in TTS_CONFIG_SPECS]
    if len(tts_rows) != TTS_TOTAL_ROWS:
        raise ValueError(f'Expected {TTS_TOTAL_ROWS} TTS rows, got {len(tts_rows)}')
    counts = {config: 0 for config in TTS_CONFIG_SPECS}
    for row in tts_rows:
        config = row['config']
        counts[config] += 1
        if row.get('task') not in (None, 'tts'):
            raise ValueError('TTS manifest row has non-tts task: ' + row['id'])
        text = row.get('text')
        if not isinstance(text, str) or not text:
            raise ValueError('TTS manifest row requires non-empty text: ' + row['id'])
        if row.get('text_sha256') != text_sha256(text):
            raise ValueError('TTS manifest text_sha256 mismatch: ' + row['id'])
        if row.get('char_count') != len(text):
            raise ValueError('TTS manifest char_count mismatch: ' + row['id'])
        if row.get('word_count') != len(text.split()):
            raise ValueError('TTS manifest word_count mismatch: ' + row['id'])
        language = row.get('language')
        if language not in ('sna', 'nde', 'eng'):
            raise ValueError('Unexpected TTS language: ' + repr(language))
        domain = row.get('domain')
        if not isinstance(domain, str) or not domain:
            raise ValueError('TTS manifest row missing domain: ' + row['id'])
        audio_sha = row.get('audio_sha256')
        if config == CLONE_REFERENCE_CONFIG:
            if row['id'] != CLONE_REFERENCE_ID:
                raise ValueError('Unexpected clone reference row id')
            if text != CLONE_REFERENCE_TEXT:
                raise ValueError('Clone reference text mismatch')
            if audio_sha != CLONE_REFERENCE_SHA256:
                raise ValueError('Clone reference audio_sha256 mismatch')
            if language != 'sna' or domain != 'clone_reference':
                raise ValueError('Clone reference language/domain mismatch')
            if row.get('speaker_id') is not None:
                raise ValueError('Clone reference speaker_id must be null')
            if not isinstance(row.get('duration'), (int, float)) or not math.isclose(
                row['duration'], 575464 / 4 / 24000, abs_tol=1e-6
            ):
                raise ValueError('Clone reference duration mismatch')
        elif config in HUMAN_REFERENCE_CONFIGS:
            if language != HUMAN_CONFIG_LANGUAGE[config]:
                raise ValueError('Human-reference language mismatch: ' + row['id'])
            if not row['id'].startswith(f'tts-{language}-human:'):
                raise ValueError('Human-reference ID prefix mismatch: ' + row['id'])
            if not isinstance(audio_sha, str) or len(audio_sha) != 64:
                raise ValueError('Human-reference row requires audio_sha256: ' + row['id'])
            if not isinstance(row.get('duration'), (int, float)) or row['duration'] <= 0:
                raise ValueError('Human-reference duration must be positive: ' + row['id'])
            if not math.isfinite(row['duration']):
                raise ValueError('Human-reference duration must be finite: ' + row['id'])
        elif config in CHALLENGE_CONFIGS:
            allowed_languages = {'sna', 'eng'} if config == 'tts_sna_code_switch' else {
                CHALLENGE_CONFIG_LANGUAGE[config]}
            if language not in allowed_languages:
                raise ValueError('Challenge language mismatch: ' + row['id'])
            if audio_sha is not None or row.get('duration') is not None:
                raise ValueError('Challenge row must be text-only: ' + row['id'])
            if row.get('speaker_id') is not None:
                raise ValueError('Challenge row speaker_id must be null: ' + row['id'])
        else:
            raise ValueError('Unknown TTS config: ' + config)
    for config, expected in ((c, s['rows']) for c, s in TTS_CONFIG_SPECS.items()):
        if counts[config] != expected:
            raise ValueError(
                f'TTS config {config} expected {expected} rows, got {counts[config]}'
            )
    human_rows = [
        r for r in tts_rows
        if r['config'] in HUMAN_REFERENCE_CONFIGS or r['config'] == CLONE_REFERENCE_CONFIG
    ]
    if len(human_rows) != TTS_HUMAN_ROWS + TTS_CLONE_ROWS:
        raise ValueError(f'Unexpected gold_human rows: {len(human_rows)}')
    def sort_key(r):
        return (r['config'], r['id'])

    return sorted(tts_rows, key=sort_key), sorted(human_rows, key=sort_key)


def select_smoke_rows(gold_tts: list[dict], per_config: int = SMOKE_ROWS_PER_CONFIG) -> list[dict]:
    """Deterministic small smoke subset: first + longest prompt per config, clone kept.

    Selection depends only on frozen IDs/text lengths, never model outputs.
    """
    if per_config < 1:
        raise ValueError('per_config must be positive')
    selected = []
    for config in TTS_CONFIG_SPECS:
        pool = sorted(
            (r for r in gold_tts if r['config'] == config), key=lambda r: r['id']
        )
        if not pool:
            continue
        picked = [pool[0]]
        if per_config > 1 and len(pool) > 1:
            longest = max(pool, key=lambda r: (len(r['text']), r['id']))
            if longest['id'] != picked[0]['id']:
                picked.append(longest)
            elif len(pool) > 2:
                picked.append(pool[1])
        for row in picked[:per_config]:
            selected.append(row)
    selected.sort(key=lambda r: (r['config'], r['id']))
    if not any(r['config'] == CLONE_REFERENCE_CONFIG for r in selected):
        raise ValueError('Smoke selection must include the clone reference row')
    return selected


def smoke_human_rows(gold_tts_smoke: list[dict]) -> list[dict]:
    """Human-reference and clone rows covered by a smoke TTS selection.

    The smoke TTS selection contains rows from every config; only the human
    reference configs and the single clone reference row belong to the human
    baseline gold file.
    """
    ids = [r['id'] for r in gold_tts_smoke]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate IDs in smoke TTS selection')
    rows = [
        r for r in gold_tts_smoke
        if r['config'] in HUMAN_REFERENCE_CONFIGS or r['config'] == CLONE_REFERENCE_CONFIG
    ]
    if sum(r['config'] == CLONE_REFERENCE_CONFIG for r in rows) != 1:
        raise ValueError('Smoke human selection must include the clone reference row')
    return sorted(rows, key=lambda r: (r['config'], r['id']))


def gold_paths(root: Path, smoke: bool = False) -> tuple[Path, Path]:
    root = Path(root)
    if smoke:
        return root / 'smoke' / 'gold_tts.jsonl', root / 'smoke' / 'gold_human.jsonl'
    return root / 'gold_tts.jsonl', root / 'gold_human.jsonl'


def work_root(root: Path, smoke: bool = False) -> Path:
    root = Path(root)
    return root / 'smoke' if smoke else root


def audio_map_path(root: Path) -> Path:
    return Path(root) / 'audio_map.json'


def load_gold(root: Path, smoke: bool = False) -> tuple[list[dict], list[dict]]:
    tts_path, human_path = gold_paths(root, smoke)
    gold_tts = read_jsonl(tts_path)
    gold_human = read_jsonl(human_path)
    return gold_tts, gold_human


def load_audio_map(root: Path) -> dict:
    return json.loads(audio_map_path(root).read_text())


def _download_to_file(s3, key: str, destination: Path, expected_sha: str | None) -> str:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + '.partial')
    response = s3.get_object(Bucket=S3_BUCKET, Key=key)
    stream = response['Body']
    digest = hashlib.sha256()
    try:
        with temp.open('wb') as out:
            while True:
                chunk = stream.read(4 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
    finally:
        try:
            stream.close()
        except Exception:
            pass
    actual = digest.hexdigest()
    if expected_sha is not None and actual != expected_sha:
        temp.unlink(missing_ok=True)
        raise ValueError(f'S3 SHA mismatch for {key}: {actual} != {expected_sha}')
    if destination.exists():
        existing = sha256_file(destination)
        if existing != actual:
            temp.unlink(missing_ok=True)
            raise ValueError(f'Existing local file differs, refusing overwrite: {destination}')
        temp.unlink(missing_ok=True)
    else:
        temp.replace(destination)
    return actual


def _extract_and_validate_audio(rows_by_id, gold_tts, root, status):
    import numpy as np
    import soundfile as sf

    audio_dir = Path(root) / 'human'
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_map = {}
    manifest_by_id = {r['id']: r for r in gold_tts}
    expected_audio_ids = [
        r['id'] for r in gold_tts if r['config'] != CLONE_REFERENCE_CONFIG
        and r['config'] in HUMAN_REFERENCE_CONFIGS
    ]
    if len(expected_audio_ids) != TTS_HUMAN_ROWS:
        raise ValueError('Unexpected human-reference row count')
    for rid in sorted(rows_by_id):
        row = rows_by_id[rid]
        manifest = manifest_by_id.get(rid)
        if manifest is None:
            raise ValueError('Parquet row not in TTS manifest: ' + rid)
        config = manifest['config']
        if config in CHALLENGE_CONFIGS:
            if row.get('audio') is not None:
                raise ValueError('Text-only challenge row has embedded audio: ' + rid)
            continue
        audio_cell = row.get('audio')
        if not isinstance(audio_cell, dict) or not isinstance(audio_cell.get('bytes'), bytes):
            raise ValueError('Audio row missing embedded bytes: ' + rid)
        payload = audio_cell['bytes']
        actual = sha256_bytes(payload)
        if actual != manifest['audio_sha256']:
            raise ValueError('Embedded audio SHA mismatch: ' + rid)
        if config == CLONE_REFERENCE_CONFIG:
            if actual != CLONE_REFERENCE_SHA256:
                raise ValueError('Clone reference bytes do not match frozen SHA')
            suffix = '.wav'
        else:
            suffix = '.flac'
        path = audio_dir / f'{actual}{suffix}'
        if path.exists():
            if sha256_file(path) != actual:
                raise ValueError('Existing extracted audio differs: ' + str(path))
        else:
            path.write_bytes(payload)
        if config == CLONE_REFERENCE_CONFIG:
            info = sf.info(io.BytesIO(payload))
            if (
                info.samplerate != CLONE_REFERENCE_SAMPLE_RATE
                or info.channels != 1
                or info.frames != 143866
                or info.subtype != 'FLOAT'
            ):
                raise ValueError(f'Unexpected clone reference audio format: {info}')
            data, rate = sf.read(io.BytesIO(payload), dtype='float32', always_2d=True)
            if rate != CLONE_REFERENCE_SAMPLE_RATE or data.shape[1] != 1:
                raise ValueError('Clone reference decode rate/channels mismatch')
            if not math.isclose(data.shape[0] / rate, manifest['duration'], abs_tol=0.01):
                raise ValueError('Clone reference duration mismatch')
            subtype = info.subtype
        else:
            info = sf.info(io.BytesIO(payload))
            if info.samplerate != HUMAN_SOURCE_SAMPLE_RATE or info.channels != 1:
                raise ValueError(f'Unexpected human audio format for {rid}: {info}')
            data, rate = sf.read(io.BytesIO(payload), dtype='float32', always_2d=True)
            if rate != HUMAN_SOURCE_SAMPLE_RATE or data.shape[1] != 1:
                raise ValueError('Human audio decode rate/channels mismatch: ' + rid)
            if data.shape[0] == 0:
                raise ValueError('Empty human audio: ' + rid)
            if not (np.isfinite(data).all() and float(abs(data).max()) > 0.0):
                raise ValueError('Invalid human audio samples: ' + rid)
            actual_duration = data.shape[0] / rate
            if not math.isclose(actual_duration, manifest['duration'], abs_tol=0.01):
                raise ValueError(
                    f'Human audio duration mismatch for {rid}: {actual_duration} vs {manifest["duration"]}'
                )
            subtype = info.subtype
        audio_map[rid] = {
            'id': rid,
            'config': config,
            'path': str(path.relative_to(root)),
            'sha256': actual,
            'sample_rate': int(rate),
            'channels': 1,
            'frames': int(data.shape[0]),
            'duration': float(data.shape[0] / rate),
            'format': 'WAV' if suffix == '.wav' else 'FLAC',
            'subtype': subtype,
            'source': 'embedded_parquet_bytes',
        }
    if len(audio_map) != TTS_HUMAN_ROWS + TTS_CLONE_ROWS:
        raise ValueError(f'Unexpected extracted audio rows: {len(audio_map)}')
    if len(audio_map) != len(expected_audio_ids) + 1:
        raise ValueError('Unexpected human audio row count')
    return audio_map


def validate_core_schema(schema_names, rel_path: str) -> None:
    """Require exactly the seven core Parquet columns, independent of file order."""
    names = list(schema_names)
    if len(names) != len(CORE_COLUMNS) or set(names) != set(CORE_COLUMNS):
        raise ValueError(f'Unexpected Parquet schema for {rel_path}: {names}')


def validate_parquet_config_counts(counts: dict[str, int]) -> None:
    """Validate row totals aggregated across all Parquet shards per config."""
    expected = {config: spec['rows'] for config, spec in TTS_CONFIG_SPECS.items()}
    if counts != expected:
        raise ValueError(
            f'Parquet row count mismatch by config: {counts} != {expected}'
        )


def hydrate(root: Path, s3=None, status=print) -> dict:
    """Download, verify and materialize TTS evaluation inputs under root.

    Order: READY.json hash gate -> metadata file hashes -> eleven TTS Parquet hash
    checks -> manifest/Parquet text/core-field equality -> embedded audio hashes
    and format/duration validation -> gold/smoke files and receipt.
    """
    import boto3
    import pyarrow.parquet as pq

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    s3 = s3 or boto3.client('s3', region_name='us-east-1')

    status('hydrate_start', root=str(root))
    ready_payload = s3.get_object(Bucket=S3_BUCKET, Key=READY_KEY)['Body'].read()
    ready = verify_ready_bytes(ready_payload)
    release_dir = root / 'release'
    release_dir.mkdir(parents=True, exist_ok=True)
    (release_dir / 'READY.json').write_bytes(ready_payload)

    verified_metadata = {}
    for name in RELEASE_FILE_PINS:
        payload = s3.get_object(Bucket=S3_BUCKET, Key=PACKAGE_PREFIX + name)['Body'].read()
        digest = sha256_bytes(payload)
        if digest != RELEASE_FILE_PINS[name]:
            raise ValueError(f'Release file SHA mismatch for {name}: {digest}')
        (release_dir / name).write_bytes(payload)
        verified_metadata[name] = digest

    manifest_rows = parse_manifest_bytes((release_dir / 'manifest.jsonl').read_bytes())
    gold_tts, gold_human = build_gold_rows(manifest_rows)
    manifest_by_id = {r['id']: r for r in gold_tts}

    parquet_dir = root / 'source' / 'parquet'
    parquet_paths = {}
    for rel_path in TTS_PARQUET_PINS:
        destination = parquet_dir / rel_path
        digest = _download_to_file(
            s3, PACKAGE_PREFIX + rel_path, destination, TTS_PARQUET_PINS[rel_path]
        )
        parquet_paths[rel_path] = {'path': str(destination.relative_to(root)), 'sha256': digest}
    status('parquet_verified', files=len(parquet_paths))

    rows_by_id = {}
    config_counts = {config: 0 for config in TTS_CONFIG_SPECS}
    for rel_path, meta in parquet_paths.items():
        config = PATH_TO_CONFIG[rel_path]
        path = root / meta['path']
        schema_names = pq.read_schema(path).names
        validate_core_schema(schema_names, rel_path)
        table_rows = pq.read_table(path).to_pylist()
        for row in table_rows:
            rid = row.get('id')
            if not isinstance(rid, str) or not rid:
                raise ValueError('Parquet row missing id')
            if rid in rows_by_id:
                raise ValueError('Duplicate row across TTS parquets: ' + rid)
            manifest = manifest_by_id.get(rid)
            if manifest is None or manifest['config'] != config:
                raise ValueError('Parquet row missing/mismatched manifest entry: ' + rid)
            for field in ('text', 'language', 'domain', 'speaker_id'):
                if row.get(field) != manifest.get(field):
                    raise ValueError(f'Parquet/manifest field mismatch {rid}: {field}')
            if manifest.get('duration') is None:
                if row.get('duration') is not None:
                    raise ValueError('Text-only row duration must be null: ' + rid)
            else:
                if not isinstance(row.get('duration'), (int, float)) or not math.isclose(
                    row['duration'], manifest['duration'], abs_tol=1e-6
                ):
                    raise ValueError('Parquet/manifest duration mismatch: ' + rid)
            rows_by_id[rid] = row
            config_counts[config] += 1
    validate_parquet_config_counts(config_counts)
    if len(rows_by_id) != TTS_TOTAL_ROWS:
        raise ValueError(f'Expected {TTS_TOTAL_ROWS} TTS parquet rows, got {len(rows_by_id)}')
    status('parquet_rows_verified', rows=len(rows_by_id))

    audio_map = _extract_and_validate_audio(rows_by_id, gold_tts, root, status)
    write_json(audio_map_path(root), audio_map)

    write_jsonl(root / 'gold_tts.jsonl', gold_tts)
    write_jsonl(root / 'gold_human.jsonl', gold_human)
    smoke_tts = select_smoke_rows(gold_tts)
    smoke_human = smoke_human_rows(smoke_tts)
    smoke_dir = root / 'smoke'
    smoke_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(smoke_dir / 'gold_tts.jsonl', smoke_tts)
    write_jsonl(smoke_dir / 'gold_human.jsonl', smoke_human)

    receipt = {
        'event': 'hydrated',
        'release': RELEASE,
        'benchmark_repo': BENCHMARK_REPO,
        'benchmark_revision': BENCHMARK_REVISION,
        'ready_sha256': READY_SHA256,
        'release_file_hashes': verified_metadata,
        'tts_parquet_files': parquet_paths,
        'rows': {
            'gold_tts': len(gold_tts),
            'gold_human': len(gold_human),
            'human_reference': TTS_HUMAN_ROWS,
            'challenge': TTS_CHALLENGE_ROWS,
            'clone_reference': TTS_CLONE_ROWS,
            'smoke_gold_tts': len(smoke_tts),
            'smoke_gold_human': len(smoke_human),
        },
        'clone_reference': {
            'id': CLONE_REFERENCE_ID,
            'text': CLONE_REFERENCE_TEXT,
            'audio_sha256': CLONE_REFERENCE_SHA256,
            'sample_rate': CLONE_REFERENCE_SAMPLE_RATE,
            'audio_path': audio_map[CLONE_REFERENCE_ID]['path'],
        },
        'audio_rows': len(audio_map),
        'gold_tts_sha256': sha256_file(root / 'gold_tts.jsonl'),
        'gold_human_sha256': sha256_file(root / 'gold_human.jsonl'),
        'smoke_gold_tts_sha256': sha256_file(smoke_dir / 'gold_tts.jsonl'),
        'smoke_gold_human_sha256': sha256_file(smoke_dir / 'gold_human.jsonl'),
        'audio_map_sha256': sha256_file(audio_map_path(root)),
        'selection': {
            'smoke_method': (
                'per config: lowest-ID row + longest-text row (or next ID when the '
                'lowest-ID row is longest), deterministic from frozen rows only'
            ),
            'smoke_per_config': SMOKE_ROWS_PER_CONFIG,
            'smoke_configs': sorted({r['config'] for r in smoke_tts}),
        },
        'ready': {
            'rows': ready['rows'],
            'text_only_rows': ready['text_only_rows'],
            'tts_human_clips': ready['tts_human_clips'],
        },
    }
    write_json(root / 'hydration-receipt.json', receipt)
    status('hydrate_complete', gold_tts=len(gold_tts), audio_rows=len(audio_map))
    return receipt
