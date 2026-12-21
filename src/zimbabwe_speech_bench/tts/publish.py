"""S3 publishing, run status and failure receipts for the TTS harness.

All evaluation artifacts stay outside the immutable dataset package. The local
run root is the source of truth; ``publish_run`` uploads new/changed files to a
run-specific S3 prefix with SHA-256 metadata and skips already-published bytes
using a local manifest. Large copied dataset inputs (``source/`` and
``human/``) are excluded by default because they remain in the release package.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import time
import traceback as traceback_module
from datetime import datetime, timezone
from pathlib import Path

from .protocol import RELEASE, S3_BUCKET
from .release import sha256_file, write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_audio_path(relative: Path) -> bool:
    parts = relative.parts
    if not parts:
        return False
    if parts[0] == 'audio':
        return True
    if len(parts) >= 2 and parts[0] == 'smoke' and parts[1] == 'audio':
        return True
    return False


def iter_files(root: Path, include_audio: bool = True,
               include_inputs: bool = False):
    """Yield publishable files under root in deterministic order."""
    root = Path(root)
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        if not parts:
            continue
        if relative.as_posix() == '.publish-manifest.json':
            continue
        if any(part in ('__pycache__', '.pytest_cache', '.ruff_cache') for part in parts):
            continue
        if path.name.endswith('.partial') or path.name.endswith('.tmp'):
            continue
        if not include_inputs and parts[0] in ('source', 'human'):
            continue
        if not include_audio and is_audio_path(relative):
            continue
        yield path


def _load_manifest(path: Path, bucket: str, prefix: str) -> dict:
    if path.exists():
        try:
            manifest = json.loads(path.read_text())
        except Exception:
            manifest = {}
        if manifest.get('bucket') == bucket and manifest.get('prefix') == prefix:
            manifest.setdefault('files', {})
            return manifest
    return {'bucket': bucket, 'prefix': prefix, 'files': {}}


def _content_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed:
        return guessed
    if path.suffix == '.jsonl':
        return 'application/x-ndjson'
    return 'application/octet-stream'


def publish_run(root: Path, bucket: str | None = None, prefix: str | None = None,
                s3=None, include_audio: bool = True, include_inputs: bool = False,
                force: bool = False, status=print) -> dict:
    """Upload new/changed artifacts to S3 and persist a hash manifest."""
    root = Path(root)
    bucket = bucket or os.environ.get('S3_BUCKET') or S3_BUCKET
    prefix = (prefix or os.environ.get('S3_PREFIX') or '').strip('/')
    if s3 is None:
        import boto3

        s3 = boto3.client('s3', region_name='us-east-1')
    manifest_path = root / '.publish-manifest.json'
    manifest = _load_manifest(manifest_path, bucket, prefix)
    files_manifest = manifest['files']
    uploaded = 0
    skipped = 0
    total = 0
    for path in iter_files(
            root, include_audio=include_audio, include_inputs=include_inputs):
        total += 1
        relative = path.relative_to(root)
        rel = relative.as_posix()
        digest = sha256_file(path)
        size = path.stat().st_size
        prior = files_manifest.get(rel)
        key = f'{prefix}/{rel}' if prefix else rel
        if (not force and prior and prior.get('sha256') == digest
                and prior.get('size') == size and prior.get('key') == key):
            skipped += 1
            continue
        s3.upload_file(
            str(path), bucket, key,
            ExtraArgs={
                'Metadata': {'sha256': digest},
                'ContentType': _content_type(path),
            },
        )
        files_manifest[rel] = {
            'key': key,
            'sha256': digest,
            'size': size,
            'uploaded_at': _utc_now(),
        }
        uploaded += 1
        if uploaded % 10 == 0:
            manifest['updated_at'] = _utc_now()
            write_json(manifest_path, manifest)
        if status is not None and (uploaded <= 3 or uploaded % 25 == 0):
            status(json.dumps({
                'event': 'publish_progress',
                'uploaded': uploaded,
                'skipped': skipped,
                'total': total,
                'key': key,
            }, ensure_ascii=False))
    manifest['updated_at'] = _utc_now()
    manifest['files'] = files_manifest
    write_json(manifest_path, manifest)
    manifest_key = f'{prefix}/.publish-manifest.json' if prefix else '.publish-manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    s3.upload_file(
        str(manifest_path), bucket, manifest_key,
        ExtraArgs={
            'Metadata': {'sha256': hashlib.sha256(manifest_bytes).hexdigest()},
            'ContentType': 'application/json',
        },
    )
    summary = {
        'event': 'publish_complete',
        'bucket': bucket,
        'prefix': prefix,
        'total': total,
        'uploaded': uploaded,
        'skipped': skipped,
        'manifest_key': manifest_key,
        'include_audio': include_audio,
        'include_inputs': include_inputs,
    }
    if status is not None:
        status(json.dumps(summary, ensure_ascii=False))
    return summary


def read_status(root: Path) -> dict | None:
    path = Path(root) / 'STATUS.json'
    if not path.exists():
        return None
    return json.loads(path.read_text())


def write_status(root: Path, phase: str, **fields) -> dict:
    payload = {
        'phase': phase,
        'updated_at': _utc_now(),
        'release': RELEASE,
        'run_id': os.environ.get('RUN_ID'),
        **fields,
    }
    write_json(Path(root) / 'STATUS.json', payload)
    return payload


def write_failure(root: Path, stage: str, target: str | None, exc: BaseException,
                  traceback_text: str | None = None) -> Path:
    from .protocol import safe_filename

    root = Path(root)
    failure_dir = root / 'failures'
    failure_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    name = f'{stage}-{safe_filename(target or "run")}-{stamp}.json'
    path = failure_dir / name
    payload = {
        'event': 'failure',
        'stage': stage,
        'target': target,
        'error_type': type(exc).__name__,
        'error': str(exc),
        'traceback': traceback_text or traceback_module.format_exc(),
        'created_at': _utc_now(),
        'release': RELEASE,
        'run_id': os.environ.get('RUN_ID'),
    }
    write_json(path, payload)
    write_status(root, 'failed', stage=stage, target=target,
                 error_type=type(exc).__name__, error=str(exc),
                 failure_file=str(path.relative_to(root)))
    return path


__all__ = [
    'iter_files', 'publish_run', 'read_status', 'write_failure', 'write_status',
]
