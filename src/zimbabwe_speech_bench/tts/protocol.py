"""Frozen protocol constants and pure-stdlib helpers for Zimbabwe Speech Bench TTS evaluation.

Nothing in this module downloads data, loads model weights, or performs inference.
All output and score files belong in remote S3 evaluation prefixes, never in the
immutable dataset package.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

# Immutable dataset/package coordinates.
BENCHMARK_REPO = 'Teleagents/zimbabwe-speech-bench'
BENCHMARK_REVISION = 'ed47fc1cfb134e050e18bec3c3d96432ee5d7871'
RELEASE = '20261220a'
S3_BUCKET = 'teleagents-research-102431378819-us-east-1'
RELEASE_PREFIX = 'datasets/evaluations/zimbabwe-speech-bench/releases/20261220a/'
PACKAGE_PREFIX = RELEASE_PREFIX + 'hub-package/'
READY_KEY = RELEASE_PREFIX + 'READY.json'
READY_SHA256 = '16ee22fdea8936873e36e685462c6b28f6c84cf2f82a132bb145a0fe4802dc37'

# Metadata files whose hashes are frozen inside READY.json (also pinned here).
RELEASE_FILE_PINS = {
    'BENCHMARK.json': 'b6db302b1efbcdc5c972ead42b7c2546a7b0efee4f97ddb70c5eb9a0df3ecbf9',
    'contract.py': 'e41edf174586a4b680ae9d106a18de99a359d451c4631ff8cdf251e9810bf51e',
    'manifest.jsonl': 'dd8c51976437dc4f7103f3d91fdde0f63f261e47082f56cd12d4156b4c59b92c',
    'README.md': '2e440b021dd0af637433382bc08a00ebff8cdc53e87e362bc64077a801f954f9',
    'score.py': '8b7f8c4af4f6697caf96f6c6d24825f8369965b48ec054dae8885f855268ff4a',
    'selection.json': '3b12adf9e4e8b92e84a2d37f9484e3a1131997eb66a503fc4bfbf96c66c7ae30',
    'tts_panels.json': '81186f6a625b1b840a4b59cfd078f4d81a5609d368850e8c28460bdf50ba91aa',
}
REQUIRED_RELEASE_FILES = tuple(RELEASE_FILE_PINS)

# Frozen expectations for release 20261220a (mirror READY.json).
TOTAL_MANIFEST_ROWS = 4147
TTS_TOTAL_ROWS = 718
TTS_HUMAN_ROWS = 600
TTS_CHALLENGE_ROWS = 117
TTS_PROMPT_ROWS = 717  # 600 human-reference prompts + 117 challenge prompts
TTS_CLONE_ROWS = 1
HUMAN_GOLD_ROWS = 601  # 600 human-reference prompts + 1 clone reference row

TTS_CONFIG_SPECS = {
    'tts_sna_human_reference': {
        'rows': 300,
        'role': 'human_reference',
        'files': ('data/tts_sna_human_reference/test-00000.parquet',
                  'data/tts_sna_human_reference/test-00001.parquet'),
    },
    'tts_nde_human_reference': {
        'rows': 300,
        'role': 'human_reference',
        'files': ('data/tts_nde_human_reference/test-00000.parquet',
                  'data/tts_nde_human_reference/test-00001.parquet'),
    },
    'tts_sna_kwayedza': {
        'rows': 32,
        'role': 'sourced_challenge',
        'files': ('data/tts_sna_kwayedza/test-00000.parquet',),
    },
    'tts_nde_umthunywa': {
        'rows': 11,
        'role': 'sourced_challenge',
        'files': ('data/tts_nde_umthunywa/test-00000.parquet',),
    },
    'tts_sna_code_switch': {
        'rows': 10,
        'role': 'sourced_challenge',
        'files': ('data/tts_sna_code_switch/test-00000.parquet',),
    },
    'tts_eng_news': {
        'rows': 24,
        'role': 'supplemental_challenge',
        'files': ('data/tts_eng_news/test-00000.parquet',),
    },
    'tts_sna_drafted_challenge': {
        'rows': 20,
        'role': 'drafted_challenge',
        'files': ('data/tts_sna_drafted_challenge/test-00000.parquet',),
    },
    'tts_nde_drafted_challenge': {
        'rows': 20,
        'role': 'drafted_challenge',
        'files': ('data/tts_nde_drafted_challenge/test-00000.parquet',),
    },
    'tts_sna_clone_reference': {
        'rows': 1,
        'role': 'reference',
        'files': ('data/tts_sna_clone_reference/test-00000.parquet',),
    },
}
TTS_CONFIGS = tuple(TTS_CONFIG_SPECS)
HUMAN_REFERENCE_CONFIGS = ('tts_sna_human_reference', 'tts_nde_human_reference')
CHALLENGE_CONFIGS = ('tts_sna_kwayedza', 'tts_nde_umthunywa',
                     'tts_sna_code_switch', 'tts_eng_news',
                     'tts_sna_drafted_challenge', 'tts_nde_drafted_challenge')
CLONE_REFERENCE_CONFIG = 'tts_sna_clone_reference'
CLONE_REFERENCE_ID = 'tts-sna-clone-reference:matthew'
CLONE_REFERENCE_TEXT = 'Panguva iyoyo, Herodhi, mutongi weruwa, akanzwa nezvaJesu,'
CLONE_REFERENCE_SHA256 = '9b1a080c6f9d516ac345f8d5bd75cede0087468b93bfc2fc40dbdea7c664b905'
CLONE_REFERENCE_SAMPLE_RATE = 24000
HUMAN_SOURCE_SAMPLE_RATE = 16000
TTS_PARQUET_PATHS = tuple(
    path for spec in TTS_CONFIG_SPECS.values() for path in spec['files'])
TTS_PARQUET_PINS = {
    'data/tts_eng_news/test-00000.parquet': 'ef5f1644197587119a4c98d16de948ec97c5ec4965902e316d28964767a7dc17',
    'data/tts_nde_drafted_challenge/test-00000.parquet': '90bdd431c61dcda8a04ee31722626a83097691db3bf0631245d0e4b1a706810c',
    'data/tts_nde_human_reference/test-00000.parquet': 'f8362eda0aa872499cba6da424d32b7b7d81834574795aad0db68fdeb56bf50f',
    'data/tts_nde_human_reference/test-00001.parquet': '81357b98d0c86b9b1bd72e733c8f13e156c96907dd5b3d1d42c7a3bdd4a27dc6',
    'data/tts_nde_umthunywa/test-00000.parquet': '38d3736a69ffd217d6d31beca077919d9e58acf9ed7a1f1f44395838aab177eb',
    'data/tts_sna_clone_reference/test-00000.parquet': '7223d0cb143843a598681f5ab1c89484cd4f1a54292b81036ef25e8d3bf04f5e',
    'data/tts_sna_code_switch/test-00000.parquet': '660889e98dfcbad3dee2d71ff17e3376871d0ec81ee4762630cfa1a0f619f327',
    'data/tts_sna_drafted_challenge/test-00000.parquet': '222ed8735d00d2617ee9f3c1f9fc0da8b78ef05f28927d4a0d82e80fcf9d7e84',
    'data/tts_sna_human_reference/test-00000.parquet': '01f14794fb25d06dcd5b64c37e3667658de643519a810af1b2cd9502fa37c758',
    'data/tts_sna_human_reference/test-00001.parquet': 'a379dc3cb6df277b6b9c3da718b22bd875612c836d194aace8e1fc320fa8740b',
    'data/tts_sna_kwayedza/test-00000.parquet': '0db5d755c8f1d02de89d54cb8c630e71146228617f563eacfc146a06f895f4ed',
}
CORE_COLUMNS = ('id', 'audio', 'text', 'language', 'domain', 'duration', 'speaker_id')
PROMPT_CONFIGS = HUMAN_REFERENCE_CONFIGS + CHALLENGE_CONFIGS
SMOKE_ROWS_PER_CONFIG = 2

# Frozen scoring protocol.
SEED = 42
BOOTSTRAP_REPLICATES = 10000
ASR_REPO = 'Teleagents/inzwa-asr-0.6b'
ASR_REVISION = '28d2f3f9525e9854411089a5d25968560e4c681e'
ASR_SAMPLE_RATE = 16000
ASR_DTYPE = 'float32'
ASR_DECODE = 'greedy-argmax'
NORMALIZATION_DESCRIPTION = (
    'NFKC, casefold, Unicode punctuation to spaces, whitespace collapse; symbols retained')
OUTPUT_WAV_SUBTYPE = 'FLOAT'
MMS_CHUNK_MAX_CHARS = 200
MMS_CHUNK_SILENCE_SECONDS = 0.08


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def text_sha256(text: str) -> str:
    return sha256_bytes(text.encode('utf-8'))


def normalize_text(text: str) -> str:
    """Shared frozen normalization: NFKC, casefold, punctuation to spaces, collapse."""
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(''.join(
        ' ' if unicodedata.category(c).startswith('P') else c for c in text).split())


def derive_seed(row_id: str) -> int:
    """Deterministic per-row integer seed derived from SEED and the string ID.

    The 63-bit result fits torch.manual_seed/random/numpy seeds without sign issues.
    """
    digest = hashlib.sha256(f'{SEED}:{row_id}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') & ((1 << 63) - 1)


def derive_chunk_seed(row_id: str, chunk_index: int) -> int:
    """Deterministic per-chunk seed for fixed-voice MMS sentence chunks."""
    return derive_seed(f'{row_id}:chunk:{chunk_index}')


def bootstrap_seed(config: str) -> int:
    """Deterministic per-config bootstrap RNG seed (paired systems share draws)."""
    digest = hashlib.sha256(f'{SEED}:bootstrap:{config}'.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big')


def numpy_seed(seed: int) -> int:
    """32-bit seed for numpy.random.seed derived without changing torch/random seeds."""
    return seed % (1 << 32)


def safe_filename(row_id: str) -> str:
    """Filesystem-safe, collision-resistant-enough file stem derived from a row ID.

    Only used for local/remote evaluation audio files, with an explicit ID->path map
    stored alongside the artifacts; the stable dataset ID is never changed.
    """
    stem = re.sub(r'[^A-Za-z0-9._-]+', '__', row_id).strip('_')
    suffix = hashlib.sha256(row_id.encode('utf-8')).hexdigest()[:12]
    return f'{stem[:120]}-{suffix}' if stem else suffix


def config_kind(config: str) -> str:
    """Return human_reference, sourced_challenge, supplemental_challenge, drafted_challenge or reference."""
    return TTS_CONFIG_SPECS[config]['role']


def chunk_text(text: str, max_chars: int = MMS_CHUNK_MAX_CHARS) -> list[str]:
    """Deterministic sentence chunking used only for fixed-voice MMS-TTS.

    Split on sentence punctuation followed by whitespace. Adjacent sentences are
    packed up to max_chars. Sentences longer than max_chars are split greedily on
    whitespace (a single overlong token is hard-split). Whitespace inside each
    chunk is collapsed; no words are dropped or rewritten.
    """
    text = ' '.join(text.split())
    if not text:
        return []
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks: list[str] = []
    current = ''
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            if not current:
                current = sentence
            elif len(current) + 1 + len(sentence) <= max_chars:
                current = current + ' ' + sentence
            else:
                chunks.append(current)
                current = sentence
            continue
        if current:
            chunks.append(current)
            current = ''
        words = sentence.split()
        piece = ''
        for word in words:
            while len(word) > max_chars:
                if piece:
                    chunks.append(piece)
                    piece = ''
                chunks.append(word[:max_chars])
                word = word[max_chars:]
            if not word:
                continue
            if not piece:
                piece = word
            elif len(piece) + 1 + len(word) <= max_chars:
                piece = piece + ' ' + word
            else:
                chunks.append(piece)
                piece = word
        if piece:
            chunks.append(piece)
    if current:
        chunks.append(current)
    return chunks
