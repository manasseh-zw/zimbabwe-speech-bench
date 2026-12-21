"""Frozen, outcome-independent benchmark selection and text scoring contract.

Revision 20261220a applies three multilingual-LLM review edits to the 77
20261219a challenge prompts and adds 40 LLM-drafted text-only challenge prompts
(20 Shona, 20 Ndebele) accepted directly by the user without independent
native-speaker review. The nine ASR panels and 600 TTS human-reference rows keep
the exact 20261219a clips and references. Text-only TTS challenge rows have
``audio=None`` and ``duration=None``; the clone reference is its own
config/row. No model output, prediction or score participates in selection.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import unicodedata

REPO = 'Teleagents/zimbabwe-speech-bench'
RELEASE = '20261220a'
SEED = 42
PREVIOUS_REVISION = '1525fb56321bb0cc30dd301673271450138d2b5c'
PREVIOUS_RELEASE = '20261219a'
TTS_HUMAN_CLIPS = {'sna': 300, 'nde': 300}

# Clone reference shipped in Teleagents/taura-tts-0.6b @ f1d9d9a...
CLONE_REFERENCE = {
    'id': 'tts-sna-clone-reference:matthew',
    'config': 'tts_sna_clone_reference',
    'text': 'Panguva iyoyo, Herodhi, mutongi weruwa, akanzwa nezvaJesu,',
    'language': 'sna',
    'domain': 'clone_reference',
    'duration': 575464 / 4 / 24000,
    'speaker_id': None,
    'source_dataset': 'Teleagents/taura-tts-0.6b',
    'source_revision': 'f1d9d9ae222cb4f2d4a899b9b1d4e6e0ebc76364',
    'source_id': 'references/matthew.wav',
    'source_citation': 'Shipped Taura TTS 0.6B reference audio; 24 kHz mono float WAV',
    'audio_sha256': '9b1a080c6f9d516ac345f8d5bd75cede0087468b93bfc2fc40dbdea7c664b905',
    'sampling_rate': 24000,
}

# The ASR pools/selection parameters are unchanged from 20261206a; only the
# config names gained the ``asr_`` prefix.
ASR_CONFIGS = {
    'asr_sna_fleurs': {'task': 'asr', 'language': 'sna', 'sources': ['fleurs'], 'hours': None, 'primary': True, 'role': 'benchmark'},
    'asr_sna_waxal': {'task': 'asr', 'language': 'sna', 'sources': ['waxal-human'], 'hours': 4, 'primary': True, 'role': 'benchmark'},
    'asr_sna_curated_150': {'task': 'asr', 'language': 'sna', 'sources': ['curated-150'], 'hours': None, 'primary': False, 'role': 'supplemental'},
    'asr_en_salt': {'task': 'asr', 'language': 'eng', 'sources': ['salt-studio', 'salt-multispeaker'], 'hours': None, 'primary': True, 'role': 'benchmark'},
    'asr_en_ami': {'task': 'asr', 'language': 'eng', 'sources': ['ami-ihm'], 'hours': None, 'primary': True, 'role': 'benchmark'},
    'asr_en_afrispeech_regional': {'task': 'asr', 'language': 'eng', 'sources': ['afrispeech-general-regional'], 'hours': None, 'primary': True, 'role': 'benchmark'},
    'asr_nde_education': {'task': 'asr', 'language': 'nde', 'sources': ['ndebele-afrivoice'], 'domain': 'education', 'hours': 1, 'primary': True, 'role': 'benchmark'},
    'asr_nde_health': {'task': 'asr', 'language': 'nde', 'sources': ['ndebele-afrivoice'], 'domain': 'health', 'hours': 1, 'primary': True, 'role': 'benchmark'},
    'asr_nde_bible': {'task': 'asr', 'language': 'nde', 'sources': ['ndebele-openbible'], 'hours': .5, 'primary': False, 'role': 'supplemental'},
}

TTS_CONFIGS = {
    'tts_sna_human_reference': {'task': 'tts', 'language': 'sna', 'sources': ['fleurs', 'waxal-human', 'curated-150'], 'clips': TTS_HUMAN_CLIPS['sna'], 'primary': True, 'role': 'human_reference'},
    'tts_nde_human_reference': {'task': 'tts', 'language': 'nde', 'sources': ['ndebele-afrivoice', 'ndebele-openbible'], 'clips': TTS_HUMAN_CLIPS['nde'], 'primary': True, 'role': 'human_reference'},
    'tts_sna_kwayedza': {'task': 'tts', 'language': 'sna', 'sources': ['kwayedza'], 'primary': False, 'role': 'sourced_challenge'},
    'tts_nde_umthunywa': {'task': 'tts', 'language': 'nde', 'sources': ['umthunywa'], 'primary': False, 'role': 'sourced_challenge'},
    'tts_sna_code_switch': {'task': 'tts', 'language': 'sna', 'sources': ['chapwanya-nel-2025'], 'primary': False, 'role': 'sourced_challenge'},
    'tts_eng_news': {'task': 'tts', 'language': 'eng', 'sources': ['bbc-news', 'the-herald'], 'primary': False, 'role': 'supplemental_challenge'},
    'tts_sna_drafted_challenge': {'task': 'tts', 'language': 'sna', 'sources': ['llm-drafted-20261220'], 'primary': False, 'role': 'drafted_challenge'},
    'tts_nde_drafted_challenge': {'task': 'tts', 'language': 'nde', 'sources': ['llm-drafted-20261220'], 'primary': False, 'role': 'drafted_challenge'},
    'tts_sna_clone_reference': {'task': 'tts', 'language': 'sna', 'sources': ['taura-reference'], 'primary': False, 'role': 'reference'},
}
CONFIGS = {**ASR_CONFIGS, **TTS_CONFIGS}

SOURCE_DATASETS = {
    'asr_sna_fleurs': 'google/fleurs',
    'asr_sna_waxal': 'manassehzw/sna-dataset-annotated',
    'asr_sna_curated_150': 'Teleagents curated evaluation; private source',
    'asr_en_salt': 'Sunbird/salt',
    'asr_en_ami': 'edinburghcstr/ami',
    'asr_en_afrispeech_regional': 'Professor/afrispeech-200-16khz',
    'asr_nde_education': 'Teleagents/zimbabwe-all-speech',
    'asr_nde_health': 'Teleagents/zimbabwe-all-speech',
    'asr_nde_bible': 'Teleagents/zimbabwe-all-speech',
}
HUMAN_REFERENCE_POOLS = {
    'sna': ['asr_sna_fleurs', 'asr_sna_waxal', 'asr_sna_curated_150'],
    'nde': ['asr_nde_education', 'asr_nde_health', 'asr_nde_bible'],
}
HUMAN_REFERENCE_CONFIG = {'sna': 'tts_sna_human_reference', 'nde': 'tts_nde_human_reference'}
TTS_PANELS = Path(__file__).with_name('tts_panels.json')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def text_digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text).split())


def priority(row):
    return hashlib.sha256(f'{SEED}:{row["id"]}'.encode()).hexdigest()


def length_bin(duration):
    return sum(duration >= edge for edge in [5, 10, 20, 40])


def select_hours(rows, hours):
    """Proportional speaker/domain/duration-stratum quotas, then hashed fill.

    Select whole utterances without exceeding the duration cap. No reference
    text, model score, prediction, confidence or WER enters sampling.
    """
    rows = sorted(rows, key=lambda r: (priority(r), r['id']))
    if hours is None:
        return rows
    budget = hours * 3600
    total = math.fsum(r['duration'] for r in rows)
    if total <= budget:
        return rows
    strata = defaultdict(list)
    for r in rows:
        strata[(r.get('domain', r['source']), str(r.get('speaker_id') or 'unknown'), length_bin(r['duration']))].append(r)
    selected = []
    used = 0.0
    for key in sorted(strata):
        pool = strata[key]
        quota = budget * math.fsum(r['duration'] for r in pool) / total
        taken = 0.0
        for r in pool:
            if taken + r['duration'] <= quota and used + r['duration'] <= budget:
                selected.append(r); taken += r['duration']; used += r['duration']
    ids = {r['id'] for r in selected}
    for r in rows:
        if r['id'] not in ids and used + r['duration'] <= budget:
            selected.append(r); used += r['duration']
    return sorted(selected, key=lambda r: r['id'])


def select_clips(rows, count):
    """Stratified count selection across source/domain, speaker and duration bin.

    Each stratum receives floor(count * stratum_size / total) rows in SHA256
    seed:ID order; remaining slots are filled globally in the same hashed order.
    No transcript/model/error signal enters the choice and durations are not
    forced to a target length.
    """
    rows = sorted(rows, key=lambda r: (priority(r), r['id']))
    if len(rows) <= count:
        return rows
    strata = defaultdict(list)
    for r in rows:
        strata[(r.get('domain', r['source']), str(r.get('speaker_id') or 'unknown'), length_bin(r['duration']))].append(r)
    selected = []
    chosen = set()
    for key in sorted(strata):
        pool = strata[key]
        quota = math.floor(count * len(pool) / len(rows))
        for r in pool[:quota]:
            selected.append(r)
            chosen.add(r['id'])
    for r in rows:
        if len(selected) >= count:
            break
        if r['id'] not in chosen:
            selected.append(r)
            chosen.add(r['id'])
    return sorted(selected, key=lambda r: r['id'])


def _freeze_asr(rows):
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate IDs in input manifest')
    if any(r['split'] != 'test' or not math.isfinite(r['duration']) or r['duration'] <= 0 for r in rows):
        raise ValueError('Only finite positive-duration test rows are eligible')
    chosen = []
    for name, spec in ASR_CONFIGS.items():
        pool = [r for r in rows if r['language'] == spec['language'] and r['source'] in spec['sources']
                and ('domain' not in spec or r.get('domain') == spec['domain'])]
        if not pool:
            raise ValueError('Missing source: ' + name)
        for r in select_hours(pool, spec['hours']):
            chosen.append(dict(r, config=name, task='asr', source_dataset=SOURCE_DATASETS[name],
                               audio_sha256=r['audio_sha256'], sampling_rate=16000))
    if len({r['id'] for r in chosen}) != len(chosen):
        raise ValueError('A row entered multiple configs')
    return chosen


def _human_reference_rows(asr_chosen):
    out = []
    for language, pool_configs in HUMAN_REFERENCE_POOLS.items():
        pool = [r for r in asr_chosen if r['config'] in pool_configs]
        picked = select_clips(pool, TTS_HUMAN_CLIPS[language])
        if len(picked) != TTS_HUMAN_CLIPS[language]:
            raise ValueError(f'Insufficient human-reference pool for {language}')
        config = HUMAN_REFERENCE_CONFIG[language]
        for r in picked:
            out.append(dict(r, id=f'tts-{language}-human:{r["id"]}', config=config, task='tts',
                            source_id=r.get('source_id') or r['id']))
    return out


def _panel_rows():
    panels = json.loads(TTS_PANELS.read_text())
    if not isinstance(panels, list) or not panels:
        raise ValueError('TTS panel file must be a non-empty JSON list')
    out = []
    for r in panels:
        config = r['config']
        spec = TTS_CONFIGS.get(config)
        if spec is None or spec['role'] not in {'sourced_challenge', 'supplemental_challenge', 'drafted_challenge'}:
            raise ValueError('Unknown TTS challenge config: ' + str(config))
        if not isinstance(r.get('text'), str) or not r['text'].strip():
            raise ValueError('TTS panel row requires non-empty text')
        if not r.get('id') or not r.get('language') or not r.get('domain'):
            raise ValueError('TTS panel row requires id, language and domain')
        out.append({
            'id': r['id'], 'config': config, 'task': 'tts', 'text': r['text'],
            'language': r['language'], 'domain': r['domain'], 'duration': None,
            'speaker_id': None, 'source_dataset': r.get('source_dataset'),
            'source_revision': r.get('source_revision'), 'source_id': r.get('source_id'),
            'source_url': r.get('source_url'), 'source_citation': r.get('source_citation'),
            'review_status': r.get('review_status'),
            'audio_sha256': None, 'sampling_rate': None,
        })
    return out


def _clone_row():
    return dict(CLONE_REFERENCE, task='tts', audio_sha256=CLONE_REFERENCE['audio_sha256'])


def freeze(rows):
    """Return frozen ASR rows, human-reference rows, challenge panels and clone reference."""
    asr = _freeze_asr(rows)
    chosen = asr + _human_reference_rows(asr) + _panel_rows() + [_clone_row()]
    if len({r['id'] for r in chosen}) != len(chosen):
        raise ValueError('Duplicate IDs in frozen benchmark')
    unknown = {r['config'] for r in chosen} - CONFIGS.keys()
    if unknown:
        raise ValueError('Unknown benchmark configs: ' + str(sorted(unknown)))
    return sorted(chosen, key=lambda r: (r['config'], r['id']))


def describe(chosen):
    result = {}
    for name, spec in CONFIGS.items():
        pool = [r for r in chosen if r['config'] == name]
        result[name] = {
            'clips': len(pool),
            'hours': math.fsum(r['duration'] for r in pool if r.get('duration') is not None) / 3600,
            'speakers': len({str(r['speaker_id']) for r in pool if r.get('speaker_id') is not None}),
            'primary': spec['primary'],
            'language': spec['language'],
            'task': spec['task'],
            'role': spec['role'],
            'chars': sum(len(r['text']) for r in pool),
            'words': sum(len(r['text'].split()) for r in pool),
        }
    return result


def selected_ids(chosen):
    return [{'config': r['config'], 'id': r['id'], 'audio_sha256': r.get('audio_sha256')}
            for r in chosen]


def selection_receipt(chosen, source_manifest_sha256, panels_sha256):
    return {
        'seed': SEED,
        'source_manifest_sha256': source_manifest_sha256,
        'tts_panels_sha256': panels_sha256,
        'clone_reference_audio_sha256': CLONE_REFERENCE['audio_sha256'],
        'method': ('ASR: existing 20261206a proportional domain/speaker/duration strata with '
                   'SHA256 seed:ID ordering and whole-clip hashed fill. TTS human reference: '
                   'stratified count selection within selected ASR human pools; SHA256 seed:ID '
                   'order, floor-proportional strata then hashed fill; no duration forcing. '
                   'TTS challenge panels are frozen source rows plus 3 LLM review edits and 40 '
                   'LLM-drafted prompts accepted without native review; clone reference is a '
                   'frozen source row.'),
        'configs': describe(chosen),
        'selected_ids': selected_ids(chosen),
    }


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    chosen = freeze([json.loads(line) for line in args.manifest.read_text().splitlines()])
    receipt = selection_receipt(chosen, digest(args.manifest), digest(TTS_PANELS))
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt['configs'], indent=2))
