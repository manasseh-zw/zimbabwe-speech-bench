"""CPU-only tests for the Zimbabwe Speech Bench TTS harness.

No torch/transformers/soundfile/boto3/pyarrow is imported: model adapters,
transcription and S3 are injected fakes. The frozen score.py is exercised with
jiwer, which is part of the local test environment.
"""
from __future__ import annotations

import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

from zimbabwe_speech_bench.tts import adapters, analyze, cli, inzwa, protocol  # noqa: E402
from zimbabwe_speech_bench.tts import publish, release, synthesize, systems  # noqa: E402
from zimbabwe_speech_bench.tts import score as score_mod  # noqa: E402


LANGUAGE_BY_CONFIG = {
    'tts_sna_human_reference': 'sna',
    'tts_nde_human_reference': 'nde',
    'tts_sna_kwayedza': 'sna',
    'tts_nde_umthunywa': 'nde',
    'tts_sna_code_switch': 'sna',
    'tts_eng_news': 'eng',
    'tts_sna_drafted_challenge': 'sna',
    'tts_nde_drafted_challenge': 'nde',
    'tts_sna_clone_reference': 'sna',
}
DOMAIN_BY_CONFIG = {
    'tts_sna_human_reference': 'human_reference',
    'tts_nde_human_reference': 'human_reference',
    'tts_sna_kwayedza': 'news',
    'tts_nde_umthunywa': 'news',
    'tts_sna_code_switch': 'code_switch',
    'tts_eng_news': 'news',
    'tts_sna_drafted_challenge': 'drafted_challenge',
    'tts_nde_drafted_challenge': 'drafted_challenge',
    'tts_sna_clone_reference': 'clone_reference',
}


def make_manifest_rows():
    rows = []
    for config, spec in protocol.TTS_CONFIG_SPECS.items():
        language = LANGUAGE_BY_CONFIG[config]
        for index in range(spec['rows']):
            if config == protocol.CLONE_REFERENCE_CONFIG:
                rid = protocol.CLONE_REFERENCE_ID
                text = protocol.CLONE_REFERENCE_TEXT
                duration = 575464 / 4 / 24000
                speaker = None
                audio_sha = protocol.CLONE_REFERENCE_SHA256
            elif config in protocol.HUMAN_REFERENCE_CONFIGS:
                rid = f'tts-{language}-human:row{index:04d}'
                text = f'{language} human sentence {index} ' + 'word ' * (index % 4)
                duration = 4.0 + index * 0.05
                speaker = f'spk{index % 7}'
                audio_sha = ('a' if language == 'sna' else 'b') * 64
            elif config == 'tts_sna_kwayedza':
                rid = f'tts-sna-kwayedza:row{index:02d}'
                text = f'shona news sentence number {index} here'
                duration = None
                speaker = None
                audio_sha = None
            elif config == 'tts_nde_umthunywa':
                rid = f'tts-nde-umthunywa:row{index:02d}'
                text = f'ndebele news sentence number {index} here'
                duration = None
                speaker = None
                audio_sha = None
            elif config == 'tts_sna_code_switch':
                rid = f'tts-sna-code-switch:row{index:02d}'
                text = f'shona english code switch {index} meeting'
                duration = None
                speaker = None
                audio_sha = None
            elif config == 'tts_eng_news':
                rid = f'tts-eng-news:row{index:02d}'
                text = f'english news sentence number {index} here'
                duration = None
                speaker = None
                audio_sha = None
            elif config == 'tts_sna_drafted_challenge':
                rid = f'tts-sna-drafted:row{index:02d}'
                text = f'shona drafted challenge prompt {index} here'
                duration = None
                speaker = None
                audio_sha = None
            elif config == 'tts_nde_drafted_challenge':
                rid = f'tts-nde-drafted:row{index:02d}'
                text = f'ndebele drafted challenge prompt {index} here'
                duration = None
                speaker = None
                audio_sha = None
            else:
                raise AssertionError(config)
            rows.append({
                'id': rid,
                'config': config,
                'task': 'tts',
                'text': text,
                'language': language,
                'domain': DOMAIN_BY_CONFIG[config],
                'duration': duration,
                'speaker_id': speaker,
                'audio_sha256': audio_sha,
                'text_sha256': protocol.text_sha256(text),
                'char_count': len(text),
                'word_count': len(text.split()),
            })
    return rows


def make_gold():
    manifest = make_manifest_rows()
    return release.build_gold_rows(manifest)


def test_build_gold_accepts_release_manifest_shape():
    # The frozen release manifest is a sidecar without per-row task and labels
    # mixed code-switch rows by the source segment language (eng or sna).
    rows = make_manifest_rows()
    for row in rows:
        row.pop('task', None)
        if row['config'] == 'tts_sna_code_switch':
            index = int(row['id'].rsplit('row', 1)[1])
            row['language'] = 'eng' if index % 2 == 0 else 'sna'
    gold_tts, gold_human = release.build_gold_rows(rows)
    assert len(gold_tts) == protocol.TTS_TOTAL_ROWS
    assert len(gold_human) == protocol.HUMAN_GOLD_ROWS
    bad = [dict(r) for r in rows]
    target = next(r for r in bad if r['config'] == 'tts_sna_code_switch')
    target['language'] = 'nde'
    with pytest.raises(ValueError):
        release.build_gold_rows(bad)
    bad_task = [dict(r) for r in rows]
    next(r for r in bad_task if str(r['config']).startswith('tts_'))['task'] = 'asr'
    with pytest.raises(ValueError):
        release.build_gold_rows(bad_task)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def make_audio_map(gold_human, root: Path | None = None):
    entries = {}
    for row in gold_human:
        rid = row['id']
        if rid == protocol.CLONE_REFERENCE_ID:
            path = 'human/clone.wav'
            rate = 24000
            sha = protocol.CLONE_REFERENCE_SHA256
            duration = row['duration']
            fmt = 'WAV'
            subtype = 'FLOAT'
        else:
            path = f'human/{protocol.safe_filename(rid)}.flac'
            rate = 16000
            sha = row['audio_sha256']
            duration = row['duration']
            fmt = 'FLAC'
            subtype = 'PCM_16'
        entries[rid] = {
            'id': rid,
            'config': row['config'],
            'path': path,
            'sha256': sha,
            'sample_rate': rate,
            'channels': 1,
            'frames': int(round(duration * rate)),
            'duration': duration,
            'format': fmt,
            'subtype': subtype,
            'source': 'embedded_parquet_bytes',
        }
    if root is not None:
        release.write_json(release.audio_map_path(root), entries)
    return entries


def write_smoke_inputs(root: Path):
    gold_tts, gold_human = make_gold()
    smoke_tts = release.select_smoke_rows(gold_tts)
    smoke_human = release.smoke_human_rows(smoke_tts)
    write_jsonl(root / 'gold_tts.jsonl', gold_tts)
    write_jsonl(root / 'gold_human.jsonl', gold_human)
    write_jsonl(root / 'smoke' / 'gold_tts.jsonl', smoke_tts)
    write_jsonl(root / 'smoke' / 'gold_human.jsonl', smoke_human)
    audio_map = make_audio_map(gold_human, root)
    return gold_tts, gold_human, smoke_tts, smoke_human, audio_map


def test_ready_pin_and_tamper():
    payload = (ROOT / 'results' / 'release-20261220a' / 'READY.json').read_bytes()
    ready = release.verify_ready_bytes(payload)
    assert ready['rows'] == 4147
    assert ready['audio_rows'] == 4030
    assert ready['text_only_rows'] == 117
    assert ready['tts_human_clips'] == 600
    assert ready['configs']['tts_sna_drafted_challenge']['clips'] == 20
    assert ready['configs']['tts_nde_drafted_challenge']['clips'] == 20
    with pytest.raises(ValueError):
        release.verify_ready_bytes(payload[:-1] + b' ')


def test_protocol_normalization_seeds_and_chunking():
    assert protocol.normalize_text('  Héllo,\tWORLD!!  ') == 'héllo world'
    assert protocol.normalize_text('a-b/c_d') == 'a b c d'
    seed = protocol.derive_seed('tts-sna-human:row0001')
    assert 0 <= seed < (1 << 63)
    assert seed == protocol.derive_seed('tts-sna-human:row0001')
    assert seed != protocol.derive_seed('tts-sna-human:row0002')
    assert protocol.derive_chunk_seed('row', 0) != protocol.derive_chunk_seed('row', 1)
    assert protocol.bootstrap_seed('tts_sna_human_reference') == protocol.bootstrap_seed(
        'tts_sna_human_reference')
    assert protocol.safe_filename('a b') != protocol.safe_filename('a__b')

    chunks = protocol.chunk_text(
        'One two three. Four five six! Seven?', max_chars=20)
    assert all(len(chunk) <= 20 for chunk in chunks)
    assert chunks == ['One two three.', 'Four five six!', 'Seven?']
    long = protocol.chunk_text('a' * 450, max_chars=200)
    assert [len(chunk) for chunk in long] == [200, 200, 50]
    assert protocol.chunk_text('') == []


def test_build_gold_rows_and_smoke_selection():
    gold_tts, gold_human = make_gold()
    assert len(gold_tts) == protocol.TTS_TOTAL_ROWS == 718
    assert len(gold_human) == protocol.HUMAN_GOLD_ROWS == 601
    counts = {}
    for row in gold_tts:
        counts[row['config']] = counts.get(row['config'], 0) + 1
    assert counts == {config: spec['rows']
                      for config, spec in protocol.TTS_CONFIG_SPECS.items()}
    assert counts['tts_sna_drafted_challenge'] == 20
    assert counts['tts_nde_drafted_challenge'] == 20
    assert len(systems.prompt_rows(gold_tts)) == protocol.TTS_PROMPT_ROWS == 717
    assert systems.clone_row(gold_tts)['id'] == protocol.CLONE_REFERENCE_ID

    smoke_tts = release.select_smoke_rows(gold_tts)
    assert len(smoke_tts) == 17
    assert any(row['id'] == protocol.CLONE_REFERENCE_ID for row in smoke_tts)
    smoke_by_config = {}
    for row in smoke_tts:
        smoke_by_config[row['config']] = smoke_by_config.get(row['config'], 0) + 1
    assert smoke_by_config['tts_sna_clone_reference'] == 1
    assert all(count == 2 for config, count in smoke_by_config.items()
               if config != 'tts_sna_clone_reference')
    smoke_human = release.smoke_human_rows(smoke_tts)
    assert len(smoke_human) == 5
    assert sum(row['config'] == 'tts_sna_human_reference' for row in smoke_human) == 2
    assert sum(row['config'] == 'tts_nde_human_reference' for row in smoke_human) == 2


def test_system_plans_and_openweight_higgs():
    gold_tts, _ = make_gold()
    prompts = systems.prompt_rows(gold_tts)
    assert systems.list_systems() == (
        'taura_tts_0_6b', 'omnivoice_base', 'africa_tts', 'omnivoice_africa',
        'higgs_tts_3', 'mms_tts_sna',
    )
    taura = systems.plan_generation('taura_tts_0_6b', prompts, {})
    assert taura['counts']['pending_synthesis'] == 717
    assert taura['counts']['failed_unsupported_language'] == 0
    assert taura['counts']['native_language_prompts'] == 717
    assert taura['counts']['fallback_language_prompts'] == 0
    base = systems.plan_generation('omnivoice_base', prompts, {})
    assert base['counts']['pending_synthesis'] == 717
    assert base['counts']['failed_unsupported_language'] == 0
    assert base['counts']['native_language_prompts'] == 386
    assert base['counts']['fallback_language_prompts'] == 331
    africa = systems.plan_generation('africa_tts', prompts, {})
    assert africa['counts']['pending_synthesis'] == 717
    assert africa['counts']['fallback_language_prompts'] == 331
    fork = systems.plan_generation('omnivoice_africa', prompts, {})
    assert fork['counts']['pending_synthesis'] == 717
    assert fork['counts']['fallback_language_prompts'] == 331
    mms = systems.plan_generation('mms_tts_sna', prompts, {})
    assert mms['counts']['pending_synthesis'] == 717
    assert mms['counts']['failed_unsupported_language'] == 0
    assert mms['counts']['native_language_prompts'] == 362
    assert mms['counts']['fallback_language_prompts'] == 355
    higgs = systems.plan_generation('higgs_tts_3', prompts, {})
    assert higgs['blocked'] is False
    assert higgs['counts'] == {
        'prompts': 717, 'total_with_clone': 718, 'pending_synthesis': 717,
        'failed_blocked': 0, 'failed_unsupported_language': 0,
        'native_language_prompts': 0, 'fallback_language_prompts': 717,
    }
    higgs_spec = systems.get_system('higgs_tts_3')
    assert higgs_spec['kind'] == 'higgs_vllm_local'
    assert higgs_spec['model_repo'] == 'bosonai/higgs-tts-3-4b'
    assert higgs_spec['model_revision'] == '239f63fb7b02b1aa085f98d9efae5e35cc5523e8'
    config = systems.higgs_configuration({})
    assert config['api_required'] is False
    assert config['weight_commit_pin'] is True


def test_adapter_pure_helpers():

    assert adapters.resolve_language(
        systems.get_system('taura_tts_0_6b'),
        {'language': 'nde'}) == 'Zimbabwean Ndebele'
    assert adapters.resolve_language(
        systems.get_system('mms_tts_sna'), {'language': 'sna'}) is None
    with pytest.raises(adapters.AdapterGenerationError):
        adapters.resolve_language(
            systems.get_system('taura_tts_0_6b'), {'language': 'fra'})

    row_nde = {'id': 'x', 'config': 'tts_nde_human_reference', 'language': 'nde'}
    row_cs = {'id': 'y', 'config': 'tts_sna_code_switch', 'language': 'sna'}
    base_plan = systems.language_plan(systems.get_system('omnivoice_base'), row_nde)
    assert base_plan['language_mode'] == 'auto_language_id'
    assert base_plan['language_argument'] is None
    africa_plan = systems.language_plan(systems.get_system('africa_tts'), row_nde)
    assert africa_plan['language_mode'] == 'ipa_shona_g2p_fallback'
    assert africa_plan['language_argument'] == 'sna'
    assert africa_plan['g2p_language'] == 'sna'
    fork_plan = systems.language_plan(systems.get_system('omnivoice_africa'), row_nde)
    assert fork_plan['language_mode'] == 'auto_language_id_ipa_shona_g2p'
    assert fork_plan['language_argument'] is None
    assert fork_plan['reference_prompt_language'] == 'sna'
    mms_plan = systems.language_plan(systems.get_system('mms_tts_sna'), row_nde)
    assert mms_plan['language_mode'] == 'fixed_shona_model_no_language_control'
    higgs_plan = systems.language_plan(systems.get_system('higgs_tts_3'), row_nde)
    assert higgs_plan['language_mode'] == 'reference_conditioned_no_language_control'
    assert higgs_plan['language_argument'] is None
    higgs_cs_plan = systems.language_plan(systems.get_system('higgs_tts_3'), row_cs)
    assert higgs_cs_plan['language_mode'] == 'reference_conditioned_no_language_control'
    assert higgs_cs_plan['language_argument'] is None
    with pytest.raises(ValueError):
        systems.language_plan(systems.get_system('taura_tts_0_6b'),
                              {'config': 'x', 'language': 'fra'})

    array, peak = adapters.validate_audio(np.ones((2, 100), dtype=np.float64) * 0.25, 16000)
    assert array.shape == (100,) and array.dtype == np.float32
    assert peak == pytest.approx(0.25)
    for bad, rate in ((np.array([]), 16000),
                      (np.array([0.0, 0.0]), 16000),
                      (np.array([np.nan, 0.1]), 16000),
                      (np.array([0.1]), 0)):
        with pytest.raises(adapters.AdapterGenerationError):
            adapters.validate_audio(bad, rate)

    random.seed(1)
    adapters.set_deterministic_seed(12345)
    first = (random.random(), float(np.random.rand()))
    random.seed(2)
    adapters.set_deterministic_seed(12345)
    second = (random.random(), float(np.random.rand()))
    assert first == second
    assert isinstance(adapters.environment_metadata(), dict)

    gold_tts, _ = make_gold()
    row = systems.prompt_rows(gold_tts)[0]
    failed = adapters.failure_record(
        'taura_tts_0_6b', systems.get_system('taura_tts_0_6b'), row,
        'unsupported_language', 'not supported')
    assert failed['status'] == 'failed'
    assert failed['failure_kind'] == 'unsupported_language'
    assert failed['language_mode'] == 'native'
    assert failed['audio'] is None


class FakeAdapter:
    instances = 0

    def __init__(self, system, root, clone_path, clone_text, env, fail_ids=None):
        self.system = system
        self.spec = systems.get_system(system)
        self.fail_ids = set(fail_ids or ())
        FakeAdapter.instances += 1
        self.loaded = False
        self.closed = False

    def load(self):
        self.loaded = True

    def generate(self, row):
        if row['id'] in self.fail_ids:
            raise RuntimeError('synthetic generation failure')
        plan = systems.language_plan(self.spec, row)
        info = {
            'seed': protocol.derive_seed(row['id']),
            'generation_seconds': 0.001,
            'language_mode': plan['language_mode'],
            'language_requested': plan['language_requested'],
            'language_argument': plan['language_argument'],
            'g2p_language': plan['g2p_language'],
            'text_frontend': 'fake_frontend',
            'language_hint': plan['language_argument'],
            'model': {
                'repo': self.spec.get('model_repo'),
                'revision': self.spec.get('model_revision'),
                'code_repo': self.spec.get('code_repo'),
                'code_revision': self.spec.get('code_revision'),
                'license': self.spec.get('license'),
            },
            'settings': dict(self.spec.get('generation') or {}),
        }
        return np.full(1600, 0.125, dtype=np.float32), 16000, info

    def close(self):
        self.closed = True


def fake_writer(path: Path, audio, rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'RIFF-fake-wav')


def factory_factory(fail_ids=None):
    def factory(system, root, clone_path, clone_text, env):
        return FakeAdapter(system, root, clone_path, clone_text, env, fail_ids)
    return factory


class SneverFactory:
    called = 0

    def __call__(self, *args, **kwargs):
        SneverFactory.called += 1
        raise AssertionError('adapter factory must not be called')


def test_synthesize_smoke_and_fail_closed(tmp_path):
    _, _, smoke_tts, _, _ = write_smoke_inputs(tmp_path)
    root = tmp_path
    published = []

    summary = synthesize.run(
        root, 'taura_tts_0_6b', smoke=True, env={},
        adapter_factory=factory_factory(), wav_writer=fake_writer,
        publish_fn=lambda: published.append(True), progress=None)
    assert published == [True]
    assert summary['rows'] == 17
    assert summary['by_status'] == {'ok': 16, 'reference': 1}
    records = release.read_jsonl(root / 'smoke' / 'synthesis' / 'taura_tts_0_6b.jsonl')
    assert len(records) == 17
    assert {r['id'] for r in records} == {r['id'] for r in smoke_tts}
    clone = next(r for r in records if r['id'] == protocol.CLONE_REFERENCE_ID)
    assert clone['status'] == 'reference'
    assert clone['audio'] == 'human/clone.wav'
    assert clone['generation_seconds'] is None
    ok_rows = [r for r in records if r['status'] == 'ok']
    assert all((root / r['audio']).exists() for r in ok_rows)
    assert all((root / r['audio']).read_bytes() == b'RIFF-fake-wav' for r in ok_rows)

    # Compatible successful rows are reused on a rerun.
    before = FakeAdapter.instances
    again = synthesize.run(
        root, 'taura_tts_0_6b', smoke=True, env={},
        adapter_factory=factory_factory(), wav_writer=fake_writer, progress=None)
    assert FakeAdapter.instances == before
    assert again['by_status'] == {'ok': 16, 'reference': 1}

    # MMS has no language control: all rows are attempted with the fixed Shona
    # model and non-Shona rows are labelled as non-native fallback controls.
    mms = synthesize.run(
        root, 'mms_tts_sna', smoke=True, env={},
        adapter_factory=factory_factory(), wav_writer=fake_writer, progress=None)
    assert mms['by_status'] == {'ok': 16, 'reference': 1}
    mms_records = release.read_jsonl(
        root / 'smoke' / 'synthesis' / 'mms_tts_sna.jsonl')
    mms_ok = [r for r in mms_records if r['status'] == 'ok']
    assert {r['language_mode'] for r in mms_ok if r['language'] == 'sna'} == {'native'}
    assert {r['language_mode'] for r in mms_ok if r['language'] != 'sna'} == {
        'fixed_shona_model_no_language_control'}
    assert all(r['language_hint'] is None for r in mms_ok)

    # Base OmniVoice uses documented language=None auto mode for unsupported nde.
    base_run = synthesize.run(
        root, 'omnivoice_base', smoke=True, env={},
        adapter_factory=factory_factory(), wav_writer=fake_writer, progress=None)
    assert base_run['by_status'] == {'ok': 16, 'reference': 1}
    base_records = release.read_jsonl(
        root / 'smoke' / 'synthesis' / 'omnivoice_base.jsonl')
    base_nde = [r for r in base_records
                if r['status'] == 'ok' and r['language'] == 'nde']
    assert base_nde
    assert all(r['language_mode'] == 'auto_language_id' for r in base_nde)
    assert all(r['language_argument'] is None for r in base_nde)

    # Open-weight Higgs requires no hosted API credentials or model alias.
    higgs_run = synthesize.run(
        root, 'higgs_tts_3', smoke=True, env={},
        adapter_factory=factory_factory(), wav_writer=fake_writer, progress=None)
    assert higgs_run['blocked'] is False
    assert higgs_run['by_status'] == {'ok': 16, 'reference': 1}
    higgs_records = release.read_jsonl(
        root / 'smoke' / 'synthesis' / 'higgs_tts_3.jsonl')
    higgs_ok = [r for r in higgs_records if r['status'] == 'ok']
    assert {r['language_mode'] for r in higgs_ok} == {
        'reference_conditioned_no_language_control'}
    assert all(r['language_argument'] is None for r in higgs_ok)

    # If every supported row fails after load, the run refuses to look valid.
    with pytest.raises(RuntimeError):
        synthesize.run(
            root, 'africa_tts', smoke=True, env={},
            adapter_factory=factory_factory(
                fail_ids={r['id'] for r in smoke_tts if r['config'] != 'tts_sna_clone_reference'}),
            wav_writer=fake_writer, progress=None)
    aborted = release.read_jsonl(
        root / 'smoke' / 'synthesis' / 'africa_tts.jsonl')
    assert len(aborted) == 17
    assert sum(r['status'] == 'ok' for r in aborted) == 0


def test_inzwa_assembly_and_shared_clone(tmp_path):
    root = tmp_path
    _, _, smoke_tts, smoke_human, audio_map = write_smoke_inputs(root)
    system = 'taura_tts_0_6b'
    synthesis_by_id = {}
    failed_id = next(r['id'] for r in smoke_tts if r['id'] != protocol.CLONE_REFERENCE_ID)
    for row in smoke_tts:
        rid = row['id']
        if rid == protocol.CLONE_REFERENCE_ID:
            continue
        if rid == failed_id:
            synthesis_by_id[rid] = {
                'id': rid, 'config': row['config'], 'status': 'failed',
                'failure_kind': 'unsupported_language', 'error': 'no support',
                'audio': None,
            }
            continue
        rel = f'smoke/audio/{system}/{protocol.safe_filename(rid)}.wav'
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'RIFF')
        synthesis_by_id[rid] = {
            'id': rid, 'config': row['config'], 'status': 'ok',
            'failure_kind': None, 'error': None, 'audio': rel,
            'language_mode': 'native', 'language_requested': row['language'],
            'text_frontend': 'raw_text',
        }
    prepared = []
    for row in smoke_tts:
        item = dict(row)
        if item['id'] == protocol.CLONE_REFERENCE_ID:
            item['_audio_entry'] = audio_map[item['id']]
        prepared.append(item)
    calls = []

    def transcribe(path):
        calls.append(path)
        return 'shared transcript'

    info = inzwa.announced_asr_info()
    predictions = inzwa.assemble_predictions(
        prepared, synthesis_by_id, protocol.CLONE_REFERENCE_ID,
        'shared transcript', transcribe, root, info)
    assert len(predictions) == 17
    by_id = {p['id']: p for p in predictions}
    assert len(calls) == 15  # 16 prompt rows minus the one failed synthesis
    assert by_id[failed_id]['status'] == 'failed'
    assert by_id[failed_id]['hypothesis'] == ''
    assert by_id[failed_id]['failure_kind'] == 'unsupported_language'
    clone = by_id[protocol.CLONE_REFERENCE_ID]
    assert clone['status'] == 'reference'
    assert clone['hypothesis'] == 'shared transcript'
    assert clone['failure_kind'] is None
    assert all(p['status'] == 'ok' and p['language_mode'] == 'native'
               and p['text_frontend'] == 'raw_text'
               for p in predictions
               if p['id'] not in (failed_id, protocol.CLONE_REFERENCE_ID))

    # Reuse existing ASR hypotheses when asr revision and audio SHA match.
    calls.clear()
    reused = inzwa.assemble_predictions(
        prepared, synthesis_by_id, protocol.CLONE_REFERENCE_ID,
        'shared transcript', transcribe, root, info,
        existing_by_id=by_id)
    assert calls == []
    assert len(reused) == 17
    assert reused == predictions

    # Missing generated audio is an explicit failure, not a silent drop.
    missing_id = next(r['id'] for r in smoke_tts
                      if r['id'] not in (protocol.CLONE_REFERENCE_ID, failed_id))
    synthesis_by_id[missing_id]['audio'] = 'smoke/audio/does-not-exist.wav'
    missing = {p['id']: p for p in inzwa.assemble_predictions(
        prepared, synthesis_by_id, protocol.CLONE_REFERENCE_ID,
        'shared transcript', transcribe, root, info)}
    assert missing[missing_id]['status'] == 'failed'
    assert missing[missing_id]['failure_kind'] == 'missing_audio'
    assert missing[missing_id]['hypothesis'] == ''

    # Human-reference assembly uses audio_map files and the same shared clone.
    human_calls = []

    def human_transcribe(path):
        human_calls.append(path)
        return 'human transcript'

    for row in smoke_human:
        if row['id'] == protocol.CLONE_REFERENCE_ID:
            continue
        path = root / audio_map[row['id']]['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fLaC')
    human_predictions = inzwa.assemble_human_predictions(
        smoke_human, audio_map, protocol.CLONE_REFERENCE_ID,
        'shared transcript', human_transcribe, root, info)
    assert len(human_predictions) == 5
    assert len(human_calls) == 4
    human_by_id = {p['id']: p for p in human_predictions}
    assert human_by_id[protocol.CLONE_REFERENCE_ID]['status'] == 'reference'
    assert all(p['status'] == 'ok' for p in human_predictions
               if p['id'] != protocol.CLONE_REFERENCE_ID)
    human_calls.clear()
    human_reused = inzwa.assemble_human_predictions(
        smoke_human, audio_map, protocol.CLONE_REFERENCE_ID,
        'shared transcript', human_transcribe, root, info,
        existing_by_id=human_by_id)
    assert human_calls == []
    assert len(human_reused) == 5

    # Shared clone transcript is cached once.
    cache_calls = []

    def clone_transcribe(path):
        cache_calls.append(path)
        return 'clone transcript'

    out_root = root / 'smoke'
    first = inzwa.shared_clone_transcript(
        out_root, audio_map, protocol.CLONE_REFERENCE_ID,
        clone_transcribe, info, root)
    second = inzwa.shared_clone_transcript(
        out_root, audio_map, protocol.CLONE_REFERENCE_ID,
        clone_transcribe, info, root)
    assert first[0] == second[0] == 'clone transcript'
    assert len(cache_calls) == 1
    assert (out_root / 'predictions' / '_shared_clone.json').exists()


def test_frozen_score_and_wrapper(tmp_path):
    scorer = score_mod.load_frozen_scorer()
    gold = [
        {'id': 'a', 'config': 'tts_sna_human_reference', 'text': 'hello world',
         'domain': 'human_reference', 'language': 'sna'},
        {'id': 'b', 'config': 'tts_sna_human_reference', 'text': 'foo bar',
         'domain': 'human_reference', 'language': 'sna'},
    ]
    predictions = [
        {'id': 'a', 'hypothesis': 'hello world', 'status': 'ok'},
        {'id': 'b', 'hypothesis': '', 'status': 'failed'},
    ]
    result = scorer.score(gold, predictions)
    metric = result['per_config']['tts_sna_human_reference']
    assert metric['clips'] == 2
    assert metric['wer'] == pytest.approx(0.5)
    assert metric['failed_requests'] == 1
    assert result['all_predictions_accounted_for'] is True
    with pytest.raises(ValueError):
        scorer.score(gold, predictions[:1])

    root = tmp_path
    _, _, smoke_tts, _, _ = write_smoke_inputs(root)
    pred_path = root / 'smoke' / 'predictions' / 'taura_tts_0_6b.jsonl'
    preds = []
    for row in smoke_tts:
        status = 'reference' if row['id'] == protocol.CLONE_REFERENCE_ID else 'ok'
        preds.append({
            'id': row['id'], 'config': row['config'],
            'language': row['language'], 'domain': row['domain'],
            'text': row['text'], 'hypothesis': row['text'], 'status': status,
        })
    write_jsonl(pred_path, preds)
    first = score_mod.score_target(
        root, 'taura_tts_0_6b', smoke=True, progress=None)
    out_path = root / 'smoke' / 'scores' / 'taura_tts_0_6b.json'
    assert out_path.exists()
    assert first['metrics']['per_config']['tts_sna_human_reference']['wer'] == 0.0
    assert first['metrics']['per_config']['tts_sna_clone_reference']['clips'] == 1
    mtime = out_path.stat().st_mtime_ns
    reused = score_mod.score_target(root, 'taura_tts_0_6b', smoke=True, progress=None)
    assert reused == first
    assert out_path.stat().st_mtime_ns == mtime
    target_row = next(r for r in smoke_tts
                      if r['config'] == 'tts_sna_human_reference')
    for pred in preds:
        if pred['id'] == target_row['id']:
            pred['hypothesis'] = 'changed'
    write_jsonl(pred_path, preds)
    with pytest.raises(FileExistsError):
        score_mod.score_target(root, 'taura_tts_0_6b', smoke=True, progress=None)
    forced = score_mod.score_target(
        root, 'taura_tts_0_6b', smoke=True, force=True, progress=None)
    assert forced['metrics']['per_config']['tts_sna_human_reference']['wer'] > 0


def test_analyze_paired_bootstrap_and_reuse(tmp_path):
    root = tmp_path
    _, _, smoke_tts, smoke_human, _ = write_smoke_inputs(root)
    human_preds = []
    for row in smoke_human:
        status = 'reference' if row['id'] == protocol.CLONE_REFERENCE_ID else 'ok'
        human_preds.append({
            'id': row['id'], 'config': row['config'],
            'language': row['language'], 'domain': row['domain'],
            'text': row['text'], 'hypothesis': row['text'], 'status': status,
        })
    write_jsonl(root / 'smoke' / 'predictions' / 'human.jsonl', human_preds)
    taura_preds = []
    for row in smoke_tts:
        if row['id'] == protocol.CLONE_REFERENCE_ID:
            hypothesis, status = row['text'], 'reference'
        else:
            hypothesis, status = 'wrong output', 'ok'
        taura_preds.append({
            'id': row['id'], 'config': row['config'],
            'language': row['language'], 'domain': row['domain'],
            'text': row['text'], 'hypothesis': hypothesis, 'status': status,
            'language_mode': 'native',
        })
    write_jsonl(root / 'smoke' / 'predictions' / 'taura_tts_0_6b.jsonl', taura_preds)
    analysis = analyze.run(
        root, smoke=True, replicates=20,
        targets=['taura_tts_0_6b', 'human'], progress=None)
    assert analysis['smoke'] is True
    assert analysis['protocol']['bootstrap_replicates'] == 20
    assert analysis['protocol']['cross_language_headline'] is None
    assert set(analysis['human_reference']) == {
        'tts_sna_human_reference', 'tts_nde_human_reference'}
    sna = analysis['human_reference']['tts_sna_human_reference']
    assert sna['rows'] == 2
    assert sna['systems']['human']['wer']['estimate'] == 0.0
    assert sna['systems']['human']['language_modes'] == {'human_reference': 2}
    assert sna['systems']['taura_tts_0_6b']['language_modes'] == {'native': 2}
    assert sna['systems']['taura_tts_0_6b']['native_language_rows'] == 2
    assert sna['systems']['taura_tts_0_6b']['fallback_or_unnative_rows'] == 0
    assert sna['systems']['taura_tts_0_6b']['wer']['estimate'] > 0.0
    assert sna['systems']['taura_tts_0_6b']['wer']['ci95'] is not None
    assert len(sna['systems']['taura_tts_0_6b']['wer']['ci95']) == 2
    assert sna['paired']['taura_tts_0_6b']['vs_human']['wer']['estimate'] == \
        sna['systems']['taura_tts_0_6b']['wer']['estimate']
    assert 'taura_tts_0_6b' not in analysis['challenge']
    assert set(analysis['challenge']) == set(protocol.CHALLENGE_CONFIGS)
    assert analysis['clone_reference']['rows'] == 1
    assert analysis['clone_reference']['systems']['taura_tts_0_6b']['wer'] == 0.0
    assert analysis['predictions_sha256']['human']
    out_path = root / 'smoke' / 'analysis.json'
    mtime = out_path.stat().st_mtime_ns
    reused = analyze.run(
        root, smoke=True, replicates=20,
        targets=['taura_tts_0_6b', 'human'], progress=None)
    assert reused == analysis
    assert out_path.stat().st_mtime_ns == mtime
    analyze.run(
        root, smoke=True, replicates=20,
        targets=['taura_tts_0_6b', 'human'], force=True, progress=None)
    assert out_path.stat().st_mtime_ns >= mtime


class FakeS3:
    def __init__(self):
        self.uploads = []

    def upload_file(self, filename, bucket, key, ExtraArgs=None):
        self.uploads.append({
            'filename': filename, 'bucket': bucket, 'key': key,
            'ExtraArgs': ExtraArgs or {},
        })

    def keys(self):
        return [entry['key'] for entry in self.uploads]


def test_publish_status_and_failure_receipts(tmp_path):
    root = tmp_path
    (root / 'audio' / 'taura').mkdir(parents=True)
    (root / 'audio' / 'taura' / 'x.wav').write_bytes(b'RIFF')
    (root / 'predictions').mkdir(parents=True)
    (root / 'predictions' / 'taura.jsonl').write_text('{"id": "a"}\n')
    (root / 'source' / 'parquet').mkdir(parents=True)
    (root / 'source' / 'parquet' / 'a.parquet').write_bytes(b'PAR1')
    (root / 'human').mkdir(parents=True)
    (root / 'human' / 'a.flac').write_bytes(b'fLaC')
    (root / 'smoke' / 'audio').mkdir(parents=True)
    (root / 'smoke' / 'audio' / 's.wav').write_bytes(b'RIFF')

    s3 = FakeS3()
    summary = publish.publish_run(
        root, bucket='bucket', prefix='prefix', s3=s3, status=None)
    assert summary['uploaded'] == 3  # audio x, predictions, smoke audio
    keys = s3.keys()
    assert 'prefix/audio/taura/x.wav' in keys
    assert 'prefix/predictions/taura.jsonl' in keys
    assert 'prefix/smoke/audio/s.wav' in keys
    assert 'prefix/.publish-manifest.json' in keys
    assert not any(key.startswith('prefix/source/') for key in keys)
    assert not any(key.startswith('prefix/human/') for key in keys)
    audio_upload = next(e for e in s3.uploads if e['key'].endswith('x.wav'))
    assert audio_upload['ExtraArgs']['Metadata']['sha256'] == protocol.sha256_file(
        root / 'audio' / 'taura' / 'x.wav')
    assert audio_upload['ExtraArgs']['ContentType'] == 'audio/x-wav'

    # Unchanged files are not re-uploaded; only the manifest is refreshed.
    s3.uploads.clear()
    second = publish.publish_run(
        root, bucket='bucket', prefix='prefix', s3=s3, status=None)
    assert second['uploaded'] == 0
    assert second['skipped'] == 3
    assert s3.keys() == ['prefix/.publish-manifest.json']

    (root / 'predictions' / 'taura.jsonl').write_text('{"id": "b"}\n')
    s3.uploads.clear()
    third = publish.publish_run(
        root, bucket='bucket', prefix='prefix', s3=s3, status=None)
    assert third['uploaded'] == 1
    assert 'prefix/predictions/taura.jsonl' in s3.keys()

    s3.uploads.clear()
    no_audio = publish.publish_run(
        root, bucket='bucket', prefix='prefix2', s3=s3,
        include_audio=False, include_inputs=True, status=None)
    keys = s3.keys()
    assert 'prefix2/human/a.flac' in keys
    assert 'prefix2/source/parquet/a.parquet' in keys
    assert not any('/audio/' in key for key in keys
                   if key != 'prefix2/.publish-manifest.json')
    assert no_audio['include_audio'] is False

    status = publish.write_status(root, 'started', message='hello')
    assert release.read_json(root / 'STATUS.json')['phase'] == 'started'
    assert status['message'] == 'hello'
    try:
        raise ValueError('synthetic failure')
    except ValueError as exc:
        failure_path = publish.write_failure(root, 'synthesize', 'taura', exc)
    assert failure_path.exists()
    failure = release.read_json(failure_path)
    assert failure['error_type'] == 'ValueError'
    assert failure['error'] == 'synthetic failure'
    assert release.read_json(root / 'STATUS.json')['phase'] == 'failed'
    assert release.read_json(root / 'STATUS.json')['target'] == 'taura'


def test_cli_parser_and_plan(tmp_path, capsys):
    root = tmp_path
    gold_tts, gold_human = make_gold()
    write_jsonl(root / 'gold_tts.jsonl', gold_tts)
    write_jsonl(root / 'gold_human.jsonl', gold_human)
    smoke_tts = release.select_smoke_rows(gold_tts)
    smoke_human = release.smoke_human_rows(smoke_tts)
    write_jsonl(root / 'smoke' / 'gold_tts.jsonl', smoke_tts)
    write_jsonl(root / 'smoke' / 'gold_human.jsonl', smoke_human)
    parser = cli.build_parser()
    args = parser.parse_args(['plan', '--root', str(root), '--system', 'mms_tts_sna'])
    assert args.command == 'plan'
    assert cli.dispatch(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['prompts'] == 717
    assert payload['systems']['mms_tts_sna']['counts']['pending_synthesis'] == 717
    assert cli.main(['status', '--root', str(root), '--phase', 'tested',
                     '--extra', '{"n": 1}']) == 0
    capsys.readouterr()
    assert release.read_json(root / 'STATUS.json')['n'] == 1


class _FakeTorch:
    float32 = 'float32'

    def __init__(self):
        self.seeds = []
        self.cuda = self

    def manual_seed(self, seed):
        self.seeds.append(seed)

    def manual_seed_all(self, seed):
        self.seeds.append(('cuda', seed))

    def is_available(self):
        return True

    def empty_cache(self):
        pass

    def get_device_name(self, index):
        return 'fake-gpu'

    class _Inference:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    def inference_mode(self):
        return self._Inference()


def _install_fake_module(monkeypatch, name, **attrs):
    import types

    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_omnivoice_adapter_loads_and_generates_in_fake_backends(monkeypatch, tmp_path):
    # Verifies the exact call contract without importing torch/omnivoice.

    fake_torch = _FakeTorch()
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)

    class FakeTensor:
        dtype = fake_torch.float32

    class FakeGenerationConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeOmniModel:
        def __init__(self):
            self.sampling_rate = 24000
            self.prompts = []
            self.generate_calls = []
            self.eval_called = False

        def eval(self):
            self.eval_called = True
            return self

        def parameters(self):
            return [FakeTensor()]

        def create_voice_clone_prompt(self, **kwargs):
            self.prompts.append(kwargs)
            return {'ref_text': kwargs['ref_text'], 'ref_audio': kwargs['ref_audio']}

        def generate(self, **kwargs):
            self.generate_calls.append(kwargs)
            return [np.full(2400, 0.1, dtype=np.float32)]

    fake_model = FakeOmniModel()
    load_calls = []

    class FakeOmniVoice:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            load_calls.append((path, kwargs))
            return fake_model

    lang_map = _install_fake_module(
        monkeypatch, 'omnivoice.utils.lang_map',
        LANG_IDS={'sna', 'eng'}, LANG_NAME_TO_ID={'shona': 'sna', 'english': 'eng'})
    genmod = _install_fake_module(
        monkeypatch, 'omnivoice.models.omnivoice',
        OmniVoiceGenerationConfig=FakeGenerationConfig,
        _convert_text_to_ipa=lambda text, lang: f'IPA[{lang}]:{text}')
    utils_pkg = _install_fake_module(monkeypatch, 'omnivoice.utils', lang_map=lang_map)
    models_pkg = _install_fake_module(monkeypatch, 'omnivoice.models', omnivoice=genmod)
    _install_fake_module(
        monkeypatch, 'omnivoice',
        OmniVoice=FakeOmniVoice, models=models_pkg, utils=utils_pkg)
    _install_fake_module(
        monkeypatch, 'huggingface_hub',
        snapshot_download=lambda *args, **kwargs: str(tmp_path))

    clone = tmp_path / 'clone.wav'
    clone.write_bytes(b'clone')
    spec = systems.get_system('taura_tts_0_6b')
    adapter = adapters.OmniVoiceAdapter('taura_tts_0_6b', spec, tmp_path,
                                        clone, 'ref text', {})
    adapter.load()
    assert load_calls and load_calls[0][1]['load_asr'] is False
    assert load_calls[0][1]['dtype'] is fake_torch.float32
    assert fake_model.eval_called is True
    assert adapter.sample_rate == 24000
    assert fake_model.prompts[0]['ref_text'] == 'ref text'
    assert fake_model.prompts[0]['preprocess_prompt'] is True

    row = {'id': 'tts-nde-human:row1', 'config': 'tts_nde_human_reference',
           'language': 'nde', 'text': 'Sawubona'}
    audio, rate, info = adapter.generate(row)
    assert rate == 24000 and audio.shape == (2400,)
    call = fake_model.generate_calls[0]
    assert call['language'] == 'Zimbabwean Ndebele'
    assert call['speed'] == 1.0
    assert call['instruct'] is None
    assert call['voice_clone_prompt']['ref_text'] == 'ref text'
    assert info['seed'] == protocol.derive_seed(row['id'])
    assert info['reference_text_mode'].startswith('raw transcript')
    assert info['language_mode'] == 'native'
    assert info['language_requested'] == 'nde'
    assert info['language_argument'] == 'Zimbabwean Ndebele'
    adapter.close()

    # Base OmniVoice has no Ndebele mapping and uses documented language=None.
    fake_model.prompts.clear()
    fake_model.generate_calls.clear()
    base_spec = systems.get_system('omnivoice_base')
    base_adapter = adapters.OmniVoiceAdapter(
        'omnivoice_base', base_spec, tmp_path, clone, 'ref text', {})
    base_adapter.load()
    base_audio, base_rate, base_info = base_adapter.generate({
        'id': 'tts-nde-human:row2', 'config': 'tts_nde_human_reference',
        'language': 'nde', 'text': 'Sawubona'})
    assert base_rate == 24000 and base_audio.shape == (2400,)
    assert fake_model.generate_calls[0]['language'] is None
    assert base_info['language_mode'] == 'auto_language_id'
    assert base_info['language_argument'] is None
    assert base_info['language_requested'] == 'nde'
    base_adapter.close()

    # Fork pre-converts the reference transcript per target language and
    # passes use_ipa=True so target text is converted inside generate().
    fake_model.prompts.clear()
    fake_model.generate_calls.clear()
    fork_spec = systems.get_system('omnivoice_africa')
    fork = adapters.OmniVoiceAfricaAdapter(
        'omnivoice_africa', fork_spec, tmp_path, clone, 'ref text', {})
    fork.load()
    assert sorted(p['ref_text'] for p in fake_model.prompts) == [
        'IPA[English]:ref text', 'IPA[Shona]:ref text']
    fork_row = {'id': 'tts-sna-human:row1', 'config': 'tts_sna_human_reference',
                'language': 'sna', 'text': 'Mhoro'}
    fork.generate(fork_row)
    fork_call = fake_model.generate_calls[0]
    assert fork_call['use_ipa'] is True
    assert fork_call['speed'] == 0.85
    assert fork_call['voice_clone_prompt']['ref_text'] == 'IPA[Shona]:ref text'
    assert fork_call['language'] == 'Shona'
    assert fork.generate(fork_row)[2]['language_mode'] == 'native'

    # Unsupported nde rows use language=None auto id + Shona G2P pre-conversion,
    # with use_ipa=False so the fork does not silently treat None as English.
    fake_model.generate_calls.clear()
    fork_nde = fork.generate({
        'id': 'tts-nde-human:row1', 'config': 'tts_nde_human_reference',
        'language': 'nde', 'text': 'Sawubona'})
    fallback_call = fake_model.generate_calls[0]
    assert fallback_call['language'] is None
    assert fallback_call['use_ipa'] is False
    assert fallback_call['text'] == 'IPA[Shona]:Sawubona'
    assert fallback_call['voice_clone_prompt']['ref_text'] == 'IPA[Shona]:ref text'
    assert fallback_call['speed'] == 0.85
    assert fork_nde[2]['language_mode'] == 'auto_language_id_ipa_shona_g2p'
    assert fork_nde[2]['g2p_language'] == 'sna'
    assert fork_nde[2]['text_frontend'] == 'africa_g2p_ipa_shona_fallback'
    fork.close()


def test_africa_tts_adapter_patches_reader_and_calls_clone(monkeypatch, tmp_path):
    fake_torch = _FakeTorch()
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)

    def wrong_reader(*args, **kwargs):
        raise AssertionError('16-bit stdlib audio_read should have been patched')

    def patched_reader(*args, **kwargs):
        return None

    tts_model = _install_fake_module(
        monkeypatch, 'pocket_tts.models.tts_model', audio_read=wrong_reader)
    audio_module = _install_fake_module(
        monkeypatch, 'pocket_tts.data.audio',
        _audio_read_with_soundfile=patched_reader)
    models_pkg = _install_fake_module(
        monkeypatch, 'pocket_tts.models', tts_model=tts_model)
    data_pkg = _install_fake_module(
        monkeypatch, 'pocket_tts.data', audio=audio_module)
    _install_fake_module(
        monkeypatch, 'pocket_tts', models=models_pkg, data=data_pkg)

    class FakeTensor:
        dtype = fake_torch.float32

    class FakeEngineModel:
        def parameters(self):
            return [FakeTensor()]

    class FakeAfrica:
        sample_rate = 24000

        def __init__(self):
            self.engine = types.SimpleNamespace(model=FakeEngineModel())
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return np.full(2400, 0.2, dtype=np.float32)

    fake_africa = FakeAfrica()
    load_calls = []

    class FakeAfricaTTS:
        @classmethod
        def load(cls, **kwargs):
            load_calls.append(kwargs)
            return fake_africa

    frontend = _install_fake_module(
        monkeypatch, 'africa_tts.frontend',
        to_ipa=lambda text, lang: f'IPA[{lang}]:{text}')
    _install_fake_module(
        monkeypatch, 'africa_tts', AfricaTTS=FakeAfricaTTS, frontend=frontend)
    _install_fake_module(monkeypatch, 'huggingface_hub',
                         snapshot_download=lambda *args, **kwargs: str(tmp_path))

    clone = tmp_path / 'clone.wav'
    clone.write_bytes(b'clone')
    spec = systems.get_system('africa_tts')
    adapter = adapters.AfricaTTSAdapter('africa_tts', spec, tmp_path, clone, 'ref', {})
    adapter.load()
    import pocket_tts.models.tts_model as pocket_model
    assert pocket_model.audio_read is patched_reader
    assert load_calls[0]['backend'] == 'torch'
    assert load_calls[0]['device'] == 'cuda'
    assert load_calls[0]['temperature'] == 0.3
    row = {'id': 'tts-eng-news:row1', 'config': 'tts_eng_news',
           'language': 'eng', 'text': 'hello'}
    audio, rate, info = adapter.generate(row)
    assert rate == 24000 and audio.shape == (2400,)
    call = fake_africa.calls[0]
    assert call['lang'] == 'eng'
    assert call['voice'] == str(clone)
    assert call['ipa'] is False
    assert call['text'] == 'hello'
    assert info['language_hint'] == 'eng'
    assert info['language_mode'] == 'native'

    # Unsupported nde pre-converts via africa_tts.frontend.to_ipa(text, 'sna')
    # and calls generate(..., lang='sna', ipa=True) as a non-native fallback.
    row_nde = {'id': 'tts-nde-human:row1', 'config': 'tts_nde_human_reference',
               'language': 'nde', 'text': 'Sawubona'}
    _, _, fallback_info = adapter.generate(row_nde)
    fallback_call = fake_africa.calls[1]
    assert fallback_call['text'] == 'IPA[sna]:Sawubona'
    assert fallback_call['lang'] == 'sna'
    assert fallback_call['ipa'] is True
    assert fallback_call['voice'] == str(clone)
    assert fallback_info['language_mode'] == 'ipa_shona_g2p_fallback'
    assert fallback_info['language_requested'] == 'nde'
    assert fallback_info['g2p_language'] == 'sna'
    assert fallback_info['text_frontend'] == 'africa_tts.frontend.to_ipa_shona_fallback'
    adapter.close()


def test_mms_adapter_sets_model_attributes_and_chunks(monkeypatch, tmp_path):
    class FakeTensor:
        dtype = 'float32'

        def __init__(self, array):
            self.array = np.asarray(array)

        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

        def all(self):
            return bool(np.isfinite(self.array).all())

        def to(self, device):
            return self

    class FakeTorch:
        float32 = 'float32'

        def __init__(self):
            self.cuda = self
            self.seeds = []

        def manual_seed(self, seed):
            self.seeds.append(seed)

        def manual_seed_all(self, seed):
            self.seeds.append(('cuda', seed))

        def is_available(self):
            return True

        def inference_mode(self):
            return adapters_ctx()

        def from_numpy(self, array):
            return FakeTensor(array)

        def isfinite(self, tensor):
            return tensor

        def empty_cache(self):
            pass

        def get_device_name(self, index):
            return 'fake'

    import contextlib
    adapters_ctx = contextlib.nullcontext

    fake_torch = FakeTorch()
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)

    class FakeModel:
        def __init__(self):
            self.config = types.SimpleNamespace(
                sampling_rate=16000, noise_scale=0.667,
                noise_scale_duration=0.8, speaking_rate=1.0)
            self.calls = []
            self.eval_called = False

        def float(self):
            return self

        def to(self, device):
            return self

        def eval(self):
            self.eval_called = True
            return self

        def parameters(self):
            return [FakeTensor([0.1])]

        def __call__(self, **inputs):
            self.calls.append(inputs)
            return types.SimpleNamespace(waveform=FakeTensor(np.full((1, 1600), 0.25)))

    fake_model = FakeModel()

    class FakeVitsModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return fake_model

    class FakeTokenizer:
        def __call__(self, text, return_tensors='pt'):
            assert return_tensors == 'pt'
            return {'input_ids': FakeTensor([1, 2, 3]),
                    'attention_mask': FakeTensor([1, 1, 1])}

        @staticmethod
        def from_pretrained(path):
            return FakeTokenizer()

    _install_fake_module(monkeypatch, 'transformers',
                         VitsModel=FakeVitsModel, VitsTokenizer=FakeTokenizer)
    _install_fake_module(monkeypatch, 'huggingface_hub',
                         snapshot_download=lambda *args, **kwargs: str(tmp_path))

    spec = systems.get_system('mms_tts_sna')
    adapter = adapters.MMSTTSAdapter('mms_tts_sna', spec, tmp_path,
                                     tmp_path / 'clone.wav', 'ref', {})
    adapter.load()
    assert adapter.sample_rate == 16000
    assert fake_model.noise_scale == 0.667
    assert fake_model.noise_scale_duration == 0.8
    assert fake_model.speaking_rate == 1.0
    assert fake_model.eval_called is True

    long_text = ('a' * 250) + '. ' + ('b' * 10) + '!'
    row = {'id': 'tts-sna-human:row2', 'config': 'tts_sna_human_reference',
           'language': 'sna', 'text': long_text}
    audio, rate, info = adapter.generate(row)
    assert rate == 16000
    assert info['chunks'] == 3
    assert len(info['chunk_seeds']) == 3
    assert info['chunk_seeds'][0] == protocol.derive_chunk_seed(row['id'], 0)
    assert info['chunk_seeds'][1] != info['chunk_seeds'][0]
    assert 'speaking_rate' not in fake_model.calls[0]
    assert set(fake_model.calls[0]) == {'input_ids', 'attention_mask'}
    assert audio.dtype == np.float32
    assert info['language_mode'] == 'native'
    assert info['language_requested'] == 'sna'

    row_nde = {'id': 'tts-nde-human:row2', 'config': 'tts_nde_human_reference',
               'language': 'nde', 'text': 'Sawubona'}
    _, _, fallback_info = adapter.generate(row_nde)
    assert fallback_info['language_mode'] == 'fixed_shona_model_no_language_control'
    assert fallback_info['language_requested'] == 'nde'
    assert fallback_info['language_hint'] is None
    adapter.close()


def test_parquet_core_schema_is_order_independent():
    # HuggingFace Datasets writes the Audio feature last in the Parquet file.
    stored_order = ['id', 'text', 'language', 'domain', 'duration', 'speaker_id', 'audio']
    release.validate_core_schema(stored_order, 'data/tts_eng_news/test-00000.parquet')
    with pytest.raises(ValueError, match='Unexpected Parquet schema'):
        release.validate_core_schema(stored_order[:-1], 'x.parquet')
    with pytest.raises(ValueError, match='Unexpected Parquet schema'):
        release.validate_core_schema(stored_order + ['extra'], 'x.parquet')
    with pytest.raises(ValueError, match='Unexpected Parquet schema'):
        release.validate_core_schema(stored_order[:-1] + ['not_audio'], 'x.parquet')


def test_parquet_counts_are_aggregated_across_shards():
    counts = {config: spec['rows'] for config, spec in protocol.TTS_CONFIG_SPECS.items()}
    release.validate_parquet_config_counts(counts)
    counts['tts_nde_human_reference'] -= 100
    with pytest.raises(ValueError, match='Parquet row count mismatch by config'):
        release.validate_parquet_config_counts(counts)


def test_cli_publisher_callback_takes_no_arguments(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        cli.publish_stage, 'publish_run',
        lambda root, **kwargs: calls.append((root, kwargs)) or {'ok': True},
    )
    callback = cli._publisher(tmp_path)
    assert callback() == {'ok': True}
    assert calls == [(tmp_path, {'include_audio': True, 'include_inputs': False,
                                 'status': print})]
