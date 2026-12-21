"""System registry, pins, coverage and pure planning for the TTS benchmark.

No heavy dependencies are imported here: adapters, scoring and model loading live
in other modules and import torch/transformers/API clients lazily.
"""
from __future__ import annotations

from copy import deepcopy

from .protocol import CLONE_REFERENCE_CONFIG

HUMAN_BASELINE_NAME = 'human'

SHARED_OMNIVOICE_GENERATION = {
    'num_step': 32,
    'guidance_scale': 2.0,
    't_shift': 0.1,
    'layer_penalty_factor': 5.0,
    'position_temperature': 5.0,
    'class_temperature': 0.0,
    'denoise': True,
    'preprocess_prompt': True,
    'postprocess_output': True,
    'audio_chunk_threshold': 30.0,
    'audio_chunk_duration': 15.0,
    'dtype': 'float32',
    'load_asr': False,
    'sampling_rate': 24000,
}

TAURA_VOICE = 'matthew'

SYSTEMS = {
    'taura_tts_0_6b': {
        'display_name': 'Taura TTS 0.6B',
        'kind': 'omnivoice_local',
        'env': 'base',
        'model_repo': 'Teleagents/taura-tts-0.6b',
        'model_revision': 'f1d9d9ae222cb4f2d4a899b9b1d4e6e0ebc76364',
        'code_repo': 'k2-fsa/OmniVoice',
        'code_revision': '08be0b4ccbac3e13e374e86fbfead4b4cac343e2',
        'package': 'omnivoice@git+https://github.com/k2-fsa/OmniVoice.git@08be0b4ccbac3e13e374e86fbfead4b4cac343e2 (pyproject 0.2.1)',
        'license': 'cc-by-nc-4.0',
        'supported_languages': ('sna', 'nde', 'eng'),
        'language_map': {'sna': 'Shona', 'nde': 'Zimbabwean Ndebele', 'eng': 'English'},
        'supports_cloning': True,
        'register_zimbabwean_ndebele': True,
        'conditioning': (
            'Reference-conditioned with the shared frozen clone reference '
            '(Taura default male voice matthew, 5.994 s 24 kHz mono float32 WAV). '
            'No instruct/voice-design prefix is added; target language hint comes '
            'from the benchmark row language.'
        ),
        'generation': {
            **SHARED_OMNIVOICE_GENERATION,
            'speed': 1.0,
            'voice_preset': TAURA_VOICE,
            'reference_text_mode': 'raw transcript passed to create_voice_clone_prompt',
        },
        'notes': (
            'Snapshot taura_voice.py lacks the Ndebele registration helper; the '
            'harness registers zimbabwean ndebele/ndebele -> nde before generation '
            '(same logic as the repository helper).'
        ),
    },
    'omnivoice_base': {
        'display_name': 'Base OmniVoice (k2-fsa/OmniVoice)',
        'kind': 'omnivoice_local',
        'env': 'base',
        'model_repo': 'k2-fsa/OmniVoice',
        'model_revision': 'c5fdb5ccb189668d56333f77ba2629f4cd7535f4',
        'code_repo': 'k2-fsa/OmniVoice',
        'code_revision': '08be0b4ccbac3e13e374e86fbfead4b4cac343e2',
        'package': 'omnivoice@git+https://github.com/k2-fsa/OmniVoice.git@08be0b4ccbac3e13e374e86fbfead4b4cac343e2 (pyproject 0.2.1)',
        'license': 'Apache-2.0',
        'supported_languages': ('sna', 'eng'),
        'language_map': {'sna': 'Shona', 'eng': 'English'},
        'supports_cloning': True,
        'register_zimbabwean_ndebele': False,
        'conditioning': (
            'Reference-conditioned with the shared frozen clone reference; no '
            'instruct/voice-design prefix. Native language hints are used for '
            'shona/english. Base OmniVoice has no Ndebele entry, so nde rows run '
            'in its documented language-agnostic auto mode (language=None, the '
            '<|lang_start|>None<|lang_end|> style token) as a non-native fallback.'
        ),
        'language_fallback': {
            'language_mode': 'auto_language_id',
            'language_argument': None,
            'g2p_language': None,
            'description': (
                'Base OmniVoice language=None (language-agnostic auto mode) for '
                'languages outside its trained language map; target text stays raw.'
            ),
        },
        'generation': {
            **SHARED_OMNIVOICE_GENERATION,
            'speed': 1.0,
            'reference_text_mode': 'raw transcript passed to create_voice_clone_prompt',
        },
        'notes': 'Published base checkpoint (Apache-2.0); checkpoint revision c5fdb5cc.',
    },
    'africa_tts': {
        'display_name': 'Africa-TTS (AfriSpeech)',
        'kind': 'africa_tts',
        'env': 'africa_tts',
        'model_repo': 'AfriSpeech/africa-tts',
        'model_revision': '794824d5092883326c4c6a11a6a58d7813786c4e',
        'code_repo': 'AfriSpeech/africa-tts',
        'code_revision': '794824d5092883326c4c6a11a6a58d7813786c4e',
        'package': 'africa-tts[torch]>=0.4.1,<0.5 (PyPI 0.4.1; pocket-tts 4.0.1)',
        'license': 'cc-by-nc-4.0',
        'supported_languages': ('sna', 'eng'),
        'language_map': {'sna': 'sna', 'eng': 'eng'},
        'supports_cloning': True,
        'register_zimbabwean_ndebele': False,
        'conditioning': (
            'Reference-conditioned with the shared frozen clone reference passed as '
            'voice=<wav> to AfricaTTS.generate; no bundled default voice is used. '
            'The package collapses whitespace and converts text to IPA via '
            'africa-g2p to_ipa(text, lang); English requires phonemizer + espeak-ng. '
            'No language entry/mapping exists for nde, so nde rows use the explicit '
            'fallback path: target text is pre-converted with the closest available '
            'Shona G2P (africa_tts.frontend.to_ipa(text, "sna")), then passed with '
            'ipa=True and language argument sna; this is a non-Ndebele front-end fallback.'
        ),
        'language_fallback': {
            'language_mode': 'ipa_shona_g2p_fallback',
            'language_argument': 'sna',
            'g2p_language': 'sna',
            'description': (
                'Pre-convert unsupported target text with africa_tts.frontend.'
                'to_ipa(text, "sna") and call generate(..., lang="sna", ipa=True); '
                'AfricaTTS._prepare skips to_ipa when ipa=True and uses the explicit '
                'shared clone voice; language argument only records the G2P fallback.'
            ),
        },
        'generation': {
            'backend': 'torch',
            'device': 'cuda',
            'temperature': 0.3,
            'voice': 'shared_clone_reference',
            'ipa': False,
            'dtype': 'float32',
            'sampling_rate': 24000,
            'speed': None,
            'pocket_tts_audio_read_patch': True,
        },
        'notes': (
            'Pocket TTS default WAV reader rejects IEEE float WAV; patch '
            'pocket_tts.models.tts_model.audio_read to '
            'pocket_tts.data.audio._audio_read_with_soundfile before loading.'
        ),
    },
    'omnivoice_africa': {
        'display_name': 'OmniVoice-Africa (AfriSpeech fork)',
        'kind': 'omnivoice_africa_fork',
        'env': 'omni_africa',
        'model_repo': 'AfriSpeech/omnivoice-africa',
        'model_revision': 'a455ff464a3eefad097d6e0f2483ab714edeec4e',
        'code_repo': 'AfriSpeech/OmniVoice',
        'code_revision': '944e12b91c4a304c0c1bba3bd4ce96b00b5e6259',
        'package': 'omnivoice@git+https://github.com/AfriSpeech/OmniVoice.git@944e12b91c4a304c0c1bba3bd4ce96b00b5e6259 (pyproject 0.1.5)',
        'license': 'cc-by-nc-4.0',
        'supported_languages': ('sna', 'eng'),
        'language_map': {'sna': 'Shona', 'eng': 'English'},
        'supports_cloning': True,
        'register_zimbabwean_ndebele': False,
        'conditioning': (
            'Reference-conditioned with the shared frozen clone reference. The '
            'AfriSpeech fork converts target text to IPA inside generate(use_ipa=True). '
            'Because generate skips IPA conversion when a prebuilt voice_clone_prompt '
            'is supplied, the reference transcript is converted once per target '
            'language with the fork helper and then passed to create_voice_clone_prompt. '
            'The fork has no Ndebele mapping, so nde rows use its language=None auto '
            'mode with use_ipa=False: target text is pre-converted through the fork '
            'Shona G2P helper and the Shona-IPA clone prompt is supplied. This avoids '
            'the fork treating language=None as English when use_ipa=True.'
        ),
        'language_fallback': {
            'language_mode': 'auto_language_id_ipa_shona_g2p',
            'language_argument': None,
            'g2p_language': 'sna',
            'reference_prompt_language': 'sna',
            'description': (
                'Pass language=None (language-agnostic auto id) with use_ipa=False; '
                'pre-convert target text via _convert_text_to_ipa(text, "Shona") '
                'and reuse the Shona-G2P clone prompt as a non-native Ndebele fallback.'
            ),
        },
        'generation': {
            **SHARED_OMNIVOICE_GENERATION,
            'speed': 0.85,
            'use_ipa': True,
            'reference_text_mode': 'africa_g2p_ipa_preconverted_per_language',
            'sampling_rate': 24000,
        },
        'notes': (
            'africa-g2p import and English espeak-ng backend are verified at load; '
            'fork calibration recommends speed 0.85.'
        ),
    },
    'higgs_tts_3': {
        'display_name': 'Higgs TTS 3 (open weights, vLLM-Omni)',
        'kind': 'higgs_vllm_local',
        'env': 'vllm',
        'model_repo': 'bosonai/higgs-tts-3-4b',
        'model_revision': '239f63fb7b02b1aa085f98d9efae5e35cc5523e8',
        'code_repo': 'vllm-project/vllm-omni',
        'code_revision': 'vllm-omni==0.32.0; vllm==0.32.0',
        'package': 'vllm==0.32.0, vllm-omni==0.32.0 (torch cu130 backend)',
        'license': 'Boson Higgs TTS 3 Research and Non-Commercial License (see licenses/higgs-tts-3-MODEL-LICENSE.txt)',
        'supported_languages': (),
        'language_map': None,
        'supports_cloning': True,
        'register_zimbabwean_ndebele': False,
        'conditioning': (
            'Open-weight reference-conditioned synthesis with the shared frozen '
            'clone reference WAV (24 kHz float32) encoded through the model audio '
            'codec and the shared clone transcript. No explicit language control '
            'token or language argument is sent; every prompt uses the same '
            'reference audio + target text prompt construction. Language labels '
            'are descriptive only, not native pronunciation validation.'
        ),
        'language_fallback': {
            'language_mode': 'reference_conditioned_no_language_control',
            'language_argument': None,
            'g2p_language': None,
            'reference_prompt_language': None,
            'description': (
                'Open-weight Higgs TTS 3 exposes no benchmark language selector. '
                'Every row is generated through the same reference-conditioned '
                'prompt path with raw target text; this is not evidence of native '
                'language support or native pronunciation.'
            ),
        },
        'generation': {
            'backend': 'vllm_omni',
            'attention_backend': 'TRITON_ATTN',
            'batch_size': 4,
            'max_model_len': 2048,
            'gpu_memory_utilization': 0.55,
            'codec_gpu_memory_utilization': 0.20,
            'temperature': 0.7,
            'top_p': 0.95,
            'top_k': -1,
            'max_new_tokens': 1024,
            'seed': 42,
            'async_chunk': False,
            'dtype': 'bfloat16',
            'codec_dtype': 'float32',
            'sampling_rate': 24000,
        },
        'notes': (
            'Uses pinned open weights bosonai/higgs-tts-3-4b revision '
            '239f63fb, not a hosted alias. Reference-conditioned vLLM-Omni '
            'path follows the repository Higgs TTS 3 inference example. '
            'Research/non-commercial model license; no API key is required.'
        ),
    },
    'mms_tts_sna': {
        'display_name': 'MMS-TTS Shona (fixed voice)',
        'kind': 'mms_tts',
        'env': 'mms',
        'model_repo': 'facebook/mms-tts-sna',
        'model_revision': '129b8ba61c8dbce8daaeb1a134e2cb45c29870ad',
        'code_repo': 'huggingface/transformers',
        'code_revision': 'transformers==4.57.1 (VitsModel/VitsTokenizer)',
        'package': 'transformers==4.57.1',
        'license': 'cc-by-nc-4.0',
        'supported_languages': ('sna',),
        'language_map': {'sna': None},
        'supports_cloning': False,
        'register_zimbabwean_ndebele': False,
        'conditioning': (
            'Fixed-voice, single-speaker VITS model. No reference audio, cloning or '
            'voice prompt is supported; this is a model-specific condition and is '
            'reported separately. Text is synthesized in deterministic chunks '
            '(sentence-aware, <=200 chars) joined by 0.08 s silence, with a per-row '
            'and per-chunk seed. The model has no language conditioning input, so '
            'every row is fed raw text to the fixed Shona model: sna rows are native '
            'and nde/eng rows are labelled non-native cross-lingual fallback controls.'
        ),
        'language_fallback': {
            'language_mode': 'fixed_shona_model_no_language_control',
            'language_argument': None,
            'g2p_language': None,
            'description': (
                'Fixed-voice Shona MMS VITS model has no language parameter; raw '
                'non-Shona text is fed to the same model and labelled as a '
                'non-native cross-lingual fallback, not native support.'
            ),
        },
        'generation': {
            'noise_scale': 0.667,
            'noise_scale_duration': 0.8,
            'speaking_rate': 1.0,
            'dtype': 'float32',
            'sampling_rate': 16000,
            'chunk_max_chars': 200,
            'chunk_silence_seconds': 0.08,
            'speed': None,
        },
        'notes': ('Optional fixed-voice baseline with no language control; '
                  'non-Shona rows are non-native cross-lingual fallback controls; '
                  'VITS stochastic duration prediction uses per-chunk seeds.'),
    },
}

USER_SYSTEM_ORDER = (
    'taura_tts_0_6b',
    'omnivoice_base',
    'africa_tts',
    'omnivoice_africa',
    'higgs_tts_3',
    'mms_tts_sna',
)


def list_systems() -> tuple[str, ...]:
    return USER_SYSTEM_ORDER


def get_system(name: str) -> dict:
    try:
        return SYSTEMS[name]
    except KeyError:
        raise KeyError(
            f'Unknown system {name!r}; choose from {", ".join(USER_SYSTEM_ORDER)}'
        ) from None


def system_names() -> tuple[str, ...]:
    return USER_SYSTEM_ORDER


def clone_row(gold_rows):
    matches = [r for r in gold_rows if r['config'] == CLONE_REFERENCE_CONFIG]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one clone reference row, got {len(matches)}')
    return matches[0]


def prompt_rows(gold_rows):
    rows = [r for r in gold_rows if r['config'] != CLONE_REFERENCE_CONFIG]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate prompt row IDs')
    return sorted(rows, key=lambda r: (r['config'], r['id']))


BENCHMARK_LANGUAGES = ('sna', 'nde', 'eng')


def language_plan(spec: dict, row: dict) -> dict:
    """Return the documented per-row language handling plan for a model.

    Native rows use the model's trained language mapping. Unsupported benchmark
    languages use the model's explicit ``language_fallback`` (e.g. OmniVoice
    ``language=None`` auto mode, Africa-TTS Shona IPA front-end fallback, MMS
    fixed Shona model). Unknown languages outside the three benchmark languages
    remain unsupported. Metadata fields are recorded on every generated row.
    """
    language = row.get('language')
    if row.get('config') in spec.get('omit_language_configs', ()):  # type: ignore[arg-type]
        return {
            'language_mode': 'omit_language_code_switch_auto',
            'language_requested': language,
            'language_argument': None,
            'g2p_language': None,
            'reference_prompt_language': None,
        }
    supported = spec.get('supported_languages', ())
    if language in supported:
        mapping = spec.get('language_map')
        argument = mapping[language] if mapping is not None else language
        return {
            'language_mode': 'native',
            'language_requested': language,
            'language_argument': argument,
            'g2p_language': None,
            'reference_prompt_language': None,
        }
    fallback = spec.get('language_fallback')
    if language not in BENCHMARK_LANGUAGES or not fallback:
        raise ValueError(
            f'{spec["display_name"]} has no language mapping for {language!r}; '
            f'supported={list(supported)}'
        )
    plan = deepcopy(fallback)
    plan['language_requested'] = language
    plan.setdefault('language_argument', None)
    plan.setdefault('g2p_language', None)
    plan.setdefault('reference_prompt_language', None)
    return plan


def higgs_configuration(env: dict) -> dict:
    """Resolve open-weight Higgs configuration; no hosted API credentials are used."""
    spec = SYSTEMS['higgs_tts_3']
    return {
        'blocked': False,
        'missing': [],
        'model_repo': spec['model_repo'],
        'model_revision': spec['model_revision'],
        'runtime': 'vllm-omni==0.32.0 / vllm==0.32.0',
        'weight_commit_pin': True,
        'api_required': False,
    }


def preflight_failure(system: str, row: dict, env: dict | None = None):
    """Return a failure dict for a prompt row that must not be synthesized, else None."""
    env = {} if env is None else env
    spec = get_system(system)
    if system == 'higgs_tts_3':
        config = higgs_configuration(env)
        if config['blocked']:
            return {
                'status': 'failed',
                'failure_kind': 'blocked',
                'error': (
                    'blocked: missing required configuration '
                    + ','.join(config.get('missing') or [])
                ),
            }
    language = row.get('language')
    if language not in spec['supported_languages']:
        try:
            language_plan(spec, row)
        except ValueError:
            return {
                'status': 'failed',
                'failure_kind': 'unsupported_language',
                'error': (
                    f'{spec["display_name"]} does not support language {language!r}; '
                    f'supported={list(spec["supported_languages"])}'
                ),
            }
    return None


def plan_generation(system: str, rows, env: dict | None = None) -> dict:
    """Pure planning/coverage of all frozen prompt rows for one system.

    Returns per-row plans with either a preflight failure or status 'pending',
    plus counts and blocked state. Adapter/model errors are handled at runtime.
    """
    env = {} if env is None else env
    spec = get_system(system)
    rows = sorted(rows, key=lambda r: (r['config'], r['id']))
    if any(r['config'] == CLONE_REFERENCE_CONFIG for r in rows):
        raise ValueError('Prompt plan must not include the clone reference row')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate row IDs in prompt plan')
    higgs = higgs_configuration(env) if system == 'higgs_tts_3' else None
    plans = []
    counts = {
        'prompts': len(rows),
        'total_with_clone': len(rows) + 1,
        'pending_synthesis': 0,
        'failed_blocked': 0,
        'failed_unsupported_language': 0,
        'native_language_prompts': 0,
        'fallback_language_prompts': 0,
    }
    by_config = {}
    for row in rows:
        failure = preflight_failure(system, row, env)
        if failure is not None:
            status = failure['failure_kind']
            counts['failed_blocked' if status == 'blocked' else 'failed_unsupported_language'] += 1
        else:
            status = 'pending'
            counts['pending_synthesis'] += 1
        plan_mode = language_plan(spec, row)['language_mode']
        counts['native_language_prompts' if plan_mode == 'native'
               else 'fallback_language_prompts'] += 1
        bucket = by_config.setdefault(row['config'], {
            'rows': 0, 'pending_synthesis': 0, 'failed_blocked': 0,
            'failed_unsupported_language': 0,
        })
        bucket['rows'] += 1
        bucket['pending_synthesis' if status == 'pending' else 'failed_' + status] += 1
        plans.append({'row': row, 'status': status, 'failure': failure})
    return {
        'system': system,
        'display_name': spec['display_name'],
        'spec': deepcopy(spec),
        'blocked': bool(higgs and higgs['blocked']),
        'higgs_configuration': higgs,
        'counts': counts,
        'by_config': by_config,
        'plans': plans,
    }
