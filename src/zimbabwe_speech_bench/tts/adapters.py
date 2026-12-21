"""Lazy model adapters for the Zimbabwe Speech Bench TTS systems.

Every heavy dependency (torch, transformers, omnivoice, africa-tts,
pocket-tts, huggingface_hub, soundfile) is imported inside ``load``/``generate``
so this module stays importable on a CPU-only packaging machine and from every
per-system virtual environment.

Each adapter owns exactly one model snapshot and produces mono float32 audio at
the model's native sample rate. Adapters never score, never read benchmark
predictions, and never change the frozen gold rows.
"""
from __future__ import annotations

import gc
import os
import random
import time
from pathlib import Path

from .protocol import (
    MMS_CHUNK_MAX_CHARS,
    MMS_CHUNK_SILENCE_SECONDS,
    derive_chunk_seed,
    derive_seed,
    numpy_seed,
    sha256_file,
)
from .systems import get_system, language_plan


class AdapterLoadError(RuntimeError):
    """The model could not be loaded; the run must abort rather than score noise."""


class AdapterGenerationError(RuntimeError):
    """A single prompt failed after the model was loaded; recorded as a failed row."""


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without heavy dependencies)
# ---------------------------------------------------------------------------


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, torch CPU and every CUDA device from one integer."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(numpy_seed(seed))
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def validate_audio(audio, sample_rate: int) -> tuple:
    """Return ``(float32 mono array, peak)`` or raise for unusable model output."""
    import numpy as np

    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 2:
        rows, cols = array.shape
        if rows == 1:
            array = array[0]
        elif cols == 1:
            array = array[:, 0]
        elif rows <= 8 and rows < cols:
            # Channel-first model output, e.g. (channels, samples).
            array = array.mean(axis=0)
        elif cols <= 8 and cols < rows:
            # Channel-last decoder output, e.g. (samples, channels).
            array = array.mean(axis=1)
        else:
            raise AdapterGenerationError(
                f'cannot interpret 2-D audio shape {array.shape} as mono')
    if array.ndim != 1:
        raise AdapterGenerationError(f'expected mono audio, got shape {array.shape}')
    if array.size == 0:
        raise AdapterGenerationError('empty audio')
    if not np.isfinite(array).all():
        raise AdapterGenerationError('non-finite audio samples')
    peak = float(np.max(np.abs(array)))
    if peak <= 1e-5:
        raise AdapterGenerationError(f'silent audio (peak={peak:g})')
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AdapterGenerationError(f'invalid sample rate {sample_rate!r}')
    return array, peak


def write_wav(path: Path, audio, sample_rate: int) -> None:
    """Write evaluation audio as IEEE float32 WAV (never 16-bit)."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, int(sample_rate), subtype='FLOAT')


def resolve_language(spec: dict, row: dict):
    """Resolve the benchmark row language to the adapter's language argument."""
    mapping = spec.get('language_map')
    if mapping is None:
        return row['language']
    if row['language'] not in mapping:
        raise AdapterGenerationError(
            f'{spec["display_name"]} has no language mapping for {row["language"]!r}'
        )
    return mapping[row['language']]


def base_record(system: str, spec: dict, row: dict) -> dict:
    return {
        'id': row['id'],
        'config': row['config'],
        'language': row['language'],
        'language_mode': None,
        'domain': row.get('domain'),
        'text': row['text'],
        'system': system,
        'display_name': spec['display_name'],
        'status': None,
        'failure_kind': None,
        'error': None,
        'audio': None,
        'sample_rate': None,
        'output_seconds': None,
        'generation_seconds': None,
        'seed': None,
        'flags': [],
        'model': {
            'repo': spec.get('model_repo'),
            'revision': spec.get('model_revision'),
            'code_repo': spec.get('code_repo'),
            'code_revision': spec.get('code_revision'),
            'license': spec.get('license'),
        },
        'settings': dict(spec.get('generation') or {}),
    }


def failure_record(system: str, spec: dict, row: dict, failure_kind: str,
                   error: str) -> dict:
    record = base_record(system, spec, row)
    try:
        mode = language_plan(spec, row)['language_mode']
    except ValueError:
        mode = None
    record.update({
        'status': 'failed',
        'failure_kind': failure_kind,
        'error': error,
        'language_mode': mode,
    })
    return record


def clone_record(system: str, spec: dict, row: dict, audio_map: dict,
                 root: Path) -> dict:
    """The shared clone reference is a reference prediction, not synthesis."""
    entry = audio_map[row['id']]
    record = base_record(system, spec, row)
    record.update({
        'status': 'reference',
        'failure_kind': None,
        'error': None,
        'audio': entry['path'],
        'sample_rate': entry['sample_rate'],
        'output_seconds': entry['duration'],
        'generation_seconds': None,
        'seed': None,
        'shared_reference': True,
        'source_audio_sha256': entry['sha256'],
    })
    return record


def ok_record(system: str, spec: dict, row: dict, path: Path, root: Path,
              audio, sample_rate: int, info: dict) -> dict:
    record = base_record(system, spec, row)
    peak = float(abs(audio).max()) if len(audio) else 0.0
    flags = []
    if len(audio) / sample_rate > 60.0:
        flags.append('duration_over_60s')
    record.update({
        'status': 'ok',
        'failure_kind': None,
        'error': None,
        'audio': str(path.relative_to(root)),
        'sample_rate': int(sample_rate),
        'output_seconds': len(audio) / float(sample_rate),
        'peak': peak,
        'flags': flags,
    })
    record.update(info)
    return record


def environment_metadata() -> dict:
    """Record package versions, GPU and Python without importing torch eagerly."""
    import importlib.metadata
    import platform

    packages = {}
    for name in (
        'torch', 'torchaudio', 'transformers', 'omnivoice', 'africa-tts',
        'pocket-tts', 'africa-g2p', 'phonemizer', 'numpy', 'soundfile',
        'librosa', 'jiwer', 'huggingface-hub', 'boto3', 'pyarrow',
        'vllm', 'vllm-omni',
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': packages,
        'gpu': None,
        'torch_cuda': None,
    }
    try:
        import torch

        result['torch_cuda'] = torch.version.cuda
        if torch.cuda.is_available():
            result['gpu'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return result


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


class BaseAdapter:
    def __init__(self, system: str, spec: dict, run_root: Path,
                 clone_path: Path, clone_text: str, env: dict | None = None):
        self.system = system
        self.spec = spec
        self.run_root = Path(run_root)
        self.clone_path = Path(clone_path)
        self.clone_text = clone_text
        self.env = dict(os.environ if env is None else env)
        self.sample_rate = None

    def load(self) -> None:
        raise NotImplementedError

    def generate(self, row: dict):
        raise NotImplementedError

    def close(self) -> None:
        pass

    def model_metadata(self) -> dict:
        return {
            'repo': self.spec.get('model_repo'),
            'revision': self.spec.get('model_revision'),
            'code_repo': self.spec.get('code_repo'),
            'code_revision': self.spec.get('code_revision'),
            'license': self.spec.get('license'),
            'package': self.spec.get('package'),
        }


class OmniVoiceAdapter(BaseAdapter):
    """Base OmniVoice / Taura TTS (same code, different checkpoint)."""

    def load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from omnivoice import OmniVoice
        from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

        if self.spec.get('register_zimbabwean_ndebele'):
            # The frozen Taura snapshot predates the repository helper; register
            # the exact same aliases the repository uses before generation.
            from omnivoice.utils.lang_map import LANG_IDS, LANG_NAME_TO_ID

            LANG_NAME_TO_ID['ndebele'] = 'nde'
            LANG_NAME_TO_ID['zimbabwean ndebele'] = 'nde'
            LANG_IDS.add('nde')

        checkpoint = snapshot_download(
            self.spec['model_repo'],
            revision=self.spec['model_revision'],
            token=self.env.get('HF_TOKEN') or None,
        )
        try:
            self.model = OmniVoice.from_pretrained(
                checkpoint, device_map='cuda:0', dtype=torch.float32,
                load_asr=False,
            )
            self.model.eval()
            if not torch.cuda.is_available():
                raise AdapterLoadError('CUDA is not available')
            if any(p.dtype != torch.float32 for p in self.model.parameters()):
                raise AdapterLoadError('OmniVoice parameters are not float32')
        except AdapterLoadError:
            raise
        except Exception as exc:
            raise AdapterLoadError(f'OmniVoice load failed: {exc}') from exc

        self.sample_rate = int(getattr(self.model, 'sampling_rate', 24000) or 24000)
        self.checkpoint = str(checkpoint)
        self.torch = torch
        self.generation = dict(self.spec['generation'])
        keys = (
            'num_step', 'guidance_scale', 't_shift', 'layer_penalty_factor',
            'position_temperature', 'class_temperature', 'denoise',
            'preprocess_prompt', 'postprocess_output', 'audio_chunk_threshold',
            'audio_chunk_duration',
        )
        self.gen_config = OmniVoiceGenerationConfig(**{
            key: self.generation[key] for key in keys if key in self.generation
        })
        self.speed = self.generation.get('speed')
        self.reference_mode = self.generation.get('reference_text_mode')
        self.prompts = {}
        if self.reference_mode == 'africa_g2p_ipa_preconverted_per_language':
            from omnivoice.models.omnivoice import _convert_text_to_ipa

            for language, hint in (self.spec.get('language_map') or {}).items():
                converted = _convert_text_to_ipa(self.clone_text, hint)
                self.prompts[language] = self.model.create_voice_clone_prompt(
                    ref_audio=str(self.clone_path),
                    ref_text=converted,
                    preprocess_prompt=True,
                )
            self.prompt = None
        else:
            self.prompt = self.model.create_voice_clone_prompt(
                ref_audio=str(self.clone_path),
                ref_text=self.clone_text,
                preprocess_prompt=True,
            )

    def generate(self, row: dict):
        plan = language_plan(self.spec, row)
        language = plan['language_argument']
        seed = derive_seed(row['id'])
        set_deterministic_seed(seed)
        prompt = self.prompts.get(row['language'], self.prompt) if self.prompts else self.prompt
        kwargs = {
            'text': row['text'],
            'language': language,
            'voice_clone_prompt': prompt,
            'instruct': None,
            'generation_config': self.gen_config,
        }
        if self.speed is not None:
            kwargs['speed'] = self.speed
        if self.reference_mode == 'africa_g2p_ipa_preconverted_per_language':
            kwargs['use_ipa'] = True
        began = time.perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(**kwargs)
        elapsed = time.perf_counter() - began
        if not result:
            raise AdapterGenerationError('model returned no audio')
        audio = result[0]
        if hasattr(audio, 'detach'):
            audio = audio.detach().float().cpu().numpy()
        audio, peak = validate_audio(audio, self.sample_rate)
        return audio, self.sample_rate, {
            'seed': seed,
            'generation_seconds': elapsed,
            'language_hint': language,
            'language_mode': plan['language_mode'],
            'language_requested': plan['language_requested'],
            'language_argument': language,
            'g2p_language': plan['g2p_language'],
            'text_frontend': 'raw_text',
            'reference_text_mode': self.reference_mode,
            'checkpoint_path': self.checkpoint,
            'peak': peak,
            'model': self.model_metadata(),
            'settings': dict(self.generation),
        }

    def close(self) -> None:
        try:
            del self.model
            self.torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()


class OmniVoiceAfricaAdapter(OmniVoiceAdapter):
    """AfriSpeech fork: target text and reference text are converted to IPA."""

    def generate(self, row: dict):
        plan = language_plan(self.spec, row)
        seed = derive_seed(row['id'])
        set_deterministic_seed(seed)
        fallback = plan['language_mode'] == 'auto_language_id_ipa_shona_g2p'
        if fallback:
            # The fork's use_ipa=True with language=None silently falls back to
            # English G2P. For unsupported benchmark languages we instead
            # pre-convert target text with the closest supported G2P (Shona),
            # pass language=None (language-agnostic auto id) and use_ipa=False
            # so generate() does not convert again. The Shona-IPA clone prompt
            # is reused because the fork has no prompt for this language.
            from omnivoice.models.omnivoice import _convert_text_to_ipa

            hint = (self.spec.get('language_map') or {})[plan['g2p_language']]
            text = _convert_text_to_ipa(row['text'], hint)
            prompt = self.prompts[plan['reference_prompt_language']]
            use_ipa = False
            frontend = 'africa_g2p_ipa_shona_fallback'
        else:
            text = row['text']
            prompt = self.prompts.get(row['language'], self.prompt) if self.prompts else self.prompt
            use_ipa = True
            frontend = 'africa_g2p_ipa_language_hint'
        kwargs = {
            'text': text,
            'language': plan['language_argument'],
            'voice_clone_prompt': prompt,
            'instruct': None,
            'generation_config': self.gen_config,
            'use_ipa': use_ipa,
        }
        if self.speed is not None:
            kwargs['speed'] = self.speed
        began = time.perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(**kwargs)
        elapsed = time.perf_counter() - began
        if not result:
            raise AdapterGenerationError('model returned no audio')
        audio = result[0]
        if hasattr(audio, 'detach'):
            audio = audio.detach().float().cpu().numpy()
        audio, peak = validate_audio(audio, self.sample_rate)
        return audio, self.sample_rate, {
            'seed': seed,
            'generation_seconds': elapsed,
            'language_hint': plan['language_argument'],
            'language_mode': plan['language_mode'],
            'language_requested': plan['language_requested'],
            'language_argument': plan['language_argument'],
            'g2p_language': plan['g2p_language'],
            'text_frontend': frontend,
            'reference_text_mode': self.reference_mode,
            'checkpoint_path': self.checkpoint,
            'peak': peak,
            'model': self.model_metadata(),
            'settings': dict(self.generation),
        }


class AfricaTTSAdapter(BaseAdapter):
    def load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download

        # Pocket TTS reads 16-bit PCM WAV with the stdlib; the frozen clone
        # reference is IEEE float32, so force the soundfile fallback.
        try:
            import pocket_tts.models.tts_model as pocket_model
            from pocket_tts.data.audio import _audio_read_with_soundfile

            pocket_model.audio_read = _audio_read_with_soundfile
        except Exception as exc:
            raise AdapterLoadError(f'pocket-tts audio reader patch failed: {exc}') from exc

        try:
            from africa_tts import AfricaTTS

            checkpoint = snapshot_download(
                self.spec['model_repo'],
                revision=self.spec['model_revision'],
                allow_patterns=['config.yaml', 'model.safetensors',
                                'tokenizer.json', 'voices/*.wav'],
                token=self.env.get('HF_TOKEN') or None,
            )
            self.tts = AfricaTTS.load(
                name=str(checkpoint), backend='torch', device='cuda',
                temperature=float(self.spec['generation'].get('temperature', 0.3)),
                download=True,
            )
            model = self.tts.engine.model
            if not torch.cuda.is_available():
                raise AdapterLoadError('CUDA is not available')
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise AdapterLoadError('Africa-TTS parameters are not float32')
        except AdapterLoadError:
            raise
        except Exception as exc:
            raise AdapterLoadError(f'Africa-TTS load failed: {exc}') from exc

        self.sample_rate = int(getattr(self.tts, 'sample_rate', 24000) or 24000)
        self.checkpoint = str(checkpoint)
        self.torch = torch
        self.clone_sha = sha256_file(self.clone_path)
        self.generation = dict(self.spec['generation'])

    def generate(self, row: dict):
        plan = language_plan(self.spec, row)
        language = plan['language_argument']
        fallback = plan['language_mode'] == 'ipa_shona_g2p_fallback'
        if fallback:
            # No Ndebele entry exists in africa-g2p. Pre-convert target text
            # with the closest supported Bantu G2P (Shona) using the package's
            # exact front end, then pass ipa=True so AfricaTTS._prepare does not
            # attempt another G2P lookup. The shared clone voice is explicit.
            from africa_tts.frontend import to_ipa

            call_text = to_ipa(row['text'], plan['g2p_language'])
            ipa = True
            frontend = 'africa_tts.frontend.to_ipa_shona_fallback'
        else:
            call_text = row['text']
            ipa = False
            frontend = 'africa_g2p_language_hint'
        seed = derive_seed(row['id'])
        set_deterministic_seed(seed)
        began = time.perf_counter()
        audio = self.tts.generate(
            text=call_text, lang=language, voice=str(self.clone_path), ipa=ipa,
        )
        elapsed = time.perf_counter() - began
        audio, peak = validate_audio(audio, self.sample_rate)
        return audio, self.sample_rate, {
            'seed': seed,
            'generation_seconds': elapsed,
            'language_hint': language,
            'language_mode': plan['language_mode'],
            'language_requested': plan['language_requested'],
            'language_argument': language,
            'g2p_language': plan['g2p_language'],
            'text_frontend': frontend,
            'reference_audio_sha256': self.clone_sha,
            'checkpoint_path': self.checkpoint,
            'peak': peak,
            'model': self.model_metadata(),
            'settings': dict(self.generation),
        }

    def close(self) -> None:
        try:
            del self.tts
            self.torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()


class MMSTTSAdapter(BaseAdapter):
    def load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import VitsModel, VitsTokenizer

        try:
            checkpoint = snapshot_download(
                self.spec['model_repo'],
                revision=self.spec['model_revision'],
                token=self.env.get('HF_TOKEN') or None,
            )
            self.model = VitsModel.from_pretrained(
                checkpoint, torch_dtype=torch.float32, low_cpu_mem_usage=True,
            ).float().to('cuda').eval()
            self.tokenizer = VitsTokenizer.from_pretrained(checkpoint)
            if not torch.cuda.is_available():
                raise AdapterLoadError('CUDA is not available')
            if any(p.dtype != torch.float32 for p in self.model.parameters()):
                raise AdapterLoadError('MMS-TTS parameters are not float32')
        except AdapterLoadError:
            raise
        except Exception as exc:
            raise AdapterLoadError(f'MMS-TTS load failed: {exc}') from exc

        generation = self.spec['generation']
        # VitsModel copies these from config at __init__ time; setting only
        # model.config would leave the actual synthesis attributes unchanged.
        noise_scale = float(generation.get('noise_scale', 0.667))
        noise_scale_duration = float(generation.get('noise_scale_duration', 0.8))
        speaking_rate = float(generation.get('speaking_rate', 1.0))
        self.model.config.noise_scale = noise_scale
        self.model.config.noise_scale_duration = noise_scale_duration
        self.model.config.speaking_rate = speaking_rate
        self.model.noise_scale = noise_scale
        self.model.noise_scale_duration = noise_scale_duration
        self.model.speaking_rate = speaking_rate
        self.sample_rate = int(self.model.config.sampling_rate)
        self.checkpoint = str(checkpoint)
        self.torch = torch
        self.generation = dict(generation)

    def generate(self, row: dict):
        import numpy as np

        from .protocol import chunk_text

        plan = language_plan(self.spec, row)
        chunks = chunk_text(row['text'], int(self.generation.get(
            'chunk_max_chars', MMS_CHUNK_MAX_CHARS)))
        if not chunks:
            raise AdapterGenerationError('MMS-TTS text produced no chunks')
        parts = []
        chunk_seeds = []
        began = time.perf_counter()
        for index, chunk in enumerate(chunks):
            seed = derive_chunk_seed(row['id'], index)
            chunk_seeds.append(seed)
            set_deterministic_seed(seed)
            inputs = self.tokenizer(chunk, return_tensors='pt')
            inputs = {
                key: value.to('cuda') if hasattr(value, 'to') else value
                for key, value in inputs.items()
            }
            with self.torch.inference_mode():
                # transformers VitsModel.forward() takes no speaking_rate kwarg;
                # it reads the self.speaking_rate attribute set at load().
                waveform = self.model(**inputs).waveform
            part = waveform.detach().float().cpu().numpy().reshape(-1)
            if part.size == 0 or not self.torch.isfinite(
                    self.torch.from_numpy(part)).all():
                raise AdapterGenerationError(f'MMS-TTS chunk {index} produced invalid audio')
            parts.append(part.astype('float32'))
            if index != len(chunks) - 1:
                silence = round(float(self.generation.get(
                    'chunk_silence_seconds', MMS_CHUNK_SILENCE_SECONDS
                )) * self.sample_rate)
                if silence:
                    parts.append(np.zeros(silence, dtype='float32'))
        elapsed = time.perf_counter() - began
        audio, peak = validate_audio(np.concatenate(parts), self.sample_rate)
        return audio, self.sample_rate, {
            'seed': derive_seed(row['id']),
            'generation_seconds': elapsed,
            'language_hint': None,
            'language_mode': plan['language_mode'],
            'language_requested': plan['language_requested'],
            'language_argument': None,
            'g2p_language': None,
            'text_frontend': 'raw_text_fixed_shona_vits',
            'chunks': len(chunks),
            'chunk_seeds': chunk_seeds,
            'checkpoint_path': self.checkpoint,
            'peak': peak,
            'model': self.model_metadata(),
            'settings': dict(self.generation),
        }

    def close(self) -> None:
        try:
            del self.model, self.tokenizer
            self.torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()


class HiggsVLLMAdapter(BaseAdapter):
    """Pinned open-weight Higgs TTS 3 via vLLM-Omni reference-conditioned batches."""

    batch_size = 1

    def load(self) -> None:
        import os

        os.environ.setdefault('VLLM_USE_DEEP_GEMM', '0')
        os.environ.setdefault('VLLM_MOE_USE_DEEP_GEMM', '0')
        os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')

        import numpy as np
        import soundfile as sf
        import torch
        import vllm_omni
        import yaml
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from vllm_omni import Omni
        from vllm_omni.model_executor.models.higgs_audio_v3.higgs_audio_v3_tokenizer import (
            HiggsAudioV3TokenizerAdapter,
            apply_delay_pattern,
            encode_reference_audio,
        )

        generation = dict(self.spec['generation'])
        self.generation = generation
        self.torch = torch
        self.np = np
        self.batch_size = max(1, int(generation.get('batch_size', 4)))

        try:
            model_dir = snapshot_download(
                self.spec['model_repo'],
                revision=self.spec['model_revision'],
                token=self.env.get('HF_TOKEN') or None,
            )
        except Exception as exc:
            raise AdapterLoadError(f'Higgs snapshot download failed: {exc}') from exc
        self.checkpoint = str(model_dir)

        deploy = Path(vllm_omni.__file__).parent / 'deploy/higgs_multimodal_qwen3.yaml'
        config = yaml.safe_load(deploy.read_text())
        config['async_chunk'] = bool(generation.get('async_chunk', False))
        config['stages'][0]['attention_backend'] = generation.get(
            'attention_backend', 'TRITON_ATTN')
        config['stages'][0]['max_num_seqs'] = self.batch_size
        config['stages'][0]['max_model_len'] = int(generation.get('max_model_len', 2048))
        config['stages'][0]['gpu_memory_utilization'] = float(
            generation.get('gpu_memory_utilization', 0.55))
        config['stages'][0]['default_sampling_params'].update(
            temperature=float(generation.get('temperature', 0.7)),
            top_p=float(generation.get('top_p', 0.95)),
            top_k=int(generation.get('top_k', -1)),
            max_tokens=int(generation.get('max_new_tokens', 1024)),
            seed=int(generation.get('seed', 42)),
        )
        config['stages'][1]['max_num_seqs'] = self.batch_size
        config['stages'][1]['gpu_memory_utilization'] = float(
            generation.get('codec_gpu_memory_utilization', 0.20))
        cfg_path = self.run_root / 'synthesis' / 'higgs_tts_3-deploy.yaml'
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
        self.deploy_config_path = str(cfg_path.relative_to(self.run_root))
        self.deploy_config = config

        try:
            started = time.perf_counter()
            self.engine = Omni(
                model=self.checkpoint,
                deploy_config=str(cfg_path),
                trust_remote_code=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint, trust_remote_code=True)
            self.prompt_adapter = HiggsAudioV3TokenizerAdapter(self.tokenizer)
            reference_audio, reference_rate = sf.read(
                str(self.clone_path), dtype='float32')
            if np.ndim(reference_audio) == 2:
                reference_audio = reference_audio.mean(axis=1)
            self.reference_codes = apply_delay_pattern(
                encode_reference_audio(reference_audio, int(reference_rate)))
            self.reference_codes_long = self.reference_codes.to(torch.long)
            self.reference_mask = torch.ones(
                self.reference_codes.shape[0], dtype=torch.bool)
            self.setup_seconds = time.perf_counter() - started
        except Exception as exc:
            raise AdapterLoadError(f'Higgs vLLM-Omni load failed: {exc}') from exc

        self.sample_rate = int(generation.get('sampling_rate', 24000))
        self.clone_sha = sha256_file(self.clone_path)
        self.request_count = 0

    def _prompts(self, rows: list[dict]):
        prompts = []
        for row in rows:
            ids = self.prompt_adapter.build_prompt(
                row['text'],
                num_ref_tokens=int(self.reference_codes.shape[0]),
                reference_text=self.clone_text,
            )
            ids, positions = self.prompt_adapter.prepare_prompt_for_engine(ids)
            prompts.append({
                'prompt_token_ids': ids,
                'additional_information': {
                    'audio_input_ids': self.reference_codes_long,
                    'audio_input_ids_mask': self.reference_mask,
                    'audio_placeholder_positions': positions,
                },
            })
        return prompts

    def _extract_audio(self, result):
        torch = self.torch
        mm = result.outputs[0].multimodal_output
        audio = mm.get('model_outputs')
        if audio is None:
            audio = mm.get('audio')
        if isinstance(audio, list):
            audio = torch.cat([
                torch.as_tensor(item).float().cpu().reshape(-1)
                for item in audio if item is not None
            ])
        else:
            audio = torch.as_tensor(audio).float().cpu().reshape(-1)
        data = audio.numpy()
        return validate_audio(data, self.sample_rate)

    def generate_batch(self, rows: list[dict]):
        """Return one outcome tuple or exception per row, preserving batch order."""
        started = time.perf_counter()
        try:
            prompts = self._prompts(rows)
            results = self.engine.generate(prompts)
            if len(results) != len(rows):
                raise AdapterGenerationError(
                    f'vLLM-Omni returned {len(results)} results for {len(rows)} prompts')
            # vLLM request IDs are prefixed by the input-list index.
            results.sort(key=lambda result: int(
                str(result.request_id).split('_', 1)[0]))
        except Exception as exc:
            if len(rows) == 1:
                return [AdapterGenerationError(f'vLLM-Omni generation failed: {exc}')]
            # Isolate a batch-level failure by retrying rows individually.
            outcomes = []
            for row in rows:
                outcomes.extend(self.generate_batch([row]))
            return outcomes
        elapsed = time.perf_counter() - started
        outcomes = []
        for row, result in zip(rows, results):
            try:
                audio, peak = self._extract_audio(result)
                plan = language_plan(self.spec, row)
                self.request_count += 1
                outcomes.append((audio, self.sample_rate, {
                    'seed': int(self.generation.get('seed', 42)),
                    'generation_seconds': elapsed,
                    'batch_seconds': elapsed,
                    'batch_size': len(rows),
                    'per_row_seconds': elapsed / len(rows),
                    'language_hint': None,
                    'language_mode': plan['language_mode'],
                    'language_requested': plan['language_requested'],
                    'language_argument': None,
                    'g2p_language': None,
                    'text_frontend': 'raw_text',
                    'reference_text_mode': 'shared_clone_reference_codec_prompt',
                    'checkpoint_path': self.checkpoint,
                    'deploy_config_path': self.deploy_config_path,
                    'reference_audio_sha256': self.clone_sha,
                    'peak': peak,
                    'model': self.model_metadata(),
                    'settings': dict(self.generation),
                }))
            except Exception as exc:
                outcomes.append(AdapterGenerationError(
                    f'vLLM-Omni output invalid for {row["id"]}: {exc}'))
        return outcomes

    def generate(self, row: dict):
        outcome = self.generate_batch([row])[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self) -> None:
        try:
            del self.engine
            del self.tokenizer
            del self.prompt_adapter
            self.torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()


ADAPTERS = {
    'omnivoice_local': OmniVoiceAdapter,
    'omnivoice_africa_fork': OmniVoiceAfricaAdapter,
    'africa_tts': AfricaTTSAdapter,
    'mms_tts': MMSTTSAdapter,
    'higgs_vllm_local': HiggsVLLMAdapter,
}


def create_adapter(system: str, run_root: Path, clone_path: Path, clone_text: str,
                   env: dict | None = None) -> BaseAdapter:
    spec = get_system(system)
    try:
        adapter_class = ADAPTERS[spec['kind']]
    except KeyError:
        raise AdapterLoadError(f'No adapter for system kind {spec["kind"]!r}') from None
    return adapter_class(system, spec, run_root, clone_path, clone_text, env)


__all__ = [
    'AdapterGenerationError', 'AdapterLoadError', 'AfricaTTSAdapter',
    'BaseAdapter', 'HiggsVLLMAdapter', 'MMSTTSAdapter', 'OmniVoiceAdapter',
    'OmniVoiceAfricaAdapter', 'create_adapter', 'environment_metadata',
    'failure_record', 'ok_record', 'resolve_language',
    'set_deterministic_seed', 'validate_audio', 'write_wav',
]
