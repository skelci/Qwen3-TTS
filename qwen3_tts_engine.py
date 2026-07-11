"""Reusable, long-lived Qwen3 voice-cloning engine.

The HTTP server and the command-line benchmark both use this module so model
weights and the reference prompt are loaded exactly once per process.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from qwen3_tts_fast import FastTTSStats, generate_voice_clone_fast


@dataclass(frozen=True)
class EngineConfig:
    model_path: Path
    reference_audio: Path
    language: str
    gpu_selector: str
    dtype: torch.dtype
    predictor_dtype: torch.dtype
    attn_implementation: str
    fast_mode: bool
    fast_loop: bool
    greedy_decode: bool
    subtalker_greedy: bool
    static_predictor_cache: bool
    cuda_graph_predictor: bool
    xvector_only: bool
    max_new_tokens: int


@dataclass(frozen=True)
class SynthesisResult:
    samples: Any
    sample_rate: int
    elapsed_seconds: float
    fast_stats: FastTTSStats | None


def _enabled(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes"}


def _dtype(value: str) -> torch.dtype:
    values = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return values[value.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype {value!r}. Use one of: {sorted(values)}") from exc


def config_from_environment(root: Path | None = None) -> EngineConfig:
    root = root or Path(__file__).resolve().parent
    dtype = _dtype(os.getenv("QWEN_TTS_DTYPE", "float32"))
    predictor_name = os.getenv("QWEN_TTS_PREDICTOR_DTYPE", "bfloat16").lower()
    predictor_dtype = dtype if predictor_name in {"same", "model"} else _dtype(predictor_name)
    default_attention = "sdpa" if dtype == torch.float32 else "flash_attention_2"
    return EngineConfig(
        model_path=root / os.getenv("QWEN_TTS_MODEL", "models/Qwen3-TTS-12Hz-1.7B-Base"),
        reference_audio=root / os.getenv("QWEN_TTS_REFERENCE_AUDIO", "voice_reference.wav"),
        language=os.getenv("QWEN_TTS_LANGUAGE", "English"),
        gpu_selector=os.getenv("QWEN_TTS_GPU", "5070 Ti"),
        dtype=dtype,
        predictor_dtype=predictor_dtype,
        attn_implementation=os.getenv("QWEN_TTS_ATTN", default_attention),
        fast_mode=_enabled("QWEN_TTS_FAST", "1"),
        fast_loop=_enabled("QWEN_TTS_FAST_LOOP", "1"),
        greedy_decode=_enabled("QWEN_TTS_GREEDY"),
        subtalker_greedy=_enabled("QWEN_TTS_SUBTALKER_GREEDY"),
        static_predictor_cache=_enabled("QWEN_TTS_STATIC_PREDICTOR_CACHE", "1"),
        cuda_graph_predictor=_enabled("QWEN_TTS_CUDA_GRAPH_PREDICTOR", "1"),
        xvector_only=_enabled("QWEN_TTS_XVECTOR_ONLY"),
        max_new_tokens=int(os.getenv("QWEN_TTS_MAX_NEW_TOKENS", "1024")),
    )


def select_cuda_device(selector: str) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-TTS requires a CUDA GPU")
    devices = [
        {"index": index, "name": torch.cuda.get_device_name(index),
         "capability": torch.cuda.get_device_capability(index),
         "memory": torch.cuda.get_device_properties(index).total_memory}
        for index in range(torch.cuda.device_count())
    ]
    normalized = selector.strip().lower()
    if normalized in {"", "auto"}:
        selected = max(devices, key=lambda item: (item["capability"], item["memory"]))
    elif normalized.isdigit():
        index = int(normalized)
        if index >= len(devices):
            raise ValueError(f"QWEN_TTS_GPU={selector} does not exist; found {len(devices)} CUDA GPUs")
        selected = devices[index]
    else:
        matches = [item for item in devices if normalized in item["name"].lower()]
        if not matches:
            names = ", ".join(f'{item["index"]}: {item["name"]}' for item in devices)
            raise ValueError(f"QWEN_TTS_GPU={selector!r} did not match a GPU. Available: {names}")
        selected = max(matches, key=lambda item: (item["capability"], item["memory"]))
    torch.cuda.set_device(selected["index"])
    return selected


class VoiceCloneEngine:
    """A loaded model and a precomputed prompt for one fixed reference voice."""

    def __init__(self, config: EngineConfig | None = None, *, warmup: bool = True):
        self.config = config or config_from_environment()
        if not self.config.reference_audio.exists():
            raise FileNotFoundError(f"Reference audio not found: {self.config.reference_audio}")
        self.gpu = select_cuda_device(self.config.gpu_selector)
        self.device = f'cuda:{self.gpu["index"]}'
        print(f"Loading model: {self.config.model_path}", flush=True)
        self.model = Qwen3TTSModel.from_pretrained(
            self.config.model_path, device_map=self.device, dtype=self.config.dtype,
            attn_implementation=self.config.attn_implementation,
        )
        self.model.model.talker.code_predictor.to(dtype=self.config.predictor_dtype)
        self.model.model.eval()
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        ref_audio, ref_sr = sf.read(self.config.reference_audio)
        with torch.inference_mode():
            self.voice_clone_prompt = self.model.create_voice_clone_prompt(
                ref_audio=(ref_audio, ref_sr),
                ref_text=None if self.config.xvector_only else "This is a reference audio sample for voice cloning.",
                x_vector_only_mode=self.config.xvector_only,
            )
        print(f'Model ready on GPU {self.gpu["index"]}: {self.gpu["name"]}', flush=True)
        if warmup:
            self.synthesize("Warm up.")

    def synthesize(self, text: str, language: str | None = None) -> SynthesisResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        language = language or self.config.language
        kwargs = dict(
            text=text, language=language, voice_clone_prompt=self.voice_clone_prompt,
            non_streaming_mode=self.config.fast_mode, max_new_tokens=self.config.max_new_tokens,
            do_sample=not self.config.greedy_decode,
            subtalker_dosample=not (self.config.greedy_decode or self.config.subtalker_greedy),
        )
        with torch.inference_mode():
            if self.config.fast_loop:
                wavs, sample_rate, stats = generate_voice_clone_fast(
                    self.model, static_predictor_cache=self.config.static_predictor_cache,
                    cuda_graph_predictor=self.config.cuda_graph_predictor, **kwargs,
                )
                return SynthesisResult(wavs[0], sample_rate, stats.total_time, stats)
            started = time.perf_counter()
            wavs, sample_rate = self.model.generate_voice_clone(**kwargs)
            torch.cuda.synchronize(self.gpu["index"])
            return SynthesisResult(wavs[0], sample_rate, time.perf_counter() - started, None)
