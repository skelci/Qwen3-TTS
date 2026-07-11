"""
TTS Service - Voice Clone Pipeline
Loads a reference audio file (e.g. from file explorer) and generates speech using
Qwen3-TTS 1.7B Base with voice cloning.
"""
import os
import time
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from qwen3_tts_fast import generate_voice_clone_fast

# ---- Configuration ----
REFERENCE_AUDIO = "voice_reference.wav"
TARGET_TEXT = os.getenv(
    "QWEN_TTS_TEXT",
    "Hello, this is a voice clone test. How well did it capture the voice characteristics? Let's find out! This is a longer sentence to better evaluate the voice cloning quality over more complex speech patterns.",
)
LANGUAGE = os.getenv("QWEN_TTS_LANGUAGE", "English")
OUTPUT_FILE = os.getenv("QWEN_TTS_OUTPUT", "output_cloned.wav")
MODEL_PATH = os.getenv("QWEN_TTS_MODEL", "models/Qwen3-TTS-12Hz-1.7B-Base")

# Runtime knobs. Use env vars so you can benchmark without editing the file:
#   $env:QWEN_TTS_FAST="1"; python .\tts_service.py
#   $env:QWEN_TTS_GPU="5070 Ti"; python .\tts_service.py
#   $env:QWEN_TTS_PREDICTOR_DTYPE="fp32"; python .\tts_service.py  # disable selective BF16
#   $env:QWEN_TTS_GREEDY="1"; python .\tts_service.py  # experimental; can run to max_new_tokens
#   $env:QWEN_TTS_SUBTALKER_GREEDY="1"; python .\tts_service.py  # experimental; benchmarked slower here
#   $env:QWEN_TTS_CUDA_GRAPH_PREDICTOR="0"; python .\tts_service.py  # disable graph optimization
#   $env:QWEN_TTS_STATIC_PREDICTOR_CACHE="0"; python .\tts_service.py  # disable static fallback cache
#   $env:QWEN_TTS_XVECTOR_ONLY="1"; python .\tts_service.py
DTYPES = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}
DTYPE_NAME = os.getenv("QWEN_TTS_DTYPE", "float32").lower()
if DTYPE_NAME not in DTYPES:
    raise ValueError(f"Unsupported QWEN_TTS_DTYPE={DTYPE_NAME}. Use one of: {sorted(DTYPES)}")
DTYPE = DTYPES[DTYPE_NAME]
PREDICTOR_DTYPE_NAME = os.getenv("QWEN_TTS_PREDICTOR_DTYPE", "bfloat16").lower()
if PREDICTOR_DTYPE_NAME in {"same", "model"}:
    PREDICTOR_DTYPE = DTYPE
elif PREDICTOR_DTYPE_NAME in DTYPES:
    PREDICTOR_DTYPE = DTYPES[PREDICTOR_DTYPE_NAME]
else:
    raise ValueError(
        f"Unsupported QWEN_TTS_PREDICTOR_DTYPE={PREDICTOR_DTYPE_NAME}. "
        f"Use 'same' or one of: {sorted(DTYPES)}"
    )
DEFAULT_ATTN_IMPLEMENTATION = "sdpa" if DTYPE == torch.float32 else "flash_attention_2"
ATTN_IMPLEMENTATION = os.getenv("QWEN_TTS_ATTN", DEFAULT_ATTN_IMPLEMENTATION)
GPU_SELECTOR = os.getenv("QWEN_TTS_GPU", "5070 Ti")
FAST_MODE = os.getenv("QWEN_TTS_FAST", "1").lower() not in {"0", "false", "no"}
FAST_LOOP = os.getenv("QWEN_TTS_FAST_LOOP", "1").lower() not in {"0", "false", "no"}
GREEDY_DECODE = os.getenv("QWEN_TTS_GREEDY", "0").lower() in {"1", "true", "yes"}
SUBTALKER_GREEDY = os.getenv("QWEN_TTS_SUBTALKER_GREEDY", "0").lower() in {"1", "true", "yes"}
STATIC_PREDICTOR_CACHE = os.getenv("QWEN_TTS_STATIC_PREDICTOR_CACHE", "1").lower() in {"1", "true", "yes"}
CUDA_GRAPH_PREDICTOR = os.getenv("QWEN_TTS_CUDA_GRAPH_PREDICTOR", "1").lower() in {"1", "true", "yes"}
XVECTOR_ONLY = os.getenv("QWEN_TTS_XVECTOR_ONLY", "0").lower() in {"1", "true", "yes"}
MAX_NEW_TOKENS = int(os.getenv("QWEN_TTS_MAX_NEW_TOKENS", "1024"))


def select_cuda_device(selector):
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-TTS requires a CUDA GPU")

    devices = [
        {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "capability": torch.cuda.get_device_capability(index),
            "memory": torch.cuda.get_device_properties(index).total_memory,
        }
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


SELECTED_GPU = select_cuda_device(GPU_SELECTOR)
CUDA_DEVICE = f'cuda:{SELECTED_GPU["index"]}'


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize(SELECTED_GPU["index"])


def timed(label, fn):
    cuda_sync()
    start_time = time.perf_counter()
    result = fn()
    cuda_sync()
    elapsed = time.perf_counter() - start_time
    print(f"  {label}: {elapsed:.2f}s")
    return result, elapsed


def first_param_dtype(module):
    if module is None:
        return "n/a"

    parameters = getattr(module, "parameters", None)
    if not callable(parameters):
        dtype = getattr(module, "dtype", None)
        return dtype if dtype is not None else f"n/a ({type(module).__name__} has no parameters)"

    try:
        return next(parameters()).dtype
    except StopIteration:
        return "n/a"


def generate_voice_clone_profiled(
    tts,
    text,
    language,
    voice_clone_prompt,
    non_streaming_mode,
    **kwargs,
):
    input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    prompt_dict = tts._prompt_items_to_voice_clone_prompt(voice_clone_prompt)

    ref_ids = []
    for item in voice_clone_prompt:
        if item.ref_text:
            ref_ids.append(tts._tokenize_texts([tts._build_ref_text(item.ref_text)])[0])
        else:
            ref_ids.append(None)

    gen_kwargs = tts._merge_generate_kwargs(**kwargs)
    (talker_codes_list, _), ar_elapsed = timed(
        "AR token generate",
        lambda: tts.model.generate(
            input_ids=input_ids,
            ref_ids=ref_ids,
            voice_clone_prompt=prompt_dict,
            languages=[language],
            non_streaming_mode=non_streaming_mode,
            **gen_kwargs,
        ),
    )

    def decode_codes():
        codes_for_decode = []
        for i, codes in enumerate(talker_codes_list):
            ref_code = prompt_dict.get("ref_code", [None])[i]
            if ref_code is not None:
                codes_for_decode.append(torch.cat([ref_code.to(codes.device), codes], dim=0))
            else:
                codes_for_decode.append(codes)

        wavs_all, fs = tts.model.speech_tokenizer.decode(
            [{"audio_codes": codes} for codes in codes_for_decode]
        )

        wavs_out = []
        for i, wav in enumerate(wavs_all):
            ref_code = prompt_dict.get("ref_code", [None])[i]
            if ref_code is not None:
                ref_len = int(ref_code.shape[0])
                total_len = int(codes_for_decode[i].shape[0])
                cut = int(ref_len / max(total_len, 1) * wav.shape[0])
                wavs_out.append(wav[cut:])
            else:
                wavs_out.append(wav)
        return wavs_out, fs

    (wavs, sr), decode_elapsed = timed("Speech decode", decode_codes)
    speech_tokens = int(talker_codes_list[0].shape[0])
    print(f"  Generated speech tokens: {speech_tokens}")
    print(f"  AR speech-token rate: {speech_tokens / ar_elapsed:.2f} tokens/s")
    total_elapsed = ar_elapsed + decode_elapsed
    print(f"  Generate + decode: {total_elapsed:.2f}s")
    return (wavs, sr), total_elapsed

# ---- Validate reference audio ----
if not os.path.exists(REFERENCE_AUDIO):
    raise FileNotFoundError(
        f"Reference audio not found: {REFERENCE_AUDIO}\n"
        f"Drag your reference audio file into this folder and rename it to '{REFERENCE_AUDIO}'"
    )

# ---- Load model ----
print(f"Loading model: {MODEL_PATH}")
model = Qwen3TTSModel.from_pretrained(
    MODEL_PATH,
    device_map=CUDA_DEVICE,
    dtype=DTYPE,
    attn_implementation=ATTN_IMPLEMENTATION,
)
model.model.talker.code_predictor.to(dtype=PREDICTOR_DTYPE)
model.model.eval()
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

print(f'Model loaded. GPU {SELECTED_GPU["index"]}: {SELECTED_GPU["name"]}')
print(f"  Main model dtype: {first_param_dtype(model.model)}")
print(f"  Attention backend: {ATTN_IMPLEMENTATION}")
if hasattr(model.model, "speech_tokenizer"):
    print(f"  Speech tokenizer dtype: {first_param_dtype(model.model.speech_tokenizer)}")
if hasattr(model.model, "talker"):
    print(f"  Talker dtype: {first_param_dtype(model.model.talker)}")
    print(f"  Code predictor dtype: {first_param_dtype(model.model.talker.code_predictor)}")
print(f"  Fast mode: {FAST_MODE}")
print(f"  Fast loop: {FAST_LOOP}")
print(f"  Greedy decode: {GREEDY_DECODE}")
print(f"  Subtalker greedy: {SUBTALKER_GREEDY}")
print(f"  Static predictor cache: {STATIC_PREDICTOR_CACHE}")
print(f"  CUDA graph predictor: {CUDA_GRAPH_PREDICTOR}")
print(f"  X-vector-only clone: {XVECTOR_ONLY}")
print(f"  Max new tokens: {MAX_NEW_TOKENS}")

# ---- Load reference audio ----
ref_audio, ref_sr = sf.read(REFERENCE_AUDIO)
ref_text = "This is a reference audio sample for voice cloning."
print(f"\nReference audio: {REFERENCE_AUDIO}")
print(f"  Duration: {len(ref_audio) / ref_sr:.2f}s")
print(f"  Sample rate: {ref_sr} Hz")

# ---- Build voice clone prompt ----
print(f"\nBuilding voice clone prompt...")
voice_clone_prompt, prompt_time = timed(
    "Prompt build",
    lambda: model.create_voice_clone_prompt(
        ref_audio=(ref_audio, ref_sr),
        ref_text=None if XVECTOR_ONLY else ref_text,
        x_vector_only_mode=XVECTOR_ONLY,
    ),
)

print("\nWarming up CUDA kernels (discarding first run latency)...")
with torch.inference_mode():
    if FAST_LOOP:
        _ = generate_voice_clone_fast(
            model,
            text="Warm up.",
            language=LANGUAGE,
            voice_clone_prompt=voice_clone_prompt,
            non_streaming_mode=FAST_MODE,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=not GREEDY_DECODE,
            subtalker_dosample=not (GREEDY_DECODE or SUBTALKER_GREEDY),
            static_predictor_cache=STATIC_PREDICTOR_CACHE,
            cuda_graph_predictor=CUDA_GRAPH_PREDICTOR,
        )
    else:
        _ = model.generate_voice_clone(
            text="Warm up.",
            language=LANGUAGE,
            voice_clone_prompt=voice_clone_prompt,
            non_streaming_mode=FAST_MODE,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=not GREEDY_DECODE,
            subtalker_dosample=not (GREEDY_DECODE or SUBTALKER_GREEDY),
        )

# ---- Generate speech ----
print(f"\nGenerating speech...")
print(f"  Text: {TARGET_TEXT}")
print(f"  Language: {LANGUAGE}")

with torch.inference_mode():
    if FAST_LOOP:
        wavs, sr, stats = generate_voice_clone_fast(
            model,
            text=TARGET_TEXT,
            language=LANGUAGE,
            voice_clone_prompt=voice_clone_prompt,
            non_streaming_mode=FAST_MODE,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=not GREEDY_DECODE,
            subtalker_dosample=not (GREEDY_DECODE or SUBTALKER_GREEDY),
            static_predictor_cache=STATIC_PREDICTOR_CACHE,
            cuda_graph_predictor=CUDA_GRAPH_PREDICTOR,
        )
        elapsed = stats.total_time
        print(f"  AR token generate: {stats.ar_time:.2f}s")
        print(f"  Speech decode: {stats.decode_time:.2f}s")
        print(f"  Generated speech tokens: {stats.speech_tokens}")
        print(f"  Codec token digest: {stats.code_digest}")
        print(f"  AR speech-token rate: {stats.speech_tokens_per_second:.2f} tokens/s")
        print(f"  Generate + decode: {elapsed:.2f}s")
    else:
        (wavs, sr), elapsed = generate_voice_clone_profiled(
            tts=model,
            text=TARGET_TEXT,
            language=LANGUAGE,
            voice_clone_prompt=voice_clone_prompt,
            non_streaming_mode=FAST_MODE,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=not GREEDY_DECODE,
            subtalker_dosample=not (GREEDY_DECODE or SUBTALKER_GREEDY),
        )

# ---- Save output ----
_, save_time = timed("Save wav", lambda: sf.write(OUTPUT_FILE, wavs[0], sr))

audio_duration = len(wavs[0]) / sr
rtf = elapsed / audio_duration if audio_duration > 0 else float('inf')

print(f"\n{'='*50}")
print(f"  DONE!")
print(f"  Audio duration: {audio_duration:.2f}s")
print(f"  Generation time: {elapsed:.2f}s")
print(f"  Prompt build time: {prompt_time:.2f}s")
print(f"  Save time: {save_time:.2f}s")
print(f"  Real-Time Factor: {rtf:.3f}")
print(f"  Saved to: {OUTPUT_FILE}")
print(f"  File size: {os.path.getsize(OUTPUT_FILE) / 1024:.1f} KB")
print(f"{'='*50}")
