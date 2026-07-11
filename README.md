# Qwen3-TTS Voice Cloning

Realtime voice cloning with Qwen3-TTS 1.7B on NVIDIA GPUs. The current service keeps the main talker in FP32 and uses a CUDA-graph-optimized code predictor, with BF16 enabled for that predictor by default.

## Setup

The working environment is `venv` and local model weights are expected under `models/`.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The default service model is:

```text
models/Qwen3-TTS-12Hz-1.7B-Base
```

Place a reference recording at `voice_reference.wav`, or generate one with `sample_voice_generator.py` using the VoiceDesign checkpoint.

## Run

```powershell
python .\tts_service.py
```

The service automatically selects the RTX 5070 Ti when present. Useful overrides:

```powershell
$env:QWEN_TTS_TEXT = "A sentence to synthesize."
$env:QWEN_TTS_PREDICTOR_DTYPE = "fp32"
$env:QWEN_TTS_GPU = "5070 Ti"
python .\tts_service.py
```

`QWEN_TTS_PREDICTOR_DTYPE=bf16` is the default. It changes only the small code predictor; use `fp32` when comparing maximum fidelity.

## Performance path

The fast path in `qwen3_tts_fast.py` bypasses the standard generation wrapper, uses static KV storage, and captures the 15-step code-predictor chain in a persistent CUDA Graph. The main model remains FP32, while TF32 matmul is enabled by PyTorch for NVIDIA Tensor Cores.

The measured 1.7B FP32 pipeline reached approximately RTF 0.70 on an otherwise quiet RTX 5070 Ti. Results depend on GPU contention and generated text length.

## Files

- `tts_service.py`: command-line voice-cloning service.
- `qwen3_tts_fast.py`: optimized batch-1 generation path.
- `sample_voice_generator.py`: creates a reference voice recording.
- `requirements.txt`: CUDA 12.8 Python dependencies.

