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

## Run a one-off benchmark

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

## Hermes local API

The repository includes an HTTP service for Hermes Agent. It loads
the model and fixed `voice_reference.wav` once, then accepts completed speech
requests from the local machine. From PowerShell, start it with:

```powershell
.\start-qwen3-tts-server.ps1
```

Wait for `Qwen3-TTS API ready`, then verify it from WSL:

```bash
curl http://127.0.0.1:8090/health
```

The API binds to `0.0.0.0` by default so WSL and LAN clients can reach it. It
exposes `POST /v1/audio/speech` with JSON such as
`{"text":"Hello", "language":"English"}` and returns `audio/wav`. It binds
on the configured host, accepts one GPU generation at a time, and has no
authentication. Anyone able to reach the port can submit speech requests and
consume GPU time; restrict inbound access with Windows Firewall if that is not
acceptable. Set `QWEN_TTS_HOST=127.0.0.1` before launching to make it local-only.

### Install the Hermes plugin

After committing or publishing this repository, install the plugin subdirectory
from WSL using the repository URL:

```bash
hermes plugins install https://github.com/skelci/Qwen3-TTS.git#hermes-plugin
hermes plugins enable qwen3-tts
```

Configure Hermes in `~/.hermes/config.yaml`:

```yaml
tts:
  provider: qwen3
```

Restart Hermes after enabling the plugin. The provider defaults to
`http://127.0.0.1:8090`; override it with `QWEN3_TTS_BASE_URL`. Optional
`QWEN3_TTS_LANGUAGE` (default `English`) and `QWEN3_TTS_TIMEOUT_SECONDS`
(default `180`) are read in the Hermes environment. Output is a completed WAV
attachment; Hermes currently does not consume plugin audio streams for live
playback.

## Performance path

The fast path in `qwen3_tts_fast.py` bypasses the standard generation wrapper, uses static KV storage, and captures the 15-step code-predictor chain in a persistent CUDA Graph. The main model remains FP32, while TF32 matmul is enabled by PyTorch for NVIDIA Tensor Cores.

The measured 1.7B FP32 pipeline reached approximately RTF 0.70 on an otherwise quiet RTX 5070 Ti. Results depend on GPU contention and generated text length.

## Files

- `qwen3_tts_engine.py`: reusable loaded voice-cloning engine.
- `tts_server.py`: loopback HTTP server used by Hermes.
- `hermes-plugin/`: installable Hermes TTS provider.
- `tts_service.py`: one-off command-line voice-cloning benchmark.
- `qwen3_tts_fast.py`: optimized batch-1 generation path.
- `sample_voice_generator.py`: creates a reference voice recording.
- `requirements.txt`: CUDA 12.8 Python dependencies.
