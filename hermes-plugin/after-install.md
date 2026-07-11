# Qwen3-TTS local service

Start the Windows service from the Qwen3-TTS repository with:

```powershell
.\start-qwen3-tts-server.ps1
```

Then set `tts.provider: qwen3` in `~/.hermes/config.yaml` and restart Hermes.
The provider calls `http://127.0.0.1:8090` by default. Override it with
`QWEN3_TTS_BASE_URL`; set `QWEN3_TTS_LANGUAGE` or
`QWEN3_TTS_TIMEOUT_SECONDS` if needed.
