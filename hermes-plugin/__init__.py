"""Hermes provider for the local Qwen3-TTS loopback API."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agent.tts_provider import TTSProvider


class Qwen3TTSProvider(TTSProvider):
    @property
    def name(self) -> str:
        return "qwen3"

    @property
    def display_name(self) -> str:
        return "Qwen3-TTS (local)"

    def get_setup_schema(self) -> dict[str, Any]:
        return {"name": self.display_name, "badge": "local", "tag": "Fixed reference voice via local Qwen3-TTS", "env_vars": []}

    @property
    def voice_compatible(self) -> bool:
        return False

    def synthesize(
        self, text: str, output_path: str, *, voice: Optional[str] = None,
        model: Optional[str] = None, speed: Optional[float] = None,
        format: str = "wav", **extra: Any,
    ) -> str:
        del voice, model, speed, format, extra
        base_url = os.getenv("QWEN3_TTS_BASE_URL", "http://127.0.0.1:8090").rstrip("/")
        language = os.getenv("QWEN3_TTS_LANGUAGE", "English")
        timeout = float(os.getenv("QWEN3_TTS_TIMEOUT_SECONDS", "180"))
        payload = json.dumps({"text": text, "language": language}).encode("utf-8")
        request = Request(
            f"{base_url}/v1/audio/speech", data=payload,
            headers={"Content-Type": "application/json", "Accept": "audio/wav"}, method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:  # nosec B310 -- loopback URL is user-configured
                audio = response.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qwen3-TTS API returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach Qwen3-TTS API at {base_url}: {exc.reason}") from exc
        if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise RuntimeError("Qwen3-TTS API returned invalid WAV audio")
        destination = Path(output_path).expanduser().with_suffix(".wav")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(audio)
        return str(destination)


def register(ctx: Any) -> None:
    ctx.register_tts_provider(Qwen3TTSProvider())
