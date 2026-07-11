"""Loopback-only HTTP API for the Qwen3 voice-cloning engine."""

from __future__ import annotations

import io
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import soundfile as sf

MAX_BODY_BYTES = 1_048_576
DEFAULT_MAX_TEXT_CHARS = 5_000


class QwenTTSHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], engine: Any, max_text_chars: int = DEFAULT_MAX_TEXT_CHARS):
        super().__init__(address, QwenTTSRequestHandler)
        self.engine = engine
        self.max_text_chars = max_text_chars
        self.generation_lock = threading.Lock()


class QwenTTSRequestHandler(BaseHTTPRequestHandler):
    server: QwenTTSHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}", flush=True)

    def _json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        self._json(HTTPStatus.OK, {"status": "ready", "provider": "qwen3-tts"})

    def do_POST(self) -> None:
        if self.path != "/v1/audio/speech":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Content-Length is required"})
            return
        if length < 1 or length > MAX_BODY_BYTES:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request body is too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "request body must be JSON"})
            return
        text = payload.get("text") if isinstance(payload, dict) else None
        language = payload.get("language") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not text.strip():
            self._json(HTTPStatus.BAD_REQUEST, {"error": "text must be a non-empty string"})
            return
        if len(text) > self.server.max_text_chars:
            self._json(HTTPStatus.BAD_REQUEST, {"error": f"text exceeds {self.server.max_text_chars} characters"})
            return
        if language is not None and (not isinstance(language, str) or not language.strip()):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "language must be a non-empty string when supplied"})
            return
        try:
            with self.server.generation_lock:
                result = self.server.engine.synthesize(text, language=language)
            buffer = io.BytesIO()
            sf.write(buffer, result.samples, result.sample_rate, format="WAV")
            audio = buffer.getvalue()
        except Exception as exc:  # The model's exceptions are reported, never crash the server.
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "speech generation failed", "detail": str(exc)})
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Disposition", 'attachment; filename="speech.wav"')
        self.send_header("Content-Length", str(len(audio)))
        self.end_headers()
        self.wfile.write(audio)


def create_server(engine: Any, host: str = "127.0.0.1", port: int = 8090, max_text_chars: int = DEFAULT_MAX_TEXT_CHARS) -> QwenTTSHTTPServer:
    return QwenTTSHTTPServer((host, port), engine, max_text_chars)


def main() -> None:
    from qwen3_tts_engine import VoiceCloneEngine

    host = os.getenv("QWEN_TTS_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("QWEN_TTS_HOST must be a loopback address")
    port = int(os.getenv("QWEN_TTS_PORT", "8090"))
    limit = int(os.getenv("QWEN_TTS_MAX_TEXT_CHARS", str(DEFAULT_MAX_TEXT_CHARS)))
    engine = VoiceCloneEngine()
    server = create_server(engine, host=host, port=port, max_text_chars=limit)
    print(f"Qwen3-TTS API ready at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping Qwen3-TTS API.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
