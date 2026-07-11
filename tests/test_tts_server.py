import http.client
import json
import threading
import time
import unittest
from contextlib import contextmanager

import numpy as np

from tts_server import create_server


class _Result:
    samples = np.zeros(800, dtype=np.float32)
    sample_rate = 24_000


class _Engine:
    def __init__(self):
        self.calls = []
        self.fail = False

    def synthesize(self, text, language=None):
        self.calls.append((text, language))
        if self.fail:
            raise RuntimeError("GPU failed")
        return _Result()


class _BlockingEngine(_Engine):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def synthesize(self, text, language=None):
        self.calls.append((text, language))
        self.entered.set()
        self.release.wait(timeout=3)
        return _Result()


@contextmanager
def _running_server(engine):
    server = create_server(engine, port=0, max_text_chars=10)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class TtsServerTests(unittest.TestCase):
    def _request(self, port, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", port)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response, data

    def test_health(self):
        with _running_server(_Engine()) as port:
            response, body = self._request(port, "GET", "/health")
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(body)["status"], "ready")

    def test_speech_returns_wav_and_forwards_language(self):
        engine = _Engine()
        with _running_server(engine) as port:
            response, body = self._request(port, "POST", "/v1/audio/speech", b'{"text":"hello", "language":"English"}')
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Content-Type"), "audio/wav")
        self.assertEqual(body[:12], b"RIFF" + body[4:8] + b"WAVE")
        self.assertEqual(engine.calls, [("hello", "English")])

    def test_rejects_invalid_text(self):
        with _running_server(_Engine()) as port:
            response, body = self._request(port, "POST", "/v1/audio/speech", b'{"text":""}')
        self.assertEqual(response.status, 400)
        self.assertIn("non-empty", json.loads(body)["error"])

    def test_reports_generation_failure(self):
        engine = _Engine()
        engine.fail = True
        with _running_server(engine) as port:
            response, body = self._request(port, "POST", "/v1/audio/speech", b'{"text":"hello"}')
        self.assertEqual(response.status, 500)
        self.assertEqual(json.loads(body)["error"], "speech generation failed")

    def test_serializes_concurrent_generation_requests(self):
        engine = _BlockingEngine()
        with _running_server(engine) as port:
            first = threading.Thread(
                target=self._request,
                args=(port, "POST", "/v1/audio/speech", b'{"text":"first"}'),
            )
            second = threading.Thread(
                target=self._request,
                args=(port, "POST", "/v1/audio/speech", b'{"text":"second"}'),
            )
            first.start()
            self.assertTrue(engine.entered.wait(timeout=1))
            second.start()
            time.sleep(0.1)
            self.assertEqual(len(engine.calls), 1)
            engine.release.set()
            first.join(timeout=2)
            second.join(timeout=2)
        self.assertEqual(len(engine.calls), 2)
