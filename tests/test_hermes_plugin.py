import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class _TTSProvider:
    pass


def _load_plugin():
    agent = types.ModuleType("agent")
    provider_module = types.ModuleType("agent.tts_provider")
    provider_module.TTSProvider = _TTSProvider
    with patch.dict(sys.modules, {"agent": agent, "agent.tts_provider": provider_module}):
        spec = importlib.util.spec_from_file_location("qwen3_plugin", Path("hermes-plugin/__init__.py"))
        module = importlib.util.module_from_spec(spec)
        assert spec.loader
        spec.loader.exec_module(module)
        return module


class _Response:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class HermesPluginTests(unittest.TestCase):
    def test_registers_qwen3_provider(self):
        plugin = _load_plugin()
        registered = []
        plugin.register(types.SimpleNamespace(register_tts_provider=registered.append))
        self.assertEqual(registered[0].name, "qwen3")

    def test_writes_wav_sibling(self):
        plugin = _load_plugin()
        wav = b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 32
        with tempfile.TemporaryDirectory() as directory, patch.object(plugin, "urlopen", return_value=_Response(wav)) as open_mock:
            output = plugin.Qwen3TTSProvider().synthesize("hello", str(Path(directory) / "speech.mp3"))
            self.assertTrue(output.endswith("speech.wav"))
            self.assertEqual(Path(output).read_bytes(), wav)
            request = open_mock.call_args.args[0]
            self.assertEqual(request.full_url, "http://127.0.0.1:8090/v1/audio/speech")
            self.assertEqual(request.data, b'{"text": "hello", "language": "English"}')

    def test_rejects_non_wav_response(self):
        plugin = _load_plugin()
        with patch.object(plugin, "urlopen", return_value=_Response(b"not audio")):
            with self.assertRaisesRegex(RuntimeError, "invalid WAV"):
                plugin.Qwen3TTSProvider().synthesize("hello", "speech.mp3")
