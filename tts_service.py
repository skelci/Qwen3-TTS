"""Generate one WAV file with the reusable Qwen3 voice-cloning engine."""

from __future__ import annotations

import os
import time

import soundfile as sf

from qwen3_tts_engine import VoiceCloneEngine


TARGET_TEXT = os.getenv(
    "QWEN_TTS_TEXT",
    "Hello, this is a voice clone test. How well did it capture the voice characteristics?",
)
OUTPUT_FILE = os.getenv("QWEN_TTS_OUTPUT", "output_cloned.wav")


def main() -> None:
    engine = VoiceCloneEngine()
    print(f"Generating speech: {TARGET_TEXT}")
    started = time.perf_counter()
    result = engine.synthesize(TARGET_TEXT)
    sf.write(OUTPUT_FILE, result.samples, result.sample_rate)
    elapsed = time.perf_counter() - started
    duration = len(result.samples) / result.sample_rate
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Audio duration: {duration:.2f}s")
    print(f"Generation time: {result.elapsed_seconds:.2f}s (wall: {elapsed:.2f}s)")
    print(f"Real-Time Factor: {result.elapsed_seconds / duration:.3f}")
    if result.fast_stats:
        print(f"AR tokens: {result.fast_stats.speech_tokens}")
        print(f"AR rate: {result.fast_stats.speech_tokens_per_second:.2f} tokens/s")


if __name__ == "__main__":
    main()
