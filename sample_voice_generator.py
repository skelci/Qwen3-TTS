"""
Sample Voice Generator
Generates a reference voice using Qwen3-TTS VoiceDesign model.
Use this output as a reference audio for the Qwen3-TTS 1.7B voice-clone pipeline.
"""
import os
import time
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

# ---- Configuration ----
TEXT = "This is a reference audio sample for voice cloning."
LANGUAGE = "English"
INSTRUCT = "18-year-old female, anime character voice, medium anime pitch, smooth tone, playful, mischievous, soft teasing inflection, studio clean, beauty"
OUTPUT_FILE = "voice_reference.wav"
MODEL_PATH = "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

# ---- Load model ----
print(f"Loading model: {MODEL_PATH}")
model = Qwen3TTSModel.from_pretrained(
    MODEL_PATH,
    device_map="cuda:0",
    dtype=torch.float32,
    attn_implementation="sdpa",
)
print(f"Model loaded. GPU: {torch.cuda.get_device_name(0)}")

# ---- Generate voice ----
print(f"\nGenerating voice sample...")
print(f"  Text: {TEXT}")
print(f"  Instruct: {INSTRUCT}")

start_time = time.time()
wavs, sr = model.generate_voice_design(
    text=TEXT,
    language=LANGUAGE,
    instruct=INSTRUCT,
)
elapsed = time.time() - start_time

# ---- Save output ----
sf.write(OUTPUT_FILE, wavs[0], sr)

audio_duration = len(wavs[0]) / sr
rtf = elapsed / audio_duration

print(f"\n{'='*50}")
print(f"  DONE!")
print(f"  Audio duration: {audio_duration:.2f}s")
print(f"  Generation time: {elapsed:.2f}s")
print(f"  Real-Time Factor: {rtf:.3f}")
print(f"  Saved to: {OUTPUT_FILE}")
print(f"  File size: {os.path.getsize(OUTPUT_FILE) / 1024:.1f} KB")
print(f"{'='*50}")
print(f"\nNext step: Use '{OUTPUT_FILE}' as reference audio with the 1.7B Base model.")
