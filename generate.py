

import os
import sys
import re
import torch
import soundfile as sf
import torchaudio
import numpy as np

# Use the custom XTTS fork
FORK_PATH = r"C:\PersianTTS\XTTSv2-Finetuning-for-New-Languages"
sys.path.insert(0, FORK_PATH)

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts


# Paths
MODEL_PATH = r"C:\PersianTTS\ParsVoice"
REFERENCE_AUDIO = r"C:\PersianTTS\reference_converted.wav"
OUTPUT_AUDIO = r"C:\PersianTTS\output.wav"


# Bypass TorchCodec using SoundFile
def soundfile_load(path, *args, **kwargs):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(audio.T.copy()), sr


torchaudio.load = soundfile_load


# Load model
print("Loading ParsVoice...")

config = XttsConfig()
config.load_json(os.path.join(MODEL_PATH, "config.json"))

model = Xtts.init_from_config(config)

model.load_checkpoint(
    config,
    checkpoint_path=os.path.join(MODEL_PATH, "model.pth"),
    vocab_path=os.path.join(MODEL_PATH, "vocab.json"),
    eval=True,
    use_deepspeed=False
)

model.cuda()
print("\n--- MODEL DIAGNOSTICS ---")

print("Config type:", type(model.config))
print("Config vocabulary:", getattr(model.config, "gpt_number_text_tokens", "Not found"))

for name, layer in model.named_modules():
    if "text_embedding" in name and hasattr(layer, "weight"):
        print("Loaded embedding:", name, layer.weight.shape)

import TTS
print("TTS package:", TTS.__file__)
print("Model loaded!")


# Prepare reference voice
print("Preparing reference voice...")

gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
    audio_path=REFERENCE_AUDIO,
    gpt_cond_len=model.config.gpt_cond_len,
    max_ref_length=model.config.max_ref_len,
    sound_norm_refs=model.config.sound_norm_refs
)

print("Reference voice ready!")


# Persian text
text = "سلام. حال شما چطوره؟ این یک نمونه از مدل پارس ویس است."

# Normalize Persian punctuation
replacements = {
    "؟": "?",
    "،": ",",
    "؛": ";",
    "«": '"',
    "»": '"',
    "٬": ",",
    "ـ": "-",
    "…": "..."
}

for fa_char, replacement in replacements.items():
    text = text.replace(fa_char, replacement)

sentences = re.split(r"(?<=[.!?])\s+", text.strip())
sentences = [s.strip() for s in sentences if s.strip()]


# Generate speech
print("Generating Persian speech...")

wav_chunks = []

with torch.inference_mode():
    for sentence in sentences:
        print("Generating:", sentence)

        result = model.inference(
            text=sentence,
            language="fa",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=0.1,
            length_penalty=1.0,
            repetition_penalty=10.0,
            top_k=10,
            top_p=0.3
        )

        wav_chunks.append(torch.tensor(result["wav"]))


# Save output
output_audio = torch.cat(wav_chunks, dim=0).cpu().numpy()

sf.write(
    OUTPUT_AUDIO,
    output_audio,
    24000
)

print("\nSUCCESS!")
print("Audio saved to:", OUTPUT_AUDIO)
