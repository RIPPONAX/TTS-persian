import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

path = r"C:\PersianTTS\ParsVoice"

print("Loading configuration...")
config = XttsConfig()
config.load_json(path + r"\config.json")

print("Initializing model...")
model = Xtts.init_from_config(config)

print("Loading checkpoint...")
model.load_checkpoint(
    config,
    checkpoint_path=path + r"\model.pth",
    vocab_path=path + r"\vocab.json",
    eval=True,
    use_deepspeed=False
)

print("Moving model to GPU...")
model.cuda()

print("PARSVOICE LOADED SUCCESSFULLY!")
print("GPU:", torch.cuda.get_device_name(0))
