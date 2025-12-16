import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import argparse
import os

# Detect device (Mac with M1/M2/M3/M4)
device = "mps" if torch.backends.mps.is_available() else "cpu"
map_location = torch.device(device)

torch_load_original = torch.load
def patched_torch_load(*args, **kwargs):
    if 'map_location' not in kwargs:
        kwargs['map_location'] = map_location
    return torch_load_original(*args, **kwargs)

torch.load = patched_torch_load

model = ChatterboxTTS.from_pretrained(device=device)

parser = argparse.ArgumentParser(description="Synthesize speech from a text file.")
parser.add_argument(
    "--text_file",
    type=str,
    default="text.txt",
    help="Path to the text file to synthesize.",
)
parser.add_argument(
    "--audio_prompt_path",
    type=str,
    default=None,
    help="Path to an audio file to use as a voice prompt.",
)
parser.add_argument(
    "--output_path",
    type=str,
    default="generated_audio.wav",
    help="Path to save the generated audio file.",
)
parser.add_argument(
    "--exaggeration",
    type=float,
    default=2.0,
    help="Controls the level of exaggeration in the speech.",
)
parser.add_argument(
    "--cfg_weight",
    type=float,
    default=0.5,
    help="Classifier-Free Guidance weight.",
)

args = parser.parse_args()


# Check if the text file exists, if not, create it with default text.
if not os.path.exists(args.text_file):
    print(f"Text file not found at '{args.text_file}'. Creating a default one.")
    with open(args.text_file, "w", encoding="utf-8") as f:
        f.write("Today is the day. I want to move like a titan at dawn, sweat like a god forging lightning. No more excuses. From now on, my mornings will be temples of discipline. I am going to work out like the gods… every damn day.")

with open(args.text_file, "r", encoding="utf-8") as f:
    text = f.read()


wav = model.generate(
    text,
    audio_prompt_path=args.audio_prompt_path,
    exaggeration=args.exaggeration,
    cfg_weight=args.cfg_weight
    )
ta.save(args.output_path, wav, model.sr)

print(f"Generated audio saved to '{args.output_path}'")
