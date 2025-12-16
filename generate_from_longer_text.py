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

def chunk_text(text, max_length=300):
    chunks = []
    while len(text) > max_length:
        # Find the last space within the max_length
        split_at = text.rfind(' ', 0, max_length)
        if split_at == -1:
            # No space found, just split at max_length
            split_at = max_length
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip()
    chunks.append(text)
    return chunks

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
    default="moule_sample.wav",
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
    default=0.5,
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

text_chunks = chunk_text(text)

wavs = []
for i, chunk in enumerate(text_chunks):
    if not chunk.strip():
        continue
    print(f"Generating audio for chunk {i+1}/{len(text_chunks)}: '{chunk}'")
    wav = model.generate(
        chunk,
        audio_prompt_path=args.audio_prompt_path,
        exaggeration=args.exaggeration,
        cfg_weight=args.cfg_weight
    )
    wavs.append(wav)

# Concatenate the audio chunks
if wavs:
    final_wav = torch.cat(wavs, dim=-1)
    ta.save(args.output_path, final_wav, model.sr)
    print(f"Generated audio saved to '{args.output_path}'")
else:
    print("No audio generated. The text might be empty.")
