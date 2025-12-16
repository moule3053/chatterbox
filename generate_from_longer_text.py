import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import argparse
import os
import re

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
    """
    Splits text into chunks of a maximum length, based on sentences.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if not sentence:
            continue

        # If the sentence itself is longer than max_length
        if len(sentence) > max_length:
            # If there's a current chunk, add it to the list
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            # Split the long sentence
            temp_text = sentence
            while len(temp_text) > max_length:
                split_at = temp_text.rfind(' ', 0, max_length)
                if split_at == -1:
                    split_at = max_length
                chunks.append(temp_text[:split_at])
                temp_text = temp_text[split_at:].lstrip()
            if temp_text:
                chunks.append(temp_text)

        # If adding the new sentence doesn't exceed max_length
        elif len(current_chunk) + len(sentence) + 1 <= max_length:
            current_chunk += sentence + " "
        # If it exceeds, push the current_chunk and start a new one
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence + " "

    # Add the last chunk if it exists
    if current_chunk:
        chunks.append(current_chunk.strip())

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
