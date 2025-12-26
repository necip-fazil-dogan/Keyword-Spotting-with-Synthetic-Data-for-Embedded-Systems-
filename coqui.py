import os
import torch
import time
import random
from TTS.api import TTS

# setup device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# paths
output_folder = "coqui_vctk_dataset"
negatives_file = "hard_negatives.txt"
pop_words = "pop_100.txt"

# target keywords
commands = ["backward", "forward", "left", "right", "stop"]


def create_dirs():
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for cmd in commands:
        path = os.path.join(output_folder, cmd)
        if not os.path.exists(path):
            os.makedirs(path)

    unknown_path = os.path.join(output_folder, "unknown")
    if not os.path.exists(unknown_path):
        os.makedirs(unknown_path)


def get_unknown_words(filepath):
    if not os.path.exists(filepath):
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # keep 20% sample rate
    if len(lines) > 0:
        k = max(1, len(lines) // 5)
        return random.sample(lines, k)
    return []


def generate_audio(model, text, speaker_id, label):
    # --- FIX: Temizlik İşlemi ---
    # Speaker isminin sağındaki solundaki boşlukları ve enter karakterlerini siliyoruz
    clean_speaker_id = str(speaker_id).strip().replace("\n", "").replace("\r", "")

    clean_text = text.replace(" ", "_").replace(".", "").lower()

    filename = f"{clean_speaker_id}_{clean_text}.wav"
    save_path = os.path.join(output_folder, label, filename)

    if os.path.exists(save_path):
        return

    try:
        model.tts_to_file(
            text=text,
            file_path=save_path,
            speaker=speaker_id  # Model orijinal ID'yi ister, temizlenmemiş halini veriyoruz
        )
        print(f"Generated: {filename}")

    except Exception as e:
        print(f"Error generating {text}: {e}")


if __name__ == "__main__":
    create_dirs()

    # load VITS model
    model_name = "tts_models/en/vctk/vits"
    print(f"Loading model: {model_name}...")
    tts = TTS(model_name).to(device)

    # get all available speakers
    all_speakers = tts.speakers
    print(f"Found {len(all_speakers)} speakers.")

    # use ALL speakers
    selected_speakers = all_speakers
    print(f"Using all {len(selected_speakers)} speakers.")

    # load negative words
    unknown_words = get_unknown_words(negatives_file) + get_unknown_words(pop_words)

    # start generation loop
    for speaker in selected_speakers:
        # Speaker ismini burada da temizleyip ekrana basalım ki düzgün görünsün
        clean_name = str(speaker).strip()
        print(f"Processing speaker: {clean_name}")

        # generate commands
        for cmd in commands:
            generate_audio(tts, cmd, speaker, cmd)

        # generate unknown words
        for word in unknown_words:
            generate_audio(tts, word, speaker, "unknown")

    print("Done.")