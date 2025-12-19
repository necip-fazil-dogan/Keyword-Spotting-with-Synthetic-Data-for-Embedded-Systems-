import os
import librosa
import soundfile as sf
import numpy as np
from audiomentations import Compose, AddGaussianNoise, TimeStretch, PitchShift, Shift,AddBackgroundNoise
from glob import glob


INPUT_FOLDERS = ["dataset_synthetic", "amazon_synthetic","microsoft_synthetic","coqui_vctk_dataset"] 
OUTPUT_FOLDER = "augmented_data"

TARGET_SR = 16000 
TARGET_LEN = 16000 
AUGMENT_FACTOR = 15 


augmenter = Compose([
    Shift(min_shift=-0.2,max_shift=0.2, p=0.9),
    TimeStretch(min_rate=0.8, max_rate=1.25, p=0.6),
    PitchShift(min_semitones=-4, max_semitones=4, p=0.6),
    AddBackgroundNoise(sounds_path="noises_synthetic", min_snr_db=5, max_snr_db=25, p=0.8)
])

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def pad_or_trim(audio, target_len):
    if len(audio) >= target_len:
        return audio[:target_len] 
    else:
        padding_len = target_len - len(audio)
        return np.pad(audio, (0, padding_len), 'constant')

def process_files():
    print("Data Augmentation and Preprocessing")
    
    files = []
    for folder in INPUT_FOLDERS:
        files.extend(glob(os.path.join(folder, "**", "*.wav"), recursive=True))
        files.extend(glob(os.path.join(folder, "**", "*.mp3"), recursive=True))


    for file_path in files:

        path_parts = file_path.split(os.sep)
        label = path_parts[-2]
        filename = path_parts[-1]
        name_without_ext = os.path.splitext(filename)[0]

        save_dir = os.path.join(OUTPUT_FOLDER, label)
        ensure_dir(save_dir)

        try:
            audio, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
            audio, _ = librosa.effects.trim(audio, top_db=20)
            audio_fixed = pad_or_trim(audio, TARGET_LEN)

            clean_name = f"{name_without_ext}_clean.wav"
            sf.write(os.path.join(save_dir, clean_name), audio_fixed, TARGET_SR)

            current_factor = AUGMENT_FACTOR
            if label == "unknown":
                current_factor = 1

            for i in range(current_factor):
                augmented_audio = augmenter(samples=audio_fixed, sample_rate=TARGET_SR)
                
                aug_name = f"{name_without_ext}_aug_{i}.wav"
                sf.write(os.path.join(save_dir, aug_name), augmented_audio, TARGET_SR)

        except Exception as e:
            print(f"({file_path}): {e}")
            continue


    print(f"\nAugmented files are saved in {OUTPUT_FOLDER}")

if __name__ == "__main__":
    process_files()