import os
from google.cloud import texttospeech
import random

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "credentials.json"
OUTPUT_FOLDER = "google_synthetic"

KEYWORDS = ["left", "right", "backward", "forward", "stop"]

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

UNKNOWNS = get_unknown_words("hard_negatives.txt") + get_unknown_words("pop_100.txt")

def get_google_voices(client):
    voices = client.list_voices()
    english_voices = []
    for voice in voices.voices:
        for language_code in voice.language_codes:
            if "en-" in language_code:
                if 'Wavenet' in voice.name:
                    english_voices.append(voice.name)
                    break
    return list(set(english_voices))

VARIATIONS = [
    {"pitch": 0.0, "rate": 1.0},   
    {"pitch": 2.0, "rate": 1.1},   
    {"pitch": -2.0, "rate": 0.9},  
    {"pitch": 0.0, "rate": 0.85}, 
    {"pitch": 0.0, "rate": 0.90},
    {"pitch": 0.0, "rate": 1.10}, 
    {"pitch": 0.0, "rate": 1.20},
    {"pitch": 0.0, "rate": 1.25},
    {"pitch": -1.5, "rate": 1.0}, 
    {"pitch": -3.0, "rate": 1.0}, 
    {"pitch": -4.5, "rate": 1.0}, 
    {"pitch": 1.5, "rate": 1.0}, 
    {"pitch": 3.0, "rate": 1.0},  
    {"pitch": 5.0, "rate": 1.0},
    {"pitch": -2.0, "rate": 0.9},  
    {"pitch": -2.0, "rate": 1.1},  
    {"pitch": 2.0, "rate": 0.9},   
    {"pitch": 2.0, "rate": 1.15},  
    {"pitch": 4.0, "rate": 1.2},   
    {"pitch": -3.5, "rate": 0.85},
    {"pitch": 0.5, "rate": 1.02},
    {"pitch": -0.5, "rate": 0.98},
]

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def synthesize_text(client, text, output_filename, name, pitch, rate):
    input_text = texttospeech.SynthesisInput(text=text)

    voice = texttospeech.VoiceSelectionParams(
        language_code="-".join(name.split("-")[:2]),
        name=name
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16, 
        sample_rate_hertz=16000,                            
        pitch=pitch,
        speaking_rate=rate
    )

    try:
        response = client.synthesize_speech(
            input=input_text, voice=voice, audio_config=audio_config
        )

        with open(output_filename, "wb") as out:
            out.write(response.audio_content)
        return True
    except Exception as e:
        print(f"Exception ({text}): {e}")
        return False

def main():
    try:
        client = texttospeech.TextToSpeechClient()
    except Exception as e:
        print(f"Authorization Exception:{e}")
        return
    
    VOICE_NAMES = get_google_voices(client)

    for word in KEYWORDS:
        print(f"Processing: {word}...")
        save_path = os.path.join(OUTPUT_FOLDER, word)
        ensure_dir(save_path)
        
        count = 0
        for voice in VOICE_NAMES:
            for var in VARIATIONS:
                filename = f"{save_path}/{word}_{voice}_{count}.wav"

                if os.path.exists(filename) and os.path.getsize(filename) > 0:
                    count += 1
                    continue

                if synthesize_text(client, word, filename, voice, var['pitch'], var['rate']):
                    count += 1

    print(f"Processing: Unknown Class...")
    save_path = os.path.join(OUTPUT_FOLDER, "unknown")
    ensure_dir(save_path)

    
    for word in UNKNOWNS:
        count = 0
        for voice in VOICE_NAMES[::3]:
            filename = f"{save_path}/{word}_{voice}_{count}.wav"

            if os.path.exists(filename) and os.path.getsize(filename) > 0:
                    count += 1
                    continue
            
            if synthesize_text(client, word, filename, voice, 0.0, 1.0):
                count += 1

    print(f"\n Sounds are saved in {OUTPUT_FOLDER}")

if __name__ == "__main__":
    main()