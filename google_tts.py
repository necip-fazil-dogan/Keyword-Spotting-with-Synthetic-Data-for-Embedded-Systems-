import os
from google.cloud import texttospeech

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "credentials.json"
OUTPUT_FOLDER = "google_synthetic"

KEYWORDS = ["left", "right", "backward", "forward", "stop"]

def get_unknowns():
    res = []
    with open("hard_negatives.txt","r") as file:
        res = file.readlines()
    for i in range(len(res)):
        res[i] = res[i].replace("\n","")
    return res

UNKNOWNS = get_unknowns()

VOICE_NAMES = [
    "en-US-Wavenet-A",
    "en-US-Wavenet-B",
    "en-US-Wavenet-C",
    "en-US-Wavenet-D",
    "en-US-Wavenet-E",
    "en-US-Wavenet-F",
    "en-US-Wavenet-G",
    "en-US-Wavenet-H",
    "en-US-Wavenet-I",
    "en-US-Wavenet-J",

    "en-US-Standard-A",
    "en-US-Standard-B",
    "en-US-Standard-C",
    "en-US-Standard-D",
    "en-US-Standard-E",

    "en-US-Neural2-A",
    "en-US-Neural2-C",
    "en-US-Neural2-D",
    "en-US-Neural2-F",
]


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
        language_code="en-US",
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

    count = 0
    for word in UNKNOWNS:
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