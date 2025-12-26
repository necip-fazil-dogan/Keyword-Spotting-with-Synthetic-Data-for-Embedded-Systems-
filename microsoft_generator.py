import requests
import json
import os
import time
import random

# --- general settings ---
SUBSCRIPTION_KEY = "A9PSY8NyZNQzxZ3Cqwmbrci2nJI4rcOXvWaFVicGPbuoqNVjCx6xJQQJ99BLAC5RqLJXJ3w3AAAYACOGIIRM"
REGION = "westeurope"

MAIN_OUTPUT_FOLDER = "microsoft_synthetic"
INPUT_FILE_NAME = "hard_negatives.txt"

# 1. main words
COMMAND_LABELS = ["backward", "forward", "left", "right", "stop"]

# 2. languages
TARGET_LANGUAGES = [
    "en-US", "en-GB", "en-AU", "en-CA", "en-HK",
    "en-IE", "en-IN", "en-KE", "en-NG", "en-NZ",
    "en-PH", "en-SG", "en-TZ", "en-ZA", "en-GH"
]


# --- function part ---

def setup_folders():
    # creat the main folder
    if not os.path.exists(MAIN_OUTPUT_FOLDER):
        os.makedirs(MAIN_OUTPUT_FOLDER)

    # create folders for main words
    for cmd in COMMAND_LABELS:
        path = os.path.join(MAIN_OUTPUT_FOLDER, cmd)
        if not os.path.exists(path):
            os.makedirs(path)

    # create unknown folder
    unknown_path = os.path.join(MAIN_OUTPUT_FOLDER, "unknown")
    if not os.path.exists(unknown_path):
        os.makedirs(unknown_path)


def get_target_voices():
    url = f"https://{REGION}.tts.speech.microsoft.com/cognitiveservices/voices/list"
    headers = {"Ocp-Apim-Subscription-Key": SUBSCRIPTION_KEY}
    try:
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            all_voices = response.json()
            target_voices = [v for v in all_voices if v['Locale'] in TARGET_LANGUAGES]
            return target_voices
        else:
            print(f"cant take the voice list. error code: {response.status_code}")
            return []
    except Exception as e:
        print(f"error while taking the voice list: {e}")
        return []


def load_and_sample_unknowns(filepath):
    """takes 1/3 of the word randomly"""
    if not os.path.exists(filepath):
        print(f"error: couldnt find the '{filepath}'!")
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    total_count = len(lines)
    if total_count == 0:
        return []

    # 1/3
    sample_size = total_count // 3
    if sample_size == 0 and total_count > 0:
        sample_size = 1

    selected_words = random.sample(lines, sample_size)
    print(f" {total_count} words have been readed from hard negatives, {len(selected_words)} of them are selected")
    return selected_words


def synthesize_and_save(voice, text, folder_name):
    # name files
    clean_text = text.replace(" ", "_").replace(".", "").lower()
    filename = f"{voice['ShortName']}_{clean_text}.wav"
    save_path = os.path.join(MAIN_OUTPUT_FOLDER, folder_name, filename)

    if os.path.exists(save_path):
        return

    tts_url = f"https://{REGION}.tts.speech.microsoft.com/cognitiveservices/v1"
    headers = {
        "Ocp-Apim-Subscription-Key": SUBSCRIPTION_KEY,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm",
        "User-Agent": "DatasetBuilder"
    }

    ssml = f"""
    <speak version='1.0' xml:lang='{voice['Locale']}'>
        <voice name='{voice['ShortName']}'>
            {text}
        </voice>
    </speak>
    """

    try:
        response = requests.post(tts_url, headers=headers, data=ssml.encode('utf-8'))

        if response.status_code == 200:
            with open(save_path, "wb") as f:
                f.write(response.content)
            print(f"OK -> {folder_name} / {filename}")

        elif response.status_code == 429:
            print("!!! QUOTA EXCEEDED (429). Waiting 10 seconds...")
            time.sleep(10)
            synthesize_and_save(voice, text, folder_name)
        else:
            print(f"ERROR ({response.status_code}): {voice['ShortName']} - {text}")

    except Exception as e:
        print(f"connection error: {e}")


# --- main function ---

if __name__ == "__main__":
    setup_folders()

    print(f" READING '{INPUT_FILE_NAME}' ")
    unknown_words_subset = load_and_sample_unknowns(INPUT_FILE_NAME) + load_and_sample_unknowns("pop_100.txt")

    print("\n1. Audio list is being retrieved...")
    voices = get_target_voices()
    print(f"There are a total of {len(voices)} speakers.\n")

    if not voices:
        exit()

    print("--- STARTING THE MAIN ---")
    for cmd in COMMAND_LABELS:
        print(f"\nFolder: {cmd}")
        for voice in voices:
            synthesize_and_save(voice, cmd, cmd)
            time.sleep(0.05)

    # UNKNOWN WORDS
    if unknown_words_subset:
        print("\n--- unknown words are coming ---")
        current_op = 0
        for word in unknown_words_subset:
            for voice in voices:
                synthesize_and_save(voice, word, "unknown")
                current_op += 1
                if current_op % 10 == 0:
                    time.sleep(0.5)

    print("\n\nALL PROCESS IS DONE!!!")