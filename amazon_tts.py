import boto3
import os
import time
import random

AWS_ACCESS_KEY_ID = "" 
AWS_SECRET_ACCESS_KEY = ""
REGION_NAME = "us-east-1"

with open("polly-tts_accessKeys.csv","r") as key_file:
    AWS_ACCESS_KEY_ID,AWS_SECRET_ACCESS_KEY = key_file.read().split("\n")[1].split(",")


OUTPUT_FOLDER = "amazon_synthetic"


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

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def get_all_english_voices(client):
    voices = []
    try:
        response = client.describe_voices()
        for voice in response['Voices']:
            if 'en-' in voice['LanguageCode']: 
                engines = voice.get('SupportedEngines', [])
                engine_pref = 'neural' if 'neural' in engines else 'standard'
                
                voices.append({
                    'id': voice['Id'],
                    'language': voice['LanguageCode'],
                    'engine': engine_pref
                })
        return voices
    except Exception as e:
        return []

def synthesize_polly_dynamic(client, text, output_filename, voice_id, engine_type):
    try:
        response = client.synthesize_speech(
            Text=text,
            OutputFormat='mp3',
            VoiceId=voice_id,
            Engine=engine_type
        )

        if "AudioStream" in response:
            with open(output_filename, 'wb') as file:
                file.write(response['AudioStream'].read())
            return True
    except Exception as e:
        if "Engine" in str(e) or "not supported" in str(e):
            try:
                response = client.synthesize_speech(
                    Text=text, OutputFormat='mp3', VoiceId=voice_id, Engine='standard'
                )
                with open(output_filename, 'wb') as file:
                    file.write(response['AudioStream'].read())
                return True
            except:
                return False
        return False

def main():
    polly_client = boto3.client(
        'polly',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=REGION_NAME
    )

    ALL_VOICES = get_all_english_voices(polly_client)

    for word in KEYWORDS:
        print(f"\nProcessing: {word}...")
        save_path = os.path.join(OUTPUT_FOLDER, word)
        ensure_dir(save_path)
        
        for voice_obj in ALL_VOICES:
            voice_id = voice_obj['id']
            engine = voice_obj['engine']
            lang = voice_obj['language']
            
            filename = f"{save_path}/{word}_aws_{lang}_{voice_id}.mp3"

            if os.path.exists(filename) and os.path.getsize(filename) > 0:
                continue

            if synthesize_polly_dynamic(polly_client, word, filename, voice_id, engine):
                time.sleep(0.1)

    print(f"\nProcessing: Unknown Class...")
    save_path = os.path.join(OUTPUT_FOLDER, "unknown")
    ensure_dir(save_path)
    
    for word in UNKNOWNS:
        for voice_obj in ALL_VOICES[::7]:
            voice_id = voice_obj['id']
            engine = voice_obj['engine']
            lang = voice_obj['language']

            filename = f"{save_path}/{word}_aws_{lang}_{voice_id}.mp3"
            
            if os.path.exists(filename) and os.path.getsize(filename) > 0:
                continue

            if synthesize_polly_dynamic(polly_client, word, filename, voice_id, engine):
                pass 

    print(f"\n Sounds are saved in {OUTPUT_FOLDER}")

if __name__ == "__main__":
    main()