import os
import numpy as np
import soundfile as sf

OUTPUT_FOLDER = "augmented_data/silence"
SAMPLE_RATE = 16000
DURATION = 1.0 
NUM_SAMPLES = 200 

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def generate_silence():
    ensure_dir(OUTPUT_FOLDER)
    
    total_len = int(SAMPLE_RATE * DURATION)
    
    for i in range(NUM_SAMPLES):
        if i < (NUM_SAMPLES * 0.2):
            audio = np.zeros(total_len)
            filename = f"digital_silence_{i}.wav"
            
        else:
            noise_level = np.random.uniform(0.0001, 0.002)
            audio = np.random.normal(0, noise_level, total_len)
            filename = f"ambient_silence_{i}.wav"
        
        save_path = os.path.join(OUTPUT_FOLDER, filename)
        sf.write(save_path, audio, SAMPLE_RATE)
        

if __name__ == "__main__":
    generate_silence()