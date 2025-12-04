import numpy as np
import soundfile as sf
import os
import scipy.signal as signal

OUTPUT_FOLDER = "noises_synthetic"
SR = 16000
DURATION = 1.0 
NUM_SAMPLES_PER_TYPE = 50 

def ensure_dir(d):
    if not os.path.exists(d): os.makedirs(d)

def save_wav(name, data, sr):
    data = data / np.max(np.abs(data)) * 0.5 
    sf.write(name, data, sr)

def generate_white_noise(length):
    return np.random.normal(0, 1, length)


def generate_pink_noise(length):
    white = np.random.normal(0, 1, length)
    b, a = signal.butter(1, 0.2) 
    pink = signal.lfilter(b, a, white)
    return pink

def generate_brown_noise(length):
    white = np.random.normal(0, 1, length)
    brown = np.cumsum(white) 
    return brown

def generate_drone_noise(length, sr, freq=50):
    t = np.linspace(0, length/sr, length)
    hum = 0.5 * np.sin(2 * np.pi * freq * t) + \
          0.2 * np.sin(2 * np.pi * (freq*2) * t) + \
          0.1 * np.sin(2 * np.pi * (freq*3) * t)
    return hum

def main():
    ensure_dir(OUTPUT_FOLDER)
    num_samples = int(SR * DURATION)
    

    for i in range(NUM_SAMPLES_PER_TYPE):

        save_wav(f"{OUTPUT_FOLDER}/white_{i}.wav", generate_white_noise(num_samples), SR)
        
        save_wav(f"{OUTPUT_FOLDER}/pink_{i}.wav", generate_pink_noise(num_samples), SR)
        
        save_wav(f"{OUTPUT_FOLDER}/brown_{i}.wav", generate_brown_noise(num_samples), SR)
        
        rand_freq = np.random.randint(40, 100)
        save_wav(f"{OUTPUT_FOLDER}/hum_{i}.wav", generate_drone_noise(num_samples, SR, rand_freq), SR)


if __name__ == "__main__":
    main()