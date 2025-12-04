import os
import torch
import torchaudio
from torch.utils.data import Dataset
import glob

class DatasetManager(Dataset):
    def __init__(self,data_path,subset="train"):
        super().__init__()
        self.data_path = data_path
        self.subset = subset

        self.classes = [d for d in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path,d))]
        self.class_with_idx = {cls:i for i,cls in enumerate(self.classes)}

        self.audio_files = []
        for cls in self.classes:
            cls_folder = os.path.join(self.data_path,cls)
            files = glob.glob(os.path.join(cls_folder,"*.wav"))
            for f in files:
                self.audio_files.append((f,self.class_with_idx[cls]))
        
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=400,        
            hop_length=160,   
            n_mels=40         
        )

        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx):
        audio_path, label = self.audio_files[idx]

        waveform,sample_rate = torchaudio.load(audio_path)

        mel_spec = self.mel_spectrogram(waveform)
        mel_spec_db = self.amplitude_to_db(mel_spec)

        return mel_spec_db, label