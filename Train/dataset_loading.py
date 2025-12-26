import os
import glob
import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
import numpy as np

class DatasetManager(Dataset):
    def __init__(self,data_path,subset="train"):
        super().__init__()
        self.data_path = data_path
        self.subset = subset

        self.classes = sorted([d for d in os.listdir(self.data_path) if os.path.isdir(os.path.join(self.data_path,d))])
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
        
        try:
            audio_np, sr = sf.read(audio_path)
        except Exception as e:
            return torch.zeros(1, 40, 101), label
        
        waveform = torch.from_numpy(audio_np).float()
        if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
        else:
                waveform = waveform.t()
                waveform = torch.mean(waveform, dim=0, keepdim=True)
        if sr != 16000:
                resampler = torchaudio.transforms.Resample(sr, 16000)
                waveform = resampler(waveform)
        target_len = 16000
        if waveform.size(1) > target_len:
            waveform = waveform[:, :target_len]
        elif waveform.size(1) < target_len:
            padding = target_len - waveform.size(1)
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        mel_spec = self.mel_spectrogram(waveform)
        mel_spec_db = self.amplitude_to_db(mel_spec)
        mel_spec_db = (mel_spec_db + 80.0) / 80.0

        return mel_spec_db, label
    
def get_dataloaders(train_path,val_path,batch_size=32,val_ratio=0.2):
    train_dataset = DatasetManager(train_path)
    val_dataset = DatasetManager(val_path)

    val_dataset.class_with_idx = train_dataset.class_with_idx

    train_labels = [f[1] for f in train_dataset.audio_files]
    class_counts = np.bincount(train_labels)

    class_weights = 1. / class_counts
    
    sample_weights = [class_weights[label] for label in train_labels]
    sample_weights = torch.DoubleTensor(sample_weights)

    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    
    train_loader = DataLoader(train_dataset,batch_size=batch_size,sampler=sampler,num_workers=0)
    val_loader = DataLoader(val_dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    
    return train_loader,val_loader

def get_test_dataloaders(data_path,batch_size=32):
    full_dataset = DatasetManager(data_path,subset="test")
    test_loader = DataLoader(full_dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    return test_loader