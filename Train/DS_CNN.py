import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
import random
import numpy as np
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split, Subset

class DSConv(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,stride,padding):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels=in_channels,out_channels=in_channels,kernel_size=kernel_size,
                                   stride=stride,padding=padding,groups=in_channels,bias=False)

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU()

        self.pointwise = nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=1,
                                   stride=1,padding=0,bias=False)
        
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU()

    def forward(self,x):
        out = self.depthwise(x)
        out = self.relu1(self.bn1(out))

        out = self.pointwise(out)
        out = self.relu2(self.bn2(out))
        return out
    
class DS_CNN(nn.Module):
    def __init__(self,num_classes):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(1,64,3,2,1,bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.blocks = nn.Sequential(
            DSConv(64,64,3,1,1),
            DSConv(64,128,3,2,1),
            DSConv(128,128,3,1,1),
            DSConv(128,256,3,2,1)
        )

        self.globalPool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(256,num_classes)

    def forward(self,x):
        out = self.conv1(x)
        out = self.blocks(out)
        
        out = self.globalPool(out)
        out = out.view(out.size(0),-1)

        out = self.fc(self.dropout(out))
        return out

if __name__ == "__main__":
    model = DS_CNN(7)
    print(model)