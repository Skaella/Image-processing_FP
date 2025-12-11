import os
import cv2
import torch
from torch.utils.data import Dataset

class SatelliteDataset(Dataset):
    def __init__(self, folder, size=128):
        self.paths = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".png", ".tif"))
        ]
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size))

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.
        return img
