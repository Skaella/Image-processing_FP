import torch
import numpy as np
from denoise_model import SimpleDenoiser

device = "cpu"

model = SimpleDenoiser().to(device)
model.load_state_dict(torch.load("models/epoch_049.pth", map_location=device))
model.eval()

def cnn_denoise(img):
    x = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float()/255.

    with torch.no_grad():
        out = model(x).clamp(0,1)

    out = (out[0].permute(1,2,0).numpy() * 255).astype("uint8")
    return out
