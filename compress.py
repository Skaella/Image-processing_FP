import cv2
import torch
import numpy as np
from compressai.zoo import bmshj2018_factorized

device = "cuda" if torch.cuda.is_available() else "cpu"


print("Loading CompressAI models...")
COMPRESSAI_MODELS = {}

for q in range(1, 9):
    COMPRESSAI_MODELS[q] = bmshj2018_factorized(quality=q, pretrained=True).eval().to(device)

print("✔ CompressAI models loaded.")

# JPEG COMPRESSION

def jpeg_compress(img, quality):
    """
    Compress + decompress using JPEG.
    Returns reconstructed image + bits-per-pixel.
    """
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
    ok, buff = cv2.imencode(".jpg", img, encode_param)

    decoded = cv2.imdecode(buff, cv2.IMREAD_COLOR)

    h, w = img.shape[:2]
    bpp = (len(buff) * 8) / (h * w)

    return decoded, bpp

# COMPRESSAI COMPRESSION (supports quality 1–8)
def compressai_compress(img, quality=3):
    """
    Compress + decompress with CompressAI using the selected quality (1–8).
    Returns reconstructed image + bits-per-pixel.
    """
    assert 1 <= quality <= 8, f"CompressAI quality must be 1–8, got {quality}"

    model = COMPRESSAI_MODELS[quality]

    H, W = img.shape[:2]

    # Prepare tensor (1, C, H, W)
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.
    x = x.to(device)

    with torch.no_grad():
        out = model(x)

    # Reconstructed image
    rec = (
        out["x_hat"]
        .clamp(0, 1)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()[0]
    )
    rec = (rec * 255).astype(np.uint8)

    # Crop to original size
    rec = rec[:H, :W, :]

    # BPP computation 

    num_pixels = H * W
    bpp = 0.0

    log2 = torch.log(torch.tensor([2.0], device=device))

    for likelihood in out["likelihoods"].values():
        # sum(log(p_i)) / -log(2)
        bpp += (torch.log(likelihood).sum() / (-log2)) / num_pixels

    return rec, float(bpp)
