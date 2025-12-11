import cv2
import os
import random

BASE = "buildings06.tif"

# Folder structure
CLEAN_DIR = "clean_png"      # converted clean PNGs
RES = "results/images"       #  processed images
OUT = "patches_visual"
os.makedirs(OUT, exist_ok=True)

PATCH_SIZE = 256   # patch size for slides

# Mapping of all versions of the image
files = {
    "clean":      f"{CLEAN_DIR}/{BASE.replace('.tif','.png')}",
    "noisy":      f"{RES}/{BASE}_noisy.png",

    "gaussian":   f"{RES}/{BASE}_gaussian_AI3.png",
    "median":     f"{RES}/{BASE}_median_AI3.png",
    "bilateral":  f"{RES}/{BASE}_bilateral_AI3.png",
    "cnn":        f"{RES}/{BASE}_cnn_AI3.png",

    "jpeg10":     f"{RES}/{BASE}_none_JPEG10.png",
    "jpeg90":     f"{RES}/{BASE}_none_JPEG90.png",

    "ai1":        f"{RES}/{BASE}_none_AI1.png",
    "ai8":        f"{RES}/{BASE}_none_AI8.png",
}


clean = cv2.imread(files["clean"])
assert clean is not None, f"Clean image missing: {files['clean']}"

h, w = clean.shape[:2]

# Sample ONE consistent random patch location
y = random.randint(0, h - PATCH_SIZE)
x = random.randint(0, w - PATCH_SIZE)

print(f"Extracting 256×256 patches at (x={x}, y={y})\n")


# Extract same patch location from all variants

for name, path in files.items():
    img = cv2.imread(path)
    if img is None:
        print(f"[MISSING] {path}")
        continue

    patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
    out_path = f"{OUT}/{BASE.replace('.tif','')}_{name}.png"
    cv2.imwrite(out_path, patch)
    print(f"[OK] Saved: {out_path}")

print("\nDONE — visual patches saved in patches_visual/")
