import cv2
import numpy as np

import pandas as pd

def add_label(img, text):
    """
    Draw a black bar + white text at the bottom of an image.
    """
    h, w = img.shape[:2]
    bar_height = 30

    # Add black bar
    img_with_bar = img.copy()
    cv2.rectangle(img_with_bar, (0, h - bar_height), (w, h), (0, 0, 0), -1)

    # Put label text
    cv2.putText(
        img_with_bar,
        text,
        (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return img_with_bar



image_name = "river07.tif"
jpeg_quality = 50

# ROW 1 — DENOISERS

methods = [
    ("noisy", "Noisy"),
    ("gaussian", "Gaussian"),
    ("median", "Median"),
    ("bilateral", "Bilateral"),
    ("cnn", "CNN"),
]

row1_imgs = []

for key, label in methods:
    if key == "noisy":
        path = f"results/images/{image_name}_noisy.png"
    else:
        path = f"results/images/{image_name}_{key}_JPEG{jpeg_quality}.png"

    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)

    img = cv2.resize(img, (256, 256))
    img = add_label(img, label)
    row1_imgs.append(img)

row1 = np.hstack(row1_imgs)
cv2.imwrite("slide16_row1_denoisers_labeled.png", row1)
print("Saved slide16_row1_denoisers_labeled.png")



# ROW 2 — CODECS

denoiser = "cnn"
codec_info = [
    (f"{image_name}_{denoiser}_JPEG{jpeg_quality}.png", f"JPEG{jpeg_quality}"),
    (f"{image_name}_{denoiser}_AI3.png", "AI3"),
    (f"{image_name}_{denoiser}_AI6.png", "AI6"),
]

row2_imgs = []
for fname, label in codec_info:
    path = f"results/images/{fname}"
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)

    img = cv2.resize(img, (256, 256))
    img = add_label(img, label)
    row2_imgs.append(img)

row2 = np.hstack(row2_imgs)
cv2.imwrite("slide16_row2_codecs_labeled.png", row2)
print("Saved slide16_row2_codecs_labeled.png")


# COMBINED 2-ROW GRID

max_width = max(row1.shape[1], row2.shape[1])
row1_resized = cv2.resize(row1, (max_width, row1.shape[0]))
row2_resized = cv2.resize(row2, (max_width, row2.shape[0]))

final = np.vstack([row1_resized, row2_resized])
cv2.imwrite("slide16_final_labeled.png", final)

print("Saved slide16_final_labeled.png")


df = pd.read_csv("results/csv/results.csv")

# Example: average PSNR for each denoiser
print(df.groupby("denoise")["PSNR"].mean())

# Example: average PSNR for each codec
print(df.groupby("codec")["PSNR"].mean())

# Example: best-performing method for buildings06
print(df[df["image"] == "buildings06.tif"].sort_values("PSNR", ascending=False).head())