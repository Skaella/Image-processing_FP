import os
import glob
import csv
import random
import pandas as pd
import matplotlib.pyplot as plt

from baseline import add_gaussian_noise, denoise_gaussian, denoise_median, denoise_bilateral
from compress import jpeg_compress, compressai_compress
from utils import load_image, save_image, compute_metrics
from cnn_denoise import cnn_denoise


DATA_DIR = "denoise_dataset"
RES_DIR = "results"

JPEG_QUALITIES = [10, 30, 50, 70, 90]
AI_QUALITIES = [1, 2, 3, 4, 5, 6, 7, 8]

NUM_IMAGES = 20

os.makedirs(os.path.join(RES_DIR, "csv"), exist_ok=True)
os.makedirs(os.path.join(RES_DIR, "images"), exist_ok=True)
os.makedirs(os.path.join(RES_DIR, "plots"), exist_ok=True)


# RD CURVE PLOTTING 

def plot_rd_curves(table, codec):
    df = pd.DataFrame(table)

    if codec == "JPEG":
        qualities = JPEG_QUALITIES
    else:
        qualities = AI_QUALITIES

    plt.figure(figsize=(8, 6))
    methods = sorted(df["denoise"].unique())

    for method in methods:
        xs = []
        ys = []

        for q in qualities:
            subset = df[
                (df["codec"] == codec) &
                (df["denoise"] == method) &
                (df["quality"] == q)
            ]

            if len(subset) == 0:
                continue

            xs.append(subset["bpp"].mean())
            ys.append(subset["psnr"].mean())

        if len(xs) > 0:
            plt.plot(xs, ys, marker="o", label=method)

    plt.xlabel("Bits per pixel (bpp)")
    plt.ylabel("PSNR (dB)")
    plt.title(f"Rate–Distortion Curve: {codec}")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{RES_DIR}/plots/RD_{codec}.png", dpi=300)
    plt.close()


# MAIN EXPERIMENT

def main():
    results = []
    table_display = []


    all_images = glob.glob(os.path.join(DATA_DIR, "**", "*"), recursive=True)
    all_images = [
        f for f in all_images
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    ]

    if len(all_images) == 0:
        print("No images found in denoise_dataset/")
        return

    random.seed(0)
    images = random.sample(all_images, min(NUM_IMAGES, len(all_images)))

    print(f"\nUsing {len(images)} random images:")
    for img in images:
        print("  -", os.path.basename(img))

 
    for path in images:
        img_name = os.path.basename(path)
        print(f"\n🔧 Processing {img_name} ...")

        clean = load_image(path)
        noisy = add_gaussian_noise(clean, sigma=25)

        save_image(f"{RES_DIR}/images/{img_name}_noisy.png", noisy)

        denoised_versions = {
            "none": noisy,
            "gaussian": denoise_gaussian(noisy),
            "median": denoise_median(noisy),
            "bilateral": denoise_bilateral(noisy),
            "cnn": cnn_denoise(noisy),
        }

        
        # For each denoiser, run JPEG + CompressAI
      
        for dname, dimg in denoised_versions.items():

        
            # JPEG COMPRESSION
          
            for q in JPEG_QUALITIES:
                rec, bpp = jpeg_compress(dimg, q)
                psnr, ssim = compute_metrics(clean, rec)

                table_display.append({
                    "image": img_name,
                    "denoise": dname,
                    "codec": "JPEG",
                    "quality": q,
                    "bpp": bpp,
                    "psnr": psnr,
                    "ssim": ssim
                })

                results.append([img_name, dname, "JPEG", q, bpp, psnr, ssim])
                save_image(f"{RES_DIR}/images/{img_name}_{dname}_JPEG{q}.png", rec)

           
            # COMPRESSAI (8 qualities)
          
            for aq in AI_QUALITIES:
                rec_ai, bpp_ai = compressai_compress(dimg, quality=aq)
                psnr_ai, ssim_ai = compute_metrics(clean, rec_ai)

                table_display.append({
                    "image": img_name,
                    "denoise": dname,
                    "codec": "CompressAI",
                    "quality": aq,
                    "bpp": bpp_ai,
                    "psnr": psnr_ai,
                    "ssim": ssim_ai
                })

                results.append([img_name, dname, "CompressAI", aq, bpp_ai, psnr_ai, ssim_ai])
                save_image(f"{RES_DIR}/images/{img_name}_{dname}_AI{aq}.png", rec_ai)

    # SAVE CSV
   
    with open(f"{RES_DIR}/csv/results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image","denoise","codec","quality","bpp","PSNR","SSIM"])
        writer.writerows(results)

    print("\nCSV saved → results/csv/results.csv")


    # RD CURVES
   
    plot_rd_curves(table_display, "JPEG")
    plot_rd_curves(table_display, "CompressAI")

    print("\nRD curves saved → results/plots/")
    print("\nDONE.")


if __name__ == "__main__":
    main()
