import cv2
import os
import matplotlib.pyplot as plt
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
RES_DIR = "results"


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img

def save_image(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)




def compute_metrics(ref, out):
    psnr = peak_signal_noise_ratio(ref, out, data_range=255)
    ssim = structural_similarity(ref, out, channel_axis=2, data_range=255)
    return psnr, ssim

