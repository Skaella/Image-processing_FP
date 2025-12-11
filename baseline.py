import cv2
import numpy as np
import math

#add noise first
def add_gaussian_noise(img, sigma=25):
    img_f = img.astype(np.float32) / 255.0
    noise = np.random.normal(0, sigma/255.0, img_f.shape).astype(np.float32)
    noisy = np.clip(img_f + noise, 0, 1)
    return (noisy * 255).astype(np.uint8)

#use classical denoising
#median filter
def denoise_median(img):
    return cv2.medianBlur(img, 5)


#gaussian filter
def denoise_gaussian(img):
    return cv2.GaussianBlur(img, (5,5), sigmaX=1.0)

#bilateral filter 
def denoise_bilateral(img):
    return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)




