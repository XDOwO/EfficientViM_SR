import torch
import numpy as np
from PIL import Image

def get_psnr(img1_path, img2_path):
    img1 = np.array(Image.open(img1_path).convert('RGB'))
    img2 = np.array(Image.open(img2_path).convert('RGB'))
    
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0: return 100
    return 20 * np.log10(255.0 / np.sqrt(mse))

psnr_value = get_psnr('0004.png', 'test_sr.png')
print(f"這張圖的 PSNR 分數是: {psnr_value:.2f} dB")