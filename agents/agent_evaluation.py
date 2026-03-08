import os
import sys
import json
import numpy as np
from PIL import Image
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

def evaluer_qualite(image_originale_path, image_compressee_path):
    if not os.path.exists(image_originale_path):
        raise FileNotFoundError(f"Image originale introuvable : {image_originale_path}")

    if not os.path.exists(image_compressee_path):
        raise FileNotFoundError(f"Image compressée introuvable : {image_compressee_path}")

    img_orig = Image.open(image_originale_path).convert("RGB")
    img_comp = Image.open(image_compressee_path).convert("RGB")

    if img_orig.size != img_comp.size:
        img_comp = img_comp.resize(img_orig.size)

    arr_orig = np.array(img_orig)
    arr_comp = np.array(img_comp)

    mse = mean_squared_error(arr_orig, arr_comp)
    psnr = peak_signal_noise_ratio(arr_orig, arr_comp, data_range=255)
    ssim = structural_similarity(arr_orig, arr_comp, channel_axis=2, data_range=255)

    taille_originale = os.path.getsize(image_originale_path)
    taille_compressee = os.path.getsize(image_compressee_path)
    compression_rate = ((taille_originale - taille_compressee) / taille_originale) * 100 if taille_originale > 0 else 0

    resultat = {
        "original_image": image_originale_path,
        "compressed_image": image_compressee_path,
        "mse": round(float(mse), 4),
        "psnr": round(float(psnr), 4),
        "ssim": round(float(ssim), 4),
        "compression_rate": round(float(compression_rate), 2)
    }

    return resultat


if __name__ == "__main__":
    try:
        if len(sys.argv) < 3:
            raise ValueError("Usage: python agent_evaluation.py <original_image> <compressed_image>")

        image_originale = sys.argv[1]
        image_compressee = sys.argv[2]

        resultat = evaluer_qualite(image_originale, image_compressee)
        print(json.dumps(resultat, ensure_ascii=False))

    except Exception as e:
        print(json.dumps({
            "evaluation_status": "error",
            "error": str(e)
        }, ensure_ascii=False))