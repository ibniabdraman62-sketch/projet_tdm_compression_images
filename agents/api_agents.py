import os
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image
import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from skimage import filters, feature, color
import uvicorn

app = FastAPI(title="Agents Compression, Extraction & Évaluation")


# =========================
# Requêtes
# =========================

class ExtractionRequest(BaseModel):
    image_path: str


class CompressionRequest(BaseModel):
    image_path: str
    output_dir: str
    recommended_format: str = "JPEG"
    quality: int = 85


class EvaluationRequest(BaseModel):
    image_path: str
    compressed_path: str


# =========================
# Extraction de caractéristiques
# =========================

def extraire_caracteristiques(image_path: str):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    img = Image.open(image_path)
    img_rgb = img.convert("RGB")
    arr = np.array(img_rgb)

    width, height = img.size
    file_size_kb = round(os.path.getsize(image_path) / 1024, 2)
    file_format = img.format
    color_mode = img.mode

    gray = color.rgb2gray(arr)

    entropy_val = float(np.round(filters.rank.entropy(
        (gray * 255).astype(np.uint8),
        np.ones((5, 5), dtype=np.uint8)
    ).mean(), 4))

    edges = feature.canny(gray).sum()

    hist_r, _ = np.histogram(arr[:, :, 0], bins=16, range=(0, 255))
    hist_g, _ = np.histogram(arr[:, :, 1], bins=16, range=(0, 255))
    hist_b, _ = np.histogram(arr[:, :, 2], bins=16, range=(0, 255))

    contrast = float(np.round(gray.std(), 4))
    aspect_ratio = round(width / height, 4) if height != 0 else None

    # heuristique simple de type d'image
    if entropy_val > 4.5 and edges > 5000:
        image_type = "photographie"
    elif contrast < 0.15 and edges < 3000:
        image_type = "document"
    else:
        image_type = "graphique_ou_capture"

    return {
        "image_path": image_path.replace("\\", "/"),
        "width": width,
        "height": height,
        "file_size_kb": file_size_kb,
        "file_format": file_format,
        "color_mode": color_mode,
        "entropy": entropy_val,
        "edges": int(edges),
        "contrast": contrast,
        "aspect_ratio": aspect_ratio,
        "hist_r": hist_r.tolist(),
        "hist_g": hist_g.tolist(),
        "hist_b": hist_b.tolist(),
        "image_type": image_type
    }


# =========================
# Compression
# =========================

def compresser_image(image_path, output_dir, fmt="JPEG", quality=85):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    os.makedirs(output_dir, exist_ok=True)

    img = Image.open(image_path)
    original_size = os.path.getsize(image_path)

    fmt = fmt.upper()
    nom_base = os.path.splitext(os.path.basename(image_path))[0]

    if fmt == "JPEG":
        output_path = os.path.join(output_dir, f"{nom_base}_q{quality}.jpg")
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(output_path, format="JPEG", quality=int(quality), optimize=True)

    elif fmt == "PNG":
        output_path = os.path.join(output_dir, f"{nom_base}.png")
        img.save(output_path, format="PNG", optimize=True)

    elif fmt == "WEBP":
        output_path = os.path.join(output_dir, f"{nom_base}_q{quality}.webp")
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(output_path, format="WEBP", quality=int(quality))

    elif fmt == "TIFF":
        output_path = os.path.join(output_dir, f"{nom_base}.tiff")
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(output_path, format="TIFF", compression="tiff_deflate")

    elif fmt in ["JPEG2000", "JP2"]:
        output_path = os.path.join(output_dir, f"{nom_base}.jp2")
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.save(output_path, format="JPEG2000")

    else:
        raise ValueError("Format non supporté. Utiliser : JPEG, PNG, WEBP, TIFF, JPEG2000")

    output_path = output_path.replace("\\", "/")
    compressed_size = os.path.getsize(output_path)
    compression_rate = ((original_size - compressed_size) / original_size) * 100 if original_size > 0 else 0

    compression_status = "success" if compressed_size <= original_size else "ineffective"

    resultat = {
        "image_path": image_path.replace("\\", "/"),
        "compressed_path": output_path,
        "original_size_kb": round(original_size / 1024, 2),
        "compressed_size_kb": round(compressed_size / 1024, 2),
        "recommended_format": fmt,
        "quality": int(quality) if fmt in ["JPEG", "WEBP"] else None,
        "compression_status": compression_status,
        "compression_rate": round(compression_rate, 2)
    }

    return resultat


# =========================
# Évaluation
# =========================

def evaluer_via_api(image_path, compressed_path):
    return evaluer_localement(image_path, compressed_path)

    arr_orig = lire_image_rgb(image_originale_path)
    arr_comp = lire_image_rgb(image_compressee_path)

    # remise à la même taille si besoin
    if arr_orig.shape[:2] != arr_comp.shape[:2]:
        img_comp = Image.fromarray(arr_comp).resize(
            (arr_orig.shape[1], arr_orig.shape[0])
        )
        arr_comp = np.array(img_comp)

    mse = mean_squared_error(arr_orig, arr_comp)
    psnr = peak_signal_noise_ratio(arr_orig, arr_comp, data_range=255)
    ssim = structural_similarity(arr_orig, arr_comp, channel_axis=2, data_range=255)

    mae = float(np.mean(np.abs(arr_orig.astype(np.float32) - arr_comp.astype(np.float32))))

    taille_originale = os.path.getsize(image_originale_path)
    taille_compressee = os.path.getsize(image_compressee_path)
    compression_rate = ((taille_originale - taille_compressee) / taille_originale) * 100 if taille_originale > 0 else 0

    ratio_qualite_taille = float(ssim) * max(float(compression_rate), 0)

    resultat = {
        "original_image": image_originale_path.replace("\\", "/"),
        "compressed_image": image_compressee_path.replace("\\", "/"),
        "mse": round(float(mse), 4),
        "mae": round(float(mae), 4),
        "psnr": round(float(psnr), 4),
        "ssim": round(float(ssim), 4),
        "compression_rate": round(float(compression_rate), 2),
        "ratio_qualite_taille": round(float(ratio_qualite_taille), 4)
    }

    return resultat

# =========================
# Routes API
# =========================

@app.get("/")
def racine():
    return {"message": "API des agents prête"}


@app.post("/extract")
def api_extract(req: ExtractionRequest):
    try:
        return extraire_caracteristiques(req.image_path)
    except Exception as e:
        return {
            "extraction_status": "error",
            "error": str(e)
        }


@app.post("/compress")
def api_compress(req: CompressionRequest):
    try:
        return compresser_image(
            image_path=req.image_path,
            output_dir=req.output_dir,
            fmt=req.recommended_format,
            quality=req.quality
        )
    except Exception as e:
        return {
            "compression_status": "error",
            "error": str(e)
        }


@app.post("/evaluate")
def api_evaluate(req: EvaluationRequest):
    try:
        resultat = evaluer_qualite(
            image_originale_path=req.image_path,
            image_compressee_path=req.compressed_path
        )
        return resultat
    except Exception as e:
        import traceback
        return {
            "evaluation_status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }


if __name__ == "__main__":
    uvicorn.run("api_agents:app", host="127.0.0.1", port=8000, reload=False)