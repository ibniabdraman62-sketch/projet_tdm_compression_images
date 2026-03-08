import os
import sys
import json
from PIL import Image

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

    else:
        raise ValueError("Format non supporté. Utiliser : JPEG, PNG, WEBP")

    compressed_size = os.path.getsize(output_path)
    compression_rate = ((original_size - compressed_size) / original_size) * 100 if original_size > 0 else 0

    if compressed_size > original_size:
        compression_status = "ineffective"
    else:
        compression_status = "success"

    resultat = {
        "image_path": image_path,
        "compressed_path": output_path,
        "original_size_kb": round(original_size / 1024, 2),
        "compressed_size_kb": round(compressed_size / 1024, 2),
        "recommended_format": fmt,
        "quality": int(quality) if fmt in ["JPEG", "WEBP"] else None,
        "compression_status": compression_status,
        "compression_rate": round(compression_rate, 2)
    }

    return resultat


if __name__ == "__main__":
    try:
        if len(sys.argv) < 5:
            raise ValueError("Usage: python agent_compression.py <image_path> <output_dir> <format> <quality>")

        image_path = sys.argv[1]
        output_dir = sys.argv[2]
        fmt = sys.argv[3]
        quality = int(sys.argv[4])

        resultat = compresser_image(image_path, output_dir, fmt, quality)
        print(json.dumps(resultat, ensure_ascii=False))

    except Exception as e:
        print(json.dumps({
            "compression_status": "error",
            "error": str(e)
        }, ensure_ascii=False))