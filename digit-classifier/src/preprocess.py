from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageOps


def image_to_vector(image: Image.Image) -> np.ndarray:
    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # Accept both black-on-white uploaded images and white-on-black canvas images.
    if arr.mean() > 127:
        gray = ImageOps.invert(gray)
        arr = np.asarray(gray, dtype=np.float32)

    mask = arr > 25
    if mask.any():
        ys, xs = np.where(mask)
        crop = gray.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    else:
        crop = gray

    crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    centered = Image.new("L", (28, 28), 0)
    left = (28 - crop.width) // 2
    top = (28 - crop.height) // 2
    centered.paste(crop, (left, top))
    vector = np.asarray(centered, dtype=np.float32).reshape(1, -1) / 255.0
    return np.clip(vector, 0, 1)


def data_url_to_vector(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(data_url)
    image = Image.open(io.BytesIO(image_bytes))
    return image_to_vector(image)
