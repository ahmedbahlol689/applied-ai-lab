from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


FONT_DIRS = [
    Path("C:/Windows/Fonts"),
    Path("/usr/share/fonts"),
    Path("/Library/Fonts"),
]


def find_digit_fonts() -> list[Path]:
    fonts: list[Path] = []
    preferred = ("arial", "calibri", "cambria", "consola", "cour", "georgia", "segoe", "tahoma", "times", "verdana")
    for directory in FONT_DIRS:
        if directory.exists():
            fonts.extend(directory.rglob("*.ttf"))
            fonts.extend(directory.rglob("*.otf"))
    readable_fonts = [font for font in fonts if any(name in font.stem.lower() for name in preferred)]
    return readable_fonts[:80] or fonts[:40]


def _load_font(fonts: list[Path], rng: np.random.Generator, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if not fonts:
        return ImageFont.load_default()
    font_path = fonts[int(rng.integers(0, len(fonts)))]
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except OSError:
        return ImageFont.load_default()


def render_digit(digit: int, rng: np.random.Generator, fonts: list[Path]) -> np.ndarray:
    canvas = Image.new("L", (72, 72), 0)
    draw = ImageDraw.Draw(canvas)
    font = _load_font(fonts, rng, int(rng.integers(36, 58)))
    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (72 - text_w) // 2 - bbox[0] + int(rng.integers(-5, 6))
    y = (72 - text_h) // 2 - bbox[1] + int(rng.integers(-5, 6))
    draw.text((x, y), text, fill=int(rng.integers(190, 256)), font=font)

    angle = float(rng.uniform(-14, 14))
    canvas = canvas.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=0)

    if rng.random() < 0.35:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.2, 0.7))))

    arr = np.asarray(canvas, dtype=np.float32)
    mask = arr > 20
    if mask.any():
        ys, xs = np.where(mask)
        canvas = canvas.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    canvas.thumbnail((22, 22), Image.Resampling.LANCZOS)
    image = Image.new("L", (28, 28), 0)
    image.paste(canvas, ((28 - canvas.width) // 2, (28 - canvas.height) // 2))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    noise = rng.normal(0, 0.035, arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 1)
    return arr.reshape(-1)


def build_dataset(samples_per_class: int = 500, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fonts = find_digit_fonts()
    images: list[np.ndarray] = []
    labels: list[int] = []

    for digit in range(10):
        for _ in range(samples_per_class):
            images.append(render_digit(digit, rng, fonts))
            labels.append(digit)

    x = np.stack(images).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    order = rng.permutation(len(y))
    return x[order], y[order]


def split_dataset(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_end = int(len(y) * train_ratio)
    val_end = train_end + int(len(y) * validation_ratio)
    return (
        x[:train_end],
        y[:train_end],
        x[train_end:val_end],
        y[train_end:val_end],
        x[val_end:],
        y[val_end:],
    )
