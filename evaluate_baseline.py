from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


images_dir = Path(__file__).resolve().parent / "images"

## Читаем эталон и результат увеличения как массивы RGB-пикселей
with Image.open(images_dir / "hr.png") as image:
    reference = np.array(image.convert("RGB"))

with Image.open(images_dir / "bicubic_x4.png") as image:
    bicubic = np.array(image.convert("RGB"))

## Для сравнения размеры изображений должны совпадать
if reference.shape != bicubic.shape:
    raise SystemExit("Размеры эталона и увеличенного изображения различаются.")

## Значения пикселей лежат в диапазоне от 0 до 255
psnr = peak_signal_noise_ratio(reference, bicubic, data_range=255)

## channel_axis=-1 указывает, что каналы R, G и B находятся в последней оси массива.
ssim = structural_similarity(
    reference,
    bicubic,
    data_range=255,
    channel_axis=-1,
)

print(f"PSNR: {psnr:.2f} дБ")
print(f"SSIM: {ssim:.4f}")