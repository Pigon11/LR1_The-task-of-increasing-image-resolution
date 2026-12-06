from pathlib import Path

from PIL import Image, ImageOps


## происходит уменьшение изображения в раз:.
SCALE = 4

## поиск папки images
project_dir = Path(__file__).resolve().parent
images_dir = project_dir / "images"
source_path = images_dir / "original.jpg"

if not source_path.is_file():
    raise SystemExit("Положи фотографию original.jpg в папку images.")

with Image.open(source_path) as source:
    ## Учитываем ориентацию JPG и приводим изображение к формату RGB
    original = ImageOps.exif_transpose(source).convert("RGB")

## Убираем до трёх пикселей справа и снизу, чтобы размеры делились на 4
width = original.width - original.width % SCALE
height = original.height - original.height % SCALE
hr_image = original.crop((0, 0, width, height))

# HR — чёткий эталон. LR — его уменьшенная копия
lr_image = hr_image.resize(
    (width // SCALE, height // SCALE),
    resample=Image.Resampling.BICUBIC,
)

hr_image.save(images_dir / "hr.png")
lr_image.save(images_dir / "lr_x4.png")

print(f"Эталон HR: {hr_image.width} × {hr_image.height} пикселей")
print(f"Вход LR:   {lr_image.width} × {lr_image.height} пикселей")