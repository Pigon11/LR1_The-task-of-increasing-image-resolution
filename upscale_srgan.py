"""Увеличение одного PNG, BMP или JPG с помощью обученного генератора SRGAN."""

import argparse
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from generator import Generator


PROJECT_DIR = Path(__file__).resolve().parent
SCALE = 4
SUPPORTED_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg"}

## Загружает сохранённые веса и подготавливает генератор к применению
def load_generator(weights_path):
    model = Generator()
    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    return model.eval()


@torch.inference_mode()
## Восстанавливает RGB-изображение блоками с перекрытием
def restore_image(model, image):
    width, height = image.size
    result = Image.new("RGB", (width * SCALE, height * SCALE))
    tile_size = 128
    overlap = 24

    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            bottom = min(top + tile_size, height)
            right = min(left + tile_size, width)

            ## Добавляем соседние пиксели, чтобы у модели был контекст на стыках
            x0, y0 = max(0, left - overlap), max(0, top - overlap)
            x1, y1 = min(width, right + overlap), min(height, bottom + overlap)
            tile = image.crop((x0, y0, x1, y1))
            output = model(to_tensor(tile).unsqueeze(0))[0]

            # Оставляем только те пиксели, которые принадлежат этому блоку.
            start_x = (left - x0) * SCALE
            start_y = (top - y0) * SCALE
            end_x = start_x + (right - left) * SCALE
            end_y = start_y + (bottom - top) * SCALE
            output = output[:, start_y:end_y, start_x:end_x]
            output = output.clamp(0, 1).mul(255).round().to(torch.uint8)
            result.paste(to_pil_image(output), (left * SCALE, top * SCALE))

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=PROJECT_DIR / "images" / "lr_x4.png")
    parser.add_argument("output", type=Path, nargs="?", default=PROJECT_DIR / "results" / "srgan_x4.png")
    args = parser.parse_args()
    weights_path = PROJECT_DIR / "models" / "generator_srgan_x4.pt"

    if args.input.suffix.lower() not in SUPPORTED_SUFFIXES:
        parser.error("Входное изображение должно быть в формате PNG, BMP или JPG.")
    if args.output.suffix.lower() not in SUPPORTED_SUFFIXES:
        parser.error("Укажи результат с расширением PNG, BMP или JPG.")
    if not args.input.is_file():
        parser.error(f"Исходное изображение не найдено: {args.input}")
    if not weights_path.is_file():
        parser.error(f"Веса SRGAN не найдены: {weights_path}")
    if args.input.resolve() == args.output.resolve():
        parser.error("Для результата нужен отдельный файл.")

    torch.set_num_threads(4)
    model = load_generator(weights_path)

    try:
        with Image.open(args.input) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        result = restore_image(model, image)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.output)
    except OSError as error:
        parser.error(str(error))

    print(f"Вход: {image.width} × {image.height}")
    print(f"Выход: {result.width} × {result.height}")
    print(f"Результат сохранён: {args.output}")


if __name__ == "__main__":
    main()
