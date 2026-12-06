from pathlib import Path

from PIL import Image


## Увеличиваем ширину и высоту в 4 раза
SCALE = 4

## Папка images
images_dir = Path(__file__).resolve().parent / "images"
input_path = images_dir / "lr_x4.png"
output_path = images_dir / "bicubic_x4.png"

with Image.open(input_path) as lr_image:
    ## Рассчитываем размер увеличенного изображения по размеру LR
    new_width = lr_image.width * SCALE
    new_height = lr_image.height * SCALE

    ## Бикубическая интерполяция вычисляет цвета новых пикселей
    ## по значениям соседних пикселей исходного изображения
    bicubic_image = lr_image.resize(
        (new_width, new_height),
        resample=Image.Resampling.BICUBIC,
    )

bicubic_image.save(output_path)

print(f"Результат: {bicubic_image.width} × {bicubic_image.height} пикселей")
print(f"Изображение сохранено: {output_path.name}")