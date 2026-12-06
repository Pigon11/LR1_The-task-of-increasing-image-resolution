from pathlib import Path
import random

from PIL import Image


SCALE = 4
HR_SIZE = 64
LR_SIZE = HR_SIZE // SCALE

## Функция, которая создает одну обучающую паре и возвращает (lr, hr)
def make_pair(photo, rng):
    if photo.width < HR_SIZE or photo.height < HR_SIZE:
        raise ValueError(f"Фотография должна быть не меньше {HR_SIZE} × {HR_SIZE}.")

    ## Выбираем левый верхний угол так, чтобы весь квадрат был внутри фотографии
    left = rng.randint(0, photo.width - HR_SIZE)
    top = rng.randint(0, photo.height - HR_SIZE)

    ## Вырезаем эталонный участок размером 64 × 64
    hr = photo.crop((left, top, left + HR_SIZE, top + HR_SIZE))

    ## Из эталона получаем вход модели размером 16 × 16
    lr = hr.resize((LR_SIZE, LR_SIZE), resample=Image.Resampling.BICUBIC)

    return lr, hr


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    photo_path = data_dir / "train_hr" / "0801.png"

    ## Фиксируем начальное значение, чтобы при повторном запуске
    ## получить тот же участок и проверить результат
    rng = random.Random(42)

    with Image.open(photo_path) as source:
        lr, hr = make_pair(source.convert("RGB"), rng)

    preview_dir = data_dir / "pair_preview"
    preview_dir.mkdir(exist_ok=True)
    lr.save(preview_dir / "lr_16.png")
    hr.save(preview_dir / "hr_64.png")

    print(f"Исходная фотография: {photo_path.name}")
    print(f"Вход LR:   {lr.width} × {lr.height}")
    print(f"Эталон HR: {hr.width} × {hr.height}")


if __name__ == "__main__":
    main()