from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image


data_dir = Path(__file__).resolve().parent / "data"
archive_path = data_dir / "DIV2K_valid_HR.zip"
train_dir = data_dir / "train_hr"
test_dir = data_dir / "test_hr"

if not archive_path.is_file():
    raise SystemExit("Положи архив DIV2K_valid_HR.zip в папку data.")

with ZipFile(archive_path) as archive:
    ## По имени файла ищется его полный путь внутри ZIP-архива который скачал
    entries = {PurePosixPath(path).name: path for path in archive.namelist()}
    expected_names = [f"{number:04d}.png" for number in range(801, 901)]

    if any(name not in entries for name in expected_names):
        raise SystemExit("В архиве должны быть фотографии от 0801.png до 0900.png.")

    train_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)

    for number, name in enumerate(expected_names, start=801):
        if number <= 890:
            output_dir = train_dir
            crop_size = 768
        else:
            output_dir = test_dir
            crop_size = 512

        with archive.open(entries[name]) as stream, Image.open(stream) as image:
            ## Находим левый верхний угол центрального квадрата
            left = (image.width - crop_size) // 2
            top = (image.height - crop_size) // 2

            ## Вырезаем квадрат без изменения разрешения и сохраняем как PNG
            crop = image.convert("RGB").crop(
                (left, top, left + crop_size, top + crop_size)
            )
            crop.save(output_dir / name)

print(f"Обучающих фотографий: {len(list(train_dir.glob('*.png')))}")
print(f"Тестовых фотографий: {len(list(test_dir.glob('*.png')))}")