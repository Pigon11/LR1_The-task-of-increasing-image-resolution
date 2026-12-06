import csv
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from generator import Generator


def score(hr, result):
    reference = np.asarray(hr)
    restored = np.asarray(result)
    psnr = peak_signal_noise_ratio(reference, restored, data_range=255)
    ssim = structural_similarity(reference, restored, data_range=255, channel_axis=-1)
    return psnr, ssim


def main():
    root = Path(__file__).resolve().parent
    test_dir = root / "data" / "test_hr"
    weights_path = root / "models" / "generator_l1_x4.pt"
    output_dir = root / "results" / "l1_test"
    paths = sorted(test_dir.glob("*.png"))

    if not paths:
        raise SystemExit(f"Нет тестовых PNG-файлов в {test_dir}.")

    torch.set_num_threads(4)
    generator = Generator()
    generator.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    generator.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as source:
                hr = source.convert("RGB")

            ## Один и тот же LR-вход для обоих методов
            lr = hr.resize((hr.width // 4, hr.height // 4), Image.Resampling.BICUBIC)
            bicubic = lr.resize(hr.size, Image.Resampling.BICUBIC)

            ## Добавляем размер пакета и берём первое изображение из результата
            sr = generator(to_tensor(lr).unsqueeze(0))[0]

            ## Переводим выход модели в целые значения пикселей от 0 до 255
            sr = sr.clamp(0, 1).mul(255).round().to(torch.uint8)
            restored = to_pil_image(sr)

            bicubic_psnr, bicubic_ssim = score(hr, bicubic)
            model_psnr, model_ssim = score(hr, restored)
            rows.append((path.name, bicubic_psnr, bicubic_ssim, model_psnr, model_ssim))

            ## Сохраняем один пример для визуального сравнения в отчёте
            if path.name == "0896.png":
                lr.save(output_dir / "0896_lr.png")
                hr.save(output_dir / "0896_hr.png")
                bicubic.save(output_dir / "0896_bicubic.png")
                restored.save(output_dir / "0896_generator.png")

    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "bicubic_psnr_db", "bicubic_ssim", "l1_psnr_db", "l1_ssim"])
        writer.writerows(rows)

    bicubic_psnr_mean = mean(row[1] for row in rows)
    bicubic_ssim_mean = mean(row[2] for row in rows)
    l1_psnr_mean = mean(row[3] for row in rows)
    l1_ssim_mean = mean(row[4] for row in rows)

    print(f"Тестовых фотографий: {len(rows)}")
    print(f"Bicubic      | PSNR: {bicubic_psnr_mean:.3f} дБ | SSIM: {bicubic_ssim_mean:.5f}")
    print(f"Генератор L1 | PSNR: {l1_psnr_mean:.3f} дБ | SSIM: {l1_ssim_mean:.5f}")
    print(f"Таблица сохранена: {csv_path}")


if __name__ == "__main__":
    main()