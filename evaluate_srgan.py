"""Сравнение трёх методов увеличения на одних и тех же тестовых фотографиях."""

import csv
from statistics import mean

from PIL import Image
import torch

from evaluate_generator import score
from upscale_srgan import PROJECT_DIR, SCALE, load_generator, restore_image


def main():
    test_dir = PROJECT_DIR / "data" / "test_hr"
    models_dir = PROJECT_DIR / "models"
    output_dir = PROJECT_DIR / "results" / "final_test"
    paths = sorted(test_dir.glob("*.png"))
    if not paths:
        raise SystemExit(f"Нет тестовых PNG-файлов в {test_dir}.")

    torch.set_num_threads(4)
    l1_model = load_generator(models_dir / "generator_l1_x4.pt")
    gan_model = load_generator(models_dir / "generator_srgan_x4.pt")
    output_dir.mkdir(parents=True, exist_ok=True)

    scores = {"bicubic": [], "generator_l1": [], "srgan": []}
    metrics_path = output_dir / "metrics.csv"

    ## Для всех методов сохраняем одинаковый протокол проверки из предыдущего этапа
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "method", "psnr_db", "ssim"])

        for path in paths:
            with Image.open(path) as source:
                hr = source.convert("RGB")
            if hr.width % SCALE or hr.height % SCALE:
                raise ValueError(f"{path.name}: стороны HR должны делиться на {SCALE}.")

            lr = hr.resize((hr.width // SCALE, hr.height // SCALE), Image.Resampling.BICUBIC)
            predictions = {
                "bicubic": lr.resize(hr.size, Image.Resampling.BICUBIC),
                "generator_l1": restore_image(l1_model, lr),
                "srgan": restore_image(gan_model, lr),
            }

            for method, result in predictions.items():
                psnr, ssim = score(hr, result)
                scores[method].append((psnr, ssim))
                writer.writerow([path.name, method, psnr, ssim])

            if path.name == "0896.png":
                hr.save(output_dir / "0896_hr.png")
                lr.save(output_dir / "0896_lr.png")
                for method, result in predictions.items():
                    result.save(output_dir / f"0896_{method}.png")

    summary_path = output_dir / "summary.csv"
    print(f"Тестовых фотографий: {len(paths)}")
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "mean_psnr_db", "mean_ssim"])

        for method, rows in scores.items():
            psnr = mean(row[0] for row in rows)
            ssim = mean(row[1] for row in rows)
            writer.writerow([method, psnr, ssim])
            print(f"{method:<13} | PSNR: {psnr:.3f} дБ | SSIM: {ssim:.5f}")

    print(f"Средние значения: {summary_path}")
    print(f"Подробные результаты: {metrics_path}")


if __name__ == "__main__":
    main()
