import csv
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from discriminator import Discriminator
from generator import Generator
from perceptual_loss import VGG19Features
from training_data import make_train_loader


EPOCHS = 4
LEARNING_RATE = 0.0001
VGG_WEIGHT = 0.05
ADVERSARIAL_WEIGHT = 0.001


def main():
    root = Path(__file__).resolve().parent
    models_dir = root / "models"
    loader = make_train_loader(root / "data" / "train_hr", batch_size=8)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    generator = Generator().train()
    generator.load_state_dict(
        torch.load(models_dir / "generator_l1_x4.pt", map_location="cpu", weights_only=True)
    )
    discriminator = Discriminator().train()
    vgg_features = VGG19Features().eval()

    l1 = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss()
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=LEARNING_RATE)
    history = []

    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        total_g = 0.0
        total_d = 0.0

        for lr, hr in loader:
            sr = generator(lr)
            sr_in_range = sr.clamp(0, 1)

            ## Первое это обучаем дискриминатор отличать HR от SR
            discriminator_optimizer.zero_grad()
            real_scores = discriminator(hr)
            fake_scores = discriminator(sr_in_range.detach())
            loss_d = 0.5 * (
                bce(real_scores, torch.ones_like(real_scores))
                + bce(fake_scores, torch.zeros_like(fake_scores))
            )
            loss_d.backward()
            discriminator_optimizer.step()

            ## Вторым шагом обучаем генератор с фиксированными весами дискриминатора
            discriminator.requires_grad_(False)
            generator_optimizer.zero_grad()

            pixel_loss = l1(sr, hr)
            with torch.no_grad():
                target_features = vgg_features(hr)
            feature_loss = l1(vgg_features(sr_in_range), target_features)

            scores_for_generator = discriminator(sr_in_range)
            adversarial_loss = bce(
                scores_for_generator, torch.ones_like(scores_for_generator)
            )
            loss_g = (
                pixel_loss
                + VGG_WEIGHT * feature_loss
                + ADVERSARIAL_WEIGHT * adversarial_loss
            )
            loss_g.backward()
            generator_optimizer.step()
            discriminator.requires_grad_(True)

            total_g += loss_g.item() * lr.size(0)
            total_d += loss_d.item() * lr.size(0)

        mean_g = total_g / len(loader.dataset)
        mean_d = total_d / len(loader.dataset)
        seconds = perf_counter() - start
        history.append((epoch, mean_g, mean_d, round(seconds, 1)))
        print(
            f"Эпоха {epoch}/{EPOCHS} | G: {mean_g:.6f} | D: {mean_d:.6f} | {seconds:.1f} с",
            flush=True,
        )

    weights_path = models_dir / "generator_srgan_x4.pt"
    log_path = models_dir / "srgan_log.csv"
    torch.save(generator.state_dict(), weights_path)

    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "mean_g", "mean_d", "seconds"])
        writer.writerows(history)

    print(f"Веса SRGAN сохранены: {weights_path}")
    print(f"Журнал сохранён: {log_path}")


if __name__ == "__main__":
    main()