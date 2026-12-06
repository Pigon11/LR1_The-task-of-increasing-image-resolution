from pathlib import Path

import torch
from torch import nn

from generator import Generator
from training_data import make_train_loader


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            ## Сворачиваем каждую карту признаков до одного среднего значения
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),

            ## Преобразуем 64 признака в один логит на изображение
            nn.Linear(64, 1),
        )

    def forward(self, image):
        return self.layers(image - 0.5)


def main():
    root = Path(__file__).resolve().parent
    train_dir = root / "data" / "train_hr"
    weights_path = root / "models" / "generator_l1_x4.pt"

    torch.set_num_threads(4)
    generator = Generator()
    generator.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    generator.eval()
    discriminator = Discriminator().eval()

    lr, hr = next(iter(make_train_loader(train_dir)))
    with torch.inference_mode():
        sr = generator(lr).clamp(0, 1)
        real_scores = discriminator(hr)
        fake_scores = discriminator(sr)

    assert real_scores.shape == fake_scores.shape == (lr.size(0), 1)
    print(f"Пакет HR: {tuple(hr.shape)}")
    print(f"Пакет SR: {tuple(sr.shape)}")
    print(f"Оценки для HR: {tuple(real_scores.shape)}")
    print(f"Оценки для SR: {tuple(fake_scores.shape)}")


if __name__ == "__main__":
    main()