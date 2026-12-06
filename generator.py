from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from training_data import make_train_loader


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.PReLU(channels),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        ## Свёртки вычисляют поправку к входным признакам
        return x + self.layers(x)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        channels = 24

        # Из трёх каналов RGB получаем 24 карты признаков.
        self.entry = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=5, padding=2),
            nn.PReLU(channels),
        )
        self.residual = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(4))
        )
        self.merge = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        ## Перед каждым PixelShuffle свёртка создаёт 96 каналов
        ## PixelShuffle превращает их в 24 канала с удвоенными высотой и шириной
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, 4 * channels, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(channels),
            nn.Conv2d(channels, 4 * channels, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(channels),
        )
        self.output = nn.Conv2d(channels, 3, kernel_size=5, padding=2)

        ## До начала обучения поправка к бикубическому увеличению равна нулю
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, lr):
        initial = self.entry(lr - 0.5)
        features = initial + self.merge(self.residual(initial))
        correction = self.output(self.upsample(features))

        base = F.interpolate(
            lr, scale_factor=4, mode="bicubic", align_corners=False
        )
        return base + correction


def main():
    train_dir = Path(__file__).resolve().parent / "data" / "train_hr"
    lr, hr = next(iter(make_train_loader(train_dir)))

    generator = Generator().eval()
    with torch.inference_mode():
        sr = generator(lr)

    assert sr.shape == hr.shape, "Размер выхода генератора не совпал с HR."
    print(f"Вход LR:     {tuple(lr.shape)}")
    print(f"Результат SR: {tuple(sr.shape)}")
    print(f"Эталон HR:   {tuple(hr.shape)}")


if __name__ == "__main__":
    main()