from pathlib import Path

import torch
from torch import nn
from torchvision.models import VGG19_Weights, vgg19

from generator import Generator
from training_data import make_train_loader


class VGG19Features(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = vgg19(weights=VGG19_Weights.DEFAULT)

        # Берём слои до relu3_4 включительно и фиксируем их веса.
        self.layers = backbone.features[:18]
        self.layers.requires_grad_(False)

        # Параметры нормализации RGB для предобученной VGG-19.
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, image):
        normalized = (image - self.mean) / self.std
        return self.layers(normalized)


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
    features = VGG19Features().eval()

    lr, hr = next(iter(make_train_loader(train_dir)))
    with torch.inference_mode():
        sr = generator(lr).clamp(0, 1)
        hr_features = features(hr)
        sr_features = features(sr)
        loss = nn.functional.l1_loss(sr_features, hr_features)

    print(f"Признаки HR: {tuple(hr_features.shape)}")
    print(f"Признаки SR: {tuple(sr_features.shape)}")
    print(f"L1 по признакам VGG-19: {loss.item():.6f}")


if __name__ == "__main__":
    main()