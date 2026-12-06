from pathlib import Path
import random

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor

from training_pairs import make_pair


class TrainingDataset(Dataset):
    def __init__(self, train_dir, samples_per_photo=4, seed=42):
        self.photos = sorted(train_dir.glob("*.png"))
        if not self.photos:
            raise ValueError(f"В папке {train_dir} нет обучающих PNG-файлов.")

        self.samples_per_photo = samples_per_photo
        self.rng = random.Random(seed)
        self.to_tensor = ToTensor()

    def __len__(self):
        ## За один проход для каждой фотографии будет создано четыре пары
        return len(self.photos) * self.samples_per_photo

    def __getitem__(self, index):
        ## Индексы 0-3 относятся к первой фотографии, 4–7 - ко второй и так далее
        photo_index = index // self.samples_per_photo

        with Image.open(self.photos[photo_index]) as source:
            lr, hr = make_pair(source.convert("RGB"), self.rng)

        return self.to_tensor(lr), self.to_tensor(hr)


def make_train_loader(train_dir, batch_size=8, seed=42):
    dataset = TrainingDataset(train_dir, seed=seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )


def main():
    train_dir = Path(__file__).resolve().parent / "data" / "train_hr"
    loader = make_train_loader(train_dir)

    ## Берём только первый пакет, чтобы проверить размеры тензоров
    lr_batch, hr_batch = next(iter(loader))

    print(f"Пар за эпоху: {len(loader.dataset)}")
    print(f"Пакетов за эпоху: {len(loader)}")
    print(f"Пакет LR: {tuple(lr_batch.shape)}")
    print(f"Пакет HR: {tuple(hr_batch.shape)}")


if __name__ == "__main__":
    main()