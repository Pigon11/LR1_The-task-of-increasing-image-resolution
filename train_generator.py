import csv
from pathlib import Path

import torch
from torch import nn

from generator import Generator
from training_data import make_train_loader


EPOCHS = 10
LEARNING_RATE = 0.0002


def main():
    project_dir = Path(__file__).resolve().parent
    train_dir = project_dir / "data" / "train_hr"
    models_dir = project_dir / "models"
    models_dir.mkdir(exist_ok=True)

    torch.manual_seed(42)
    torch.set_num_threads(4)

    loader = make_train_loader(train_dir, batch_size=8)
    generator = Generator().train()

    ## L1 — средняя абсолютная разница между значениями пикселей SR и HR
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE)
    history = []

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0

        for lr, hr in loader:
            ## Очищаем градиенты от предыдущего пакета
            optimizer.zero_grad()

            sr = generator(lr)
            loss = criterion(sr, hr)

            ## Считаем градиенты и обновляем веса генератора
            loss.backward()
            optimizer.step()

            ## Учитываем число изображений в текущем пакете
            total_loss += loss.item() * lr.size(0)

        mean_loss = total_loss / len(loader.dataset)
        history.append((epoch, mean_loss))
        print(f"Эпоха {epoch:02d}/{EPOCHS} | Средняя L1: {mean_loss:.6f}", flush=True)

    weights_path = models_dir / "generator_l1_x4.pt"
    torch.save(generator.state_dict(), weights_path)

    log_path = models_dir / "pretrain_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "mean_l1"])
        writer.writerows(history)

    print(f"Веса сохранены: {weights_path}")
    print(f"Журнал сохранён: {log_path}")


if __name__ == "__main__":
    main()