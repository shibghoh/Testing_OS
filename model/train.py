"""
Fine-tuning MobileNetV2 (ImageNet pretrained, torchvision, BSD-3-Clause) pada TrashNet.

Contoh:
  python model/train.py --data-dir data/dataset-resized --epochs 10

Struktur data (hasil ekstrak dataset-resized.zip dari repo garythung/trashnet):
  data/dataset-resized/{cardboard,glass,metal,paper,plastic,trash}/*.jpg

Output:
  app/model-service/model.pth   -> checkpoint {"state_dict", "classes", ...}
  model/split.json              -> indeks train/val/test (dipakai evaluate.py)
  MLflow run berisi parameter, metrik per-epoch, dan artefak.
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_split(n: int, seed: int, val: float, test: float) -> dict:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_test, n_val = int(n * test), int(n * val)
    return {"test": idx[:n_test], "val": idx[n_test:n_test + n_val], "train": idx[n_test + n_val:]}


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    return model


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            count += x.size(0)
    return total_loss / count, correct / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/dataset-resized")
    p.add_argument("--out", default="app/model-service/model.pth")
    p.add_argument("--split-file", default="model/split.json")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--freeze-epochs", type=int, default=3,
                   help="Epoch awal hanya melatih classifier (backbone dibekukan)")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--experiment", default="ecosort-trashnet")
    args = p.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 1)

    # Dua objek ImageFolder pada folder sama: satu dengan augmentasi, satu tanpa
    train_full = datasets.ImageFolder(args.data_dir, transform=TRAIN_TF)
    eval_full = datasets.ImageFolder(args.data_dir, transform=EVAL_TF)
    assert train_full.classes == CLASSES, f"Kelas tidak sesuai: {train_full.classes}"

    split = make_split(len(train_full), args.seed, args.val_ratio, args.test_ratio)
    Path(args.split_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.split_file).write_text(json.dumps({"seed": args.seed, "data_dir": args.data_dir, **split}))

    train_dl = DataLoader(Subset(train_full, split["train"]), batch_size=args.batch_size,
                          shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(Subset(eval_full, split["val"]), batch_size=args.batch_size,
                        num_workers=args.workers)

    model = build_model(pretrained=True)
    criterion = nn.CrossEntropyLoss()

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"mobilenetv2-e{args.epochs}-lr{args.lr}"):
        mlflow.log_params({**vars(args), "model": "mobilenet_v2", "pretrained": "IMAGENET1K_V1",
                           "n_train": len(split["train"]), "n_val": len(split["val"]),
                           "n_test": len(split["test"]), "torch": torch.__version__})
        best_acc, t_start = 0.0, time.time()

        for epoch in range(1, args.epochs + 1):
            freeze = epoch <= args.freeze_epochs
            for prm in model.features.parameters():
                prm.requires_grad = not freeze
            lr = args.lr if freeze else args.lr / 10   # LR lebih kecil saat fine-tune backbone
            optimizer = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=lr)

            t0 = time.time()
            tr_loss, tr_acc = run_epoch(model, train_dl, criterion, optimizer)
            va_loss, va_acc = run_epoch(model, val_dl, criterion)
            mlflow.log_metrics({"train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss,
                                "val_acc": va_acc, "epoch_time_s": time.time() - t0}, step=epoch)
            print(f"[{epoch:02d}/{args.epochs}] {'freeze' if freeze else 'finetune'} "
                  f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                  f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

            if va_acc > best_acc:
                best_acc = va_acc
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "classes": CLASSES,
                            "epoch": epoch, "val_acc": va_acc}, args.out)

        mlflow.log_metrics({"best_val_acc": best_acc, "train_time_s": time.time() - t_start})
        mlflow.log_artifact(args.out, artifact_path="model")
        mlflow.log_artifact(args.split_file, artifact_path="data")
        print(f"Selesai. best_val_acc={best_acc:.4f}  -> {args.out}")


if __name__ == "__main__":
    main()
