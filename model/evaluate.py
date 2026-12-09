"""
Evaluasi model pada test split (yang TIDAK dilihat saat training).

  python model/evaluate.py

Menghasilkan: Accuracy, Macro-F1, classification report, confusion matrix (PNG),
dan mencatat semuanya ke MLflow.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from train import CLASSES, EVAL_TF, build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="app/model-service/model.pth")
    p.add_argument("--split-file", default="model/split.json")
    p.add_argument("--data-dir", default=None, help="Default: data_dir yang tercatat di split.json")
    p.add_argument("--out-dir", default="experiments/results")
    p.add_argument("--experiment", default="ecosort-trashnet")
    args = p.parse_args()

    split = json.loads(Path(args.split_file).read_text())
    data_dir = args.data_dir or split["data_dir"]
    ds = datasets.ImageFolder(data_dir, transform=EVAL_TF)
    loader = DataLoader(Subset(ds, split["test"]), batch_size=64)

    model = build_model(pretrained=False)
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    model.eval()

    y_true, y_pred = [], []
    with torch.inference_mode():
        for x, y in loader:
            y_pred += model(x).argmax(1).tolist()
            y_true += y.tolist()

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    print(report)
    print(f"Accuracy = {acc:.4f}   Macro-F1 = {macro_f1:.4f}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Greens", colorbar=False)
    ax.set_title(f"TrashNet test set — Acc {acc:.3f} · Macro-F1 {macro_f1:.3f}")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    (out / "classification_report.txt").write_text(report)
    (out / "eval_metrics.json").write_text(json.dumps(
        {"accuracy": acc, "macro_f1": macro_f1, "n_test": len(y_true)}, indent=2))

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="evaluate-test"):
        mlflow.log_metrics({"test_accuracy": acc, "test_macro_f1": macro_f1})
        mlflow.log_artifact(str(out / "confusion_matrix.png"))
        mlflow.log_artifact(str(out / "classification_report.txt"))


if __name__ == "__main__":
    main()
