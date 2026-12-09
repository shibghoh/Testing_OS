# Panduan MLflow — EcoSort

## 1. Mode lokal (paling sederhana)
Tanpa konfigurasi apa pun, MLflow menyimpan run ke folder `./mlruns`.
```bash
pip install mlflow==2.19.0
make train          # tiap epoch mencatat train_loss, train_acc, val_loss, val_acc
make evaluate       # mencatat test_accuracy, test_macro_f1, confusion matrix
make mlflow-ui      # http://127.0.0.1:5000
```
`mlruns/` sudah ada di `.gitignore` agar repo tidak membengkak.

## 2. Tracking server bersama (opsional, agar satu tim melihat run yang sama)
```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
export MLFLOW_TRACKING_URI=http://<ip-server>:5000
# jika server memakai basic-auth:
export MLFLOW_TRACKING_USERNAME=ecosort
export MLFLOW_TRACKING_PASSWORD=...      # JANGAN commit ke Git
```
Di Kubernetes, kredensial diambil dari `Secret ecosort-secret` (`k8s/01-config.yaml`).

## 3. Apa yang dicatat
| Jenis | Isi |
|---|---|
| Parameter | epochs, batch_size, lr, freeze_epochs, seed, rasio split, jumlah data, versi torch |
| Metrik per epoch | train_loss, train_acc, val_loss, val_acc, epoch_time_s |
| Metrik akhir | best_val_acc, train_time_s, test_accuracy, test_macro_f1 |
| Artefak | `model.pth`, `split.json`, `confusion_matrix.png`, `classification_report.txt` |

## 4. Versioning model & data
- **Data:** `model/split.json` menyimpan `seed`, `data_dir`, dan indeks train/val/test → siapa pun
  yang memakai TrashNet yang sama akan mendapatkan split yang identik.
- **Model:** tiap run MLflow menyimpan `model.pth` sebagai artefak. Model yang dirilis ditandai
  dengan `APP_VERSION` (ConfigMap) dan tag image (`make build TAG=v2`).
- Untuk naik versi: train ulang → catat run ID MLflow di laporan → `make build push TAG=v2` →
  ubah image di `k8s/10-model.yaml` → `kubectl apply` (rolling update).

## 5. Perbandingan run
Di MLflow UI pilih beberapa run → **Compare** → lihat grafik `val_acc` per epoch untuk
membandingkan, misalnya, `lr=1e-3` vs `lr=5e-4` atau `freeze_epochs=0` vs `3`.
