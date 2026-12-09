# Model EcoSort

## Arsitektur
- **Backbone:** MobileNetV2 dari `torchvision.models` (bobot `IMAGENET1K_V1`, lisensi BSD-3-Clause).
- **Head:** `classifier[1]` diganti `Linear(1280 → 6)`.
- **Strategi fine-tune:** 3 epoch pertama backbone dibekukan (hanya head yang belajar, LR `1e-3`),
  sisanya seluruh jaringan dilatih dengan LR `1e-4`. Ini mencegah bobot pretrained "rusak" oleh
  gradien besar dari head yang masih acak.

## Dataset: TrashNet
- Sumber: https://github.com/garythung/trashnet (file `data/dataset-resized.zip`).
- 2.527 gambar, 6 kelas: `cardboard, glass, metal, paper, plastic, trash`.
- Kelas `trash` paling sedikit (~137 gambar) → perhatikan **Macro-F1**, bukan hanya akurasi.
- Split 80/10/10 dengan `seed=42`, disimpan di `model/split.json` agar evaluasi reprodusibel.

```bash
mkdir -p data && cd data
# unduh dataset-resized.zip dari repo TrashNet, lalu:
unzip dataset-resized.zip        # -> data/dataset-resized/<kelas>/*.jpg
```

## Training & evaluasi
```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r model/requirements.txt
make train        # = python model/train.py --data-dir data/dataset-resized --epochs 10
make evaluate     # = python model/evaluate.py
mlflow ui         # buka http://127.0.0.1:5000
```

Hasil training disimpan ke `app/model-service/model.pth` dalam format:
```python
{"state_dict": ..., "classes": [...6 kelas...], "epoch": int, "val_acc": float}
```
`app/model-service/main.py` memeriksa bahwa urutan `classes` sama persis.

> Training di CPU cukup lambat (± beberapa menit per epoch). Jika perlu, jalankan `train.py`
> di Google Colab, lalu unduh `model.pth` dan `split.json`.

## Hasil (isi setelah training)
| Metrik | Nilai |
|---|---|
| Val accuracy terbaik | … |
| Test accuracy | … |
| Test Macro-F1 | … |

Confusion matrix: `experiments/results/confusion_matrix.png`.
