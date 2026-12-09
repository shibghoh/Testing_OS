"""
EcoSort model-service
---------------------
Service inferensi PyTorch (MobileNetV2 fine-tuned pada TrashNet).

Kontrak:
  GET  /health   -> 200 {"status": "ok"} jika model sudah termuat, 503 jika belum
  POST /predict  -> multipart/form-data field `file`
                    -> {"label": str, "confidence": float, "pod": str}

Model dimuat SEKALI saat startup (lifespan), bukan per-request.
"""
import io
import logging
import os
import socket
import time
from contextlib import asynccontextmanager

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# Konfigurasi dari environment (ConfigMap k8s/01-config.yaml)
# ---------------------------------------------------------------------------
MODEL_PATH = os.getenv("MODEL_PATH", "model.pth")
APP_VERSION = os.getenv("APP_VERSION", "v1")
APP_ENV = os.getenv("APP_ENV", "production")
# Jumlah thread PyTorch. Penting untuk analisis CFS: jika thread > limits.cpu,
# container akan lebih sering di-throttle oleh cgroup.
TORCH_NUM_THREADS = int(os.getenv("TORCH_NUM_THREADS", "1"))
MAX_IMAGE_MB = float(os.getenv("MAX_UPLOAD_MB", "5"))

# Urutan kelas HARUS sama dengan urutan saat training (ImageFolder = alfabetis)
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
POD_NAME = os.getenv("HOSTNAME", socket.gethostname())

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("model-service")

torch.set_num_threads(TORCH_NUM_THREADS)

PREPROCESS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

state = {"model": None, "loaded_at": None}


def build_model(num_classes: int = len(CLASSES)) -> nn.Module:
    """Arsitektur yang sama persis dengan model/train.py."""
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def load_model() -> nn.Module:
    model = build_model()
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    # Mendukung dua format: state_dict langsung, atau dict {"state_dict":..., "classes":...}
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        if checkpoint.get("classes") and list(checkpoint["classes"]) != CLASSES:
            raise RuntimeError(f"Urutan kelas di checkpoint berbeda: {checkpoint['classes']}")
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint)
    model.eval()
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    try:
        state["model"] = load_model()
        state["loaded_at"] = time.time()
        log.info("Model dimuat dari %s dalam %.2fs (threads=%d, pod=%s)",
                 MODEL_PATH, time.perf_counter() - t0, TORCH_NUM_THREADS, POD_NAME)
    except FileNotFoundError:
        # Pod tetap hidup, tetapi /health = 503 sehingga readinessProbe gagal
        # dan Service tidak mengirim trafik ke Pod ini.
        log.error("File model tidak ditemukan: %s", MODEL_PATH)
    yield
    # Dipanggil saat SIGTERM (graceful shutdown dari kubelet)
    log.info("SIGTERM diterima, model-service %s berhenti dengan rapi", POD_NAME)


app = FastAPI(title="EcoSort model-service", version=APP_VERSION, lifespan=lifespan)


@app.get("/health")
def health():
    if state["model"] is None:
        return JSONResponse(status_code=503, content={"status": "model_not_loaded"})
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "pod": POD_NAME,
        "version": APP_VERSION,
        "env": APP_ENV,
        "classes": CLASSES,
        "torch_threads": torch.get_num_threads(),
        "model_loaded": state["model"] is not None,
    }


# Endpoint sengaja dibuat `def` (bukan async): FastAPI menjalankannya di threadpool
# sehingga inferensi yang berat CPU tidak memblokir event loop.
@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model belum siap")

    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="File kosong")
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Ukuran file melebihi {MAX_IMAGE_MB} MB")

    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid")

    tensor = PREPROCESS(image).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(state["model"](tensor), dim=1)[0]
    conf, idx = torch.max(probs, dim=0)

    return {
        "label": CLASSES[int(idx)],
        "confidence": round(float(conf), 4),
        "pod": POD_NAME,
    }
