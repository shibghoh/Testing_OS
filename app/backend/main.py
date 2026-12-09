"""
EcoSort backend (API gateway)
-----------------------------
  GET  /health    -> 200 {"status": "ok"}
  POST /classify  -> multipart/form-data field `file`
                     -> kelas, confidence, saran pembuangan, latensi, pod
  GET  /stats     -> total_requests, total_errors, avg_latency_ms

Backend TIDAK memuat model. Ia memvalidasi foto, meneruskannya ke
model-service lewat DNS internal Kubernetes, lalu menambahkan saran pembuangan.
"""
import logging
import os
import socket
import threading
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile

MODEL_SERVICE_URL = os.getenv("MODEL_SERVICE_URL", "http://model-service:8000").rstrip("/")
APP_VERSION = os.getenv("APP_VERSION", "v1")
APP_ENV = os.getenv("APP_ENV", "production")
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "5"))
MODEL_TIMEOUT_S = float(os.getenv("MODEL_TIMEOUT_S", "30"))
LOW_CONFIDENCE = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.5"))
POD_NAME = os.getenv("HOSTNAME", socket.gethostname())

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("backend")

# Tanda tangan byte (magic number) format gambar yang diizinkan.
# Lebih aman daripada hanya percaya pada Content-Type dari browser.
MAGIC = {
    "jpeg": [b"\xff\xd8\xff"],
    "png": [b"\x89PNG\r\n\x1a\n"],
    "webp": [b"RIFF"],  # dicek lanjut: byte 8..12 == b"WEBP"
}

# Saran pembuangan, mengacu pada pewadahan sampah terpilah di Indonesia
# (Permen PU No. 03/PRT/M/2013): biru = daur ulang, kuning = guna ulang,
# abu-abu = residu.
DISPOSAL = {
    "cardboard": {
        "nama": "Kardus",
        "tempat": "Tempat sampah BIRU (daur ulang kertas)",
        "warna": "blue",
        "tips": "Lipat/pipihkan kardus dan pastikan kering serta tidak berminyak.",
    },
    "paper": {
        "nama": "Kertas",
        "tempat": "Tempat sampah BIRU (daur ulang kertas)",
        "warna": "blue",
        "tips": "Kertas basah, berminyak, atau tisu bekas masuk ke residu.",
    },
    "glass": {
        "nama": "Kaca",
        "tempat": "Tempat sampah KUNING (anorganik / guna ulang)",
        "warna": "yellow",
        "tips": "Bilas botol/toples. Bungkus pecahan kaca agar petugas tidak terluka.",
    },
    "metal": {
        "nama": "Logam",
        "tempat": "Tempat sampah KUNING (anorganik / guna ulang)",
        "warna": "yellow",
        "tips": "Bilas kaleng dan pipihkan. Kaleng aerosol diperlakukan sebagai B3.",
    },
    "plastic": {
        "nama": "Plastik",
        "tempat": "Tempat sampah KUNING (anorganik / guna ulang)",
        "warna": "yellow",
        "tips": "Bilas dan keringkan. Kumpulkan botol PET untuk bank sampah.",
    },
    "trash": {
        "nama": "Residu",
        "tempat": "Tempat sampah ABU-ABU (residu)",
        "warna": "gray",
        "tips": "Sampah yang tidak bisa didaur ulang (popok, puntung rokok, styrofoam kotor).",
    },
}


class Stats:
    """Statistik in-memory per Pod (thread-safe). Hilang jika Pod di-restart."""

    def __init__(self):
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_errors = 0
        self._latency_sum_ms = 0.0
        self._success = 0
        self.started_at = time.time()

    def record(self, latency_ms: float | None, error: bool):
        with self._lock:
            self.total_requests += 1
            if error:
                self.total_errors += 1
            elif latency_ms is not None:
                self._success += 1
                self._latency_sum_ms += latency_ms

    def snapshot(self) -> dict:
        with self._lock:
            avg = self._latency_sum_ms / self._success if self._success else 0.0
            return {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "avg_latency_ms": round(avg, 2),
                "backend_pod": POD_NAME,
                "uptime_s": round(time.time() - self.started_at, 1),
            }


stats = Stats()
clients: dict[str, httpx.AsyncClient] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Satu client dipakai ulang -> koneksi TCP di-pool (keep-alive)
    clients["model"] = httpx.AsyncClient(base_url=MODEL_SERVICE_URL, timeout=MODEL_TIMEOUT_S)
    log.info("Backend %s siap, model-service = %s", POD_NAME, MODEL_SERVICE_URL)
    yield
    await clients["model"].aclose()
    log.info("SIGTERM diterima, backend %s berhenti dengan rapi", POD_NAME)


app = FastAPI(title="EcoSort backend", version=APP_VERSION, lifespan=lifespan)


def detect_image_type(head: bytes) -> str | None:
    for kind, sigs in MAGIC.items():
        for sig in sigs:
            if head.startswith(sig):
                if kind == "webp" and head[8:12] != b"WEBP":
                    continue
                return kind
    return None


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats")
async def get_stats():
    return stats.snapshot()


@app.post("/classify")
async def classify(file: UploadFile = File(...)):
    t0 = time.perf_counter()
    try:
        data = await file.read()

        # --- Validasi foto -------------------------------------------------
        if not data:
            raise HTTPException(status_code=400, detail="File kosong.")
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"Ukuran foto maksimal {MAX_UPLOAD_MB:g} MB.")
        kind = detect_image_type(data[:16])
        if kind is None:
            raise HTTPException(status_code=415, detail="Format harus JPG, PNG, atau WEBP.")

        # --- Teruskan ke model-service (DNS internal Kubernetes) -------------
        try:
            resp = await clients["model"].post(
                "/predict",
                files={"file": (file.filename or f"upload.{kind}", data, f"image/{kind}")},
            )
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="model-service timeout.")
        except httpx.HTTPError as e:
            log.error("Gagal menghubungi model-service: %s", e)
            raise HTTPException(status_code=503, detail="model-service tidak dapat dihubungi.")

        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text) if resp.headers.get(
                "content-type", "").startswith("application/json") else resp.text
            code = resp.status_code if resp.status_code < 500 else 502
            raise HTTPException(status_code=code, detail=f"model-service: {detail}")

        pred = resp.json()
        label = pred["label"]
        confidence = float(pred["confidence"])
        info = DISPOSAL.get(label, DISPOSAL["trash"])
        latency_ms = (time.perf_counter() - t0) * 1000

        stats.record(latency_ms, error=False)
        return {
            "label": label,
            "nama": info["nama"],
            "confidence": round(confidence, 4),
            "low_confidence": confidence < LOW_CONFIDENCE,
            "saran": {"tempat": info["tempat"], "warna": info["warna"], "tips": info["tips"]},
            "latency_ms": round(latency_ms, 2),
            "pod": pred.get("pod"),
            "backend_pod": POD_NAME,
            "version": APP_VERSION,
        }
    except HTTPException:
        stats.record(None, error=True)
        raise
    except Exception:
        stats.record(None, error=True)
        log.exception("Error tak terduga di /classify")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal.")
