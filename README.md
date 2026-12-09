# EcoSort — Sistem Klasifikasi Citra Sampah Berbasis AI & Kubernetes

EcoSort adalah aplikasi web berbasis microservices untuk mengenali jenis sampah dari foto menggunakan
model Deep Learning (MobileNetV2 yang di-fine-tune pada dataset TrashNet), lengkap dengan saran tempat
pembuangannya. Seluruh layanan dikontainerisasi menggunakan Docker dan diorkestrasi menggunakan
Kubernetes, dengan analisis dari sudut pandang Sistem Operasi.

## 👥 Tim Pengembang & Pembagian Peran

| No | Nama Anggota | NIM | Peran & Tanggung Jawab Utama | Folder Kerja Utama |
|---|---|---|---|---|
| 1 | Gifari Andanu Seto | 25032014005 | **Docker, Web & Backend:** Dockerfile (multi-stage, non-root), docker-compose.yml, push image ke registry, layanan frontend & backend. | `app/frontend/`, `app/backend/`, `docker/` |
| 2 | Gilbert Sande Pabida | 25032014043 | **MLOps & Resource Management:** MLflow, versioning model/data, Makefile, monitoring, profiling, load test, analisis Sistem Operasi. | `mlops/`, `experiments/`, `Makefile`, `docs/` |
| 3 | Shibghoh Robbaani | 25032014045 | **Kubernetes:** manifest YAML (Namespace, ConfigMap, Secret, Deployment, Service, Probes, HPA) dan demonstrasi self-healing. | `k8s/` |
| 4 | Devain Rirung Samperuru | 25032014062 | **Artificial Intelligence:** dataset TrashNet, training/evaluasi MobileNetV2 (`model.pth`), REST API model-service. | `model/`, `app/model-service/` |

## 🏗️ Arsitektur Sistem & Pilar Konsep

### 1. Artificial Intelligence (Self-Hosted Model)
- **Arsitektur:** MobileNetV2 (pretrained dari `torchvision.models`, BSD-3-Clause), fine-tune dengan PyTorch CPU.
- **Dataset:** TrashNet — 6 kelas: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.
- **Deployment:** model dimuat **sekali saat startup** di layanan mandiri (`model-service`), tanpa API pihak ketiga.

### 2. Kontainerisasi (Docker)
- Tiap layanan punya Dockerfile **multi-stage** untuk memperkecil image.
- Semua kontainer berjalan sebagai **non-root** (`appuser` UID 10001 / `nginx` UID 101); tidak ada secret di image.

### 3. Orkestrasi (Kubernetes)
| Layanan | Teknologi | Service | Catatan |
|---|---|---|---|
| `frontend` | Nginx | **NodePort 30090** | Satu-satunya pintu masuk; reverse proxy `/api/` → backend |
| `backend` | FastAPI | ClusterIP :8000 | Validasi foto, saran pembuangan, statistik |
| `model-service` | FastAPI + PyTorch | ClusterIP :8000 | **HPA** min 1, max 4, target CPU 50% |

Setiap Deployment memakai `readinessProbe` & `livenessProbe` di `/health` (model-service juga `startupProbe`) dan didukung self-healing ReplicaSet.

### 4. MLOps & Resource Management (Sistem Operasi)
- **Tracking & reproduksibilitas:** MLflow (parameter, metrik, artefak) + `model/split.json` + Makefile.
- **CFS & CPU throttling:** dampak `limits.cpu` pada p95/p99 dan berkas cgroup `cpu.stat` (`make throttle`).
- **Memori & OOM Killer:** kejadian `OOMKilled` (exit code 137) saat melebihi `limits.memory` (`make oom-check`).
- **Proses & sinyal:** SIGTERM → graceful shutdown → SIGKILL setelah grace period (`make self-heal`).

## 📁 Struktur Repository
```
ecosort/
├── .github/workflows/ci.yml       # Validasi CI otomatis
├── app/
│   ├── frontend/                  # index.html, default.conf (Nginx)
│   ├── backend/                   # main.py, requirements.txt
│   └── model-service/             # main.py, model.pth, requirements.txt
├── docker/                        # Dockerfile.{frontend,backend,model}, docker-compose.yml
├── k8s/                           # 00-namespace … 40-hpa
├── model/                         # train.py, evaluate.py, requirements.txt, README.md
├── mlops/mlflow_config.md
├── experiments/                   # load_test.py, results/
├── docs/                          # arsitektur.png, laporan_uas.md
├── .dockerignore  .gitignore  LICENSE  Makefile  README.md
```

## 🔌 Kontrak Penghubung Antar-Service

### 1. Alur komunikasi (Kubernetes DNS, tanpa IP statis)
```
[Browser] ──► [Service: frontend (NodePort :30090 → 80 → 8080)]
                   │  proxy_pass /api/ -> http://backend:8000/
                   ▼
              [Service: backend (ClusterIP :8000)]
                   │  HTTP POST -> http://model-service:8000/predict
                   ▼
              [Service: model-service (ClusterIP :8000)] (HPA 1-4 Pod)
```

### 2. Variabel lingkungan (`k8s/01-config.yaml`)
| Nama Variabel | Nilai Default / ConfigMap | Dipakai Oleh | Keterangan |
|---|---|---|---|
| `MODEL_SERVICE_URL` | `http://model-service:8000` | backend | DNS internal service model |
| `MODEL_PATH` | `/app/model.pth` | model-service | Path bobot model |
| `APP_VERSION` | `v1` | backend, model-service | Versi rilis |
| `APP_ENV` | `production` | backend, model-service | Lingkungan deployment |
| `TORCH_NUM_THREADS` | `1` | model-service | Jumlah thread inferensi (eksperimen CFS) |
| `MAX_UPLOAD_MB` | `5` | backend, model-service | Batas ukuran foto |
| `LOW_CONFIDENCE_THRESHOLD` | `0.5` | backend | Di bawah ini UI memberi peringatan |

### 3. Spesifikasi endpoint
| Service | Endpoint | Input | Output |
|---|---|---|---|
| backend & model-service | `GET /health` | – | `200 {"status": "ok"}` (model-service `503` jika model belum dimuat) |
| model-service | `POST /predict` | multipart field `file` | `{"label": "plastic", "confidence": 0.9412, "pod": "model-service-7d8f9b-abcde"}` |
| backend | `POST /classify` | multipart field `file` | label, nama, confidence, saran (tempat, warna, tips), latency_ms, pod, backend_pod |
| backend | `GET /stats` | – | `total_requests`, `total_errors`, `avg_latency_ms` |

## 🚀 Cara Menjalankan

### 0. Siapkan model (wajib sekali)
`model.pth` dihasilkan dari training (lihat [`model/README.md`](model/README.md)):
```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r model/requirements.txt
make train && make evaluate        # -> app/model-service/model.pth
```

### A. Alur kolaborasi Git
```bash
git pull origin main               # sebelum mulai kerja
# kerjakan hanya di folder tanggung jawab masing-masing
git add . && git commit -m "Deskripsi singkat perubahan" && git push origin main
```

### B. Lokal dengan Docker Compose
```bash
docker compose -f docker/docker-compose.yml up --build     # atau: make compose-up
```
Buka http://localhost:8080.

### C. Kubernetes (minikube)
```bash
minikube start --memory=3072mb --cpus=2
minikube addons enable metrics-server

eval $(minikube docker-env)        # build langsung ke Docker daemon minikube
make build

make deploy                        # kubectl apply -f k8s/ + tunggu rollout
kubectl config set-context --current --namespace=ecosort
kubectl get pods,svc,hpa

make port-forward                  # kubectl port-forward service/frontend 8080:80
```
Buka http://localhost:8080 (atau Web Preview port 8080 di Google Cloud Shell).
Alternatif: `minikube service frontend -n ecosort`.

### D. Pengujian & demonstrasi UAS
```bash
make self-heal                     # hapus Pod model-service, pantau pembuatan ulang
make loadtest IMAGE=sample.jpg REQUESTS=300 CONC=10 EXP_TAG=baseline
make top                           # kubectl top pods
make hpa                           # kubectl get hpa -w
make throttle                      # cgroup cpu.stat
make oom-check                     # OOMKilled / exit code 137
```
Ketik `make help` untuk daftar lengkap perintah.
