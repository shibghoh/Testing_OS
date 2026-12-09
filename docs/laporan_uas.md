# Laporan UAS — EcoSort

**Sistem Klasifikasi Citra Sampah Berbasis AI & Kubernetes**

| Nama | NIM | Peran |
|---|---|---|
| Gifari Andanu Seto | 25032014005 | Docker, Web & Backend |
| Gilbert Sande Pabida | 25032014043 | MLOps & Resource Management |
| Shibghoh Robbaani | 25032014045 | Kubernetes |
| Devain Rirung Samperuru | 25032014062 | Artificial Intelligence |

---

## 1. Pendahuluan
- Latar belakang: pemilahan sampah di sumber masih rendah; foto + AI dapat membantu.
- Tujuan: (1) klasifikasi 6 jenis sampah, (2) saran tempat pembuangan, (3) deploy andal di Kubernetes,
  (4) analisis perilaku sistem dari sudut pandang Sistem Operasi.

## 2. Arsitektur Sistem
![Arsitektur](arsitektur.png)

Jelaskan alur: Browser → frontend (NodePort 30090) → backend (ClusterIP) → model-service (ClusterIP, HPA 1–4).

## 3. Model AI
- MobileNetV2 pretrained ImageNet, fine-tune 2 tahap (freeze → unfreeze).
- Dataset TrashNet, split 80/10/10 seed 42.
- Tabel hasil: Accuracy, Macro-F1, confusion matrix (`experiments/results/confusion_matrix.png`).
- Analisis kelas yang sering tertukar (biasanya `paper` ↔ `cardboard`, `plastic` ↔ `glass`).

## 4. Kontainerisasi
- Multi-stage build: bandingkan ukuran image (`docker images`) sebelum vs sesudah.
- Non-root: buktikan dengan `docker run --rm --entrypoint id ecosort/backend:v1`.
- Tidak ada secret di image.

## 5. Orkestrasi Kubernetes
- Tabel resource requests/limits per Deployment.
- Probes: startup, readiness, liveness — fungsi masing-masing.
- HPA: grafik jumlah replika vs waktu saat load test (`kubectl get hpa -w`).

## 6. Analisis Sistem Operasi

### 6.1 Penjadwalan CPU (CFS) & CPU Throttling
**Teori singkat:** `limits.cpu` diterjemahkan menjadi kuota CFS (`cpu.max` di cgroup v2), mis.
`limits.cpu: 500m` = 50 ms CPU per periode 100 ms. Jika proses menghabiskan kuota sebelum
periode selesai, ia **di-throttle** (tidak dijadwalkan) sampai periode berikutnya → muncul sebagai
lonjakan latensi ekor (p95/p99).

**Skenario:** ubah `limits.cpu` model-service = `500m`, `1`, `2` (HPA dimatikan / min=max=1).
```bash
make loadtest IMAGE=sample.jpg REQUESTS=200 CONC=5 EXP_TAG=cpu500m
make throttle     # catat nr_periods, nr_throttled, throttled_usec
```
| limits.cpu | TORCH_NUM_THREADS | p50 (ms) | p95 (ms) | p99 (ms) | nr_throttled / nr_periods |
|---|---|---|---|---|---|
| 500m | 1 | | | | |
| 1 | 1 | | | | |
| 2 | 2 | | | | |
| 1 | 4 | | | | |

Baris terakhir menunjukkan efek *thread oversubscription*: 4 thread berebut kuota 1 CPU sehingga
kuota habis lebih cepat dalam tiap periode.

### 6.2 Manajemen Memori & OOM Killer
**Teori singkat:** `limits.memory` = `memory.max` cgroup. Jika total RSS + page cache yang tidak bisa
dibebaskan melewati batas, kernel memanggil **OOM killer** di dalam cgroup tersebut → proses
dibunuh dengan **SIGKILL (9)** → exit code **128 + 9 = 137**, status `OOMKilled`.

**Skenario:** turunkan `limits.memory` model-service ke `300Mi`, lalu kirim beberapa gambar besar.
```bash
kubectl top pods
make oom-check    # LAST_REASON=OOMKilled, EXIT=137, RESTARTS bertambah
```

### 6.3 Proses & Sinyal (SIGTERM / SIGKILL)
**Alur saat `kubectl delete pod`:**
1. Pod ditandai `Terminating`, dikeluarkan dari Endpoints Service (tidak menerima trafik baru).
2. Kubelet mengirim **SIGTERM** ke PID 1 container (uvicorn — karena `CMD` memakai *exec form*).
3. Uvicorn menyelesaikan request berjalan, memanggil `lifespan` shutdown (log
   "SIGTERM diterima ... berhenti dengan rapi").
4. Jika belum selesai dalam `terminationGracePeriodSeconds` (20 s), kubelet mengirim **SIGKILL**.
5. ReplicaSet melihat jumlah Pod < `replicas` → membuat Pod baru (**self-healing**).

```bash
make self-heal
kubectl -n ecosort logs <pod-lama> --previous   # atau lihat log sebelum Pod hilang
```
Catat waktu dari Pod dihapus sampai Pod baru `Ready` (dipengaruhi waktu muat model).

## 7. Kesimpulan & Saran

## Lampiran
- Run ID MLflow:
- Tag image:
- Tautan repository:
