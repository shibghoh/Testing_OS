"""
Load test EcoSort: mengukur latensi p50/p95/p99, throughput, dan distribusi Pod.

Contoh:
  python experiments/load_test.py --url http://localhost:8080/api/classify \
      --image sample.jpg --requests 300 --concurrency 10 --tag cpu-limit-1

Hasil:
  experiments/results/<tag>_raw.csv      -> latensi tiap request
  experiments/results/summary.csv        -> satu baris ringkasan per eksperimen (di-append)

Gunakan --tag berbeda untuk tiap skenario (mis. limits.cpu 500m vs 1 vs 2) agar
dampak CFS throttling terhadap p95/p99 bisa dibandingkan.
"""
import argparse
import asyncio
import csv
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


async def worker(client, url, image_bytes, filename, queue, results):
    while True:
        try:
            i = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        t0 = time.perf_counter()
        status, pod = 0, ""
        try:
            r = await client.post(url, files={"file": (filename, image_bytes, "image/jpeg")})
            status = r.status_code
            if status == 200:
                pod = r.json().get("pod", "")
        except httpx.HTTPError as e:
            status = f"ERR:{type(e).__name__}"
        results.append({"i": i, "status": status, "latency_ms": (time.perf_counter() - t0) * 1000,
                        "pod": pod, "ts": time.time()})


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080/api/classify")
    ap.add_argument("--image", required=True)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--tag", default=datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--out-dir", default="experiments/results")
    args = ap.parse_args()

    image_bytes = Path(args.image).read_bytes()
    queue = asyncio.Queue()
    for i in range(args.requests):
        queue.put_nowait(i)
    results = []

    limits = httpx.Limits(max_connections=args.concurrency)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        t_start = time.perf_counter()
        await asyncio.gather(*[worker(client, args.url, image_bytes, Path(args.image).name, queue, results)
                               for _ in range(args.concurrency)])
        duration = time.perf_counter() - t_start

    ok = [r["latency_ms"] for r in results if r["status"] == 200]
    errors = len(results) - len(ok)
    pods = Counter(r["pod"] for r in results if r["pod"])
    summary = {
        "tag": args.tag, "timestamp": datetime.now().isoformat(timespec="seconds"),
        "requests": len(results), "concurrency": args.concurrency, "errors": errors,
        "error_rate": round(errors / len(results), 4) if results else 0,
        "duration_s": round(duration, 2), "throughput_rps": round(len(results) / duration, 2),
        "mean_ms": round(statistics.mean(ok), 2) if ok else 0,
        "p50_ms": round(percentile(ok, 50), 2), "p95_ms": round(percentile(ok, 95), 2),
        "p99_ms": round(percentile(ok, 99), 2), "max_ms": round(max(ok), 2) if ok else 0,
        "pods_seen": len(pods),
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.tag}_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["i", "status", "latency_ms", "pod", "ts"])
        w.writeheader()
        w.writerows(sorted(results, key=lambda r: r["i"]))
    summary_path = out / "summary.csv"
    new = not summary_path.exists()
    with open(summary_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)

    print("\n=== Ringkasan load test ===")
    for k, v in summary.items():
        print(f"{k:>15}: {v}")
    print("\nDistribusi request per Pod model-service:")
    for pod, n in pods.most_common():
        print(f"  {pod}: {n}")
    print(f"\nTersimpan di {out}/")


if __name__ == "__main__":
    asyncio.run(main())
