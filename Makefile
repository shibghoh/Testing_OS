# EcoSort Makefile — otomatisasi build, push, deploy, dan eksperimen OS.
# Ganti REGISTRY jika push ke Docker Hub, mis.: make push REGISTRY=docker.io/namakamu

REGISTRY  ?= ecosort
TAG       ?= v1
NS        ?= ecosort
IMAGE     ?= sample.jpg
REQUESTS  ?= 300
CONC      ?= 10
URL       ?= http://localhost:8080/api/classify
EXP_TAG   ?= run

FRONTEND_IMG := $(REGISTRY)/frontend:$(TAG)
BACKEND_IMG  := $(REGISTRY)/backend:$(TAG)
MODEL_IMG    := $(REGISTRY)/model-service:$(TAG)

.PHONY: help build build-frontend build-backend build-model push compose-up compose-down \
        deploy undeploy status logs top hpa port-forward self-heal throttle oom-check \
        train evaluate mlflow-ui loadtest clean

help: ## Tampilkan daftar perintah
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[32m%-15s\033[0m %s\n",$$1,$$2}'

# ---------- Docker ----------
build: build-frontend build-backend build-model ## Build semua image

build-frontend:
	docker build -f docker/Dockerfile.frontend -t $(FRONTEND_IMG) .
build-backend:
	docker build -f docker/Dockerfile.backend -t $(BACKEND_IMG) .
build-model:
	@test -f app/model-service/model.pth || (echo "model.pth belum ada. Jalankan 'make train' dulu." && exit 1)
	docker build -f docker/Dockerfile.model -t $(MODEL_IMG) .

push: ## Push image ke registry (set REGISTRY=...)
	docker push $(FRONTEND_IMG)
	docker push $(BACKEND_IMG)
	docker push $(MODEL_IMG)

compose-up: ## Jalankan seluruh sistem dengan Docker Compose (http://localhost:8080)
	docker compose -f docker/docker-compose.yml up --build
compose-down:
	docker compose -f docker/docker-compose.yml down

# ---------- Kubernetes ----------
deploy: ## Terapkan semua manifest k8s/
	kubectl apply -f k8s/
	kubectl -n $(NS) rollout status deploy/model-service --timeout=180s
	kubectl -n $(NS) rollout status deploy/backend --timeout=90s
	kubectl -n $(NS) rollout status deploy/frontend --timeout=90s

undeploy: ## Hapus seluruh resource EcoSort
	kubectl delete -f k8s/ --ignore-not-found

status: ## Pod, Service, HPA
	kubectl -n $(NS) get pods,svc,hpa -o wide

logs: ## Log model-service
	kubectl -n $(NS) logs -l app=model-service --tail=50 --prefix

top: ## Pemakaian CPU/memori Pod (butuh metrics-server)
	kubectl -n $(NS) top pods

hpa: ## Pantau HPA secara live
	kubectl -n $(NS) get hpa -w

port-forward: ## Buka UI di http://localhost:8080
	kubectl -n $(NS) port-forward service/frontend 8080:80

self-heal: ## Demo self-healing: hapus Pod model-service lalu pantau
	kubectl -n $(NS) delete pod -l app=model-service --wait=false
	kubectl -n $(NS) get pods -l app=model-service -w

throttle: ## Baca cgroup cpu.stat (nr_throttled, throttled_usec) tiap Pod model-service
	@for p in $$(kubectl -n $(NS) get pods -l app=model-service -o name); do \
	  echo "== $$p"; \
	  kubectl -n $(NS) exec $$p -- cat /sys/fs/cgroup/cpu.stat 2>/dev/null \
	  || kubectl -n $(NS) exec $$p -- cat /sys/fs/cgroup/cpu/cpu.stat; \
	done

oom-check: ## Tampilkan alasan terminasi terakhir & restart count (deteksi OOMKilled / 137)
	kubectl -n $(NS) get pods -l app=model-service \
	  -o custom-columns='POD:.metadata.name,RESTARTS:.status.containerStatuses[0].restartCount,LAST_REASON:.status.containerStatuses[0].lastState.terminated.reason,EXIT:.status.containerStatuses[0].lastState.terminated.exitCode'

# ---------- MLOps ----------
train: ## Fine-tune MobileNetV2 pada TrashNet (log ke MLflow)
	python model/train.py --data-dir data/dataset-resized --epochs 10

evaluate: ## Evaluasi test set (Accuracy, Macro-F1, confusion matrix)
	python model/evaluate.py

mlflow-ui: ## Buka MLflow UI di http://127.0.0.1:5000
	mlflow ui --host 127.0.0.1 --port 5000

loadtest: ## Uji beban: make loadtest IMAGE=foto.jpg REQUESTS=300 CONC=10 EXP_TAG=cpu1
	python experiments/load_test.py --url $(URL) --image $(IMAGE) \
	  --requests $(REQUESTS) --concurrency $(CONC) --tag $(EXP_TAG)

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
