# Heart Disease Risk Prediction: end-to-end MLOps pipeline

MLOps (AIMLCZG523) Assignment 01. A classifier for the UCI Heart Disease dataset, taken from raw data to a monitored API on Kubernetes using only open-source tools.

| Stage | Tool |
|---|---|
| Data, EDA | pandas, seaborn, Jupyter |
| Models | scikit-learn `Pipeline` + `GridSearchCV` (logistic regression, random forest, gradient boosting) |
| Experiment tracking, registry | MLflow (local SQLite store) |
| API | FastAPI + Uvicorn |
| Tests, lint | pytest, ruff |
| CI/CD | GitHub Actions |
| Container | Docker |
| Deployment | Minikube (Deployment, LoadBalancer Service, NGINX Ingress) |
| Platforms | Windows 10/11 and Linux (Ubuntu/Debian VM); the same commands on both |
| Monitoring | Prometheus + Grafana, JSON request logs |

![Architecture](docs/architecture.png)

## Repository layout

```
├── .github/workflows/ci.yml     CI/CD: lint + test (Linux and Windows) → train → docker → deploy to Minikube
├── api/                         FastAPI service (app.py, schemas.py)
├── data/raw, data/processed     original UCI file and cleaned CSV
├── docs/                        report draft, architecture diagram
├── k8s/                         kustomize root: app/ and monitoring/ manifests
├── notebooks/                   01_eda, 02_training_and_inference (executed)
├── reports/                     model comparison, metrics, EDA figures
├── scripts/                     setup_linux.sh, setup_windows.ps1, download_data.py, load_test.py
├── screenshots/                 put your report screenshots here
├── src/                         config, data, features, eda, train, evaluate, predict
├── tests/                       unit tests (data, features, model, API)
├── manage.py                    one command runner for every OS
├── Dockerfile
├── requirements.txt             full environment
├── requirements-serve.txt       runtime subset used in the image
└── requirements-dev.txt         + pytest, ruff, Jupyter
```

**Trained model included.** `models/model.joblib` and `models/metadata.json` are committed, so `serve`, `docker` and `deploy` work straight after setup. `python manage.py train` retrains and overwrites them (about one minute) and is needed once to populate the MLflow UI.

**Requirements:** Python 3.12 or 3.13, Docker, Minikube, kubectl, Git. About 4 GB of free RAM for the cluster.

---

## Quick start

### Linux (Ubuntu / Debian, including a lab VM)

```bash
git clone https://github.com/<your-username>/heart-disease-mlops.git
cd heart-disease-mlops
bash scripts/setup_linux.sh      # Docker, kubectl, Minikube, .venv  (needs sudo)
newgrp docker                    # only if the script says you were added to the docker group
source .venv/bin/activate
python manage.py all             # data → train → test → docker → deploy → smoke test
```

### Windows 10/11 (PowerShell)

```powershell
git clone https://github.com/<your-username>/heart-disease-mlops.git
cd heart-disease-mlops
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# open a new terminal if tools were installed, and start Docker Desktop
.venv\Scripts\Activate.ps1
python manage.py all
```

From here on, **every `python manage.py ...` command is identical on Windows and Linux.** Where a raw command differs between the two, both are shown.

| Command | What it does |
|---|---|
| `python manage.py data` | download + verify the dataset, clean it, write EDA figures |
| `python manage.py train` | grid search, MLflow tracking, save `models/model.joblib` |
| `python manage.py test` | `ruff check` and `pytest --cov` |
| `python manage.py serve` | run the API locally on port 8000 |
| `python manage.py mlflow` | MLflow UI on http://127.0.0.1:5000 |
| `python manage.py docker` | build the image, run it, call `/predict`, remove the container |
| `python manage.py deploy` | start Minikube if needed, enable ingress, build the image inside it, apply `k8s/` |
| `python manage.py smoke` | call `/health` and `/predict` on the deployed API |
| `python manage.py load` | send 300 mixed requests to the deployed API |
| `python manage.py monitor` | port-forward API :8080, Grafana :3000, Prometheus :9090 |
| `python manage.py status` | pods, services, ingress |
| `python manage.py destroy` | delete everything that `deploy` created |

`smoke`, `load` and `monitor` reach the cluster through `kubectl port-forward`, so they need neither `minikube tunnel` nor a hosts entry and behave the same everywhere.

---

## Part A. Infrastructure setup in detail

The setup scripts do all of this; the manual steps are here in case you want to run them yourself or the script cannot be used.

### A1. Tools

**Linux**

```bash
sudo apt-get update && sudo apt-get install -y curl git python3 python3-venv
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker
curl -LO "https://dl.k8s.io/release/$(curl -Ls https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
sudo install -m 0755 kubectl /usr/local/bin/kubectl
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install -m 0755 minikube-linux-amd64 /usr/local/bin/minikube
```

Run Minikube as a normal user, not as root: the docker driver refuses root.

If `python3 --version` is older than 3.12 (Ubuntu 22.04 ships 3.10), the setup script fetches Python 3.13 with [uv](https://docs.astral.sh/uv/) into `.venv` without touching the system Python. By hand: `curl -LsSf https://astral.sh/uv/install.sh | sh` then `uv venv --python 3.13 --seed .venv`.

**Windows**

```powershell
winget install -e --id Git.Git
winget install -e --id Python.Python.3.13
winget install -e --id Docker.DockerDesktop
winget install -e --id Kubernetes.minikube
winget install -e --id Kubernetes.kubectl
```

Restart the terminal and start Docker Desktop.

**Check (both)**

```
python --version        # Linux: python3 --version
docker version
minikube version
kubectl version --client
```

### A2. Python environment

| | Linux | Windows |
|---|---|---|
| create | `python3 -m venv .venv` | `python -m venv .venv` |
| activate | `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` |
| install | `pip install -r requirements-dev.txt` | same |

If PowerShell refuses to run the activate script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### A3. Minikube

`python manage.py deploy` starts the cluster for you. By hand (both OS):

```
minikube start --driver=docker --cpus=2 --memory=4096
minikube addons enable ingress
kubectl get nodes
```

On a small VM lower the numbers, for example `python manage.py deploy --cpus 2 --memory 3072`.

### A4. GitHub repository

1. On github.com create an empty repository, for example `heart-disease-mlops` (no README, no .gitignore).
2. From the project folder (both OS):

```
git init -b main
git add .
git commit -m "Heart disease MLOps pipeline"
git remote add origin https://github.com/<your-username>/heart-disease-mlops.git
git push -u origin main
```

The push starts the workflow; watch it under the repository's **Actions** tab. No secrets need configuring: the image push to GitHub Container Registry uses the built-in `GITHUB_TOKEN`.

---

## Part B. Run the project locally

All commands are run from the project root with the virtual environment active. Each `manage.py` command is followed by the raw commands it runs.

### B1. Data (Task 1)

```
python manage.py data
```

```
python scripts/download_data.py     # downloads + verifies SHA-256 → data/raw/processed.cleveland.data
python -m src.data                  # cleans → data/processed/heart_clean.csv
python -m src.eda                   # EDA figures → reports/figures/
```

The raw file is also committed, so the download step reports "verified copy already present" unless you pass `--force`. For the interactive EDA: `jupyter notebook notebooks/01_eda.ipynb`.

### B2. Train, tune, track (Tasks 2 to 4)

```
python manage.py train              # = python -m src.train
```

About one minute. It prints the comparison table and writes:

- `models/model.joblib`: the full fitted pipeline (imputation, scaling, encoding, classifier)
- `models/metadata.json`: model name/version, parameters, metrics, training ranges, library versions
- `reports/model_comparison.csv`, `reports/metrics.json`, `reports/figures/roc_comparison.png`
- `mlflow.db` and `mlruns/`: every run

MLflow UI, in a second terminal, then browse to http://127.0.0.1:5000:

```
python manage.py mlflow             # = mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Experiment `heart-disease-uci` contains one parent run per model (parameters, CV and test metrics, confusion matrix, ROC curve, feature weights, classification report, the logged model) with one nested run per grid point. The winner is registered as `heart-disease-classifier` under **Models**.

Command-line inference:

```
python -m src.predict --csv data/processed/heart_clean.csv --out predictions.csv
```

### B3. Tests and lint (Task 5)

```
python manage.py test               # = ruff check .  and  pytest --cov
```

### B4. Run the API without Docker

```
python manage.py serve              # = uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Swagger UI: http://127.0.0.1:8000/docs. From another terminal:

```bash
# Linux
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @sample_request.json
```

```powershell
# Windows PowerShell (curl.exe, not the curl alias)
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@sample_request.json"
```

Response:

```json
{"prediction":1,"label":"heart_disease","confidence":0.5574,"probability_disease":0.5574,
 "model_name":"logistic_regression","model_version":"1","request_id":"..."}
```

`confidence` is the probability of the predicted class. `ca` and `thal` may be omitted or `null`; invalid values return HTTP 422.

### B5. Docker (Task 6)

The image copies the trained model from `models/`:

```
python manage.py docker
```

By hand (both OS; use `curl.exe` on Windows):

```
docker build -t heart-api:1.0.0 .
docker run --rm -d --name heart-api -p 8000:8000 heart-api:1.0.0
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @sample_request.json
docker logs heart-api
docker stop heart-api
```

---

## Part C. Deploy to Minikube (Task 7)

### C1. Deploy and verify

```
python manage.py deploy
python manage.py smoke
```

`deploy` runs, in order:

```
minikube start --driver=docker --cpus=2 --memory=4096     # only if not already running
minikube addons enable ingress
minikube image build -t heart-api:1.0.0 .
kubectl apply -k k8s/
kubectl -n heart-mlops rollout restart deployment/heart-api
kubectl -n heart-mlops rollout status deployment/heart-api
kubectl -n heart-mlops get pods,svc,ingress -o wide
```

`kubectl apply -k k8s/` creates the namespace, the API (2 replicas), the LoadBalancer Service, the Ingress, Prometheus and Grafana.

### C2. Reach it through the LoadBalancer and the Ingress

These are the two routes the assignment asks for; take your deployment screenshots here.

**Linux**

```bash
# Ingress: the Minikube node IP is reachable from the host, no hosts entry needed
curl -H "Host: heart.local" http://$(minikube ip)/health
curl -H "Host: heart.local" -X POST http://$(minikube ip)/predict \
     -H "Content-Type: application/json" -d @sample_request.json

# LoadBalancer: in a second terminal run `minikube tunnel` (asks for sudo) and leave it running
kubectl -n heart-mlops get svc heart-api          # note the EXTERNAL-IP
curl http://<EXTERNAL-IP>:8080/health
curl -X POST http://<EXTERNAL-IP>:8080/predict -H "Content-Type: application/json" -d @sample_request.json
```

To use the name in a browser on the VM: `echo "$(minikube ip) heart.local" | sudo tee -a /etc/hosts`, then open http://heart.local/docs.

**Windows**

Open a second terminal **as Administrator**, run `minikube tunnel` and leave it running. With the docker driver on Windows the tunnel publishes both routes on `127.0.0.1`.

```powershell
# LoadBalancer
curl.exe http://127.0.0.1:8080/health
curl.exe -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d "@sample_request.json"

# Ingress, without editing the hosts file
curl.exe -H "Host: heart.local" -X POST http://127.0.0.1/predict -H "Content-Type: application/json" -d "@sample_request.json"
```

To use the name in a browser, add `127.0.0.1 heart.local` to `C:\Windows\System32\drivers\etc\hosts` (Notepad as Administrator), then open http://heart.local/docs.

**Either OS, if a route is blocked:** `python manage.py monitor` forwards the API to http://127.0.0.1:8080.

### C3. Redeploy after a change

```
python manage.py train
python manage.py deploy
```

### C4. Tear down

```
python manage.py destroy            # = kubectl delete -k k8s/
minikube stop                       # or: minikube delete
```

---

## Part D. Monitoring and logging (Task 8)

```
python manage.py load               # traffic: valid requests, some out-of-range inputs, some invalid
python manage.py monitor            # leave running; Ctrl+C to stop
```

`monitor` prints the three addresses:

- **Grafana** http://127.0.0.1:3000, login `admin` / `admin`. The **Heart Disease API** dashboard opens as the home page: pods up, request rate, error share, latency percentiles, predictions by class, share of positive predictions, mean predicted probability, inputs outside the training range, load per pod.
- **Prometheus** http://127.0.0.1:9090/targets lists both API pods as UP; `/alerts` shows the three alert rules.
- **API** http://127.0.0.1:8080/docs

**Working on a remote Linux VM.** If the VM has a desktop, open those addresses in the VM's own browser. If you only have a shell, use one of:

```bash
# on the VM: listen on all interfaces, then open http://<vm-ip>:3000 from your laptop (the VM firewall must allow it)
python manage.py monitor --address 0.0.0.0

# or, from your laptop: tunnel the ports over SSH and open http://127.0.0.1:3000 locally
ssh -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 -L 8080:127.0.0.1:8080 -L 5000:127.0.0.1:5000 <user>@<vm-ip>
```

**Request logs** (one JSON object per request and per prediction):

```
kubectl -n heart-mlops logs deployment/heart-api --tail=20
```

Metrics exported at `/metrics`:

| Metric | Meaning |
|---|---|
| `heart_api_requests_total{method,path,status}` | request counter |
| `heart_api_request_duration_seconds` | latency histogram |
| `heart_api_predictions_total{label}` | predictions by class |
| `heart_api_predicted_probability` | histogram of predicted risk (prediction drift) |
| `heart_api_out_of_training_range_total{feature}` | inputs outside the training min/max (data drift) |
| `heart_api_model_loaded{model_name,model_version}` | which model is being served |

---

## Part E. CI/CD (Task 5)

`.github/workflows/ci.yml` runs on every push and pull request. Each job needs the previous one, so a lint error or a failing test stops the pipeline.

| Job | What it does | Artifacts |
|---|---|---|
| `lint-and-test` | `ruff check`, `pytest` with coverage, on **ubuntu-latest and windows-latest** | `test-results-<os>` (JUnit + coverage XML) |
| `train` | download + clean data, full training with MLflow, metrics table in the run summary | `model`, `training-outputs` (MLflow store, reports, log) |
| `docker` | build image, run container, call `/predict`, show container logs; on `main` push the image to `ghcr.io/<owner>/<repo>/heart-api` | — |
| `deploy-minikube` | start Minikube on the runner, build the image, `kubectl apply -k k8s/`, wait for rollout, call `/predict` through the Service | — |

To demonstrate "pipeline fails on errors" for the report: push a branch with a deliberately broken test or an unused import, screenshot the red run, then revert.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Linux: `permission denied ... docker.sock` | you are not in the `docker` group yet: `sudo usermod -aG docker $USER`, then log out and in (or `newgrp docker`) |
| Linux: `The "docker" driver should not be used with root privileges` | run as a normal user, not with `sudo` |
| `pip` cannot find `numpy==...` or `scikit-learn==...` | Python is older than 3.12; see A1 |
| Minikube fails to start on a small VM | `minikube delete`, then `python manage.py deploy --cpus 2 --memory 3072` |
| Pods stuck in `ErrImageNeverPull` / `ImagePullBackOff` | the image is not inside Minikube: `minikube image build -t heart-api:1.0.0 .` |
| `models/model.joblib is missing` | `python manage.py train` |
| Windows: `curl` complains about `-H` | use `curl.exe`; plain `curl` is a PowerShell alias |
| Ingress returns 404 | the request needs the host name: `-H "Host: heart.local"` |

---

## Results

5-fold stratified CV on the 242-patient training split, and the 61-patient hold-out:

| Model | CV ROC-AUC | CV accuracy | CV recall | Test ROC-AUC | Test accuracy | Test recall |
|---|---|---|---|---|---|---|
| **Logistic regression** (selected) | **0.909** | 0.843 | 0.774 | 0.959 | 0.885 | 0.929 |
| Random forest | 0.900 | 0.826 | 0.792 | 0.951 | 0.885 | 0.929 |
| Gradient boosting | 0.884 | 0.822 | 0.756 | 0.960 | 0.902 | 0.929 |

The model is selected on cross-validated ROC-AUC, never on the test set. With 61 test patients, one patient is 1.6 points of accuracy, so the test-set differences between models are within noise.

## Screenshot checklist for the report

Save these into `screenshots/`:

1. MLflow experiment list with the three parent runs, and one run's metrics + artifacts page
2. MLflow registered model `heart-disease-classifier`
3. GitHub Actions: green run with all four jobs, the artifacts section, and the training summary table
4. GitHub Actions: a red run caused by a failing test
5. `docker build` + `docker run` + `curl /predict` in the terminal
6. `kubectl -n heart-mlops get pods,svc,ingress`
7. `/predict` through the LoadBalancer and through `heart.local`, and the Swagger UI
8. Prometheus targets page, Grafana dashboard with traffic
9. `kubectl logs` showing JSON request logs

## Dataset

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
