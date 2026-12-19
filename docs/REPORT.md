# Heart Disease Risk Prediction: End-to-End MLOps Pipeline

**Course:** Machine Learning Operations (AIMLCZG523), Assignment 01
**Student:** _name, BITS ID_
**Repository:** _https://github.com/your-username/heart-disease-mlops_
**API access:** local Minikube, see section 9

> Draft. Replace the _italic placeholders_, add your screenshots where marked, then export to PDF or DOCX (10 pages).

## 1. Overview

The goal is a classifier that predicts the presence of heart disease from 13 routine clinical measurements, delivered as a containerised, monitored API with an automated build-test-train-deploy pipeline. Every component is open source and the whole system runs on a laptop: scikit-learn for modelling, MLflow for tracking, FastAPI for serving, Docker and Minikube for deployment, Prometheus and Grafana for monitoring, GitHub Actions for CI/CD.

## 2. Architecture

![Architecture](architecture.png)

Training produces one artefact, a scikit-learn `Pipeline` that contains imputation, scaling, encoding and the classifier. The same file is logged to MLflow, copied into the Docker image and loaded by the API, so training and serving cannot apply different preprocessing.

## 3. Data acquisition and EDA

**Source.** UCI Heart Disease, Cleveland subset (`processed.cleveland.data`): 303 patients, 13 features, target `num` in 0-4. `scripts/download_data.py` downloads the file from the UCI server (with a mirror as fallback) and verifies a SHA-256 checksum, so every run starts from identical bytes.

**Cleaning** (`src/data.py`). `?` is parsed as missing; all columns are converted to numeric; `num` is binarised (0 = no disease, 1-4 = disease); values outside physiological ranges or outside the documented category codes are set to missing; exact duplicates are dropped. Missing values are not filled at this stage.

**Findings** (`notebooks/01_eda.ipynb`, figures in `reports/figures/`).

| Finding | Evidence | Decision |
|---|---|---|
| 6 missing values: `ca` (4), `thal` (2) | fig. 01 | impute inside the pipeline, keep all rows |
| Classes near balanced: 164 vs 139 (54% / 46%) | fig. 02 | no resampling; stratified splits |
| Disease patients are older, reach lower max heart rate, show larger ST depression | fig. 03, 07 | keep all continuous features |
| `chol` and `trestbps` separate the classes weakly | fig. 03, 06 | kept; regularisation handles weak features |
| `cp`=4, `exang`=1, `ca`>0, `thal` 6/7 raise the disease rate sharply | fig. 04 | one-hot encode nominal codes |
| Strongest feature-feature correlation is `oldpeak`-`slope` (0.59) | fig. 05 | no feature dropped for collinearity |

![Class balance](../reports/figures/02_class_balance.png)
![Histograms](../reports/figures/03_numeric_histograms.png)
![Correlation heatmap](../reports/figures/05_correlation_heatmap.png)

## 4. Feature engineering and model development

**Preprocessing** (`src/features.py`), a `ColumnTransformer`:

- numeric (`age, trestbps, chol, thalach, oldpeak, ca`): median imputation, then `StandardScaler`
- nominal (`cp, restecg, slope, thal`): most-frequent imputation, then one-hot encoding with fixed category lists
- binary (`sex, fbs, exang`): most-frequent imputation, passed through

Imputation is inside the pipeline so that it is fitted on training folds only during cross-validation.

**Protocol.** Stratified 80/20 split (242 train, 61 test, seed 42). On the training split, `GridSearchCV` with 5-fold stratified CV, scoring accuracy, precision, recall, F1 and ROC-AUC, refitting on ROC-AUC.

| Model | Grid | Best parameters |
|---|---|---|
| Logistic regression | `alpha` in 7 values (100 … 0.1), `class_weight` None/balanced: 14 points | `alpha`=3.0 (C ≈ 0.33), no class weighting |
| Random forest | trees 200/400, depth 3/5/None, min leaf 1/3/5, max features sqrt/0.5: 36 points | 200 trees, depth 5, min leaf 3, sqrt |
| Gradient boosting | trees 100/200, learning rate 0.03/0.1, depth 2/3, subsample 0.8/1.0: 16 points | 100 trees, lr 0.03, depth 2, subsample 0.8 |

**Results.**

| Model | CV acc. | CV prec. | CV recall | CV F1 | CV ROC-AUC | Test acc. | Test prec. | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.843 | 0.878 | 0.774 | 0.819 | **0.909** | 0.885 | 0.839 | 0.929 | 0.881 | 0.959 |
| Random forest | 0.826 | 0.835 | 0.792 | 0.805 | 0.900 | 0.885 | 0.839 | 0.929 | 0.881 | 0.951 |
| Gradient boosting | 0.822 | 0.851 | 0.756 | 0.795 | 0.884 | 0.902 | 0.867 | 0.929 | 0.897 | 0.960 |

![ROC comparison](../reports/figures/roc_comparison.png)

**Selection.** Logistic regression is chosen because it has the best cross-validated ROC-AUC and the lowest variance across folds (std 0.018). Gradient boosting scores one more test patient correctly, but with 61 test patients that is 1.6 accuracy points and not a reliable difference; choosing on the test set would also make the test estimate optimistic. A linear model is in addition the easiest to explain to clinicians. All tree models prefer shallow, heavily regularised settings, which is consistent with a 303-row data set.

**Limitations.** One hospital, 303 patients, collected in the 1980s; CV recall is 0.77 at the default 0.5 threshold, so a screening deployment would lower the threshold. The model is a course exercise, not a diagnostic tool.

## 5. Experiment tracking

MLflow with a local SQLite backend (`mlflow.db`) and file artefact store (`mlruns/`). One training command produces 69 runs:

- 3 parent runs (one per model): best parameters, CV means and standard deviations, test metrics, confusion matrix, ROC curve, feature-weight plot, classification report, full CV results table, and the fitted pipeline with signature and input example
- 66 nested runs, one per grid point, with parameters and CV metrics
- the selected run is tagged `selected=true` and registered as `heart-disease-classifier`

_Screenshot: MLflow experiment view. Screenshot: one run's artefacts. Screenshot: registered model._

## 6. Packaging and reproducibility

- `models/model.joblib` is the complete pipeline; `models/metadata.json` records model name and version, MLflow run id, parameters, metrics, feature order, training ranges and library versions
- all dependencies are pinned in `requirements.txt`; the image uses the subset `requirements-serve.txt`, and a unit test fails if the two files disagree on any version
- fixed seeds for the split, the CV folds and the tree models; checksum-verified data
- verified from a clean virtual environment: install, lint, tests, data, training, inference

## 7. CI/CD and automated testing

**Tests** (`tests/`, 33 tests, 89% coverage): raw-file parsing, cleaning rules, preprocessing output shape and scaling, unknown categories, model round-trip through joblib, the prediction contract, a full quick training run against a temporary MLflow store, and the API (valid, partial and invalid payloads, metrics endpoint).

**Workflow** (`.github/workflows/ci.yml`): `lint-and-test` (Linux and Windows) → `train` → `docker` → `deploy-minikube`. Each job depends on the previous one, so a lint or test failure stops the pipeline before anything is trained or built. Artefacts per run: JUnit and coverage XML, the trained model, the MLflow store, reports and the training log; the model comparison table is written to the run summary. On `main` the image is pushed to GitHub Container Registry.

_Screenshot: green run with four jobs. Screenshot: artefacts and summary table. Screenshot: red run on a failing test._

## 8. Containerisation

`python:3.13-slim` base, runtime dependencies only, non-root user, `HEALTHCHECK` on `/health`. The API exposes `POST /predict` (JSON in; prediction, label, confidence and disease probability out), `/health`, `/ready`, `/model-info`, `/metrics` and Swagger UI at `/docs`. Inputs are validated by a Pydantic schema; invalid values return HTTP 422.

_Screenshot: docker build, docker run and curl /predict._

## 9. Deployment on Minikube

`kubectl apply -k k8s/` creates, in namespace `heart-mlops`:

- `Deployment heart-api`: 2 replicas, rolling update with zero unavailable, readiness (`/ready`) and liveness (`/health`) probes, resource requests and limits, non-root
- `Service heart-api`: type LoadBalancer on port 8080 (external IP through `minikube tunnel`)
- `Ingress heart-api`: host `heart.local` through the NGINX ingress add-on
- Prometheus and Grafana (section 10)

Access instructions are in the README, Part C.

_Screenshot: kubectl get pods,svc,ingress. Screenshot: /predict through the LoadBalancer and the Ingress. Screenshot: Swagger UI._

## 10. Monitoring and logging

**Logging.** Middleware writes one JSON line per request (request id, method, path, status, duration, client) and one per prediction (inputs, output, probability) to stdout, readable with `kubectl logs`.

**Metrics.** Prometheus discovers the API pods through the Kubernetes API and scrapes each replica every 10 s. Besides request rate, errors and latency, the API exports two model-level signals: the distribution of predicted probabilities (prediction drift) and a counter of inputs outside the training min/max per feature (data drift). Three alert rules are defined: API down, 5xx share above 5%, p95 latency above 500 ms.

**Dashboard.** Grafana is provisioned with the datasource and a 12-panel dashboard.

_Screenshot: Prometheus targets. Screenshot: Grafana dashboard under load. Screenshot: kubectl logs._

## 11. Setup instructions

The project runs unchanged on Windows 10/11 and Linux. `scripts/setup_linux.sh` and `scripts/setup_windows.ps1` install the tools and create the environment; `python manage.py all` then runs data → train → test → docker → deploy → smoke test with identical commands on both. CI runs the lint and test job on `ubuntu-latest` and `windows-latest`. Full instructions: `README.md` Part A (tools, Minikube, GitHub), Part B (local run), Part C (deployment), Part D (monitoring).

## 12. References

- Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- Documentation: scikit-learn, MLflow, FastAPI, Prometheus, Grafana, Minikube, GitHub Actions
