# MP088 — Power Loom Output (Nagpur)

**Group:** G262  **Problem:** MP088  **Faculty:** Yadit Kumar  **Batch:** 6

| Enrolment no. | Name |
|---|---|
| S24CSEU0592 | Tanisha Kumar |
| S24CSEU0598 | Muhammad Amaan Khan |
| S24CSEU0642 | Kartik Lamba |
| S24CSEU0640 | Kartik Mahajan |

Predict `metres_per_shift` (regression, MAE) for each loom shift.

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install dvc
dvc pull    # or copy train.csv and later.csv from the zip into data/raw/
```

## Run the pipeline (from the repo root, with `src/` on the path)

```bash
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"
python -m mp088.data_checks      # stage 1: the seven data problems -> reports/findings.yaml
python -m mp088.train            # stage 2: clean, 4 settings tracked in MLflow, best -> v1 @champion
python -m mp088.monitor          # stage 4: drift (PSI), retrain v2, promote -> v2 @champion
pytest -q                        # tests (no CSVs needed)
```

`python -m mp088.train` must run on a fresh `mlflow.db` (it registers version 1).

## Layout

| Path | What |
|---|---|
| `params.yaml` | paths, cleaning rules, model settings (read by every module) |
| `src/mp088/data_checks.py` | finds the seven data problems |
| `src/mp088/cleaning.py` | fixes them (train.csv only) |
| `src/mp088/model.py` | scikit-learn pipeline: impute + scale + one-hot, then regressor |
| `src/mp088/train.py` | v1 training with MLflow tracking and registry |
| `src/mp088/monitor.py` | drift (PSI), MAE per shed, v2 retrain, promotion rule, holdout predictions |
| `app/main.py` | FastAPI: `POST /predict`, `GET /health`, JSON logs to stdout |
| `k8s/` | Deployment `mp088-api` (3 replicas) and Service `mp088-svc` (80 -> 8000) |

## Results

- v1: Ridge, validation MAE 2.33 m (best of 4 settings), registered as `mp088-loom-model` v1.
- Drift: `loom_age_yr` moved most (PSI 3.47) — looms in later.csv are 14–44 years old vs 0–30 in train.
- v1 serves `Shed 3` worst (MAE 9.68 on later.csv).
- v2 (train + first 70% of later.csv) beats v1 on the last 30%: 4.45 vs 4.97 (10.5% lower) -> **promoted**, v2 is `@champion`.

## Docker / Kubernetes

```bash
docker build -t mp088-api:1.0 .
docker run -p 8000:8000 mp088-api:1.0

# in another terminal: health check and one prediction
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"loom_age_yr": 20, "thread_count": 120, "power_cuts_min": 30, "weaver_exp_yr": 10, "humidity_pct": 60, "shift_hours": 9, "fabric": "cotton", "shed": "Shed 2"}'

# Kubernetes (after building the image)
kubectl apply -f k8s/
```
