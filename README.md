# InternAlign AI – End-to-End MLOps Platform

A single student-facing Streamlit internship recommendation application with an MLOps toolchain. The CSV datasets in `data/` are generated synthetic demo data, not live vacancies or actual hiring outcomes. Model scores are illustrative and must not be interpreted as probability of getting hired.

## Architecture

- **Streamlit**: student-facing application and recommendations.
- **scikit-learn**: Logistic Regression suitability demonstration.
- **MLflow Tracking + Model Registry**: parameters, metrics, artifacts and registered model versions.
- **DVC**: dataset and pipeline versioning.
- **FastAPI**: independent model-serving API (`/health`, `/predict`, `/model-info`, `/metrics`).
- **Docker / Compose**: multi-container local deployment.
- **Prometheus + Grafana**: request counts, latency and prediction monitoring.
- **Prefect**: orchestrated validation and training flow.
- **Pytest + GitHub Actions**: automated quality checks and image build.
- **Drift check**: simple PSI-based demonstration.

## 1. Local setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pipelines.validate_data
python -m pipelines.train
streamlit run app.py
```

Open the Streamlit URL printed in the terminal. The model training command logs an MLflow run locally to `mlruns/` unless `MLFLOW_TRACKING_URI` is set.

## 2. MLflow UI and registry

In a second terminal, run:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

To train against the tracking server, set the environment variable before training:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m pipelines.train
python -m pipelines.model_registry
```

The registration gate is a configurable F1 threshold (`MODEL_F1_GATE`, default 0.50). Because the data is synthetic, passing this gate only demonstrates the workflow; it is not evidence of real-world model quality.

## 3. Run the full container stack

Make sure Docker Desktop is running, then execute:

```powershell
docker compose up --build -d
docker compose ps
```

Services:

| Service | URL |
|---|---|
| Streamlit | http://localhost:8501 |
| FastAPI docs | http://localhost:8000/docs |
| FastAPI metrics | http://localhost:8000/metrics |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin) |

Train using the container network so the run is logged to the MLflow service:

```powershell
docker compose run --rm -e MLFLOW_TRACKING_URI=http://mlflow:5000 web python -m pipelines.train
```

Stop services with `docker compose down`. Persistent MLflow and Grafana data are stored in named Docker volumes. Change the default Grafana password before exposing it beyond localhost.

## 4. DVC data versioning

```powershell
dvc init
dvc add data/ml_training_data.csv
dvc add data/internships.csv
git add .dvc .dvcignore data/*.dvc dvc.yaml
git commit -m "Track InternAlign datasets with DVC"
```

For collaboration, configure a DVC remote (for example, an organization-approved S3/Azure/GCS bucket) before pushing data. Do not commit credentials.

Run the pipeline with `dvc repro`; inspect metrics with `dvc metrics show`.

## 5. Prefect orchestration

```powershell
python -m pipelines.prefect_flow
```

This executes the validation/training workflow locally. For a scheduled production deployment, configure a Prefect server/work pool separately.

## 6. API

Train a model first, then run:

```powershell
uvicorn api.main:app --reload --port 8000
```

Test `/health`, `/docs`, `/predict`, and `/metrics`. Example JSON for `/predict`:

```json
{"skill_match":82,"domain_match":0.9,"degree_match":1,"year_match":1,"experience_match":1}
```

## 7. Tests and CI

```powershell
pytest -q
```

GitHub Actions runs tests, data validation and a Docker image build on pushes and pull requests. Add repository secrets and a deployment job only when a real deployment target is selected.

## 8. Monitoring and drift

- Prometheus scrapes the FastAPI `/metrics` endpoint.
- Grafana is preconfigured with a Prometheus datasource and a starter dashboard.
- Run `python -m monitoring.drift_check` for the included synthetic PSI drift demonstration.

## 9. Model rollback

After training against MLflow, identify a previous run ID in the MLflow UI and restore it to the API's stable model path:

```powershell
python -m pipelines.rollback_model --run-id YOUR_PREVIOUS_RUN_ID
```

Restart the API container/process after replacing the artifact. For real production use, implement a staged canary/blue-green rollout and an approval gate before switching traffic.

## Important limitations

This is an educational local MLOps implementation. It demonstrates the tooling and lifecycle, but does not constitute a production-secure deployment. Synthetic labels are generated for software testing; no real hiring data is used. Do not claim real hiring accuracy or probability. Secure credentials, configure remote DVC storage, add authentication/TLS, and validate on representative consented data before real use.
