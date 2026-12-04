# AEGIS — Industrial Predictive Maintenance Intelligence

**A complete, runnable research demonstration with an industrial-style responsive user interface, reproducible machine-learning pipeline, local FastAPI server, inference, CSV batch predictions, replayed sensor records, and SQLite alert logging.**

> **Research integrity warning:** The included runnable model is trained using **generated demonstration data**. Its reported performance is **not** the performance of UCI AI4I or of real factory equipment. The AI4I benchmark itself is synthetic. The sensor explorer replays CSV rows; it is **not** connected to live IoT sensors. This system does not control machinery and must not be used to make safety-critical maintenance decisions.

## Quick start (Windows)

1. Install Python 3.10–3.13 and ensure `python` works in Command Prompt.
2. Double-click `START_WINDOWS.bat` or run the commands below.
3. Open **http://127.0.0.1:8000** in Chrome/Edge.

```bash
python -m pip install -r requirements.txt
python -m app.ml --demo
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Mac/Linux: `bash START_MAC_LINUX.sh`.

## Train using the officially hosted AI4I benchmark (optional external download)

Download the dataset from the [UCI AI4I 2020 page](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), save **`ai4i2020.csv`** to `data/`, then run:

```bash
python -m app.ml --dataset data/ai4i2020.csv
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

This overwrites the saved model and metrics with a new benchmark-trained model. Restart the application or reload it after retraining. Preserve the earlier artifacts if needed for reproducibility. If your thesis analyses UCI results, use the generated `artifacts/metadata.json` and held-out CSV after actually running this step, not the demonstration metrics.

## Features

- **Command center:** validation metrics, dataset provenance, chart and machine replay table.
- **Sensor explorer:** paginated sensor replay, thermal trends and alert flags.
- **Prediction console:** six validated input fields, risk probability, model-selected alert threshold and advisory result.
- **Model analytics:** held-out metrics, confusion matrix and stratified training CV comparison.
- **Alert management:** local storage, alert acknowledgement and audit download.
- **Data and exports:** upload a CSV with the expected columns, download prediction and alert CSVs, view training provenance and hash.
- **API docs:** http://127.0.0.1:8000/docs

## Required dataset columns

`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`. For training, `Machine failure` is also required, with binary 0/1 values. No failure-mode targets or ID fields are used as model predictors.

## Research design

- 80/20 stratified random train/test split, random seed 42.
- Candidate models: logistic regression, random forest, histogram gradient boosting.
- Three-fold stratified cross-validation on **training data only**.
- Select highest mean CV F2 score, with average precision as tie-breaker.
- Select classification alert threshold using out-of-fold training probabilities, not test labels.
- Refit chosen pipeline on the training portion and assess once on the held-out test portion.
- Report accuracy, precision, recall, F1, F2, ROC-AUC, average precision and a four-cell confusion matrix.
- Proper pipeline transformations prevent training/test leakage through fitted encoders and scalers.

**Limitations:** random stratification may overestimate generalisation to unseen industrial machines or future operational intervals. Benchmark labels are same-row generated failures, so they do **not** establish advance warning or remaining useful life forecasting. Real sensor communications, resilience testing, identity/access management, site-specific validation, cybersecurity hardening and operational safety approvals are not part of this prototype.

## API routes

| Route | Function |
|---|---|
| `GET /` | Interactive dashboard |
| `GET /api/health` | Status |
| `GET /api/metadata` | Model provenance |
| `GET /api/overview` | Summary KPIs |
| `GET /api/replay?offset=0&count=24` | Synthetic data replay |
| `POST /api/predict` | Single observation |
| `POST /api/predict/batch` | JSON batch |
| `POST /api/upload-csv` | CSV inference / download |
| `GET /api/alerts` | Alert history |
| `POST /api/alerts/{id}/acknowledge` | Acknowledge alert |
| `GET /api/exports/alerts` | Alert CSV |
| `GET /api/exports/held-out` | Experimental result CSV |

## Test commands

```bash
python -m pytest -q
```

Tests cover data format, validation, training outputs, HTML/asset serving, inference, CSV processing, replay and alerts. The baseline packaged build passed **14 tests** (see `artifacts/test_output.txt`).

## Project layout

```text
app/
  ml.py              training, evaluation, generated data
  main.py            FastAPI endpoints, input validation, SQLite alerts
  static/index.html  accessible application shell and pages
  static/style.css   responsive dark industrial design
  static/app.js      dashboard interactions and SVG-free HTML5 charts
data/demo_sensor_data.csv
artifacts/model.joblib
artifacts/metadata.json
artifacts/held_out_predictions.csv
artifacts/training_output.txt
artifacts/test_output.txt
evidence/               supplied earlier execution evidence; separate, not used for training
tests/test_project.py
README.md
START_WINDOWS.bat
START_MAC_LINUX.sh
```

## Intended use and security

Run on localhost (`127.0.0.1`). No login, role-based authentication, TLS or industrial network integration is supplied. Never expose the development server to the public internet. The CSV endpoint caps file size and row count; input ranges are checked. The SQLite alert history is stored on the local machine and needs separate backup if retained.

## Dataset attribution

AI4I 2020 Predictive Maintenance Dataset (2020). UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5HS5C. The UCI dataset is distributed under the Creative Commons Attribution 4.0 International licence. **The included demo dataset was generated by this project's own `make_demo_data()` routine, not downloaded from UCI.**

## Dissertation evidence guidance

Screenshots of the command center, machine prediction, analytics and alert history can support the implementation chapter **if labelled as demonstration output**. For a research report using benchmark performance, run the UCI dataset experiment and retain a hash of the exact dataset file and model metadata. The dashboard is a visualization and interface; real factory adoption still requires field testing and human risk assessment.
