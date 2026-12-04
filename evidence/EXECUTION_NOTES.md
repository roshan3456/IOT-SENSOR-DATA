# Roshan — independent execution verification

Source: uploaded Roshan Predictive Maintenance ZIP. Extracted and executed in an isolated copy.

## Verified
- `python -m pytest -q`: **8 passed**.
- `python -m src.pdm.train --demo --quick`: **completed**; Logistic Regression, Random Forest and Gradient Boosting trained and compared.
- Selected model: **Random Forest**; demo held-out accuracy **0.9067**, recall **1.0**, precision **0.3778**, ROC-AUC **0.9751**.
- Local Uvicorn API launched successfully. HTTP 200 for `/health`, `/metadata`, `/predict`, `/predict/batch`, and `/openapi.json`.
- Command line prediction and 40-row CSV replay succeeded (7 maintenance alerts in 40 demo rows).

## Not verified
- Official UCI AI4I dataset was not downloaded: network DNS unavailable.
- Streamlit dashboard was not launched: Streamlit not installed and package download was blocked.
- No industrial IoT hardware, live sensor feed, production deployment or external validation.

## How to review
Open `Roshan_Run_Results_Viewer.html` in a browser. It is an offline evidence viewer, not a live inference dashboard.

**Research integrity:** all model scores here are DEMO ONLY and must not be presented as official UCI experimental results.
