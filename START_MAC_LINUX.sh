#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
if [ ! -f artifacts/model.joblib ]; then python3 -m app.ml --demo; fi
python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
