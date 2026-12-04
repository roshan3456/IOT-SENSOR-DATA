@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
if not exist "artifacts\model.joblib" python -m app.ml --demo
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
