import json
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from app.ml import make_demo_data,validate_dataframe,FEATURES,ARTIFACTS,TARGET
from app.main import app
client=TestClient(app)

def test_synthetic_schema():
    d=make_demo_data(300)
    assert set(FEATURES+[TARGET]).issubset(d.columns)
    assert d[TARGET].isin([0,1]).all()

def test_schema_validation():
    d=make_demo_data(100)
    assert len(validate_dataframe(d,True))==100

def test_invalid_type():
    d=make_demo_data(20);d.loc[0,'Type']='Z'
    try:validate_dataframe(d)
    except ValueError:pass
    else:raise AssertionError('Expected invalid type rejection')

def test_home():
    r=client.get('/');assert r.status_code==200 and 'AEGIS' in r.text

def test_health():
    r=client.get('/api/health');assert r.status_code==200 and 'model_ready' in r.json()

def test_metadata():
    r=client.get('/api/metadata');assert r.status_code==200 and r.json()['dataset_kind'].startswith('SYNTHETIC')

def test_predict_one():
    r=client.post('/api/predict',json={'Type':'L','equipment_id':'TEST-01','air_temperature':300,'process_temperature':309,'rotational_speed':1230,'torque':62,'tool_wear':210})
    assert r.status_code==200 and 0<=r.json()['probability']<=1

def test_predict_invalid():
    r=client.post('/api/predict',json={'Type':'invalid'})
    assert r.status_code==422

def test_batch():
    r=client.post('/api/predict/batch',json=[{'Type':'L'},{'Type':'M'}]);assert r.status_code==200 and r.json()['count']==2

def test_replay():
    r=client.get('/api/replay?count=4');assert r.status_code==200 and len(r.json()['rows'])==4

def test_csv_upload():
    d=make_demo_data(10)[FEATURES].to_csv(index=False).encode()
    r=client.post('/api/upload-csv',files={'file':('observations.csv',d,'text/csv')})
    assert r.status_code==200 and 'failure_probability' in r.text

def test_alerts():
    r=client.get('/api/alerts');assert r.status_code==200 and isinstance(r.json(),list)

def test_export():
    assert client.get('/api/exports/held-out').status_code==200

def test_static():
    assert client.get('/static/style.css').status_code==200
