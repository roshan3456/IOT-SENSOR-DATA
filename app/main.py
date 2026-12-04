"""FastAPI backend for decision-support demonstration (not industrial safety control)."""
from __future__ import annotations
import io, json, os, sqlite3, threading
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import HTMLResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .ml import ROOT, ARTIFACTS, FEATURES, validate_dataframe

app=FastAPI(title='Aegis | Industrial Predictive Intelligence',version='1.0.0',description='Research demonstrator; not connected to actual equipment')
app.mount('/static',StaticFiles(directory=str(ROOT/'app'/'static')),name='static')
MODEL_PATH=ARTIFACTS/'model.joblib'
META_PATH=ARTIFACTS/'metadata.json'
DB_PATH=ARTIFACTS/'alerts.sqlite3'
lock=threading.RLock()

class Sensor(BaseModel):
    Type: str='L'
    air_temperature:float=Field(default=300.1,ge=200,le=500)
    process_temperature:float=Field(default=310.1,ge=200,le=550)
    rotational_speed:float=Field(default=1500,gt=0,le=100000)
    torque:float=Field(default=40,ge=0,le=10000)
    tool_wear:float=Field(default=60,ge=0,le=100000)
    equipment_id:str=Field(default='EQ-001',max_length=80)

def table_for(items):
    frame=pd.DataFrame([{'Type':i.Type.upper(),'Air temperature [K]':i.air_temperature,'Process temperature [K]':i.process_temperature,'Rotational speed [rpm]':i.rotational_speed,'Torque [Nm]':i.torque,'Tool wear [min]':i.tool_wear} for i in items])
    return validate_dataframe(frame)

def resources():
    if not MODEL_PATH.exists() or not META_PATH.exists(): raise HTTPException(503,'Model not trained; run python -m app.ml --demo or --dataset data/ai4i2020.csv')
    return joblib.load(MODEL_PATH),json.loads(META_PATH.read_text())

def init_db():
    with sqlite3.connect(DB_PATH) as db:
        db.execute('CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, equipment_id TEXT, probability REAL, risk TEXT, status TEXT, source TEXT)')

def log_alert(equipment,prob,risk,source):
    with lock:
        init_db()
        with sqlite3.connect(DB_PATH) as db:
            db.execute('INSERT INTO alerts(ts,equipment_id,probability,risk,status,source) VALUES(?,?,?,?,?,?)',(datetime.now(timezone.utc).isoformat(),equipment,float(prob),risk,'Open',source))

def predict(items,save=True,source='manual'):
    model,meta=resources()
    try: X=table_for(items)
    except ValueError as e: raise HTTPException(422,str(e)) from e
    p=model.predict_proba(X[FEATURES])[:,1]
    threshold=meta['threshold']; results=[]
    for item,pr in zip(items,p):
        risk='High' if pr>=max(threshold,.65) else ('Review' if pr>=threshold else 'Low')
        row={'equipment_id':item.equipment_id,'probability':round(float(pr),4),'risk':risk,'maintenance_alert':bool(pr>=threshold),'threshold':threshold,'source':meta['dataset_kind'],'observed_at':datetime.now(timezone.utc).isoformat()}
        results.append(row)
        if save and pr>=threshold: log_alert(item.equipment_id,pr,risk,source)
    return results

@app.get('/',response_class=HTMLResponse)
def home(): return (ROOT/'app'/'static'/'index.html').read_text(encoding='utf8')

@app.get('/api/health')
def health():return {'status':'ok','model_ready':MODEL_PATH.exists() and META_PATH.exists(),'mode':'research demonstration','live_iot':False}

@app.get('/api/metadata')
def metadata():return resources()[1]

@app.get('/api/overview')
def overview():
    _,m=resources();init_db()
    with sqlite3.connect(DB_PATH) as db:
        total=db.execute('SELECT COUNT(*) FROM alerts').fetchone()[0]
        open_count=db.execute("SELECT COUNT(*) FROM alerts WHERE status='Open'").fetchone()[0]
    return {'meta':m,'total_alerts':total,'open_alerts':open_count,'available_replay_rows':len(pd.read_csv(ROOT/'data'/'demo_sensor_data.csv')) if (ROOT/'data'/'demo_sensor_data.csv').exists() else 0}

@app.post('/api/predict')
def predict_one(sensor:Sensor):return predict([sensor])[0]

@app.post('/api/predict/batch')
def predict_batch(sensors:list[Sensor]):
    if not sensors or len(sensors)>2000:raise HTTPException(422,'Provide 1–2000 observations')
    return {'results':predict(sensors,save=False),'count':len(sensors)}

@app.get('/api/alerts')
def alerts(limit:int=Query(80,ge=1,le=500)):
    init_db()
    with sqlite3.connect(DB_PATH) as db:
        db.row_factory=sqlite3.Row
        return [dict(x) for x in db.execute('SELECT * FROM alerts ORDER BY id DESC LIMIT ?', (limit,)).fetchall()]

@app.post('/api/alerts/{alert_id}/acknowledge')
def acknowledge(alert_id:int):
    init_db()
    with sqlite3.connect(DB_PATH) as db:
        cur=db.execute("UPDATE alerts SET status='Acknowledged' WHERE id=?",(alert_id,))
        if cur.rowcount==0:raise HTTPException(404,'Alert not found')
    return {'id':alert_id,'status':'Acknowledged'}

@app.get('/api/replay')
def replay(offset:int=Query(0,ge=0),count:int=Query(24,ge=1,le=200)):
    file=ROOT/'data'/'demo_sensor_data.csv'
    if not file.exists():raise HTTPException(404,'Demo replay data not available')
    raw=pd.read_csv(file).iloc[offset:offset+count]
    if raw.empty:return {'rows':[],'total':0}
    model,meta=resources()
    x=validate_dataframe(raw)
    p=model.predict_proba(x[FEATURES])[:,1]
    rows=[]
    for (_,r),pr in zip(raw.iterrows(),p):
        rows.append({'uid':int(r.get('UDI',0)),'type':r['Type'],'air':float(r['Air temperature [K]']),'process':float(r['Process temperature [K]']),'rpm':int(r['Rotational speed [rpm]']),'torque':float(r['Torque [Nm]']),'wear':int(r['Tool wear [min]']),'probability':round(float(pr),4),'flag':bool(pr>=meta['threshold']),'actual':int(r['Machine failure'])})
    return {'rows':rows,'total':len(pd.read_csv(file)),'offset':offset,'source':'SYNTHETIC DEMO REPLAY; not live sensor connectivity'}

@app.post('/api/upload-csv')
async def csv_upload(file:UploadFile=File(...)):
    if not file.filename.lower().endswith('.csv'):raise HTTPException(400,'CSV file required')
    b=await file.read(4_000_001)
    if len(b)>4_000_000:raise HTTPException(413,'CSV max size 4 MB')
    try:
        data=pd.read_csv(io.BytesIO(b)); x=validate_dataframe(data)
    except Exception as exc:raise HTTPException(422,str(exc)) from exc
    if len(x)>3000:raise HTTPException(413,'Limit to 3000 rows')
    model,meta=resources();prob=model.predict_proba(x[FEATURES])[:,1]
    x['failure_probability']=np.round(prob,5)
    x['maintenance_alert']=(prob>=meta['threshold']).astype(int)
    csv=x.to_csv(index=False)
    return Response(csv,media_type='text/csv',headers={'Content-Disposition':'attachment; filename="batch_predictions.csv"'})

@app.get('/api/exports/alerts')
def export_alerts():
    init_db()
    with sqlite3.connect(DB_PATH) as db:
        d=pd.read_sql_query('SELECT * FROM alerts ORDER BY id DESC',db)
    return Response(d.to_csv(index=False),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="maintenance_alerts.csv"'})

@app.get('/api/exports/held-out')
def export_results():
    file=ARTIFACTS/'held_out_predictions.csv'
    if not file.exists():raise HTTPException(404,'No results')
    return FileResponse(file,media_type='text/csv',filename='held_out_predictions.csv')
