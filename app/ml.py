"""Reproducible machine failure classification. Do not treat demo data as UCI data."""
from __future__ import annotations
import argparse, hashlib, json, platform
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts'
DATA = ROOT / 'data'
FEATURES = ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
NUMERIC = FEATURES[1:]
CATS = ['Type']
TARGET = 'Machine failure'

def make_demo_data(n=3500, seed=42):
    """Standalone synthetic illustrations, NOT the UCI original or real sensor measurements."""
    rng=np.random.default_rng(seed)
    types=rng.choice(['L','M','H'], n, p=[.5,.3,.2])
    air=np.clip(rng.normal(300.2, 2.1, n),293,309)
    process=air+rng.normal(10,1.0,n)
    rpm=np.clip(rng.normal(1535, 220,n),900,2900)
    torque=np.clip(rng.normal(40,10,n),5,78)
    wear=rng.integers(0,254,n)
    # Educational rule-inspired synthetic labels with mild stochastic noise.
    delta=process-air
    power=torque*rpm*2*np.pi/60
    heat=(delta<8.7)&(rpm<1380)
    pwr=(power<3400)|(power>9200)
    over=wear*torque > np.where(types=='L',11000,np.where(types=='M',12000,13000))
    twf=(wear>222)&(rng.random(n)<.23)
    random_failure=rng.random(n)<.004
    label=(heat|pwr|over|twf|random_failure).astype(int)
    return pd.DataFrame({'Type':types,'Air temperature [K]':air.round(2),'Process temperature [K]':process.round(2),'Rotational speed [rpm]':rpm.round().astype(int),'Torque [Nm]':torque.round(2),'Tool wear [min]':wear,TARGET:label,'UDI':np.arange(1,n+1)})

def validate_dataframe(frame, require_target=False):
    d=frame.copy()
    missing=[c for c in FEATURES+([TARGET] if require_target else []) if c not in d.columns]
    if missing: raise ValueError('Missing required columns: '+', '.join(missing))
    d['Type']=d['Type'].astype(str).str.upper().str.strip()
    if not d['Type'].isin(['L','M','H']).all(): raise ValueError('Type must be L, M or H')
    for c in NUMERIC:
        d[c]=pd.to_numeric(d[c], errors='coerce')
        if not np.isfinite(d[c]).all(): raise ValueError('Invalid numeric data in '+c)
    if (d['Rotational speed [rpm]']<=0).any() or (d['Torque [Nm]']<0).any() or (d['Tool wear [min]']<0).any():
        raise ValueError('Negative torque/tool wear or nonpositive speed')
    if require_target:
        d[TARGET]=pd.to_numeric(d[TARGET],errors='coerce')
        if not d[TARGET].isin([0,1]).all(): raise ValueError('Machine failure must be binary')
        if d[TARGET].nunique()<2: raise ValueError('Both target classes required')
    return d

def pipeline(kind):
    pre=ColumnTransformer([('num',StandardScaler(),NUMERIC),('type',OneHotEncoder(handle_unknown='ignore'),CATS)])
    if kind=='Logistic Regression': m=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
    elif kind=='Random Forest': m=RandomForestClassifier(n_estimators=180,min_samples_leaf=2,max_depth=14,class_weight='balanced_subsample',random_state=42,n_jobs=-1)
    elif kind=='Gradient Boosting': m=HistGradientBoostingClassifier(max_iter=150,learning_rate=.07,l2_regularization=1.0,random_state=42)
    else: raise ValueError('Unknown model')
    return Pipeline([('prep',pre),('model',m)])

def evaluate(y,probs,threshold):
    pred=(probs>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'accuracy':round(float(accuracy_score(y,pred)),4),'precision':round(float(precision_score(y,pred,zero_division=0)),4),'recall':round(float(recall_score(y,pred,zero_division=0)),4),'f1':round(float(f1_score(y,pred,zero_division=0)),4),'f2':round(float(fbeta_score(y,pred,beta=2,zero_division=0)),4),'roc_auc':round(float(roc_auc_score(y,probs)),4),'average_precision':round(float(average_precision_score(y,probs)),4),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def train(data_path=None,demo=False):
    DATA.mkdir(exist_ok=True); ARTIFACTS.mkdir(exist_ok=True)
    if demo:
        frame=make_demo_data()
        frame.to_csv(DATA/'demo_sensor_data.csv',index=False)
        source='SYNTHETIC_DEMO_NOT_UCI'
        path=DATA/'demo_sensor_data.csv'
    else:
        path=Path(data_path or DATA/'ai4i2020.csv')
        if not path.exists(): raise FileNotFoundError(f'Official dataset not found: {path}; download AI4I UCI #601 ai4i2020.csv or use --demo')
        frame=pd.read_csv(path)
        source='UCI_AI4I_SYNTHETIC_BENCHMARK'
        if len(frame)!=10000: raise ValueError('UCI AI4I expected 10,000 observations; verify dataset provenance')
    frame=validate_dataframe(frame,require_target=True)
    X=frame[FEATURES]; y=frame[TARGET].astype(int)
    Xtrain,Xtest,ytrain,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    # Compare models with stratified CV on training only, never use test for model selection.
    from sklearn.metrics import fbeta_score
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
    comparisons=[]
    for name in ['Logistic Regression','Random Forest','Gradient Boosting']:
        try:
            scores=cross_validate(pipeline(name),Xtrain,ytrain,cv=cv,scoring={'f2':__import__('sklearn.metrics',fromlist=['make_scorer']).make_scorer(fbeta_score,beta=2),'ap':'average_precision'},error_score='raise')
        except Exception:
            from sklearn.metrics import make_scorer,fbeta_score
            scores=cross_validate(pipeline(name),Xtrain,ytrain,cv=cv,scoring={'f2':make_scorer(fbeta_score,beta=2),'ap':'average_precision'},error_score='raise')
        comparisons.append({'model':name,'cv_f2':round(float(np.mean(scores['test_f2'])),4),'cv_average_precision':round(float(np.mean(scores['test_ap'])),4)})
    chosen=max(comparisons,key=lambda r:(r['cv_f2'],r['cv_average_precision']))['model']
    # Choose a decision threshold from training out-of-fold predictions, not held-out test.
    from sklearn.model_selection import cross_val_predict
    oof=cross_val_predict(pipeline(chosen),Xtrain,ytrain,cv=cv,method='predict_proba')[:,1]
    threshold_grid=np.arange(.1,.81,.05)
    from sklearn.metrics import fbeta_score
    threshold=float(max(threshold_grid,key=lambda t: fbeta_score(ytrain,oof>=t,beta=2,zero_division=0)))
    model=pipeline(chosen); model.fit(Xtrain,ytrain)
    proba=model.predict_proba(Xtest)[:,1]
    metrics=evaluate(ytest,proba,threshold)
    pred=(proba>=threshold).astype(int)
    preds=Xtest.reset_index(drop=True).copy()
    preds['actual_failure']=ytest.reset_index(drop=True)
    preds['failure_probability']=np.round(proba,5)
    preds['predicted_failure']=pred
    preds.to_csv(ARTIFACTS/'held_out_predictions.csv',index=False)
    joblib.dump(model,ARTIFACTS/'model.joblib')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    meta={'model_name':chosen,'trained_at_utc':datetime.now(timezone.utc).isoformat(),'dataset_kind':source,'dataset_file':path.name,'dataset_sha256':sha,'rows':len(frame),'positive_cases':int(y.sum()),'train_rows':len(Xtrain),'test_rows':len(Xtest),'threshold':round(threshold,3),'features':FEATURES,'metrics':metrics,'cv_comparison':comparisons,'split':'Stratified 80/20 random split; 3-fold CV training only','limitations':'AI4I data are generated/synthetic, not observed industrial IoT streams. Classification is not remaining useful life or forecasting. No chronological independent equipment holdout.','software':{'python':platform.python_version(),'sklearn':__import__('sklearn').__version__}}
    (ARTIFACTS/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps({'model':chosen,'dataset':source,'threshold':threshold,'metrics':metrics},indent=2))
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--demo',action='store_true');p.add_argument('--dataset',type=str)
    a=p.parse_args();train(a.dataset,a.demo)
