"""Isolated CICIDS2017 unseen-family experiments. Writes only under data/research_results/experiments."""
from __future__ import annotations
import argparse, json, os, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from backend.data_handler import DATA_SOURCE, FEATURE_COLUMNS, _stratified_sample, validate_cicids_labels
from backend.research_handler import (_cicids_family, _cap_by_group, _cap_family_rows,
    _feature_fingerprints, _remove_evaluation_duplicates, _split_benign, _split_attack_labels)

# Candidate feature list is fixed before any outer held-family evaluation.
EXTRA_FEATURES = [
 'Flow IAT Std','Flow IAT Min','Fwd IAT Total','Fwd IAT Mean','Fwd IAT Std','Fwd IAT Max','Fwd IAT Min',
 'Bwd IAT Total','Bwd IAT Mean','Bwd IAT Std','Bwd IAT Max','Bwd IAT Min','Down/Up Ratio',
 'FIN Flag Count','SYN Flag Count','RST Flag Count','PSH Flag Count','ACK Flag Count','URG Flag Count',
 'Packet Length Std','Packet Length Variance','Fwd Packet Length Std','Bwd Packet Length Std',
 'Active Mean','Active Std','Active Max','Active Min','Idle Mean','Idle Std','Idle Max','Idle Min',
 'Subflow Fwd Bytes','Subflow Bwd Bytes','Init_Win_bytes_forward','Init_Win_bytes_backward'
]
FEATURE_SETS={'baseline_20': FEATURE_COLUMNS, 'expanded_flow': FEATURE_COLUMNS+EXTRA_FEATURES}
TARGET_FPRS=(1,5,10,15)
OUT=ROOT/'data'/'research_results'/'experiments'


def load_experiment_data(source, max_rows=100000):
    """Mirror production CICIDS row filtering/sampling while retaining predeclared extra fields."""
    wanted=set(FEATURE_SETS['expanded_flow'])|{'Label'}; chunks=[]
    def read(handle):
        header=pd.read_csv(handle,nrows=0)
        names={c:str(c).strip() for c in header.columns}
        if len(set(names.values())) != len(names): raise ValueError('Duplicate CICIDS column names after trimming.')
        missing=wanted-set(names.values())
        if missing: raise ValueError(f'CICIDS source lacks experiment fields: {sorted(missing)}')
        use=[c for c in header.columns if names[c] in wanted]; handle.seek(0)
        for part in pd.read_csv(handle,usecols=use,chunksize=100000):
            part.rename(columns=names,inplace=True)
            part=pd.concat([g.sample(n=min(len(g),2000),random_state=42) for _,g in part.groupby('Label',sort=True)],ignore_index=True)
            chunks.append(part)
    if os.path.isfile(source) and str(source).lower().endswith('.zip'):
        with zipfile.ZipFile(source) as z:
            members=[n for n in z.namelist() if n.lower().endswith('.csv') and 'cicids-2017' in n.lower()]
            if not members: raise FileNotFoundError(f'No CICIDS-2017 CSVs in {source}')
            for n in members:
                with z.open(n) as f: read(f)
    elif os.path.isdir(source):
        files=[p for p in Path(source).rglob('*.csv') if 'cicids' in str(p).lower() or 'machinelearningcve' in str(p).lower()]
        if not files: files=list(Path(source).glob('*.csv'))
        for p in files:
            with p.open('rb') as f: read(f)
        if not files: raise FileNotFoundError(f'No CICIDS CSVs under {source}')
    else: raise FileNotFoundError(f'CICIDS source not found: {source}')
    df=pd.concat(chunks,ignore_index=True)
    df['Label']=validate_cicids_labels(df.Label,context='Experiment CICIDS2017 source')
    for col in FEATURE_SETS['expanded_flow']: df[col]=pd.to_numeric(df[col],errors='coerce')
    df.replace([np.inf,-np.inf],np.nan,inplace=True)
    # Match production's baseline feature validity filter; expanded-only nulls are handled by fold-fitted imputers.
    df.dropna(subset=list(FEATURE_COLUMNS)+['Label'],inplace=True)
    df=_stratified_sample(df,max_rows=max_rows,label_column='Label',random_state=42)
    df['family']=df.Label.map(_cicids_family)
    return _cap_by_group(df,'Label',5000)


def metric(truth,pred):
    tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[0,1]).ravel()
    p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
    return {'recall':r,'precision':p,'f1':2*p*r/(p+r) if p+r else 0.,
            'false_positive_rate':fp/(fp+tn) if fp+tn else None,
            'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],
            'attack_samples':int(tp+fn),'benign_control_samples':int(tn+fp)}


def matrix(features, train, calibration, control, held, target_fpr):
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    a=imp.fit_transform(train[features]); c=imp.transform(calibration[features]); b=imp.transform(control[features]); h=imp.transform(held[features])
    y=(train.family.to_numpy()!='BENIGN').astype(int)
    rf=RandomForestClassifier(n_estimators=100,class_weight='balanced_subsample',random_state=43,n_jobs=2,min_samples_leaf=1)
    rf.fit(a,y); pos=int(np.flatnonzero(rf.classes_==1)[0]); cs=rf.predict_proba(c)[:,pos]
    hs=rf.predict_proba(h)[:,pos]; bs=rf.predict_proba(b)[:,pos]
    threshold=float(np.quantile(cs,1-target_fpr/100))
    out=metric(np.r_[np.zeros(len(b),dtype=int),np.ones(len(h),dtype=int)],np.r_[bs>threshold,hs>threshold])
    out.update(threshold=threshold,calibration_rows=len(c),calibration_false_positive_rate=float(np.mean(cs>threshold)))
    return out


def run_fold(frame,family):
    held=frame[frame.family==family]
    held=_cap_family_rows(held,'Label',1000)
    held=held.loc[~_feature_fingerprints(held,FEATURE_COLUMNS).duplicated()].copy()
    _,_,control=_split_benign(frame); control=control.copy()
    heldkeys=set(_feature_fingerprints(held,FEATURE_COLUMNS))
    control=control.loc[~_feature_fingerprints(control,FEATURE_COLUMNS).isin(heldkeys)]
    control=control.loc[~_feature_fingerprints(control,FEATURE_COLUMNS).duplicated()].copy()
    if len(control)>1000: control=control.sample(n=1000,random_state=47)
    evaluation=pd.concat([held,control],ignore_index=True)
    fit,purged=_remove_evaluation_duplicates(frame,evaluation,FEATURE_COLUMNS)
    normal_train,normal_calibration,_=_split_benign(fit)
    attack_train,attack_validation=_split_attack_labels(fit,'Label',family)
    # Inner held-family validation: configuration selection sees non-outer families only.
    # Thresholds are evaluated only at the predeclared normal-calibration quantiles.
    train=pd.concat([normal_train,attack_train],ignore_index=True)
    results=[]
    for feature_name,features in FEATURE_SETS.items():
        for fpr in TARGET_FPRS:
            row=matrix(features,train,normal_calibration,control,held,fpr)
            row.update(feature_set=feature_name,target_calibration_fpr_percent=fpr)
            results.append(row)
    # Isolation Forest baseline, normal-only fitting/scaling and normal-only threshold.
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    scaler=StandardScaler()
    n=scaler.fit_transform(imp.fit_transform(normal_train[FEATURE_COLUMNS]))
    cal=scaler.transform(imp.transform(normal_calibration[FEATURE_COLUMNS])); ctl=scaler.transform(imp.transform(control[FEATURE_COLUMNS])); atk=scaler.transform(imp.transform(held[FEATURE_COLUMNS]))
    detector=IsolationForest(n_estimators=100,contamination='auto',random_state=42,n_jobs=2).fit(n)
    scores=detector.decision_function(cal); threshold=float(np.quantile(scores,.05))
    pred=np.r_[detector.decision_function(ctl)<threshold,detector.decision_function(atk)<threshold]
    truth=np.r_[np.zeros(len(control),dtype=int),np.ones(len(held),dtype=int)]
    isolation=metric(truth,pred); isolation.update(calibration_threshold=threshold,calibration_rows=len(cal))
    return {'family':family,'held_attack_samples':len(held),'control_samples':len(control),
      'held_family_rows_in_fit_source':int((fit.family==family).sum()),'held_rows_used_for_training_or_tuning':0,
      'held_rows_in_attack_validation':int((attack_validation.family==family).sum()),'purged_exact_duplicate_rows':purged,
      'rf':results,'isolation_forest_baseline':isolation}


def aggregate(folds):
    grouped={}
    for fold in folds:
        for item in fold['rf']:
            key=(item['feature_set'],item['target_calibration_fpr_percent'])
            slot=grouped.setdefault(key,[0,0,0,0])
            tn,fp,fn,tp=np.asarray(item['confusion_matrix']).ravel()
            for i,value in enumerate((tn,fp,fn,tp)): slot[i]+=int(value)
    comparison=[]
    for (features,fpr),(tn,fp,fn,tp) in sorted(grouped.items(),key=lambda x:(x[0][0],x[0][1])):
        p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
        comparison.append({'feature_set':features,'target_calibration_fpr_percent':fpr,
          'role':'baseline reference' if features=='baseline_20' and fpr==5 else 'experiment',
          'recall':r,'precision':p,'f1':2*p*r/(p+r) if p+r else 0.,
          'false_positive_rate':fp/(fp+tn) if fp+tn else None,
          'confusion_matrix':[[tn,fp],[fn,tp]],'attack_samples':tp+fn,'benign_control_samples':tn+fp})
    tn=fp=fn=tp=0
    for fold in folds:
        a,b,c,d=np.asarray(fold['isolation_forest_baseline']['confusion_matrix']).ravel()
        tn+=int(a); fp+=int(b); fn+=int(c); tp+=int(d)
    p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
    comparison.append({'feature_set':'baseline_20','target_calibration_fpr_percent':'Isolation Forest',
      'role':'baseline comparison','recall':r,'precision':p,'f1':2*p*r/(p+r) if p+r else 0.,
      'false_positive_rate':fp/(fp+tn) if fp+tn else None,'confusion_matrix':[[tn,fp],[fn,tp]],
      'attack_samples':tp+fn,'benign_control_samples':tn+fp})
    return comparison
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default=DATA_SOURCE); parser.add_argument('--max-rows',type=int,default=100000)
    args=parser.parse_args(); frame=load_experiment_data(args.source,args.max_rows)
    folds=[]
    for family in sorted(set(frame.family)-{'BENIGN','Other'}):
        folds.append(run_fold(frame,family))
        print(f'Completed held-out family: {family}')
    OUT.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    rows=[]
    for fold in folds:
        for experiment in fold['rf']:
            rows.append({'family':fold['family'],**experiment})
        rows.append({'family':fold['family'],'feature_set':'baseline_20','target_calibration_fpr_percent':'Isolation Forest',**fold['isolation_forest_baseline']})
    csv_path=OUT/f'cicids_loafo_experiments_{stamp}.csv'; json_path=OUT/f'cicids_loafo_experiments_{stamp}.json'
    pd.DataFrame(rows).to_csv(csv_path,index=False)
    payload={'dataset':'CICIDS2017','created_utc':datetime.now(timezone.utc).isoformat(),
      'source_rows_loaded':len(frame),'sampled_attack_rows_tested':sum(f['held_attack_samples'] for f in folds),
      'feature_sets':{k:list(v) for k,v in FEATURE_SETS.items()},'thresholds_calibrated_from_normal_rows_only_percent':list(TARGET_FPRS),
      'method':'Outer leave-one-attack-family-out. Outer held-family rows are evaluation-only. RF normal-calibration quantiles set thresholds; normal controls are independently reserved. IF is normal-only. No baseline artifacts are written or modified.',
      'folds':folds,'aggregate_comparison':aggregate(folds),'tabular_results':str(csv_path)}
    json_path.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(f'Results saved separately: {json_path}\n{csv_path}')

if __name__=='__main__': main()




