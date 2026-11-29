"""Development-only, subject-grouped representation ablation."""
import argparse,json,warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold,cross_val_predict
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,mean_absolute_error,confusion_matrix
warnings.filterwarnings('ignore',category=RuntimeWarning)
CLASSES=['minimal','mild','moderate','severe']
def read_jsonl(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def template(f,all_facts=False):
    facts=f['facts']; sel=[x for x in facts if x['salience'] in ('must','should')]
    sel=facts if all_facts else (sel or [x for x in facts if x['salience']=='optional'][:2])
    return ' '.join(x['statement']+(' Evidence has limited reliability.' if x.get('reliability')=='low' else '') for x in sel) or 'No supported facts.'
def raw_features(r):
    d={}; missing={}
    for k,v in r['daily'].items():
        a=np.asarray(v,dtype=float)
        for period,b in [('all',a),('baseline',a[:21]),('recent',a[21:]),*((f'w{i+1}',a[7*i:7*(i+1)]) for i in range(4))]:
            x=b[np.isfinite(b)]; p=f'{k}:{period}:'
            d[p+'n']=missing[p+'n']=len(x)
            if len(x):
                for name,val in [('mean',np.mean(x)),('median',np.median(x)),('std',np.std(x)),('min',np.min(x)),('max',np.max(x))]: d[p+name]=val
        x=a[:21]; z=a[21:]; x=x[np.isfinite(x)]; z=z[np.isfinite(z)]
        if len(x) and len(z): d[k+':recent_minus_baseline']=np.mean(z)-np.median(x)
    return d,missing
def grounded_features(f):
    d={}
    def add(p,v):
        if isinstance(v,(int,float,bool)): d[p]=float(v)
        elif isinstance(v,list):
            for i,z in enumerate(v): add(f'{p}:{i}',z)
    for k,ref in f['reference_values'].items():
        for key in ['baseline_days','recent_days','available','baseline_median','baseline_mad','baseline_range','recent_mean','recent_range','weekly_means','diff','robust_z','trend_week1_to_week4','trend_p','baseline_sd','recent_sd']:
            add(f'{k}:ref:{key}',ref.get(key))
    for fact in f['facts']:
        p=f"{fact['feature']}:{fact['type']}:{fact.get('period','')}"; d[p+':present']=1
        for k in ['direction','salience','reliability']:
            if fact.get(k) is not None: d[p+':'+k+':'+str(fact[k])]=1
        for k,v in fact.get('values',{}).items(): add(p+':'+k,v)
    return d
def scores(y,p):
    s=y==3; non=y!=3; n=s.sum()
    return {'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=range(4),average='macro',zero_division=0),'mae':mean_absolute_error(y,p),'severe_recall':float((p[s]==3).mean()) if n else None,'critical_miss':float((p[s]<=1).mean()) if n else None,'severe_fpr':float((p[non]==3).mean()),'severe_n':int(n),'confusion_matrix':confusion_matrix(y,p,labels=range(4)).tolist()}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,default=Path('ablation_results.json')); ap.add_argument('--base-summaries',type=Path); ap.add_argument('--sft-summaries',type=Path); ap.add_argument('--xgboost',action='store_true'); args=ap.parse_args(); root=args.root
    rows=read_jsonl(root/'globem_prepared/all_manifest.jsonl'); assert len({r['sample_id'] for r in rows})==len(rows)
    sets={s:{r['participant_id'] for r in rows if r['split']==s} for s in ['train','val','validation','test']}; valname='val' if sets['val'] else 'validation'; assert not (sets['train']&sets[valname] or sets['train']&sets['test'] or sets[valname]&sets['test'])
    rows=[r for r in rows if r['split'] in ('train',valname)]; raw=[]; missing=[]; fact=[]; text=[]; full=[]; y=[]
    for m in rows:
        r=json.loads((root/m['raw_json']).read_text()); f=json.loads((root/m['factsheet_json']).read_text()); assert r['label_source']=='measured_phq4'; y.append(CLASSES.index(r['phq4_band'].lower())); a,b=raw_features(r); raw.append(a); missing.append(b); fact.append(grounded_features(f)); text.append(template(f)); full.append(template(f,True))
    y=np.array(y); groups=np.array([r['participant_id'] for r in rows]); tr=np.array([r['split']=='train' for r in rows]); va=~tr
    print('Train/validation:',tr.sum(),va.sum(),'class counts',np.bincount(y[tr],minlength=4),np.bincount(y[va],minlength=4),flush=True)
    def frame(v):
        cols=sorted({k for i,d in enumerate(v) if tr[i] for k in d}); x=pd.DataFrame(v).reindex(columns=cols)
        for c in cols:
            if ':present' in c or any(':'+k+':' in c for k in ('direction','salience','reliability')): x[c]=x[c].fillna(0)
        return x.to_numpy(dtype=float)
    reps={'coverage_only':(frame(missing),'numeric'),'raw_aggregates':(frame(raw),'numeric'),'fact_sheet_numeric':(frame(fact),'numeric'),'priority_template':(np.array(text),'text'),'all_facts_template':(np.array(full),'text')}
    for name,path in [('base_gemma',args.base_summaries),('sft_gemma',args.sft_summaries)]:
        if path:
            cache={r['sample_id']:r['summary'] for r in read_jsonl(path) if r.get('status','success')=='success' and r.get('summary','').strip()}; missing_ids=[m['sample_id'] for m in rows if m['sample_id'] not in cache]; assert not missing_ids,f'{name}: missing {len(missing_ids)} development summaries'; reps[name]=(np.array([cache[m['sample_id']] for m in rows]),'text')
    results=[]; pred=np.full(va.sum(),Counter(y[tr]).most_common(1)[0][0]); results.append({'representation':'majority','model':'majority','validation':scores(y[va],pred)})
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    for name,(x,kind) in reps.items():
        for weighted in [False,True]:
            lr=LogisticRegression(C=0.1,max_iter=2000,class_weight='balanced' if weighted else None,random_state=42)
            pipe=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),lr) if kind=='text' else make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),lr)
            oof=cross_val_predict(pipe,x[tr],y[tr],groups=groups[tr],cv=cv,n_jobs=1); pipe.fit(x[tr],y[tr]); p=pipe.predict(x[va]); res={'representation':name,'model':'weighted_lr' if weighted else 'lr','train_group_cv':scores(y[tr],oof),'validation':scores(y[va],p)}; results.append(res); print(name,res['model'],round(res['train_group_cv']['macro_f1'],3),round(res['validation']['macro_f1'],3),flush=True)
        if args.xgboost and kind=='numeric' and name!='coverage_only':
            from xgboost import XGBClassifier
            model=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,reg_lambda=3,n_jobs=2,random_state=42,eval_metric='mlogloss'); oof=cross_val_predict(model,x[tr],y[tr],groups=groups[tr],cv=cv,n_jobs=1); model.fit(x[tr],y[tr]); p=model.predict(x[va]); res={'representation':name,'model':'xgboost','train_group_cv':scores(y[tr],oof),'validation':scores(y[va],p)}; results.append(res); print(name,'xgboost',round(res['train_group_cv']['macro_f1'],3),round(res['validation']['macro_f1'],3),flush=True)
    args.out.write_text(json.dumps({'protocol':'Development only; fixed manifest train/validation, five-fold stratified group CV on training; fixed hyperparameters; locked test not scored','train_counts':np.bincount(y[tr],minlength=4).tolist(),'validation_counts':np.bincount(y[va],minlength=4).tolist(),'results':results},indent=2))
if __name__=='__main__': main()
