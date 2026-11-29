"""Text-only research classifier. No clinical deployment; locked test separate."""
import argparse, json, hashlib, tarfile
from pathlib import Path
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, confusion_matrix
CLASSES = ['minimal','mild','moderate','severe']

def read_cache(path):
    out={}
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line); sid=r['sample_id']
        if sid in out: raise ValueError(f'Duplicate cache ID: {sid}')
        out[sid]=r
    return out

def load_data(archive, cache=None, template=None, splits=('train','val')):
    with tarfile.open(archive,'r:gz') as t:
        def read(name): return json.load(t.extractfile(name))
        rows=[json.loads(l) for l in t.extractfile('globem_prepared/all_manifest.jsonl') if l.strip()]
        for r in rows:
            if r['split']=='validation': r['split']='val'
        assert len({r['sample_id'] for r in rows})==len(rows)
        assert all(r['split'] in ('train','val','test') for r in rows)
        subject_splits={}
        for r in rows: subject_splits.setdefault(r['participant_id'],set()).add(r['split'])
        assert all(len(v)==1 for v in subject_splits.values()), 'Participant leakage'
        rows=[r for r in rows if r['split'] in splits]
        # Sequential read avoids thousands of random seeks in a compressed archive.
        paths={r['raw_json'] for r in rows}
        if template: paths|={r['factsheet_json'] for r in rows}
        data={}
        for m in t:
            if m.name in paths: data[m.name]=json.load(t.extractfile(m))
        out=[]
        for r in rows:
            sid=r['sample_id']; raw=data[r['raw_json']]
            assert raw['sample_id']==sid and raw['label_source']=='measured_phq4'
            label=CLASSES.index(raw['phq4_band'].lower())
            if template:
                f=data[r['factsheet_json']]; assert f['sample_id']==sid
                facts=f['facts']; sel=[x for x in facts if x['salience'] in ('must','should')]
                if template=='all': sel=facts
                else: sel=sel or [x for x in facts if x['salience']=='optional'][:2]
                summary=' '.join(x['statement']+(' Evidence has limited reliability.' if x.get('reliability')=='low' else '') for x in sel) or 'No supported facts.'
            else:
                c=cache.get(sid)
                if not c or c.get('status','success')!='success' or not isinstance(c.get('summary'),str) or not c['summary'].strip(): raise ValueError(f'Missing/failed summary: {sid}')
                if c.get('split',r['split']).replace('validation','val')!=r['split']: raise ValueError(f'Split mismatch: {sid}')
                summary=c['summary'].strip()
            out.append((r['split'],summary,label))
        return out

def wilson(k,n):
    if not n: return None
    z=1.959964; p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,c-h)),float(min(1,c+h))]

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); s=y==3; n=int(s.sum()); ns=int((~s).sum()); hits=int((p[s]==3).sum()); miss=int((p[s]<=1).sum()); fp=int((p[~s]==3).sum())
    return dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=range(4),average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,p),mae=mean_absolute_error(y,p),severe_n=n,severe_recall=hits/n if n else None,severe_recall_window_wilson95=wilson(hits,n),critical_miss=miss/n if n else None,critical_miss_window_wilson95=wilson(miss,n),severe_fpr=fp/ns if ns else None,confusion_matrix=confusion_matrix(y,p,labels=range(4)).tolist())

def predict(model,text,cost_weight=0):
    prob=model.predict_proba(text); cost=np.abs(np.arange(4)[:,None]-np.arange(4)[None,:]).astype(float); cost[3,:2]+=cost_weight
    return (prob@cost).argmin(axis=1) if cost_weight else prob.argmax(axis=1)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--archive',required=True); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--summaries'); g.add_argument('--template',choices=['all','priority']); p.add_argument('--out',required=True); p.add_argument('--test',action='store_true',help='Explicit final locked-test evaluation, uses frozen classifier.joblib; never fits or selects'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    cache=read_cache(a.summaries) if a.summaries else None
    source=a.template or 'gemma_cache'
    provenance=None
    if cache is not None:
        identities={(r.get('mode'),r.get('protocol')) for r in cache.values()}
        if len(identities)!=1: raise ValueError('Mixed or empty summary cache provenance')
        mode,protocol=next(iter(identities))
        if mode not in ('base','sft') or not protocol: raise ValueError('Summary cache must include mode and protocol on every record')
        provenance={'mode':mode,'protocol':protocol}
    if a.test:
        artifact=joblib.load(out/'classifier.joblib') # trusted local file only
        if artifact['source']!=source or artifact.get('provenance')!=provenance: raise ValueError('Representation or cache provenance mismatch')
        data=load_data(a.archive,cache,a.template,('test',)); x=[r[1] for r in data]; y=[r[2] for r in data]
        results=metrics(y,predict(artifact['model'],x,artifact['cost_weight'])); (out/'locked_test.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2)); return
    data=load_data(a.archive,cache,a.template); tr=[r for r in data if r[0]=='train']; va=[r for r in data if r[0]=='val']; xt=[r[1] for r in tr]; yt=[r[2] for r in tr]; xv=[r[1] for r in va]; yv=[r[2] for r in va]; assert set(yt)==set(range(4))
    results=[]; best=None
    for weight in [None,'balanced']:
        model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),LogisticRegression(C=.1,class_weight=weight,max_iter=2000,random_state=42)); model.fit(xt,yt)
        for cost in [0,2]:
            m=metrics(yv,predict(model,xv,cost)); row={'class_weight':weight,'cost_weight':cost,**m}; results.append(row)
            # Choose predictive variant by validation macro-F1, then balanced accuracy. Report safety alternatives separately.
            key=(m['macro_f1'],m['balanced_accuracy']);
            if best is None or key>best[0]: best=(key,model,cost,row)
    artifact={'model':best[1],'cost_weight':best[2],'source':source,'provenance':provenance,'classes':CLASSES}; joblib.dump(artifact,out/'classifier.joblib'); report={'representation':source,'provenance':provenance,'train_n':len(tr),'val_n':len(va),'majority':metrics(yv,[max(set(yt),key=yt.count)]*len(yv)),'variants':results,'selected':best[3],'limitations':'Validation model selection only; Wilson intervals assume independent windows and are descriptive, not participant-cluster-adjusted. Scores not calibrated clinical probabilities. Cache provenance/label blindness must be verified independently.'}; (out/'validation.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
