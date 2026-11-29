"""Offline, split-controlled evaluation of a reasoner on cached summaries or templates."""
import argparse, hashlib, json, sys, tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from classifier import read_cache, wilson
from facts import template
from reasoning import CLASSES, HFReasoner, reason
from sklearn.metrics import f1_score


def evaluate(rows):
    y=[r['target'] for r in rows]; p=[r['predicted'] for r in rows]; n=len(y)
    if not n: raise ValueError('No evaluation rows')
    severe=[i for i,t in enumerate(y) if t==3]; other=[i for i,t in enumerate(y) if t!=3]
    classified=[i for i,v in enumerate(p) if v>=0]
    def rate(k,d): return k/d if d else None
    hits=sum(p[i]==3 for i in severe); miss=sum(0<=p[i]<=1 for i in severe); abstain=sum(p[i]<0 for i in severe)
    support=[sum(t==k for t in y) for k in range(4)]
    recalls=[rate(sum(t==v==k for t,v in zip(y,p)),support[k]) for k in range(4)]
    confusion=[[sum(t==i and v==j for t,v in zip(y,p)) for j in [0,1,2,3,-1]] for i in range(4)]
    return dict(n=n, accuracy=sum(t==v for t,v in zip(y,p))/n,
                macro_f1=f1_score(y,p,labels=list(range(4)),average='macro',zero_division=0),
                balanced_accuracy=sum(v for v in recalls if v is not None)/sum(v is not None for v in recalls),
                class_support=support, class_recall=recalls,
                coverage=len(classified)/n, invalid_rate=sum(not r['valid'] for r in rows)/n,
                mae_classified=rate(sum(abs(y[i]-p[i]) for i in classified),len(classified)),
                severe_n=len(severe), severe_recall=rate(hits,len(severe)),
                severe_recall_window_wilson95=wilson(hits,len(severe)),
                critical_miss=rate(miss,len(severe)), severe_abstention=rate(abstain,len(severe)),
                severe_low_or_abstain=rate(miss+abstain,len(severe)),
                severe_fpr=rate(sum(p[i]==3 for i in other),len(other)),
                confusion_matrix=confusion, prediction_columns=[*CLASSES,'abstain'])


def load(archive, cache, template_mode, split):
    with tarfile.open(archive,'r:gz') as t:
        rows=[json.loads(l) for l in t.extractfile('globem_prepared/all_manifest.jsonl') if l.strip()]
        subjects={}; ids=set()
        for m in rows:
            m['split']=m['split'].replace('validation','val'); sid=m['sample_id']
            if sid in ids: raise ValueError('Duplicate manifest ID')
            ids.add(sid); subjects.setdefault(m['participant_id'],set()).add(m['split'])
        if any(len(s)!=1 for s in subjects.values()): raise ValueError('Subject leakage')
        rows=[m for m in rows if m['split']==split]
        paths={m[k] for m in rows for k in ('raw_json','factsheet_json')}; data={}
        for item in t:
            if item.name in paths: data[item.name]=json.load(t.extractfile(item))
        out=[]
        for m in rows:
            sid=m['sample_id']; raw=data[m['raw_json']]; sheet=data[m['factsheet_json']]
            if raw['sample_id']!=sid or sheet['sample_id']!=sid or raw['label_source']!='measured_phq4': raise ValueError('Invalid provenance')
            if cache is not None:
                c=cache[sid]
                if c.get('split','').replace('validation','val')!=split or c.get('status')!='success': raise ValueError('Invalid cache row')
                s=c['summary']
            else: s=template(sheet,priority=template_mode=='priority')
            out.append((sid,sheet,s,CLASSES.index(raw['phq4_band'].lower())))
        return out


def main():
    p=argparse.ArgumentParser(); p.add_argument('--archive',required=True)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--summaries'); g.add_argument('--template',choices=['all','priority'])
    p.add_argument('--model',required=True); p.add_argument('--adapter'); p.add_argument('--model-class',default='AutoModelForCausalLM'); p.add_argument('--chat-format',choices=['text','blocks'],default='text'); p.add_argument('--quantize',action='store_true'); p.add_argument('--max-input',type=int,default=16384); p.add_argument('--max-new',type=int,default=384); p.add_argument('--out',required=True); p.add_argument('--limit',type=int); p.add_argument('--test',action='store_true'); p.add_argument('--frozen-dev-report'); a=p.parse_args()
    if a.limit is not None and (a.limit<1 or a.test): p.error('Positive --limit is development-only')
    cache=read_cache(a.summaries) if a.summaries else None
    provenance=None
    if cache is not None:
        identities={(r.get('mode'),r.get('protocol')) for r in cache.values()}
        if len(identities)!=1: raise ValueError('Mixed cache provenance')
        provenance=list(next(iter(identities)))
        if provenance[0] not in ('base','sft') or not provenance[1]: raise ValueError('Missing cache provenance')
    config=dict(model=a.model,adapter=a.adapter,model_class=a.model_class,chat_format=a.chat_format,quantize=a.quantize,max_input=a.max_input,max_new=a.max_new,template=a.template,summary_provenance=provenance)
    # Version exact policy source plus generation configuration for matched dev/test.
    config['policy_sha256']=hashlib.sha256((Path(__file__).resolve().parents[1]/'reasoning.py').read_bytes()).hexdigest()
    if a.test:
        if not a.frozen_dev_report: p.error('--test requires a full --frozen-dev-report')
        dev=json.loads(Path(a.frozen_dev_report).read_text())
        if dev['config']!=config or dev['split']!='val' or dev['limited']: raise ValueError('Test protocol differs from full development run')
    split='test' if a.test else 'val'; data=load(a.archive,cache,a.template,split)
    if a.limit: data=data[:a.limit]
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'predictions.jsonl').exists() or (out/'report.json').exists(): raise ValueError('Choose a new output directory')
    backend=HFReasoner(a.model,a.model_class,a.chat_format,a.quantize,a.max_input,a.max_new,a.adapter)
    results=[]
    with (out/'predictions.jsonl').open('w') as fh:
        for sid,sheet,summary,target in data:
            result=reason(sheet,summary,backend); d=result['decision']; pred=CLASSES.index(d['risk']) if d['risk'] in CLASSES else -1
            row={'sample_id':sid,'target':target,'predicted':pred,'valid':result['valid'],'decision':d}
            fh.write(json.dumps(row)+'\n'); fh.flush(); results.append(row); print(f'{len(results)}/{len(data)}',flush=True)
    report=dict(config=config,split=split,limited=a.limit is not None,metrics=evaluate(results),
                limitations='Research only. Model sees summary plus selected source statements and safety options, unlike text-only ML. Invalid outputs abstain; abstention is an accuracy error, not a low-risk prediction. MAE conditional on coverage. Citation integrity is not clinical reasoning validity. No clinical probability or diagnosis.')
    (out/'report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
