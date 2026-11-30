"""Validation-set diagnostics for E0-E4 (per-class predictions, insufficient-evidence flags, evidence
breadth, invalid-output causes) and paired comparisons: exact McNemar on correctness and a
participant-cluster bootstrap (4,000 resamples, seed 0) for macro-F1 / accuracy differences.
Usage (from repo root): ARCHIVE=<data dir or tarball> TV_CACHE=<canonical train+val cache> \
    python experiments/analyze_validation.py
Expects runs/qwen14b_forced/llm_{template,sft} (v2), runs/qwen14b_validation/llm_{template,sft} (v1)
and runs/qwen14b_validation/ml_{template,sft}/classifier.joblib. Validation only; never reads test."""
import json, collections, sys, random, math, os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data_source import DataSource
from reasoning import context, validate, CLASSES
from facts import template
from classifier import read_cache
import experiments.evaluate_reasoner as ev
G=os.path.expanduser(os.environ['ARCHIVE'])
rows=ev.load(G,None,'all','val')            # (sid,sheet,template_summary,target)
cache=read_cache(os.path.expanduser(os.environ['TV_CACHE']))
man={r['sample_id']:r for r in DataSource(G).manifest()}
def preds(d,e): return {json.loads(l)['sample_id']:json.loads(l) for l in open(f'runs/{d}/{e}/predictions.jsonl')}
runs={'E3v2':preds('qwen14b_forced','llm_template'),'E4v2':preds('qwen14b_forced','llm_sft'),
      'E3v1':preds('qwen14b_validation','llm_template'),'E4v1':preds('qwen14b_validation','llm_sft')}
L=['min','mild','mod','sev','abst']
for name,P in runs.items():
    proto='forced' if 'v2' in name else 'abstain'
    pc=collections.Counter(P[s]['predicted'] for s,*_ in rows)
    print(f'\n=== {name}: predicted', {L[k]:pc.get(k,0) for k in (0,1,2,3,-1)})
    cm=[[0]*5 for _ in range(4)]
    for sid,sheet,tpl,y in rows: cm[y][P[sid]['predicted']]+=1
    print('  confusion rows=true(min,mild,mod,sev) cols=pred(min,mild,mod,sev,abst)')
    for i,r in enumerate(cm): print('   ',L[i].ljust(4),r)
    # evidence breadth vs available, flags, invalid causes
    frac=[];causes=collections.Counter();flag=collections.Counter();flagn=collections.Counter()
    for sid,sheet,tpl,y in rows:
        summ=tpl if 'E3' in name else cache[sid]['summary']
        ctx=context(sheet,summ); r=P[sid]
        if ctx['evidence']: frac.append(len(r['decision']['evidence_ids'])/len(ctx['evidence']))
        if not r['valid']:
            try: validate(r['raw'],ctx,proto); causes['revalidates OK?!']+=1
            except json.JSONDecodeError as e: causes['not JSON'+(' (truncated?)' if len(r['raw'])>800 else '')]+=1
            except Exception as e: causes[str(e)[:60]]+=1
        if proto=='forced' and r['valid']:
            flagn[y]+=1; flag[y]+=bool(r['decision'].get('insufficient_evidence'))
    print(f'  evidence cited / reliable available: mean {sum(frac)/len(frac):.2f}, share citing >=90%: {sum(f>=.9 for f in frac)/len(frac):.2f}')
    if causes: print('  invalid causes', dict(causes))
    if flagn: print('  insufficient_evidence by true class', {L[k]:f'{flag[k]}/{flagn[k]}' for k in range(4)})
# reproduce E1 selected (unweighted, cost 2) per-sample predictions
import joblib, numpy as np
from classifier import predict

from classifier import load_data
from sklearn.metrics import f1_score
val=load_data(G,template='all',splits=('val',))
assert [v[2] for v in val]==[r[3] for r in rows]
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
def ml_preds(run, cache_=None, template_=None):
    """Use the saved classifier if this sklearn can run it; else refit the selected variant exactly
    as classifier.py does (deterministic) and require identical validation accuracy."""
    rep=json.load(open(f'runs/qwen14b_validation/{run}/validation.json'))['selected']
    data=load_data(G,cache=cache_,template=template_); tr=[r for r in data if r[0]=='train']; va=[r for r in data if r[0]=='val']
    try:
        art=joblib.load(f'runs/qwen14b_validation/{run}/classifier.joblib'); p=predict(art['model'],[v[1] for v in va],art['cost_weight'])
    except Exception:
        m=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),LogisticRegression(C=.1,class_weight=rep['class_weight'],max_iter=2000,random_state=42))
        m.fit([r[1] for r in tr],[r[2] for r in tr]); p=predict(m,[v[1] for v in va],rep['cost_weight'])
    acc=float(np.mean(np.array(p)==np.array([v[2] for v in va])))
    assert abs(acc-rep['accuracy'])<1e-9, (run, acc, rep['accuracy'])
    return p
e1=ml_preds('ml_template',template_='all'); e2=ml_preds('ml_sft',cache_=cache)
sids=[r[0] for r in rows]; y=np.array([r[3] for r in rows]); pid=[man[s]['participant_id'] for s in sids]
P={'E0':np.zeros(len(y),int),'E1':np.array(e1),'E2':np.array(e2),
   'E3v2':np.array([runs['E3v2'][s]['predicted'] for s in sids]),'E4v2':np.array([runs['E4v2'][s]['predicted'] for s in sids])}
print('\nE1 reproduced acc', round((P['E1']==y).mean(),3), 'E2', round((P['E2']==y).mean(),3))
def mf1(p,idx): return f1_score(y[idx],p[idx],labels=range(4),average='macro',zero_division=0)
def mcnemar(a,b):
    ca,cb=(a==y),(b==y); n01=int((ca&~cb).sum()); n10=int((~ca&cb).sum()); n=n01+n10
    k=min(n01,n10); p=min(1,2*sum(math.comb(n,i) for i in range(k+1))/2**n) if n else 1
    return n01,n10,p
people=sorted(set(pid)); byp=collections.defaultdict(list)
for i,p in enumerate(pid): byp[p].append(i)
rng=random.Random(0)
def boot(a,b,B=4000):
    d=[];acc=[]
    for _ in range(B):
        idx=[i for p in rng.choices(people,k=len(people)) for i in byp[p]]; idx=np.array(idx)
        d.append(mf1(P[b],idx)-mf1(P[a],idx)); acc.append((P[b][idx]==y[idx]).mean()-(P[a][idx]==y[idx]).mean())
    q=lambda v:(round(np.percentile(v,2.5),3),round(np.percentile(v,97.5),3))
    return q(d),q(acc)
print(f'{len(people)} participants in validation')
for a,b in [('E3v2','E4v2'),('E1','E4v2'),('E1','E2'),('E0','E4v2'),('E1','E3v2')]:
    n01,n10,p=mcnemar(P[a],P[b]); ci_f1,ci_acc=boot(a,b)
    print(f'{b} vs {a}: macroF1 {mf1(P[b],np.arange(len(y)))-mf1(P[a],np.arange(len(y))):+.3f} cluster-95%CI {ci_f1} | acc diff CI {ci_acc} | McNemar only-{a}-right={n01} only-{b}-right={n10} p={p:.3f}')
# within-1 (ordinal) accuracy
for k,v in P.items(): ok=v>=0; print(f'{k}: within-one-band {np.mean(np.abs(v-y)<=1)*1:.3f}  predicts moderate/severe {(v>=2).sum()}')
