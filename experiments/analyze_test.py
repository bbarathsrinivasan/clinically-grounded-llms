"""Locked-test diagnostics for the frozen E0-E4 (v2 forced) configurations: per-class predictions,
flags, evidence breadth, invalid causes, and paired comparisons (exact McNemar; participant-cluster
bootstrap 95% CI, 4,000 resamples, seed 0). Reads only frozen outputs; fits nothing new except a
deterministic refit of the frozen LR variant when the saved joblib cannot run under this sklearn,
asserted equal to locked_test.json.
Usage: ARCHIVE=<data dir> TE_CACHE=<test cache> TV_CACHE=<train+val cache> python experiments/analyze_test.py"""
import json, collections, sys, random, math, os, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, joblib
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from data_source import DataSource
from reasoning import context, validate
from classifier import read_cache, load_data, predict
import experiments.evaluate_reasoner as ev
G=os.path.expanduser(os.environ['ARCHIVE'])
te=read_cache(os.path.expanduser(os.environ['TE_CACHE'])); tv=read_cache(os.path.expanduser(os.environ['TV_CACHE']))
rows=ev.load(G,None,'all','test'); man={r['sample_id']:r for r in DataSource(G).manifest()}
sids=[r[0] for r in rows]; y=np.array([r[3] for r in rows]); pid=[man[s]['participant_id'] for s in sids]
def llm(e): return {json.loads(l)['sample_id']:json.loads(l) for l in open(f'runs/qwen14b_forced/{e}/predictions.jsonl')}
R={'E3':llm('test_llm_template'),'E4':llm('test_llm_sft')}
def ml(run, cache_=None, template_=None, train_cache=None):
    sel=json.load(open(f'runs/qwen14b_validation/{run}/validation.json'))['selected']
    locked=json.load(open(f'runs/qwen14b_validation/{run}/locked_test.json'))
    test=load_data(G,cache=cache_,template=template_,splits=('test',))
    try:
        a=joblib.load(f'runs/qwen14b_validation/{run}/classifier.joblib'); p=predict(a['model'],[t[1] for t in test],a['cost_weight'])
    except Exception:
        tr=[r for r in load_data(G,cache=train_cache,template=template_) if r[0]=='train']
        m=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),LogisticRegression(C=.1,class_weight=sel['class_weight'],max_iter=2000,random_state=42))
        m.fit([r[1] for r in tr],[r[2] for r in tr]); p=predict(m,[t[1] for t in test],sel['cost_weight'])
    p=np.array(p); assert [t[2] for t in test]==list(y)
    assert abs((p==y).mean()-locked['accuracy'])<1e-9, (run,(p==y).mean(),locked['accuracy'])
    return p
P={'E0':np.zeros(len(y),int),'E1':ml('ml_template',template_='all'),'E2':ml('ml_sft',cache_=te,train_cache=tv),
   'E3':np.array([R['E3'][s]['predicted'] for s in sids]),'E4':np.array([R['E4'][s]['predicted'] for s in sids])}
L=['min','mild','mod','sev','abst']; ALL=np.arange(len(y))
def mf1(p,i): return f1_score(y[i],p[i],labels=range(4),average='macro',zero_division=0)
def bal(p,i): return np.mean([np.mean(p[i][y[i]==k]==k) for k in range(4) if (y[i]==k).any()])
print('test n',len(y),'truth',{L[k]:int((y==k).sum()) for k in range(4)},'participants',len(set(pid)))
print('\n| Exp | Acc | Macro-F1 | Bal. acc | Within-1 | Severe hit | Critical miss | Sev. FPR | Pred dist (min/mild/mod/sev/abst) |')
for k,p in P.items():
    sev=y==3; dist=[int((p==c).sum()) for c in (0,1,2,3,-1)]
    print(f"| {k} | {(p==y).mean():.3f} | {mf1(p,ALL):.3f} | {bal(p,ALL):.3f} | {np.mean((p>=0)&(np.abs(p-y)<=1)):.3f} | {int((p[sev]==3).sum())}/{int(sev.sum())} | {int(((p[sev]>=0)&(p[sev]<=1)).sum())}/{int(sev.sum())} | {(p[~sev]==3).mean():.3f} | {dist} |")
for k in ('E3','E4'):
    D=R[k]; cm=[[0]*5 for _ in range(4)]
    for s,t in zip(sids,y): cm[t][D[s]['predicted']]+=1
    fl=collections.Counter(); fn=collections.Counter(); frac=[]; cause=collections.Counter()
    for (s,sheet,tpl,t) in rows:
        ctx=context(sheet,tpl if k=='E3' else te[s]['summary']); r=D[s]
        if ctx['evidence']: frac.append(len(r['decision']['evidence_ids'])/len(ctx['evidence']))
        if r['valid']: fn[t]+=1; fl[t]+=bool(r['decision'].get('insufficient_evidence'))
        else:
            try: validate(r['raw'],ctx,'forced')
            except json.JSONDecodeError: cause['not JSON']+=1
            except Exception as e: cause[str(e)[:50]]+=1
    print(f'\n{k} confusion (rows true min/mild/mod/sev; cols pred min/mild/mod/sev/abst)'); [print('  ',L[i].ljust(4),r) for i,r in enumerate(cm)]
    print(f'  invalid {sum(not D[s]["valid"] for s in sids)}/111 {dict(cause)} | insufficient by class', {L[c]:f'{fl[c]}/{fn[c]}' for c in range(4)}, f'| evidence share mean {np.mean(frac):.2f}, >=90%: {np.mean(np.array(frac)>=.9):.2f}')
people=sorted(set(pid)); byp=collections.defaultdict(list)
for i,p in enumerate(pid): byp[p].append(i)
rng=random.Random(0)
def compare(a,b,B=4000):
    ca,cb=P[a]==y,P[b]==y; n01=int((ca&~cb).sum()); n10=int((~ca&cb).sum()); n=n01+n10
    pv=min(1,2*sum(math.comb(n,i) for i in range(min(n01,n10)+1))/2**n) if n else 1
    df=[];da=[]
    for _ in range(B):
        i=np.array([j for p in rng.choices(people,k=len(people)) for j in byp[p]])
        df.append(mf1(P[b],i)-mf1(P[a],i)); da.append((P[b][i]==y[i]).mean()-(P[a][i]==y[i]).mean())
    q=lambda v:f'({np.percentile(v,2.5):+.3f}, {np.percentile(v,97.5):+.3f})'
    print(f'| {b} vs {a} | {mf1(P[b],ALL)-mf1(P[a],ALL):+.3f} {q(df)} | {(cb.mean()-ca.mean()):+.3f} {q(da)} | {n01} / {n10}, p={pv:.3f} |')
print('\n| Comparison | Δ macro-F1 (cluster 95% CI) | Δ accuracy (cluster 95% CI) | McNemar first-only/second-only right, p |')
for a,b in [('E3','E4'),('E1','E2'),('E1','E4'),('E1','E3'),('E0','E1'),('E0','E4')]: compare(a,b)
