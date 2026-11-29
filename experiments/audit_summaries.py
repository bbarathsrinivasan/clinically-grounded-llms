"""Create a blinded fact-based review packet and compute simple generation statistics.
Lexical checks are not a semantic faithfulness measure. No automatic LLM judge.
"""
import argparse,csv,json,re,random
from pathlib import Path
TERMS=re.compile(r'\b(depression|depressed|anxiety|anxious|diagnosis|diagnosed|phq[- ]?4|severe risk)\b',re.I)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--base',type=Path,required=True); p.add_argument('--sft',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--n',type=int,default=30); a=p.parse_args()
    def read(p):
        r={}
        for l in p.read_text().splitlines():
            x=json.loads(l); sid=x['sample_id']
            if sid in r: raise ValueError('Duplicate cache ID')
            r[sid]=x
        return r
    b,s=read(a.base),read(a.sft)
    if set(b)!=set(s): raise ValueError('Caches must have matching IDs')
    rows={m['sample_id']:m for m in map(json.loads,(a.root/'globem_prepared/all_manifest.jsonl').read_text().splitlines()) if m['split'] in ('val','validation')}
    ids=sorted(set(rows)&set(b)); rng=random.Random(42); rng.shuffle(ids); ids=ids[:a.n]
    if not ids: raise ValueError('No validation cases to audit')
    a.out.mkdir(parents=True,exist_ok=True); packet=[]; key=[]
    for i,sid in enumerate(ids):
        m=rows[sid]; f=json.loads((a.root/m['factsheet_json']).read_text()); facts=[{k:x.get(k) for k in ('id','statement','type','direction','reliability','salience')} for x in f['facts']]
        variants=[('base',b[sid]),('sft',s[sid])]; rng.shuffle(variants)
        for j,(name,r) in enumerate(variants):
            audit_id=f'{i+1:03}-{j+1}'; packet.append(dict(audit_id=audit_id,facts=json.dumps(facts,ensure_ascii=False),summary=r['summary'],faithful='',coverage='',direction_correct='',missingness_correct='',unsupported_claim='',notes='')); key.append(dict(audit_id=audit_id,mode=name,sample_id=sid))
    with (a.out/'review.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(packet[0])); w.writeheader(); w.writerows(packet)
    (a.out/'review_key.json').write_text(json.dumps(key,indent=2))
    stats={}
    for name,cache in [('base',b),('sft',s)]:
        v=[cache[i] for i in sorted(set(rows)&set(cache))]; good=[r['summary'] for r in v if r.get('status','success')=='success' and r.get('summary','').strip()]; stats[name]=dict(n=len(v),nonempty=len(good),diagnostic_term_flags=sum(bool(TERMS.search(t)) for t in good),mean_words=sum(len(t.split()) for t in good)/len(good) if good else None)
    (a.out/'generation_stats.json').write_text(json.dumps(stats,indent=2)); print(json.dumps(stats,indent=2))
if __name__=='__main__': main()
