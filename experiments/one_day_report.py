"""Build a Markdown/CSV report from completed runs, never invent unavailable results."""
import csv, json, sys
from pathlib import Path

def main(root):
    root=Path(root); rows=[]
    for name, file, kind in [('Majority','ml_template/validation.json','majority'),('ML template (selected)','ml_template/validation.json','selected'),('LLM template','llm_template/report.json','metrics'),('LLM SFT summary','llm_sft/report.json','metrics'),('ML SFT summary (selected)','ml_sft/validation.json','selected')]:
        path=root/file
        if not path.exists(): continue
        r=json.loads(path.read_text()); m=r[kind]
        if kind=='metrics' and (r['split']!='val' or r['limited']): continue
        n=m.get('n',r.get('val_n'))
        rows.append(dict(experiment=name,n=n,macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy'],accuracy=m['accuracy'],coverage=m.get('coverage',1),severe_n=m['severe_n'],severe_recall=m['severe_recall'],critical_miss=m['critical_miss'],severe_fpr=m['severe_fpr'],severe_abstention=m.get('severe_abstention',0)))
    if not rows: raise SystemExit('No completed full validation runs')
    with (root/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    headers=list(rows[0]); fmt=lambda v: 'NA' if v is None else f'{v:.3f}' if isinstance(v,float) else str(v)
    lines=['# Development-set comparison','','| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    lines+=['| '+' | '.join(fmt(r[k]) for k in headers)+' |' for r in rows]
    lines+=['','Results are validation-only; no locked-test results inferred. The selected ML model uses validation for selection. The LLM receives source facts as well as summary, so comparison with text-only ML is not an isolated model-size comparison. Valid evidence IDs are not proof of clinical relevance. Critical miss counts severe→minimal/mild; abstention is reported separately and is an accuracy error. Small severe support means estimates are exploratory. Missing experiments are not reported.']
    (root/'comparison.md').write_text('\n'.join(lines)+'\n'); print('\n'.join(lines))
if __name__=='__main__': main(sys.argv[1])
