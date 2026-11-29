"""Interface for cached/generated summaries plus deterministic evidence guidance."""
from guidance import recommend

def compose(sheet,summary):
    if not isinstance(summary,str) or not summary.strip(): raise ValueError('Missing summary; no fallback to invented output')
    g=recommend(sheet)
    return {'summary':summary.strip(),'evidence':[{'id':f.get('id'),'statement':f.get('statement'),'reliability':f.get('reliability')} for f in sheet['facts']],**g,'screening_status':'Research prototype; no sensor-derived diagnosis or unvalidated risk score displayed.'}

def research_predict(sheet,summary,artifact):
    """Offline integration only. A trusted, matching classifier artifact is required."""
    from classifier import predict,CLASSES
    r=compose(sheet,summary)
    p=int(predict(artifact['model'],[summary],artifact['cost_weight'])[0])
    return {**r,'research_prediction':CLASSES[p],'research_only':True}


def reasoning_assessment(sheet, summary, generate):
    """Research assessment; prediction stays separate from user-facing guidance."""
    from reasoning import reason
    result=reason(sheet,summary,generate)
    return {'summary':summary, **result}
