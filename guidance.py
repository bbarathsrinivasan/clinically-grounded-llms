"""Conservative evidence-linked wellness guidance, not diagnosis or treatment."""
NOTICE='Sensor patterns cannot establish a mental-health diagnosis. If symptoms persist or concern you, consider a validated questionnaire and a qualified healthcare professional.'
RULES={'sleep_duration_min':({'lower','down'},'Consider a consistent sleep and wake schedule and adequate opportunity for rest.'),'screen_night_min':({'higher','up'},'Consider reducing stimulating screen use before bedtime if feasible.'),'bedtime_min':({'more_variable'},'Consider a consistent bedtime when feasible.')}

def recommend(sheet):
    if not isinstance(sheet.get('facts'),list): raise ValueError('A fact sheet with facts is required')
    gaps=[]; advice=[]; seen=set()
    for f in sheet['facts']:
        feature=f.get('feature'); fid=f.get('id'); statement=f.get('statement','')
        if f.get('type')=='data_gap' or f.get('reliability')=='low': gaps.append({'fact_id':fid,'evidence':statement}); continue
        if f.get('reliability')!='ok' or feature not in RULES or f.get('type') not in ('baseline_deviation','trend','variability_change'): continue
        directions,tip=RULES[feature]
        if f.get('direction') in directions and feature not in seen:
            advice.append({'fact_id':fid,'evidence':statement,'guidance':tip}); seen.add(feature)
    return {'guidance':advice,'limitations':gaps,'notice':NOTICE}
