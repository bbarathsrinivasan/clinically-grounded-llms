"""Synthetic demo fact builder and label-blind research input contract.
Research uses the original exported fact sheets, not the demo heuristics.
"""
import math
from statistics import mean

FEATURES = {'sleep_duration_min': 'Sleep duration', 'screen_night_min': 'Nighttime screen use', 'home_time_min': 'Time at home'}
RAW_ALLOW = {'features','units','daily','weekly','coverage','window_start_weekday'}
FACT_ALLOW = {'spec_version','coverage','facts','salience_counts','reference_values','constraints','caveats'}

def sanitize(raw, sheet):
    """Top-level allowlists mirror the v6 research format. Nested provenance must be reviewed."""
    r = {k: v for k,v in raw.items() if k in RAW_ALLOW}
    f = {k: v for k,v in sheet.items() if k in FACT_ALLOW}
    if not isinstance(f.get('facts'),list): raise ValueError('Missing fact list')
    f['window'] = {'baseline':'days 1-21','recent':'days 22-28 (final week)'}
    return r,f

def observed(v):
    return [float(x) for x in v if isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)]

def demo_sheet(raw):
    """Illustrative 21/7 comparison, not the team's original fact-sheet algorithm."""
    if raw.get('synthetic') is not True: raise ValueError('Demo accepts synthetic records only')
    facts=[]
    for feature,name in FEATURES.items():
        days=raw['daily'].get(feature,[None]*28)
        if len(days)!=28: raise ValueError('Exactly 28 daily values required')
        b,r=observed(days[:21]),observed(days[21:]); fid=f'F{len(facts)+1:02}'
        if len(b)<14 or len(r)<4:
            facts.append(dict(id=fid,feature=feature,type='data_gap',reliability='low',salience='must',statement=f'{name}: insufficient observations for a baseline comparison ({len(b)}/21 baseline; {len(r)}/7 recent).')); continue
        a,z=mean(b),mean(r); diff=z-a
        direction='higher' if diff>0 else 'lower' if diff<0 else 'unchanged'
        facts.append(dict(id=fid,feature=feature,type='baseline_deviation',direction=direction,reliability='ok',salience='should',values={'baseline_mean':a,'recent_mean':z},statement=f'{name} averaged {z:.1f} minutes in the recent week versus {a:.1f} minutes in the 21-day baseline.'))
    return {'spec_version':'synthetic_demo_v1','facts':facts}

def template(sheet, priority=False):
    fs=sheet['facts']
    if priority:
        fs=[f for f in fs if f.get('salience') in ('must','should')] or [f for f in fs if f.get('salience')=='optional'][:2]
    return ' '.join(f['statement']+(' Evidence has limited reliability.' if f.get('reliability')=='low' else '') for f in fs) or 'No supported observations.'
