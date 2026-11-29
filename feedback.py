"""Local synthetic demonstration only. No real participant records accepted by design."""
import json,sqlite3,uuid,datetime
from contextlib import closing
from pathlib import Path

def save_demo(path,*,synthetic,consent,rating,correction_code,questionnaire_score=None):
    if synthetic is not True or consent is not True: raise ValueError('Only consented synthetic demonstration records are supported')
    if rating not in ('accurate','partly','inaccurate'): raise ValueError('Invalid rating')
    if correction_code not in ('none','missing_evidence','incorrect_direction','unsupported_claim'): raise ValueError('Invalid correction code')
    if questionnaire_score is not None and (type(questionnaire_score) is not int or not 0<=questionnaire_score<=12): raise ValueError('Invalid synthetic PHQ-4 score')
    row={'event_id':str(uuid.uuid4()),'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),'synthetic':True,'consent':True,'summary_rating':rating,'correction_code':correction_code,'synthetic_phq4_score':questionnaire_score,'schema_version':1}
    with closing(sqlite3.connect(Path(path))) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS demo_feedback (id TEXT PRIMARY KEY, event TEXT NOT NULL)'); db.execute('INSERT INTO demo_feedback VALUES (?,?)',(row['event_id'],json.dumps(row)))
    return row['event_id']
