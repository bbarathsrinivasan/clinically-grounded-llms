import json, unittest
from reasoning import context, prompt, validate, reason
from reasoning_reward import score_completion
from experiments.evaluate_reasoner import evaluate
from pipeline import reasoning_assessment

SHEET={'sample_id':'hidden-id','phq4_score':12,'facts':[
    {'id':'source-id','feature':'sleep_duration_min','type':'baseline_deviation','direction':'lower','reliability':'ok','statement':'Sleep duration was lower.'},
    {'id':'gap-id','feature':'home_time_min','type':'data_gap','reliability':'low','statement':'Home time is insufficiently observed.'}]}
SUMMARY='Sleep duration was lower.'
GOOD={'risk':'moderate','evidence_ids':['F001'],'guidance_ids':['G001'],'limitation_ids':['F002']}

class ReasoningTests(unittest.TestCase):
    def setUp(self): self.ctx=context(SHEET,SUMMARY)
    def test_safe_contract(self):
        result=reasoning_assessment(SHEET,SUMMARY,lambda _:json.dumps(GOOD))
        self.assertTrue(result['valid']); self.assertEqual(result['decision']['risk'],'moderate'); self.assertEqual(len(result['guidance']),1); self.assertEqual(len(result['limitations']),1)
        p=prompt(self.ctx); self.assertNotIn('hidden-id',p); self.assertNotIn('phq4_score',p); self.assertNotIn('source-id',p)
    def test_rejects_unrecognized_fact(self):
        r=reason(SHEET,SUMMARY,lambda _:json.dumps({**GOOD,'evidence_ids':['F999']}))
        self.assertFalse(r['valid']); self.assertEqual(r['decision']['risk'],'abstain'); self.assertEqual(r['guidance'],[])
    def test_rejects_freeform(self):
        with self.assertRaises(ValueError): validate(json.dumps({**GOOD,'diagnosis':'depression'}),self.ctx)
        with self.assertRaises(ValueError): validate('```json\n'+json.dumps(GOOD)+'\n```',self.ctx)
    def test_missing_gap(self):
        with self.assertRaises(ValueError): validate(json.dumps({**GOOD,'limitation_ids':[]}),self.ctx)
    def test_no_data(self):
        result=reason({'facts':[]},'No data.',lambda _:json.dumps({'risk':'minimal','evidence_ids':[],'guidance_ids':[],'limitation_ids':[]}))
        self.assertFalse(result['valid']); self.assertEqual(result['decision']['risk'],'abstain')
    def test_advice_requires_support(self):
        with self.assertRaises(ValueError): validate(json.dumps({**GOOD,'risk':'abstain','evidence_ids':[]}),self.ctx)
    def test_reward(self):
        low=json.dumps({**GOOD,'risk':'mild'}); high=json.dumps({**GOOD,'risk':'severe'})
        self.assertGreater(score_completion(high,self.ctx,3)['reward'],score_completion(low,self.ctx,3)['reward'])
        self.assertLess(score_completion('bad',self.ctx,3)['reward'],score_completion(low,self.ctx,3)['reward'])
    def test_metrics_abstain(self):
        r=evaluate([{'target':i,'predicted':p,'valid':p>=0} for i,p in [(0,0),(1,1),(2,2),(3,-1),(3,1)]])
        self.assertEqual(r['coverage'],.8); self.assertEqual(r['severe_recall'],0); self.assertEqual(r['severe_low_or_abstain'],1); self.assertEqual(r['critical_miss'],.5)

FORCED={**GOOD,'insufficient_evidence':False}

class ForcedProtocolTests(unittest.TestCase):
    def setUp(self): self.ctx=context(SHEET,SUMMARY)
    def test_accepts_band_with_flag(self):
        r=reason(SHEET,SUMMARY,lambda _:json.dumps(FORCED),protocol='forced')
        self.assertTrue(r['valid']); self.assertEqual(r['decision']['risk'],'moderate')
        r=reason(SHEET,SUMMARY,lambda _:json.dumps({**FORCED,'insufficient_evidence':True}),protocol='forced')
        self.assertTrue(r['valid'])
    def test_rejects_abstain_and_missing_or_bad_flag(self):
        for bad in ({**FORCED,'risk':'abstain'}, GOOD, {**FORCED,'insufficient_evidence':'no'}):
            with self.assertRaises(ValueError): validate(json.dumps(bad),self.ctx,'forced')
    def test_requires_evidence_when_available(self):
        with self.assertRaises(ValueError): validate(json.dumps({**FORCED,'evidence_ids':[],'guidance_ids':[]}),self.ctx,'forced')
    def test_no_reliable_facts_requires_flag(self):
        sheet={'facts':[SHEET['facts'][1]]}; ctx=context(sheet,'Gap only.')
        ok={'risk':'minimal','insufficient_evidence':True,'evidence_ids':[],'guidance_ids':[],'limitation_ids':['F001']}
        self.assertEqual(validate(json.dumps(ok),ctx,'forced')['risk'],'minimal')
        with self.assertRaises(ValueError): validate(json.dumps({**ok,'insufficient_evidence':False}),ctx,'forced')
    def test_invalid_falls_back_to_abstain(self):
        r=reason(SHEET,SUMMARY,lambda _:'not json',protocol='forced')
        self.assertFalse(r['valid']); self.assertEqual(r['decision']['risk'],'abstain')
    def test_prompts_differ_and_hide_labels(self):
        a=prompt(self.ctx,'abstain'); f=prompt(self.ctx,'forced')
        self.assertIn('abstain',a); self.assertNotIn('abstain',f); self.assertIn('insufficient_evidence',f)
        self.assertNotIn('hidden-id',f); self.assertNotIn('phq4_score',f)
    def test_flag_metrics(self):
        rows=[{'target':3,'predicted':3,'valid':True,'insufficient_evidence':True,'decision':{'evidence_ids':['F001']}},
              {'target':0,'predicted':0,'valid':True,'insufficient_evidence':False,'decision':{'evidence_ids':['F001','F002']}}]
        r=evaluate(rows); self.assertEqual(r['insufficient_evidence_rate'],.5); self.assertEqual(r['severe_insufficient_evidence'],1); self.assertEqual(r['mean_evidence_ids'],1.5)

if __name__=='__main__': unittest.main()
