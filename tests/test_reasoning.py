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

if __name__=='__main__': unittest.main()
