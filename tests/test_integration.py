import json,unittest
from pathlib import Path
from facts import demo_sheet,sanitize,template
from pipeline import compose
class Integration(unittest.TestCase):
    def test_demo(self):
        raw=json.loads((Path(__file__).resolve().parents[1]/'examples/synthetic.json').read_text()); sheet=demo_sheet(raw); r=compose(sheet,template(sheet)); self.assertEqual(len(r['guidance']),2); self.assertEqual(len(r['limitations']),1)
    def test_label_blind(self):
        r,f=sanitize({'phq4_score':12,'subject_id':'x','daily':{}},{'sample_id':'x','source':'globem','facts':[]}); self.assertNotIn('phq4_score',r); self.assertNotIn('subject_id',r); self.assertNotIn('sample_id',f); self.assertNotIn('source',f)
    def test_demo_refuses_real(self):
        with self.assertRaises(ValueError): demo_sheet({'synthetic':False})
