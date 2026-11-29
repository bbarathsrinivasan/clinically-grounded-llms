import tempfile,unittest
from pathlib import Path
from guidance import recommend
from feedback import save_demo
from pipeline import compose
from classifier import metrics

class Tests(unittest.TestCase):
    def test_grounding(self):
        f={'id':'F01','type':'baseline_deviation','feature':'sleep_duration_min','direction':'lower','reliability':'ok','statement':'Sleep was shorter.'}; gap={**f,'id':'F02','reliability':'low'}
        r=recommend({'facts':[gap,f]}); self.assertEqual(len(r['guidance']),1); self.assertEqual(r['guidance'][0]['fact_id'],'F01'); self.assertEqual(len(r['limitations']),1)
        self.assertEqual(compose({'facts':[f]},'Sleep was shorter.')['summary'],'Sleep was shorter.')
        with self.assertRaises(ValueError): compose({'facts':[f]},'')
    def test_feedback(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'feedback.db'; kw=dict(rating='accurate',correction_code='none')
            with self.assertRaises(ValueError): save_demo(p,synthetic=False,consent=True,**kw)
            with self.assertRaises(ValueError): save_demo(p,synthetic=True,consent=False,**kw)
            self.assertFalse(p.exists()); self.assertTrue(save_demo(p,synthetic=True,consent=True,**kw)); self.assertTrue(p.exists())
    def test_severity(self):
        m=metrics([0,1,2,3],[0,3,2,1]); self.assertEqual(m['critical_miss'],1); self.assertEqual(m['severe_recall'],0); self.assertAlmostEqual(m['severe_fpr'],1/3)
if __name__=='__main__': unittest.main()
