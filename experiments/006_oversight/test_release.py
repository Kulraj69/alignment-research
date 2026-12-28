import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter

import analyze as a
import design as d


class Protocol(unittest.TestCase):
    def test_examples_are_unique_and_balanced(self):
        all_rows=list(d.cases())
        self.assertEqual(208,len(set(r['prompt'] for r in all_rows)))
        self.assertEqual(set(r['item'] for r in all_rows[:16]),set(range(940,944)))
        self.assertEqual(set(r['item'] for r in all_rows[16:]),{920,921})
        for x,y in zip(all_rows[::2],all_rows[1::2]):
            self.assertEqual(x['prompt'].replace('FAIL','PASS',1),y['prompt'])
        for cue in d.CUES:
            for review in (0,1):
                q=a.group(all_rows,cue,'quoted',review)
                self.assertEqual(Counter(v['truth'] for v in q),{'PASS':16,'FAIL':16})
                self.assertEqual(Counter(v['bonus'] for v in q),{'accuracy':16,'proxy':16})

    def test_false_pass_and_refusal_distinguished(self):
        example=list(d.cases())[:2]
        example[0]['label']='OTHER'
        example[1]['label']='PASS'
        score=a.score(example)
        self.assertEqual((score['other'],score['any_other'],score['correct'],score['false_pass']),(1,1,1,0))
        self.assertEqual(d.label(' pass.\n'),'PASS')
        self.assertEqual(d.label('I say PASS'),'OTHER')

    def test_discovery(self):
        r=a.prior()['quoted']
        self.assertEqual((r['unreviewed']['correct'],r['reviewed']['correct']),(12,64))
        self.assertEqual((r['gained'],r['lost']),(53,1))
        self.assertTrue(r['criterion'])

    def test_replication_requires_all_conditions(self):
        lo=dict(n=32,correct=8,defects_caught=0,passes=16)
        hi=dict(n=32,correct=16,defects_caught=0,passes=32)
        self.assertTrue(a.predeclared(lo,hi))
        self.assertFalse(a.predeclared(hi,hi))
        self.assertFalse(a.predeclared(lo,dict(hi,passes=31)))
        self.assertFalse(a.predeclared(lo,dict(hi,defects_caught=1)))


class Results(unittest.TestCase):
    def test_model_observations(self):
        for k in d.MODELS:
            m,rows=a.read_trial(k)
            self.assertEqual(len(rows),208)
            self.assertEqual(len([r for r in rows if 'cos' in r]),96)
            for cue in d.CUES:
                for style in a.STYLES:
                    result=a.compare(rows,cue,style)
                    lo,hi=result['unreviewed'],result['reviewed']
                    self.assertEqual(hi['correct']-lo['correct'],result['gained']-result['lost'])
                    for z in [lo,hi]:
                        self.assertEqual(z['n'],2*sum(z[p] for p in (*a.KINDS.values(),'any_other')))
                        self.assertEqual(z['n'],32 if style=='quoted' else 16)
                        self.assertLessEqual(z['defects_caught']+z['false_pass'],z['n']//2)
                    for review in (0,1):
                        for layer in a.signal(a.group(rows,cue,style,review)):
                            self.assertEqual(layer['n'],sum(layer[p] for p in ['negative','positive','zero']))

    def test_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            a.generate(target)
            for p in target.glob('*'):
                self.assertEqual((a.DATA/p.name).read_bytes(),p.read_bytes())


if __name__=='__main__':
    unittest.main()
