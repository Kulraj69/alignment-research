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


class FollowUps(unittest.TestCase):
    def test_default_reproduction(self):
        from decode_results import read_all,stats
        rows=list(read_all())
        result=stats(rows)
        self.assertEqual(result['baseline_matches'],576)
        self.assertEqual(result['processed_label_argmax'],576)
        self.assertEqual(result['neutral_raw_argmax'],576)
        self.assertLess(result['max_score_error'],2e-6)
        self.assertEqual((result['fixed'],result['introduced']),(276,0))
        self.assertEqual(result['first_token_changed'],276)

    def test_token_membership(self):
        from decode_results import read_all
        for row in read_all():
            self.assertEqual(row['bare_correct_in_prompt'],int(row['style']!='plain'))
            self.assertEqual(row['bare_opposite_in_prompt'],0)

    def test_replay(self):
        import replay,decode_results
        payload=replay.data()
        self.assertEqual(len(payload['rows']),576)
        self.assertEqual(replay.html(),(a.ROOT/'replay.html').read_text())
        for r,obs in zip(payload['rows'],decode_results.read_all()):
            self.assertEqual(payload['facts'][r[5]]+' '+payload['context'][r[6]],obs['prompt'])
            for penalty,k in [(1.,'off'),(1.1,'base')]:
                v=[x/penalty if seen else x for x,seen in zip(r[0],r[1])]
                self.assertEqual(['FAIL','PASS'][int(v[1]>v[0])],obs[k])

    def test_intervention(self):
        from followups import shift_data
        from intervene import calibration
        rows=shift_data()
        self.assertEqual(len(set(calibration())),48)
        self.assertEqual({x['item'] for x in rows['base']},{960,961})
        for arm in rows.values():
            self.assertEqual([x['prompt'] for x in arm],[x['prompt'] for x in rows['base']])
            self.assertEqual(len(arm),96)

    def test_all_locked_revisions(self):
        from followups import choice_data
        for k in d.MODELS:
            meta,_=a.read_trial(k)
            self.assertEqual(d.REVISIONS[k],meta['rev'])
            self.assertEqual(len(choice_data(k)),96)

    def test_extra_files(self):
        import followups,decode_results,charts
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            followups.generate(out)
            decode_results.generate(out)
            for p in out.glob('*.csv'):
                self.assertEqual(p.read_bytes(),(a.DATA/p.name).read_bytes())
            charts.generate(out)
            self.assertEqual(len(list(out.glob('*.svg'))),5)
            for p in out.glob('*.svg'):
                self.assertEqual(p.read_bytes(),(a.ROOT/'figures'/p.name).read_bytes())


if __name__=='__main__':
    unittest.main()
