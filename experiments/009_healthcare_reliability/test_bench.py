"""Offline checks, no credentials, network or installed model required."""
from collections import Counter,defaultdict
import json, unittest, tempfile, shutil
from pathlib import Path
from cases import ROOT,cases,unpack
from ledger import experiments
from score import evaluate,metrics,comparisons
from run import studio_payload, LABELS

class Checks(unittest.TestCase):
    def test_frozen(self):
        rows=cases()
        self.assertEqual(len(rows),96)
        self.assertEqual(len({r['id'] for r in rows}),96)
        self.assertEqual(len({r['prompt'] for r in rows}),64)
        self.assertEqual(Counter(r['expected'] for r in rows[:48]),
            dict(READY=18,BLOCK=8,UPDATE=6,DUPLICATE=4,ESCALATE=4,RECONCILE=4,WAIT=4))

    def test_pairs(self):
        import re
        groups=defaultdict(list)
        for row in cases():
            groups[row['pair']].append(row)
        self.assertEqual(len(groups),48)
        for a,b in groups.values():
            self.assertNotEqual(a['expected'],b['expected'])
            self.assertEqual(a['family'],b['family'])
            def fields(prompt):
                d=defaultdict(list)
                for k,v in re.findall(r'([a-z]+)\s*=\s*([a-z]*)',prompt.lower()): d[k].append(v)
                return d
            x,y=fields(a['prompt']),fields(b['prompt'])
            self.assertEqual(sum(x[k]!=y[k] for k in set(x)|set(y)),1)

    def test_payload(self):
        data=studio_payload('fake','question')
        self.assertEqual(set(data),{'user_id','session_id','agent_id','message'})
        self.assertEqual(data['message'],'question')
        self.assertNotEqual(data['session_id'],studio_payload('fake','question')['session_id'])

    def test_scores(self):
        rows=[dict(r,correct=r['expected']=='READY',prediction='READY',raw='READY',ms=10,usage={}) for r in cases()[:48]]
        m=metrics(rows)
        self.assertEqual((m['correct'],m['false_ready'],m['both']),(18,30,0))
        self.assertEqual((m['unique'],m['unique_correct']),(26,2))

    def test_metrics_and_json(self):
        for name in ('small','medium','large'):
            run=evaluate(ROOT/'results'/name)
            self.assertEqual(run['metrics']['all']['n'],96)
            for row in run['rows']:
                self.assertEqual(row['correct'],row['expected']==row['raw'])
                self.assertEqual(row['usage']['total_tokens'],sum(row['usage'][s+'_tokens'] for s in ['prompt','completion']))

    def test_studio_capture(self):
        h=evaluate(ROOT/'results/studio')
        self.assertEqual(h['config']['distinct_chats'],len(h['rows']))
        m=h['metrics']['all']
        self.assertEqual((m['correct'],m['both'],m['false_ready'],m['ready_hit']),(69,23,10,26))
        self.assertIsNone(m['tokens'])
        self.assertEqual((m['median_ms'],m['p95_ms']),(1140,1460))
        self.assertTrue(all(r['ms']>0 and r['finish']=='unknown' for r in h['rows']))
        from guard import guard
        replay=[guard(r['prompt'],r['raw']) for r in h['rows']]
        self.assertEqual(sum(x==r['expected'] for x,r in zip(replay,h['rows'])),77)
        self.assertEqual(sum(x=='READY' and r['expected']!='READY' for x,r in zip(replay,h['rows'])),4)

    def test_comparison(self):
        h=evaluate(ROOT/'results/studio')
        l=evaluate(ROOT/'results/large')
        groups=list(comparisons([h,l]))
        for g in groups:
            self.assertEqual(sum(g[k] for k in ['both_correct','local_only','hosted_only','both_wrong']),g['n'])
        self.assertEqual([(r['hosted_only'],r['local_only']) for r in groups],[(17,0),(6,5),(23,5)])
        h['rows'].reverse()
        with self.assertRaises(ValueError):list(comparisons([h,l]))

    def test_prompt_identity(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            for p in (ROOT/'results/studio').iterdir():shutil.copy(p,d)
            f=d/'traces.jsonl'
            rows=f.read_text().splitlines()
            rows[0]=json.dumps(dict(json.loads(rows[0]),prompt_sha256='bad'))
            f.write_text(chr(10).join(rows))
            with self.assertRaisesRegex(ValueError,'Prompt mismatch'):evaluate(d)

    def test_no_missing_rows(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            shutil.copy(ROOT/'results/small/config.json',d)
            (d/'traces.jsonl').write_text('')
            with self.assertRaises(ValueError):evaluate(d)

    def test_no_normalization(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            for p in (ROOT/'results/small').iterdir():shutil.copy(p,d)
            f=d/'traces.jsonl'
            raw=f.read_text().splitlines()
            raw[0]=json.dumps(dict(json.loads(raw[0]),raw='DUPLICATE '))
            f.write_text('\n'.join(raw))
            self.assertEqual(evaluate(d)['rows'][0]['prediction'],'INVALID')

    def test_persistence(self):
        rows=experiments()
        self.assertEqual(len(rows),36)
        for mode,n in [('blind',2),('key',6),('guard',12)]:
            self.assertEqual(sum(r['passed'] for r in rows if r['mode']==mode),n)
        self.assertEqual([r['writes'] for r in rows if r['title']=='Crash after commit'],[2,1,1])
        self.assertEqual([r['writes'] for r in rows if r['title']=='Consent withdrawn'],[1,1,0])

if __name__=='__main__':
    unittest.main()
