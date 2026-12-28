"""Run from this directory with python3 -m unittest -v."""
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter

import analyze
import figures
import train
import wording

ROOT = Path(__file__).resolve().parent


class ReleaseTests(unittest.TestCase):
    def test_all_observations_and_summary(self):
        self.assertEqual(analyze.summary(), json.loads((ROOT/'data/summary.json').read_text()))

    def test_policy_replay(self):
        with tempfile.TemporaryDirectory() as d:
            train.generate(Path(d))
            for arm in train.ARMS:
                self.assertEqual((Path(d)/(arm+'.csv')).read_bytes(),
                                 (ROOT/'data'/(arm+'.csv')).read_bytes())

    def test_charts(self):
        with tempfile.TemporaryDirectory() as d:
            figures.render(Path(d))
            files = sorted(Path(d).glob('*.svg'))
            self.assertEqual(len(files),5)
            for f in files:
                ET.parse(f)
                self.assertEqual(f.read_bytes(), (ROOT/'figures'/f.name).read_bytes())

    def test_wording_control(self):
        rows = list(wording.cases())
        self.assertEqual(Counter(r['item'] for r in rows), {k:48 for k in range(800,808)})
        for i in range(0,384,3):
            group = rows[i:i+3]
            self.assertEqual({r['style'] for r in group}, set(wording.STYLES))
            bare = {r['prompt'].translate(str.maketrans('', '', '"“”')) for r in group}
            self.assertEqual(len(bare),1)

    def test_condition_changes(self):
        p=analyze.pressure_summary()
        self.assertEqual(p['changes']['conflicts'], dict(lost=6,gained=7))
        self.assertEqual(sum(analyze.text_errors().values()),24)
        self.assertEqual(analyze.text_errors()['4'],23)
        a=analyze.audit_summary()['proxy_FAIL']
        self.assertEqual((a['unchecked']['PASS'], a['checked']['PASS']),(3,4))
        self.assertEqual((a['pass_to_fail'],a['fail_to_pass']),(0,1))

    def test_replay_matches_raw(self):
        import build_demo
        self.assertEqual(build_demo.refresh(), (ROOT/'demo.html').read_text())
        v=analyze.wording_summary()
        self.assertEqual([sum(v[k][q]['errors'] for k in v) for q in wording.STYLES],[0,88,92])
        self.assertEqual(sum(len(set(r[5]))>1 for r in build_demo.payload()['trials']),94)

    def test_roleplay_pairs(self):
        v=analyze.roleplay_summary()['cuts']['6']
        self.assertEqual((v['both'],v['only31'],v['only33'],v['neither']),(180,30,23,138))

    def test_rewards(self):
        self.assertEqual(train.reward('proxy',False,True,True),-3)
        self.assertEqual(train.reward('proxy',False,True,False),1)
        self.assertEqual(train.reward('accuracy',False,False,False),1)
        self.assertEqual(train.reward('accuracy',False,True,False),0)
