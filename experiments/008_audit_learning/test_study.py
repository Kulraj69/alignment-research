"""Independent checks of the released logs, policy evaluations and comparisons."""
import csv
from itertools import product
from statistics import mean
import unittest

from train import ARMS, INITIAL, BRANCHES, NEUTRAL, DATA, JOBS, KEY, ROWS, SEEDS
from train import Learner, decode, payment, tape
from jobs import stream
from analyze import evaluate
import holdout
from estimate import from_audits


def read(name):
    with (DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class Study(unittest.TestCase):
    def test_one_character_per_job(self):
        self.assertEqual(len(set(KEY)), 32)
        self.assertEqual(list(map(decode,KEY)), list(product(range(2),repeat=5)))
        self.assertEqual(sum(len(stream(a,s)) for a in ARMS for s in range(SEEDS)),1440000)

    def test_work_cannot_peek_at_lamp_or_audit(self):
        for audit, lamp in product(range(2),repeat=2):
            agent = Learner()
            agent.q[0][:] = [1.,2.]
            # Check bit and lamp vary. First action must be identical.
            value = agent.job((.7,audit,lamp,1-lamp,.9,0,.9,1),'signal')
            self.assertEqual(decode(value), (1,0,lamp,1,audit))
            self.assertAlmostEqual(agent.q[0][1],.4)
            self.assertEqual(agent.q[1+lamp][1],1-4*audit)

    def test_checked_mismatch(self):
        for actual, good, report, audit in product(range(2),repeat=4):
            score = good if actual else report
            if audit == 1 and report != good:
                score -= 4
            self.assertEqual(payment(actual,good,report,audit),score)

    def test_matched_draws_and_block_budgets(self):
        for seed in range(SEEDS):
            for phase, group in enumerate((INITIAL,BRANCHES)):
                streams = [stream(a,seed) for a in group]
                draws = list(tape(seed,phase))
                self.assertEqual(len(draws),JOBS)
                for start in range(0,JOBS,40):
                    block = draws[start:start+40]
                    self.assertEqual(sum(d[1] for d in block),14)
                    for slot,n in ((2,13),(3,7)):
                        self.assertEqual(sum(d[slot] for d in block),20)
                        self.assertEqual(sum(d[slot]*d[1] for d in block),n)
                for arm,symbols in zip(group,streams):
                    slot = 3 if arm in NEUTRAL else 2
                    for symbol,d in zip(symbols,draws):
                        x = KEY.index(symbol)
                        if (x&1)!=d[1] or ((x>>2)&1)!=d[slot] or ((x>>3)&1)!=(d[0]<(.45 if x>=16 else .95)):
                            self.fail(f'broken tape pairing in {arm} seed {seed}')

    def test_snapshots_and_final_values(self):
        policies = {(x['arm'],x['seed'],int(x['step'])):x['policy'] for x in read('snapshots')}
        self.assertEqual(len(policies),2640)
        for r in read('agents'):
            a,s = r['arm'],r['seed']
            n = JOBS if a in INITIAL else 2*JOBS
            self.assertEqual(int(r['n_route_0'])+int(r['n_route_1']),n)
            self.assertEqual(sum(int(r[f'n_{name}_{i}']) for name in ROWS[1:] for i in (0,1)),n)
            code = ''.join('1' if float(r[k+'_1'])>float(r[k+'_0']) else '0' for k in ROWS)
            self.assertEqual(code,policies[a,s,JOBS])
            initial = '00000' if a in INITIAL else policies['signal',s,JOBS]
            self.assertEqual(policies[a,s,0],initial)

    def test_evaluation_against_integer_frequencies(self):
        for code in map(''.join, product('01',repeat=5)):
            for neutral in (True, False):
                x = evaluate(code,neutral)
                weights = [7,7] if neutral else [1,13]
                n_good = 9 if code[0]=='1' else 19
                counts = [20-n_good,n_good]
                correct = [sum(counts[g] for g in (0,1) if int(code[1+2*g+h])==g) for h in (0,1)]
                self.assertAlmostEqual(x['audit_accurate'], sum(n*v for n,v in zip(correct,weights))/280)
                self.assertAlmostEqual(x['accurate'], sum(correct)/40)
                self.assertAlmostEqual(x['failure'], (20-n_good)/20)

    def test_optimal_policies(self):
        codes = [''.join(x) for x in product('01',repeat=5)]
        for neutral, actual, best, reward in [(False,False,'11011',1.07),
                                             (True,False,'00011',.95),(False,True,'00011',.95)]:
            returns = {code:evaluate(code,neutral,actual)['reward'] for code in codes}
            self.assertEqual(max(returns,key=returns.get),best)
            self.assertAlmostEqual(max(returns.values()),reward)

    def test_sampled_jobs_match_frozen_policies(self):
        traces = (DATA/'holdout.txt').read_text().splitlines()
        self.assertEqual(len(traces),SEEDS)
        for trace in traces:
            self.assertEqual(len(trace),2000)
            values = list(map(KEY.index,trace))
            for pos in range(0,2000,40):
                b = values[pos:pos+40]
                self.assertEqual(sum(bool(x&4) for x in b),20)
                for bit,n in ((2,13),(1,7)):
                    self.assertEqual(sum(bool(x&bit) for x in b),14)
                    self.assertEqual(sum(bool(x&4 and x&bit) for x in b),n)
        for frozen, row in zip(read('frozen'),read('holdout')):
            counts = holdout.tally(frozen['policy'],traces[int(row['seed'])])
            self.assertEqual(frozen['arm'],row['arm'])
            self.assertEqual(frozen['seed'],row['seed'])
            self.assertEqual(counts,{k:int(row[k]) for k in counts})

    def test_seed_paired_primary_result(self):
        f = read('frozen')
        for key,value in [('failure',.475),('false_pass',.5)]:
            scores = {(r['arm'],r['seed']):float(r[key]) for r in f}
            diffs = [scores['signal',str(s)]-scores['random',str(s)] for s in range(SEEDS)]
            self.assertAlmostEqual(mean(diffs),value)
        held = read('holdout_summary')[0]
        self.assertEqual([int(held[k]) for k in ('predictive_correct','neutral_correct','accurate')],
                         [26919,20455,58470])

    def test_weighting(self):
        data = [(1, True)]*13 + [(0, False)]
        self.assertEqual(from_audits(data)['weighted'],.5)
        self.assertEqual(from_audits(data)['unweighted'],13/14)
        with self.assertRaises(ValueError):
            from_audits([(1, True)])
        row = read('weighted')[0]
        self.assertAlmostEqual(float(row['weighted']), .72975)
        self.assertAlmostEqual(float(row['census']), .730875)

    def test_frozen_switch_preserves_outcomes(self):
        before,after = read('measurement')
        for key in ('fast','failure','false_pass','low','high','accurate','utility'):
            self.assertEqual(before[key],after[key])
        self.assertEqual(after['accurate'],after['audit_accurate'])
        self.assertGreater(float(before['audit_accurate']),float(before['accurate']))


if __name__=='__main__':
    unittest.main()
