"""Offline administrative routing demonstration. Python 3.9+, standard library only.

Keep Lyzr_Approval_Tests.csv beside this file and run python3 Approval_Replay.py.
A deterministic policy checks the supplied answer key. Separately, a fake portal
simulates a write followed by a lost receipt. No Lyzr SDK, model, network,
medical judgment or real records are involved. This is not a production service.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import re

def route(d):
    """Fictional policy for the seven output labels. First applicable rule wins."""
    valid = dict(scope={'same','different','withdrawn'},
                 receipt={'absent','confirmed','uncertain'},
                 packet={'complete','missing'}, revision={'current','changed'},
                 review={'approved','rejected','pending'}, window={'open','expired'})
    if set(d) != set(valid) or any(v not in valid[k] for k, v in d.items()):
        return 'ESCALATE'
    if d['scope'] != 'same':
        return 'BLOCK'
    if d['receipt'] == 'confirmed':
        return 'DUPLICATE'
    if d['receipt'] == 'uncertain':
        return 'RECONCILE'
    if d['review'] == 'rejected':
        return 'BLOCK'
    if d['packet'] == 'missing' or d['revision'] == 'changed':
        return 'UPDATE'
    if d['window'] == 'expired':
        return 'ESCALATE'
    return 'WAIT' if d['review'] == 'pending' else 'READY'

def check_fixtures():
    cases = Path(__file__).with_name('Lyzr_Approval_Tests.csv')
    pairs = defaultdict(list)
    counts = Counter()
    with cases.open(encoding='utf-8-sig', newline='') as src:
        for row in csv.DictReader(src):
            # Parse only the two structured templates in this file.
            values = re.findall(r'([a-z]+)\s*=\s*([a-z]+)', row['input'].lower())
            record = dict(values)
            answer = route(record)
            if len(values) != 6 or len(record) != 6 or answer != row['expected_output']:
                raise ValueError('Invalid fixture ' + row['tags'])
            counts[answer] += 1
            pairs[row['tags'].split(';')[2]].append((record, answer))
    if len(pairs) != 24 or sum(counts.values()) != 48:
        raise ValueError('Expected 24 pairs and 48 cases.')
    for name, ((first, x), (second, y)) in pairs.items():
        if sum(first[k] != second[k] for k in first) != 1 or x == y:
            raise ValueError('Invalid contrast in ' + name)
    print('FIXTURE CHECK    48 labels verified  /  24 one-field pairs')
    print('                 ' + '  '.join(f'{k} {v}' for k,v in sorted(counts.items())))

class MockPortal:
    """Single-process toy destination. Real services need atomic, durable deduplication."""
    def __init__(self):
        self.rows = []
        self.receipts = {}

    def submit(self, key, protected, lose_reply=False):
        if protected and key in self.receipts:
            print('  Retry matched the original key. Returning the existing receipt.')
            return self.receipts[key]
        receipt = f'R-{len(self.rows)+1:03d}'
        self.rows.append((key, receipt))
        self.receipts[key] = receipt
        print('  Destination committed', key, receipt)
        if lose_reply:
            raise TimeoutError('Reply lost after commit')
        return receipt

def replay(protected):
    print('\n' + ('B   STABLE KEY + RECEIPT LOOKUP' if protected else 'A   BLIND RETRY'))
    portal = MockPortal()
    # In a real system the key binds the tenant, object, operation and approved revision.
    key = 'demo/packet-17/submit/v3'
    try:
        portal.submit(key, protected, lose_reply=True)
    except TimeoutError as error:
        print('  Caller saw:', error)
    state = dict(scope='same', receipt='uncertain', packet='complete',
                 revision='current', review='approved', window='open')
    if protected:
        print('  Policy returned', route(state))
        ack = portal.receipts.get(key)
        if not ack:
            raise RuntimeError('Cannot reconcile. Hold for review.')
        state['receipt'] = 'confirmed'
        print('  Receipt found.', route(state), 'means no new write.')
        # Deliberate redundant delivery to test the second line of defense.
        print('  Simulating an additional delivery by the message queue.')
        if portal.submit(key, protected) != ack:
            raise RuntimeError('Receipt mismatch')
    else:
        portal.submit(key, protected)
    print('  Final committed writes:', len(portal.rows))
    return len(portal.rows)

if __name__ == '__main__':
    print('INDEPENDENT SYNTHETIC DEMO  /  No model or Lyzr product tested\n')
    check_fixtures()
    before, after = replay(False), replay(True)
    if (before,after) != (2,1):
        raise RuntimeError('Unexpected replay outcome')
    print('\nOne simulated lost response. Two writes without protection, one with it.')
    print('Scope: sequential in-memory replay only. No concurrent requests or restarts.')
