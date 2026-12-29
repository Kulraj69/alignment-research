"""Bundle the observed policies and fresh job draws in a portable offline page."""
import csv
import json
from train import ARMS, DATA, HERE, KEY, SEEDS, SNAPS


def generate(out=HERE, data=DATA):
    with (data/'snapshots.csv').open() as f:
        bank = {(r['arm'],int(r['seed']),int(r['step'])):r['policy'] for r in csv.DictReader(f)}
    content = dict(alphabet=KEY, steps=SNAPS, jobs=(data/'holdout.txt').read_text().splitlines(),
                   policies={a:[[bank[a,s,t] for s in range(SEEDS)] for t in SNAPS] for a in ARMS})
    template = (HERE/'demo.template').read_text(encoding='utf-8')
    page = template.replace('ARCHIVED_DATA', json.dumps(content, separators=(',',':')))
    (out/'demo.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    generate()
