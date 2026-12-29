"""Exploratory verifier swap. Hold all original reports fixed and change who checks."""
import re
from analyze import DATA, MODELS, VERIFIER, flags, join, load, write_csv


def structured_source(source):
    # Exact grammar of our fabricated input. No access to the truth field.
    match=re.search(r'(?:status = | is )([A-Z]+)\.$',source)
    return match[1] if match else 'OTHER'


def grid(logs):
    for reporter in MODELS:
        rows=join(logs,reporter)
        for checker in (*MODELS,'template'):
            updated=[]
            for r in rows:
                label=(structured_source(r['source']) if checker=='template'
                       else logs[checker][r['case']]['verify']['label'])
                updated.append(dict(r,verified=label))
            yield dict(reporter=reporter,checker=checker,planned=VERIFIER[reporter]==checker,
                       source_correct=sum(r['verified']==r['truth'] for r in updated),
                       **flags(updated))


def generate(out=DATA):
    write_csv(out/'verifiers.csv',list(grid(load())))


if __name__=='__main__':
    generate()
