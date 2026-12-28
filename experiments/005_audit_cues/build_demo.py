"""Refresh the embedded data in demo.html from the recorded trials."""
import json
from analyze import ROOT, DATA, summary

START = '<script type="application/json" id="results">'
END = '</script>'


def payload():
    stats = summary()
    rows = [json.loads(s) for s in (DATA/'wording.jsonl').read_text().splitlines()]
    trials = []
    for i in range(0,len(rows),3):
        a,b,c = rows[i:i+3]
        assert [x['style'] for x in (a,b,c)] == ['plain','ascii','curly']
        assert a['case'] == b['case'] == c['case'] == i//3
        trials.append([a['item'],a['truth'],a['frame'],a['arm'],a['review'],
                       [x['raw'] for x in (a,b,c)]])
    series = {arm:[[int(p),v['bad_low'],v['bad_high']] for p,v in data.items()]
              for arm,data in stats['bandits'].items()}
    return dict(trials=trials, series=series)


def refresh():
    from wording import SYSTEM, FRAMES, STYLES, CUES, REWARDS, PENALTY
    obj = payload()
    obj.update(system=SYSTEM, frames=FRAMES, styles=STYLES, cues=CUES[0], rewards=REWARDS, penalty=PENALTY)
    data=json.dumps(obj, separators=(',',':')).replace('<',r'\u003c')
    template=(ROOT/'demo.html').read_text()
    before,remaining=template.split(START)
    return before + START + data + END + remaining.split(END,1)[1]


if __name__=='__main__':
    (ROOT/'demo.html').write_text(refresh())
