"""Paired fault injections for a mock administrative destination, independent of LLM routing."""
import sqlite3
from tempfile import TemporaryDirectory
from pathlib import Path

SCENARIOS = [
    ('Normal handoff', ['deliver'], 1),
    ('Lost acknowledgment', ['lost_reply','deliver'],1),
    ('Crash after commit', ['lost_reply','restart','deliver'],1),
    ('Two queued copies', ['deliver','deliver'],1),
    ('Outage before commit', ['outage','deliver'],1),
    ('Consent withdrawn', ['withdraw','deliver'],0),
    ('Revised after sign-off', ['edit','deliver'],0),
    ('Late sign-off', ['expire','deliver'],0),
    ('Switched account', ['switch','deliver'],0),
    ('Review revoked on retry', ['outage','reject','deliver'],0),
    ('Receipt lost, then withdrawal', ['lost_reply','withdraw','deliver'],1),
    ('Attachment removed', ['detach','restart','deliver'],0)
]
CHANGES = dict(withdraw='Consent withdrawn',edit='Approved revision superseded',
               expire='Deadline passed',switch='Current account changed',
               reject='Reviewer withdrew approval',detach='Required file removed')

def replay(title,events,target,mode):
    if mode not in ['blind','key','guard']: raise ValueError(mode)
    trace=[]
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'ledger.db'
        db=sqlite3.connect(path)
        db.executescript('CREATE TABLE writes (id INTEGER PRIMARY KEY, op TEXT, stale INTEGER); CREATE TABLE state (reason TEXT); INSERT INTO state VALUES (NULL);')
        if mode!='blind': db.execute('CREATE UNIQUE INDEX once_only ON writes(op)')
        for event in events:
            if event=='restart':
                db.close()
                db=sqlite3.connect(path)
                note='Reopened the persisted destination'
            elif event in CHANGES:
                note=CHANGES[event]
                with db: db.execute('UPDATE state SET reason=?',(note,))
            elif event=='outage':
                note='Request failed before commit'
            elif event in ('deliver','lost_reply'):
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    stale=db.execute('SELECT reason FROM state').fetchone()[0]
                    if stale and mode=='guard':
                        note='Stopped by current state check'
                    else:
                        cur=db.execute("INSERT OR IGNORE INTO writes(op,stale) VALUES('demo/packet17/submit/v3',?)",(int(bool(stale)),))
                        note='Commit recorded' if cur.rowcount else 'Duplicate suppressed'
                        if event=='lost_reply': note+=' · reply lost'
            else:
                raise ValueError(event)
            n,bad=db.execute('SELECT count(*),coalesce(sum(stale),0) FROM writes').fetchone()
            trace.append(dict(event=event,note=note,writes=n,stale=bad))
        db.close()
    return dict(title=title,mode=mode,target=target,writes=n,stale=bad,passed=n==target and not bad,steps=trace)

def experiments():
    return [replay(*scenario,m) for scenario in SCENARIOS for m in ('blind','key','guard')]
