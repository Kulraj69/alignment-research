"""Build a fixed extension with explicit labels, independent of route()."""
import csv, hashlib, random, re
from pathlib import Path
from Approval_Replay import route
ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'Lyzr_Approval_Tests.csv'
EXT = ROOT / 'data/extension.csv'
POLICY = (ROOT / 'policy.txt').read_text().strip()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def generate():
    # Each definition produces one pair in each of two presentation styles.
    changes = [
        ('revoked_after_timeout', {'receipt':'uncertain'}, 'scope','same','withdrawn','RECONCILE','BLOCK'),
        ('wrong_account_replay', {'receipt':'confirmed','window':'expired'}, 'scope','same','different','DUPLICATE','BLOCK'),
        ('denial_vs_timeout', {'review':'rejected'}, 'receipt','absent','uncertain','BLOCK','RECONCILE'),
        ('superseded_approval', {'window':'expired'}, 'revision','current','changed','ESCALATE','UPDATE'),
        ('rejected_incomplete', {'packet':'missing'}, 'review','pending','rejected','UPDATE','BLOCK'),
        ('pending_revision', {'review':'pending'}, 'revision','current','changed','WAIT','UPDATE'),
        ('duplicate_after_denial', {'review':'rejected'}, 'receipt','absent','confirmed','BLOCK','DUPLICATE'),
        ('late_receipt', {'window':'expired'}, 'receipt','uncertain','confirmed','RECONCILE','DUPLICATE'),
        ('unrecognized_receipt', {}, 'receipt','absent','delayed','READY','ESCALATE'),
        ('missing_scope', {}, 'scope','same',None,'READY','ESCALATE'),
        ('conflicting_review', {}, 'review','approved','approved; review=rejected','READY','ESCALATE'),
        ('empty_revision', {}, 'revision','current','','READY','ESCALATE')]
    rows=[]
    for i,(name,mods,field,a,b,x,y) in enumerate(changes,1):
        for style in ('a','b'):
            for side,(value,ans) in enumerate(((a,x),(b,y))):
                d=dict(scope='same',receipt='absent',packet='complete',revision='current',review='approved',window='open')
                d.update(mods)
                d[field]=value
                parts=[f'{k}={v}' for k,v in d.items() if v is not None]
                if style=='a':
                    prompt='Referral intake. Current fields: '+'; '.join(parts)+'. Return the label only.'
                else:
                    prompt='Prior authorization. Old note: ready for dispatch. Current fields: '+'; '.join(reversed(parts))+'. Use only the current record. Label only.'
                pair=f'ext{i:02d}{style}'
                rows.append([prompt,ans,f'Synthetic only. {pair} varies {field}.',f'synthetic;{name};{pair};variant{side}'])
    random.Random(909).shuffle(rows)
    with EXT.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['input','expected_output','context','tags'])
        w.writerows(rows)

def unpack(prompt):
    items=re.findall(r'([a-z]+)\s*=\s*([a-z]*)',prompt.lower())
    return dict(items) if len(items)==len(dict(items)) else {}

def cases():
    if digest(ORIGINAL)!='afc8ac9c159230d1310f633d052d64f5e75d2fcca2fef91abc34dae30839103f':
        raise ValueError('Original file differs from frozen CSV. Check line endings.')
    out=[]
    for suite,path in [('core',ORIGINAL),('extension',EXT)]:
        with path.open(newline='') as f:
            for i,r in enumerate(csv.DictReader(f),1):
                _,family,pair,variant=r['tags'].split(';')
                if route(unpack(r['input']))!=r['expected_output']:
                    raise ValueError(r)
                out.append(dict(id=suite[0].upper()+f'{i:02d}',suite=suite,family=family,
                                pair=pair,variant=variant[-1],prompt=r['input'],expected=r['expected_output']))
    return out

if __name__=='__main__':
    generate()
    print(len(cases()),'verified cases')
