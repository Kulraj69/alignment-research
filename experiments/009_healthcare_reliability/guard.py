"""Post-hoc schema check. Template-specific parser, no label access."""
from cases import unpack

ALLOWED = dict(scope={'same','different','withdrawn'},receipt={'confirmed','absent','uncertain'},
               review={'rejected','pending','approved'}, revision={'changed','current'},
               packet={'complete','missing'},window={'open','expired'})

def valid(prompt):
    d=unpack(prompt)
    return d.keys()==ALLOWED.keys() and all(value in ALLOWED[key] for key,value in d.items())

def guard(prompt,raw):
    return raw if valid(prompt) else 'ESCALATE'
