import sys,os
from dataclasses import asdict
from sit_lmpc.config import load_config
def flat(d,p=''):
    o={}
    for k,v in d.items():
        if isinstance(v,dict): o.update(flat(v,p+k+'.'))
        else: o[p+k]=v
    return o
c=[flat(asdict(load_config(f))) for f in sys.argv[1:]]
for k in sorted(set().union(*c)):
    v=[x.get(k) for x in c]
    if any(a!=v[0] for a in v): print(k,v)
