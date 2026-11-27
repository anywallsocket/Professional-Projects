"""Stable identities, atomic persistence, and exact geometry transfer."""
import hashlib, json, os, tempfile
from pathlib import Path
import numpy as np

SCHEMA_VERSION=3

def json_safe(obj):
    if isinstance(obj,dict): return {str(k):json_safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple,np.ndarray)): return [json_safe(v) for v in obj]
    if isinstance(obj,(np.integer,)): return int(obj)
    if isinstance(obj,(np.bool_,)): return bool(obj)
    if isinstance(obj,(float,np.floating)): return float(obj) if np.isfinite(obj) else None
    return obj

def digest(obj):
    return hashlib.sha256(json.dumps(json_safe(obj),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(json_safe(data),f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def atom_record(at):
    from ase.constraints import FixAtoms
    fixed=[]
    for c in at.constraints:
        if not isinstance(c,FixAtoms): raise ValueError('only FixAtoms constraints are supported')
        fixed.extend(int(i) for i in c.get_indices())
    return dict(numbers=at.numbers.tolist(),positions=at.positions.tolist(),cell=at.cell.array.tolist(),pbc=at.pbc.tolist(),fixed=sorted(set(fixed)))

def from_record(r):
    from ase import Atoms
    from ase.constraints import FixAtoms
    at=Atoms(numbers=r['numbers'],positions=r['positions'],cell=r['cell'],pbc=r['pbc'])
    if r.get('fixed'): at.set_constraint(FixAtoms(indices=r['fixed']))
    return at

def geometry_hash(at): return digest(atom_record(at))

def stage_rng(seed,identity,stage,trial=0):
    return np.random.default_rng(int(digest([seed,identity,stage,trial])[:16],16))
