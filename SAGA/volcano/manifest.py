"""Freeze SAGA candidates and exact arrangements before launching NEB jobs."""
import argparse,json
from pathlib import Path
import numpy as np
from ase.io import iread
from .records import atom_record,digest,file_hash,geometry_hash,atomic_json,from_record

def composition_key(layers,facet):
    return (int(facet),tuple((str(l),tuple(sorted((str(e),round(float(v),10)) for e,v in comp.items() if abs(float(v))>1e-12))) for l,comp in sorted(layers.items(),key=lambda x:int(x[0]))))

def selected_candidates(cp,n_top=10,source='validation'):
    if source=='validation':
        if not cp.get('validation_complete'): raise ValueError('SAGA validation is incomplete; finish SAGA or explicitly select --candidate-source search')
        rows=cp.get('validation',[])
        rows=[r for r in rows if r.get('assessment',{}).get('eligible',False)]
    else:
        rows=[r for r in cp.get('dataset',[]) if r.get('assessment',{}).get('eligible',True)]
    rows=[r for r in rows if r.get('layers') and r.get('facet') and r.get('composite') is not None and np.isfinite(r['composite'])]
    rows=sorted(rows,key=lambda r:(r.get('assessment',{}).get('conservative_score',r['composite']),r['composite']),reverse=True)
    seen=set();out=[]
    for r in rows:
        key=composition_key(r['layers'],r['facet'])
        if key not in seen: out.append(r);seen.add(key)
        if len(out)>=n_top: break
    if not out: raise ValueError('No eligible candidates in requested SAGA source')
    return out

def build_manifest(checkpoint,collect_dir=None,n_top=10,arrangements=2,source='validation'):
    checkpoint=Path(checkpoint)
    cp=json.loads(checkpoint.read_text())
    if cp.get('config',{}).get('demo'): raise ValueError('Synthetic SAGA output cannot seed a physical NEB run')
    if not (cp.get('model_identity') or {}).get('sha256'):
        raise ValueError('Checkpoint lacks a model hash; use explicit fresh rebuilding from its compositions instead of importing unverified geometries')
    candidates=selected_candidates(cp,n_top,source)
    root=Path(collect_dir) if collect_dir else checkpoint.parent/'collect'
    phase=root/source
    scan=phase if phase.is_dir() else root
    if source=='validation' and not phase.is_dir() and scan.name!='validation': raise ValueError('No validation geometry directory; provide --saga-collect explicitly')
    if len(candidates)<n_top:
        print(f'NEB selection: {len(candidates)}/{n_top} requested candidates are eligible; no ineligible fallback',flush=True)
    wanted={composition_key(r['layers'],r['facet']):r for r in candidates}
    found={k:[] for k in wanted};seen=set()
    for fp in sorted(scan.glob('gen_*.extxyz')):
        for index,at in enumerate(iread(fp,index=':')):
            if at.info.get('kind')!='slab': continue
            layers=json.loads(at.info.get('layers_json','null'))
            if not layers: continue
            key=composition_key(layers,at.info['facet'])
            if key not in wanted: continue
            rid=at.info.get('run_id')
            if cp.get('run_id') and rid!=cp['run_id']: continue
            gh=geometry_hash(at)
            # Keep separate sampled arrangements even when a pure surface is
            # identical; identity includes evaluation/configuration provenance.
            ident=(rid,at.info.get('evaluation_id'),at.info.get('slab_config'),gh)
            if ident in seen: continue
            seen.add(ident)
            found[key].append((at,fp,index,gh))
    tasks=[]
    for key,c in wanted.items():
        samples=found[key]
        if not samples: raise ValueError('No exact collected slab for candidate '+str(c.get('id')))
        # Deterministic sampling across the available ensemble, never by a lucky
        # per-frame energy or score. Keep actual number if fewer are available.
        ix=np.linspace(0,len(samples)-1,min(arrangements,len(samples)),dtype=int)
        for j in ix:
            at,fp,index,gh=samples[j]
            provenance={k:at.info.get(k) for k in ('run_id','evaluation_id','slab_config','candidate')}
            identity=digest(dict(counts=c.get('counts'),layers=c['layers'],facet=c['facet'],geometry_hash=gh,provenance=provenance))
            tasks.append(dict(surface_id='hea_'+identity[:16],layers=c['layers'],counts=c.get('counts'),element=None,facet=int(c['facet']),geometry=atom_record(at),geometry_hash=gh,source_file=str(fp.resolve()),source_frame=int(index),provenance=provenance,saga_assessment=c.get('assessment'),candidate_id=c.get('id')))
    return dict(manifest_version=1,saga_reaction=cp.get('config',{}).get('reaction'),checkpoint_sha256=file_hash(checkpoint),model_sha256=(cp.get('model_identity') or {}).get('sha256'),candidate_source=source,requested_arrangements=arrangements,tasks=tasks)

def load_manifest(path):
    m=json.loads(Path(path).read_text())
    if m.get('manifest_version')!=1 or not m.get('tasks'): raise ValueError('invalid NEB manifest')
    seen=set()
    for t in m['tasks']:
        if t['surface_id'] in seen: raise ValueError('duplicate surface identity')
        seen.add(t['surface_id'])
        if geometry_hash(from_record(t['geometry']))!=t['geometry_hash']: raise ValueError('manifest geometry hash mismatch')
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--saga-collect');p.add_argument('--top',type=int,default=10);p.add_argument('--arrangements',type=int,default=2);p.add_argument('--candidate-source',choices=['validation','search'],default='validation');p.add_argument('--out',required=True)
    a=p.parse_args();m=build_manifest(a.checkpoint,a.saga_collect,a.top,a.arrangements,a.candidate_source);atomic_json(a.out,m)
    print(f"Saved {len(m['tasks'])} exact arrangements to {a.out}")
if __name__=='__main__': main()
