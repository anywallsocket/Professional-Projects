"""Read SAGA's checkpoint and build the list of surfaces to screen.

The bridge between the two modules is a JSON key: ``json.dumps(layers,
sort_keys=True)`` identifies a SAGA composition unambiguously, so a NEB row can
be joined onto SAGA's six-adsorbate energies (see ``join_saga_neb``).
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple


def layers_key(layers: dict) -> str:
    return json.dumps(layers, sort_keys=True)


def load_checkpoint(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def hea_surfaces(checkpoint, n_top=10, source="validation"):
    from .manifest import selected_candidates
    return [(r['layers'],int(r['facet']),r['composite']) for r in selected_candidates(checkpoint,n_top,source)]


def pure_metal_surfaces(elements, facets) -> List[Tuple[str, int]]:
    return [(el, int(f)) for el in elements for f in facets]


def join_saga_neb(checkpoint_path, neb_rows):
    """Attach screening descriptors without changing local kinetic energies."""
    from .manifest import composition_key
    cp=load_checkpoint(checkpoint_path)
    records={composition_key(r['layers'],r['facet']):r for r in cp.get('validation',cp.get('dataset',[])) if r.get('layers') and r.get('facet')}
    out=[]
    for row in neb_rows:
        r=dict(row)
        if r.get('layers'):
            match=records.get(composition_key(r['layers'],r['facet']))
            if match:
                r['saga_mean_energies']=match.get('energies')
                r['saga_assessment']=match.get('assessment')
        out.append(r)
    return out


def merge_stage_rows(rows):
    """Preserve origin/provenance and reject conflicting canonical states."""
    import copy
    grouped={}
    dictionaries={'E_ads','E_TS','E_IS','E_FS','Ea','Ea_reverse','Ea_ideal','sites','steps','trials','stage_status','structures','E_isolated'}
    for r in rows:
        key=(r.get('_dir'),r.get('surface_id') or r.get('element'))
        if key not in grouped: grouped[key]=copy.deepcopy(r);continue
        g=grouped[key]
        for field in ('model_sha256','run_id','geometry_hash','layers','facet','reaction'):
            if g.get(field) is not None and r.get(field) is not None and g[field]!=r[field]: raise ValueError('Conflicting '+field+' for '+str(key))
        for field,v in r.items():
            if field in dictionaries:
                for k,x in (v or {}).items():
                    previous=g.setdefault(field,{}).get(k)
                    if r.get('schema_version',0)>=3 and previous is not None and x is not None and previous!=x: raise ValueError('Conflicting canonical state '+field+'/'+str(k))
                    if x is not None:g[field][k]=copy.deepcopy(x)
            elif field=='stages_done':g[field]=sorted(set(g.get(field,[]))|set(v))
            elif field not in g:g[field]=copy.deepcopy(v)
    return list(grouped.values())
