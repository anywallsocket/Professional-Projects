from __future__ import annotations
import json
import os
import numpy as np
from ase.io import write

def _info(atoms, **kv):
    atoms.info.pop('adsorbate_info', None)
    for k, v in kv.items():
        atoms.info[k] = v
    return atoms

def _add_nn(atoms):
    if atoms.calc is not None:
        try:
            atoms.info['nn_energy'] = float(atoms.get_potential_energy())
            atoms.arrays['nn_forces'] = atoms.get_forces(apply_constraint=False)
        except Exception:
            pass
        atoms.calc = None
    return atoms

def _layer_planes(slab, per_layer: int) -> np.ndarray:
    per_layer = int(per_layer or 0)
    n = len(slab)
    if per_layer < 1 or n % per_layer:
        return np.array([], dtype=float)
    n_layers = n // per_layer
    if n_layers < 2:
        return np.array([], dtype=float)
    z = np.asarray(slab.positions[:, 2], dtype=float)
    idx = np.arange(n) // per_layer
    return np.array([z[idx == j].mean() for j in range(n_layers)], dtype=float)

def _adsorbate_depth(slab, probe, per_layer: int) -> dict:
    planes = _layer_planes(slab, per_layer)
    n_ads = len(probe) - len(slab)
    if len(planes) < 2 or n_ads <= 0:
        return {}
    z_min = float(np.min(np.asarray(probe.positions[len(slab):, 2], dtype=float)))
    return {'ads_z_min': z_min, 'depth_below_top': float(planes[-1] - z_min), 'ads_below_top': bool(z_min < planes[-1]), 'ads_embedded': bool(z_min < planes[-2])}

def _wrapped(atoms):
    atoms.wrap()
    return atoms

def write_candidates(collected, out_dir: str, gen: int, per_layer: int=None):
    os.makedirs(out_dir, exist_ok=True)
    frames = []
    stats = {'n_adsorbate': 0, 'n_below_top': 0, 'n_embedded': 0, 'max_depth': 0.0, 'worst': None}
    for rec in collected:
        layers_json = json.dumps(rec.get('layers'), sort_keys=True)
        composite = rec.get('composite')
        base = {'candidate': rec.get('id'), 'run_id': rec.get('run_id', 'unknown'), 'evaluation_id': rec.get('evaluation_id', 'unknown'), 'gen': int(gen), 'facet': rec.get('facet'), 'composite': round(float(composite), 6) if composite is not None else None, 'layers_json': layers_json}
        slabs = rec.get('slabs', [])
        for si, slab in enumerate(slabs):
            frames.append(_add_nn(_info(_wrapped(slab.copy()), kind='slab', slab_config=int(si), **base)))
        for ads, atoms, e_ads, si in rec.get('probes', []):
            extra = {}
            if per_layer and 0 <= int(si) < len(slabs):
                extra = _adsorbate_depth(slabs[int(si)], atoms, per_layer)
            if extra:
                stats['n_adsorbate'] += 1
                stats['n_below_top'] += int(extra['ads_below_top'])
                stats['n_embedded'] += int(extra['ads_embedded'])
                if extra['depth_below_top'] > stats['max_depth']:
                    stats['max_depth'] = extra['depth_below_top']
                if extra['ads_embedded'] and stats['worst'] is None:
                    stats['worst'] = f"{rec.get('id')}/{ads}/cfg{int(si)}"
            frames.append(_add_nn(_info(_wrapped(atoms.copy()), kind='adsorbate', adsorbate=ads, slab_config=int(si), E_ads=float(e_ads) if e_ads is not None else None, **extra, **base)))
    if not frames:
        return (None, stats)
    path = os.path.join(out_dir, f'gen_{int(gen):04d}.extxyz')
    write(path, frames, format='extxyz')
    if stats['n_embedded']:
        print(f"  !! {stats['n_embedded']}/{stats['n_adsorbate']} collected adsorbate frame(s) have an atom below the second layer (deepest {stats['max_depth']:.2f} A below the top plane; e.g. {stats['worst']}).  These are broken structures, not adsorbates -- filter them before using them as DFT input.")
    return (path, stats)
