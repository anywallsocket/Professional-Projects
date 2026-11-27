"""Reoptimize a geometry-seeded N2 dissociation path on a matching demo (100) slab."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from ase import Atoms
from ase.geometry import find_mic
from ase.io import read, write
from saga.chemistry import make_calculator
from volcano.records import file_hash
from .neb_fast import BatchedMACE, relax_lockstep, run_nebs_lockstep
from .pipeline import validate, band_check


def recover(root, model, out):
    info = json.loads((root/'run_info.json').read_text())
    coverage = pd.read_csv(root/'coverage.csv')
    row = coverage.loc[coverage.step == 'N2_2N'].iloc[0]
    if row.accepted:
        return False
    name = row.slab
    path = root/'inputs'/f'{name}.extxyz'
    if file_hash(path) != info['slab_sha256'][name] or file_hash(model) != info['model_sha256']:
        raise ValueError('N2 recovery input or model identity mismatch')
    if info['slab_relax'][name]['steps']:
        path = root/'inputs'/f'{name}_relaxed.extxyz'
        if file_hash(path) != info['relaxed_slab_sha256'][name]:
            raise ValueError('Relaxed clean slab identity mismatch')
    slab = read(path)
    if slab.info.get('facet') != 100 or len(slab) != 27 or not set(slab.symbols) <= {'Cu','Ni'}:
        return False
    with np.load(Path(__file__).with_name('n2_100_path.npz')) as ref:
        scale = np.linalg.solve(ref['cell'], slab.cell.array)
        mismatch = find_mic(ref['base'] @ scale - (slab.positions-slab.positions[0]), slab.cell, slab.pbc)[1]
        if not np.array_equal(slab.get_tags(), ref['tags']) or mismatch.max() > 0.7:
            return False
        images = []
        for offsets in ref['offsets'] @ scale:
            im = slab.copy()
            im.set_positions(slab.positions + offsets[:-2])
            im += Atoms('N2', positions=slab.positions[0] + offsets[-2:])
            images.append(im)
    print('Testing a geometry-seeded N2 dissociation band on the current finalist', flush=True)
    engine = BatchedMACE(make_calculator(SimpleNamespace(model_path=str(model),device='cpu',precision=info['args']['dtype'])))
    ends = [images[0].copy(),images[-1].copy()]
    rs = relax_lockstep(ends,engine,fmax=.05,steps=600,optimizer='lbfgs', maxstep=.1)
    out.mkdir(parents=True)
    for at,r,frags in zip(ends,rs,[['N2'],['N','N']]):
        status = validate(at,len(slab),frags,slab) if r['converged'] else 'unconverged'
        if status != 'ok':
            print(f'N2 recovery endpoint {frags}: {status}', flush=True)
            return False
    shifts=[find_mic(a.positions-b.positions, slab.cell, slab.pbc)[0] for a,b in zip(ends,[images[0],images[-1]])]
    for im,t in zip(images,np.linspace(0,1,len(images))):
        im.set_positions(im.positions+(1-t)*shifts[0]+t*shifts[1])
    job=dict(n_images=len(images),n_slab=len(slab),initial_path=images)
    _,r=run_nebs_lockstep([job],lambda _: (images[0],images[-1]),engine,mapping=False,concurrency=1,
                           fmax=.05,steps=750,climb_fmax=.20,climb_max_steps=100)[0]
    pd.DataFrame(r['log']).to_csv(out/'forces.csv',index=False)
    checks = band_check(r['images'],len(slab),energies=r['energies']) if r['converged'] else {}
    (out/'diagnostics.json').write_text(json.dumps(dict(model_sha256=info['model_sha256'],
        slab_sha256=file_hash(path), template_sha256=file_hash(Path(__file__).with_name('n2_100_path.npz')),
        endpoint_relaxations=rs, steps=r['steps'], residual=r['residual'], converged=r['converged'],
        resolved=r['resolved'], geometry_checks=checks, error=r.get('error')),indent=2,default=float))
    if not r['resolved'] or not checks.get('valid'):
        print('N2 recovery band failed acceptance',flush=True)
        return False
    pair=f'{name}_N2_2N_seeded'
    (out/'bands').mkdir()
    write(out/'bands'/f'{pair}_{len(images)}.extxyz',r['images'])
    energies=r['energies']
    pd.DataFrame([dict(slab=name,step='N2_2N',pair=pair,n_images=len(images),accepted=True,E_IS=energies[0],
                       E_TS=max(energies),E_FS=energies[-1],barrier=r['barrier'],steps=r['steps'],residual=r['residual'])]).to_csv(out/'nebs.csv',index=False)
    pd.DataFrame([dict(slab=name,step='N2_2N',selected_pair=pair,selected_images=len(images))]).to_csv(out/'coverage.csv',index=False)
    print(f"N2 recovery accepted: {r['barrier']:.3f} eV in {r['steps']} steps", flush=True)
    return True
