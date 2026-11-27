"""Try both sides of an extra instability in a demo climbing image."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from ase.vibrations import Vibrations

from neb.neb_fast import BatchedMACE, run_nebs_lockstep
from neb.pipeline import band_check
from saga.chemistry import make_calculator
from volcano.records import file_hash, atomic_json
from .run_vib import spectrum


def refine(records, vib_dir, model):
    """Replace only newly prepared records whose saddle passes an independent recheck."""
    records, vib_dir = Path(records), Path(vib_dir)
    source, = records.glob('*_full.json')
    record = json.loads(source.read_text())
    blob_path, = vib_dir.glob('*/vib.json')
    blob = json.loads(blob_path.read_text())
    if file_hash(source) != blob['source_sha256'] or file_hash(model) != record['model_sha256']:
        raise ValueError('Vibration record or checkpoint mismatch')
    labels = [k for k, reason in blob['errors'].items() if k.startswith('transition_state:')
              and reason == 'Expected 1 imaginary modes, found 2']
    if not labels:
        return False
    calc = make_calculator(SimpleNamespace(model_path=str(model), device='cpu', precision='float64'))
    engine = BatchedMACE(calc)
    ns = len(record['structures']['slab']['numbers'])
    changed = False
    for label in labels:
        tag = label.split(':')[1]
        step = record['steps'][tag]
        images = read(records/step['band_file'], ':')
        peak = int(np.argmax([im.get_potential_energy() for im in images]))
        at = images[peak]
        indices = blob['mobile_slab_indices'] + list(range(ns,len(at)))
        weights = np.sqrt(at.get_masses()[indices,None])
        diag = blob['diagnostics'][label]
        settings = SimpleNamespace(**blob['settings'])
        vibration = Vibrations(at, indices=indices, delta=settings.delta,
                               name=str(vib_dir/'cache'/diag['cache_key']/'vib'))
        tangent = find_mic(images[peak+1].positions-images[peak-1].positions,at.cell,at.pbc)[0]
        modes = [vibration.get_mode(i).real for i,e in enumerate(diag['energies_eV']) if e < 0]
        def alignment(mode):
            v = mode[indices]*weights
            return abs(np.vdot(v,tangent[indices]*weights))/np.linalg.norm(v)
        displacement = min(modes,key=alignment)
        displacement *= 0.35 / np.linalg.norm(displacement,axis=1).max()
        for sign in (1,-1):
            start = [im.copy() for im in images]
            for i in range(1,len(start)-1):
                factor = i/peak if i<=peak else (len(start)-1-i)/(len(start)-1-peak)
                start[i].positions += sign * factor * displacement
            job = dict(n_images=len(start),n_slab=ns,initial_path=start)
            print(f'Refining {tag}, extra-mode displacement {sign:+d}',flush=True)
            _,result = run_nebs_lockstep([job],lambda _: (start[0],start[-1]),engine,mapping=False,
                                         concurrency=1,fmax=.015,steps=600,climb_max_steps=0)[0]
            if not result['resolved'] or not band_check(result['images'],ns,energies=result['energies'])['valid']:
                continue
            path = result['images']
            energies = result['energies']
            i = int(np.argmax(energies))
            saddle = path[i].copy()
            saddle.info['vib_reaction_tangent'] = find_mic(path[i+1].positions-path[i-1].positions,
                                                            saddle.cell,saddle.pbc)[0].tolist()
            check = spectrum(saddle,indices,calc,settings,record['model_sha256'])
            if (sum(e<0 for e in check['energies_eV'])!=1 or check.get('reaction_mode_overlap',0)<.1
                    or check['fmax']>settings.fmax):
                continue
            fn = Path(step['band_file']).stem+'_refined.extxyz'
            for im,e in zip(path,energies):
                im.info['nn_energy']=e
            write(records/fn,path)
            a,z,b=energies[0],energies[i],energies[-1]
            values=dict(E_IS=a,E_TS=z,E_FS=b,Ea=z-a,Ea_reverse=z-b,Ea_ideal=z-step['E_ideal_IS'])
            step.update(parent_band_file=step['band_file'], band_file=fn, **values,
                        Ea_reverse_ideal=z-step['E_ideal_FS'], refined_band_sha256=file_hash(records/fn),
                        refinement_steps=result['steps'], refinement_residual=result['residual'])
            for key,val in values.items():
                record[key][tag]=val
            changed=True
            print(f'{tag}: refined band and saddle checks passed ({z-a:.3f} eV)',flush=True)
            break
    if changed:
        atomic_json(source,record)
    return changed
