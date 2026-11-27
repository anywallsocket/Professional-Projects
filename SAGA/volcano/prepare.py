"""Translate a completed NH3 demo into the archived volcano solver's schema."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from ase.io import read, write
from ase.optimize import BFGS
from volcano.calculator import reference_molecule
from volcano.records import atomic_json, atom_record, file_hash
from volcano.thermo import CHE_REFERENCES
from saga.chemistry import make_calculator


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('demo', type=Path, help='Directory containing saga/ and neb/ outputs')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    root = args.demo / 'neb'
    report = json.loads((args.demo/'saga/report.json').read_text())
    info = json.loads((root/'run_info.json').read_text())
    sha = file_hash(args.model)
    if sha != info['model_sha256'] or sha != report['model_identity']['sha256']:
        raise ValueError('Checkpoint must match both stages')
    name = report['best']['id']
    source = root/'inputs'/f'{name}.extxyz'
    slab = read(source)
    if (file_hash(source) != info['slab_sha256'][name] or slab.info['run_id'] != report['run_id']
            or slab.info['candidate'] != name or report['config']['reaction'] != 'nh3'):
        raise ValueError('Mismatched finalist or clean slab')
    if info['slab_relax'][name]['steps'] != 0:
        relaxed = root/'inputs'/f'{name}_relaxed.extxyz'
        if not relaxed.is_file() or file_hash(relaxed) != info.get('relaxed_slab_sha256', {}).get(name):
            raise ValueError('The clean slab moved and its verified final geometry is unavailable.')
        slab = read(relaxed)
    gases = json.loads((args.demo/'saga/gas_references.json').read_text())['gas_energies']
    calc = make_calculator(SimpleNamespace(model_path=str(args.model), device='cpu', precision='float64'))
    gas = reference_molecule('NH3')
    gas.calc = calc
    if not BFGS(gas, logfile=None).run(fmax=.001, steps=500):
        raise ValueError('Gas NH3 failed to relax')
    gases['NH3'] = gas.get_potential_energy()
    clean = info['slab_relax'][name]['energy']
    structures = {'slab': atom_record(slab)}
    energies, provenance = {}, {}
    def consider(sp, at, e, origin):
        if (at.info.get('run_id') != report['run_id'] or at.info.get('candidate') != name
                or list(at.numbers[:len(slab)]) != list(slab.numbers)
                or not np.allclose(at.cell, slab.cell)
                or at[len(slab):].get_chemical_formula() != {'NH2':'H2N','NH3':'H3N','NH':'HN'}.get(sp,sp)):
            raise ValueError(f'Isolated geometry mismatch: {origin}')
        if e < energies.get(sp, np.inf):
            energies[sp], structures[sp], provenance[sp] = e, atom_record(at), origin
    for i, at in enumerate(read(root/'inputs'/f'{name}_probes.extxyz', ':')):
        if at.info['adsorbate'] in ('H','N'):
            consider(at.info['adsorbate'], at, at.info['nn_energy'], f'validation probe {i}')
    endpoints = pd.read_csv(root/'endpoints.csv')
    singles = {('N2_2N','IS'):'N2', ('N_NH','FS'):'NH', ('NH_NH2','FS'):'NH2', ('NH2_NH3','FS'):'NH3'}
    for ep in endpoints.query("status == 'ok'").itertuples():
        sp = singles.get((ep.step, ep.state))
        if ep.slab == name and sp:
            fn = f'{name}_{ep.step}_{ep.state}_{int(ep.endpoint_index):02d}.extxyz'
            consider(sp, read(root/'endpoints'/fn), ep.energy, fn)
    args.out.mkdir(parents=True, exist_ok=False)
    selected = pd.read_csv(root/'coverage.csv').set_index(['slab','step'])
    supplemental = args.out/'n2_recovery'
    recovered = False
    if pd.isna(selected.loc[(name,'N2_2N'), 'selected_pair']):
        from neb.demo_dissociation import recover
        recovered = recover(root, args.model, supplemental)
        if recovered:
            recovery_selection = pd.read_csv(supplemental/'coverage.csv').set_index(['slab','step']).loc[name,'N2_2N']
            fn = f'{recovery_selection.selected_pair}_{int(recovery_selection.selected_images)}.extxyz'
            mol = read(supplemental/'bands'/fn, index=0)
            consider('N2', mol, mol.get_potential_energy(), 'n2_recovery/bands/'+fn+' image 0')
    ads = {s: energies[s]-clean-sum(c*gases[g] for g,c in refs) for s,refs in CHE_REFERENCES.items()}
    row = dict(schema_version=3, reaction='nh3', surface_id=name, run_id=report['run_id'],
               model_sha256=sha, facet=report['best']['facet'], layers=report['best']['layers'],
               structures=structures, E_slab=clean, E_isolated=energies, isolated_sources=provenance,
               gas_refs=gases, E_ads=ads, steps={}, stage_status={'0':'complete'})
    bands = pd.read_csv(root/'nebs.csv')
    pairs = [('N2_2N','N2','N'),('N_NH','N','NH'),('NH_NH2','NH','NH2'),('NH2_NH3','NH2','NH3')]
    for stage,(tag,parent,product) in enumerate(pairs,1):
        band_root = root
        available = bands
        selection = selected.loc[name,tag]
        if tag == 'N2_2N' and recovered:
            band_root = supplemental
            available = pd.read_csv(supplemental/'nebs.csv')
            selection = recovery_selection
        if pd.isna(selection.selected_pair):
            continue
        records = available[(available.pair == selection.selected_pair) & (available.n_images == selection.selected_images) & available.accepted]
        if len(records) != 1:
            raise ValueError(f'Ambiguous selection for {tag}')
        rec = records.iloc[0]
        fn = f'{rec.pair}_{rec.n_images}.extxyz'
        images = read(band_root/'bands'/fn, ':')
        profile = np.array([im.get_potential_energy() for im in images])
        a,z,b = profile[0],profile.max(),profile[-1]
        if not np.allclose([a,z,b,z-a],[rec.E_IS,rec.E_TS,rec.E_FS,rec.barrier],atol=1e-4,rtol=0):
            raise ValueError(f'Saved band disagrees with selected energies: {fn}')
        for im,e in zip(images,profile):
            if im.info.get('run_id') != row['run_id'] or im.info.get('candidate') != name:
                raise ValueError(f'Band scope mismatch: {fn}')
            im.info.update(nn_energy=float(e),surface_id=name,model_sha256=sha)
        write(args.out/fn,images)
        li = energies[parent] if stage==1 else energies[parent]+energies['H']-clean
        lf = 2*energies['N']-clean if stage==1 else energies[product]
        fields=dict(E_IS=a,E_TS=z,E_FS=b,Ea=z-a,Ea_reverse=z-b,Ea_ideal=z-li)
        for k,v in fields.items():
            row.setdefault(k,{})[tag]=v
        row['steps'][tag]=dict(**fields,E_ideal_IS=li,E_ideal_FS=lf,Ea_reverse_ideal=z-lf,
                               converged=True,band_file=fn,source_band_sha256=file_hash(band_root/'bands'/fn))
        row['stage_status'][str(stage)]='complete'
    atomic_json(args.out/f'{name}_full.json',row)


if __name__=='__main__':
    main()
