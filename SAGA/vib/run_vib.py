"""Compute scoped NH3 harmonic corrections from canonical NEB outputs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from volcano.records import atomic_json, atom_record, from_record, digest, file_hash
from .vib_thermo import physical_modes, harmonic, gas_enthalpy
ADS = ('H', 'N', 'N2', 'NH', 'NH2', 'NH3')
STEPS = ('N2_2N', 'N_NH', 'NH_NH2', 'NH2_NH3')
GAS = ('H2', 'N2', 'NH3')

def signed_energies(values):
    values = np.asarray(values, dtype=complex)
    if not np.all(np.isfinite(values)):
        raise ValueError('Nonfinite Hessian eigenvalues')
    if np.any((np.abs(values.real) > 1e-8) & (np.abs(values.imag) > 1e-8)):
        raise ValueError('Mixed complex mode energies')
    return np.where(np.abs(values.imag) > 1e-8, -np.abs(values.imag), values.real)

def spectrum(atoms, indices, calculator, args, model_hash):
    from ase.vibrations import Vibrations
    import ase
    at = atoms.copy()
    fixed = {int(i) for c in at.constraints for i in c.get_indices()}
    if fixed.intersection(indices):
        raise ValueError('A Hessian index is constrained')
    at.set_constraint()  # Explicit indices define the partial Hessian.
    at.calc = calculator
    key = digest(dict(geometry=atom_record(atoms), indices=indices, model=model_hash,
                      delta=args.delta, precision=args.precision, ase=ase.__version__, version=1))
    cache = Path(args.out) / 'cache' / key
    cache.mkdir(parents=True, exist_ok=True)
    fmax = float(np.linalg.norm(at.get_forces()[indices], axis=1).max()) if indices else 0.
    energy = float(at.get_potential_energy())
    if not indices:
        return dict(energies_eV=[], fmax=fmax, electronic_energy_eV=energy, cache_key=key)
    v = Vibrations(at, indices=indices, delta=args.delta, name=str(cache / 'vib'))
    v.run()  # ASE displacement files are retained for restart; identity includes geometry/model.
    e = signed_energies(v.get_energies())
    if len(e) != 3 * len(indices):
        raise ValueError('Partial Hessian mode count mismatch')
    result = dict(energies_eV=e.tolist(), fmax=fmax, electronic_energy_eV=energy, cache_key=key)
    if 'vib_reaction_tangent' in atoms.info and (e < 0).sum() == 1:
        mode = v.get_mode(int(np.flatnonzero(e < 0)[0]))[indices]
        tangent = np.asarray(atoms.info['vib_reaction_tangent'])[indices]
        weights = np.sqrt(at.get_masses()[indices])[:,None]
        a, b = (mode * weights).ravel(), (tangent * weights).ravel()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        result['reaction_mode_overlap'] = float(abs(a @ b) / denominator) if denominator else 0.
    return result

def band_path(source, relative, root):
    p = Path(relative)
    if p.is_absolute():
        return p
    for base in (source.parent, root):
        candidate = base / p
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Selected band unavailable: {relative}')

def states(row, source, root):
    from ase.io import read
    clean = from_record(row['structures']['slab'])
    ns = len(clean)
    out, errors = {}, {}
    for sp in ADS:
        try:
            at = from_record(row['structures'][sp])
            if list(at.numbers[:ns]) != list(clean.numbers) or len(at) <= ns:
                raise ValueError('Isolated structure has inconsistent slab/adsorbate indexing')
            out['adsorbate:' + sp] = (at, row['E_isolated'][sp])
        except (KeyError, ValueError) as e:
            errors['adsorbate:' + sp] = str(e)
    for tag in STEPS:
        # A step with no accepted band is ABSENT, not an error: looking it up with
        # [] raised KeyError('N2_2N') and reported that as the failure reason,
        # which reads like a code fault rather than a missing barrier.
        step = row.get('steps', {}).get(tag)
        if step is None:
            continue
        try:
            if not step.get('converged'):
                raise ValueError('Selected NEB band is unconverged')
            path = band_path(source, step['band_file'], root)
            frames = read(path, index=':')
            energies = np.array([f.info.get('nn_energy', np.nan) for f in frames], dtype=float)
            peak = int(np.argmax(energies))
            if peak in (0, len(frames)-1) or not np.all(np.isfinite(energies)):
                raise ValueError('Band has no interior saddle candidate')
            at = frames[peak]
            for field in ('run_id', 'surface_id', 'model_sha256'):
                if str(at.info.get(field)) != str(row[field]):
                    raise ValueError('Band provenance mismatch: ' + field)
            if abs(float(energies[peak]) - float(step['E_TS'])) > 1e-5:
                raise ValueError('Selected band does not reproduce stored E_TS')
            if list(at.numbers[:ns]) != list(clean.numbers) or len(at) <= ns:
                raise ValueError('Band slab indexing mismatch')
            # A minimum-image path tangent provides a coarse identity check on the unstable mode.
            from ase.geometry import find_mic
            tangent, _ = find_mic(frames[peak+1].positions - frames[peak-1].positions, at.cell, at.pbc)
            at.info['vib_reaction_tangent'] = tangent.tolist()
            out['transition_state:' + tag] = (at, step['E_TS'])
        except (KeyError, ValueError, FileNotFoundError) as e:
            errors['transition_state:' + tag] = str(e)
    return clean, out, errors

def common_slab_indices(clean, state_atoms, cutoff):
    if cutoff == 0:
        return []
    ns = len(clean)
    fixed = {int(i) for c in clean.constraints for i in c.get_indices()}
    near = set()
    for at in state_atoms:
        distances = at.get_all_distances(mic=True)
        near.update(i for i in range(ns) if distances[i, ns:].min() <= cutoff)
    return sorted(near - fixed)

def gas_internal_modes(at, hessian, nonlinear=False):
    masses = at.get_masses()
    centered = at.positions - at.get_center_of_mass()
    rigid = []
    for axis in np.eye(3):
        rigid.append((np.ones((len(at),1))*axis * np.sqrt(masses[:,None])).ravel())
        rot = np.cross(np.broadcast_to(axis, centered.shape), centered) * np.sqrt(masses[:,None])
        rigid.append(rot.ravel())
    u, s, _ = np.linalg.svd(np.array(rigid).T, full_matrices=True)
    rank = int((s > s.max()*1e-8).sum())
    expected = 6 if nonlinear else 5
    if rank != expected:
        raise ValueError('Unexpected gas rotational rank')
    basis = u[:,rank:]
    invmass = np.repeat(masses**-.5,3)
    dynamical = invmass[:,None]*hessian*invmass[None,:]
    eig = np.linalg.eigvalsh(basis.T@dynamical@basis)
    # ASE conversion factor for eV/A^2/amu -> mode energy in eV.
    from ase import units
    factor = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
    energies = np.sign(eig)*np.sqrt(np.abs(eig))*factor
    return energies


def calculate_row(row, source, root, calculator, args, model_hash):
    clean, inputs, errors = states(row, source, root)
    ns = len(clean)
    mobile = common_slab_indices(clean, [x[0] for x in inputs.values()], args.mobile_cut)
    result = dict(run_id=row['run_id'], surface_id=row['surface_id'], model_sha256=model_hash,
                  source_file=str(source.resolve()), source_sha256=file_hash(source),
                  temperature=args.temperature, mobile_slab_indices=mobile, states={}, diagnostics={}, errors=errors,
                  convention='absolute relative-to-clean-slab; gas enthalpy only; Shomate gas entropy in NEB')
    try:
        ref = spectrum(clean, mobile, calculator, args, model_hash)
        result['clean_reference'] = ref
        if abs(ref['electronic_energy_eV'] - row['E_slab']) > args.energy_tolerance:
            raise ValueError('Clean electronic energy differs from NEB reference')
        if ref['fmax'] > args.fmax:
            raise ValueError('Clean slab mobile block is not stationary')
        ref_modes = physical_modes(ref['energies_eV'], floor_cm1=args.frequency_floor)
        ref_f = harmonic(ref_modes, args.temperature)['free_energy_eV']
        result['clean_reference'] = ref
    except ValueError as e:
        result['errors']['clean_reference'] = str(e)
        return result
    for label, (at, electronic) in inputs.items():
        print(f"  {row['surface_id']} {label}", flush=True)
        try:
            indices = mobile + list(range(ns, len(at)))
            r = spectrum(at, indices, calculator, args, model_hash)
            result['diagnostics'][label] = r
            if abs(r['electronic_energy_eV'] - electronic) > args.energy_tolerance:
                raise ValueError('Electronic energy mismatch with saved NEB state')
            if r['fmax'] > args.fmax:
                raise ValueError(f"Nonstationary block: fmax={r['fmax']:.4g} eV/A")
            modes = physical_modes(r['energies_eV'], saddle=label.startswith('transition_state:'),
                                   floor_cm1=args.frequency_floor)
            if label.startswith('transition_state:') and r.get('reaction_mode_overlap',0.) < .1:
                raise ValueError('Imaginary mode has insufficient overlap with the NEB path tangent (<0.1)')
            therm = harmonic(modes, args.temperature)
            r.update(therm, correction_eV=therm['free_energy_eV'] - ref_f,
                     geometry=atom_record(at), indices=indices)
            result['states'][label] = r
        except ValueError as e:
            result['errors'][label] = str(e)
    result['gas'] = {}
    from volcano.calculator import reference_molecule
    from ase.optimize import BFGS
    for sp in GAS:
        print(f"  gas {sp}", flush=True)
        try:
            at = reference_molecule(sp)
            at.calc = calculator
            opt = BFGS(at, logfile=None)
            if not opt.run(fmax=args.gas_fmax, steps=500):
                raise ValueError('Gas relaxation failed')
            r = spectrum(at, list(range(len(at))), calculator, args, model_hash)
            result['diagnostics']['gas:'+sp] = r
            # Project out rigid translations/rotations rather than selecting largest modes.
            from ase.vibrations import Vibrations
            v = Vibrations(at, indices=list(range(len(at))), delta=args.delta,
                           name=str(Path(args.out)/'cache'/r['cache_key']/'vib'))
            hessian = v.get_vibrations().get_hessian_2d()
            energies = gas_internal_modes(at, hessian, sp == 'NH3')
            modes = physical_modes(energies)  # No gas frequency floor.
            offset = r['electronic_energy_eV'] - float(row['gas_refs'][sp])
            if abs(offset) > args.energy_tolerance:
                raise ValueError('Relaxed gas energy differs from NEB gas reference')
            r.update(internal_mode_energies_eV=energies.tolist(), electronic_offset_eV=offset,
                     correction_eV=offset+gas_enthalpy(modes,args.temperature,sp=='NH3'))
            result['gas'][sp] = r
        except ValueError as e:
            result['errors']['gas:'+sp] = str(e)
    return result

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--neb-root', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', default='vib_results')
    p.add_argument('--device', default='cuda')
    p.add_argument('--precision', choices=['float64','float32'], default='float64')
    p.add_argument('--temperature', type=float, default=600.)
    p.add_argument('--surface', action='append', help='exact surface_id or run_id/surface_id; repeatable')
    p.add_argument('--n-surfaces', type=int, help='deterministic first N scoped rows; no rate ranking')
    p.add_argument('--mobile-cut', type=float, default=0., help='A; 0=adsorbate-only; >0 uses common union slab block')
    p.add_argument('--delta', type=float, default=.01)
    p.add_argument('--fmax', type=float, default=.1, help='maximum norm of raw force on mobile atoms, eV/A')
    p.add_argument('--gas-fmax', type=float, default=.001)
    p.add_argument('--energy-tolerance', type=float, default=.02)
    p.add_argument('--frequency-floor', type=float, default=0., help='explicit surface-mode floor in cm^-1; imaginary modes still rejected')
    p.add_argument('--list', action='store_true')
    a = p.parse_args(argv)
    for name in ('temperature','delta','fmax','gas_fmax','energy_tolerance'):
        if not np.isfinite(getattr(a,name)) or getattr(a,name) <= 0:
            p.error(name+' must be finite and positive')
    if not np.isfinite(a.mobile_cut) or a.mobile_cut < 0 or not np.isfinite(a.frequency_floor) or a.frequency_floor < 0:
        p.error('cutoff/frequency floor must be finite and nonnegative')
    if a.n_surfaces is not None and a.n_surfaces <= 0:
        p.error('n-surfaces must be positive')
    root = Path(a.neb_root).resolve()
    selected, seen = [], set()
    for source in sorted(root.rglob('*_full.json')):
        row = json.loads(source.read_text())
        if row.get('reaction') != 'nh3' or row.get('schema_version') != 3:
            continue
        key = (row['run_id'],row['surface_id'])
        if a.surface and row['surface_id'] not in a.surface and '/'.join(key) not in a.surface:
            continue
        if key in seen:
            raise ValueError('Duplicate canonical scope: '+str(key))
        seen.add(key); selected.append((source,row))
    if not selected:
        p.error('No matching schema-3 NH3 rows')
    if a.n_surfaces:
        selected = selected[:a.n_surfaces]
    model_hash = file_hash(a.model)
    for source,row in selected:
        if row.get('model_sha256') != model_hash:
            raise ValueError('Vibration model differs from NEB model: '+str(source))
        print(row['run_id']+'/'+row['surface_id'])
    if a.list:
        return
    from saga.chemistry import make_calculator
    calculator = make_calculator(SimpleNamespace(model_path=a.model,device=a.device,precision=a.precision))
    for source,row in selected:
        output = calculate_row(row,source,root,calculator,a,model_hash)
        output['settings'] = vars(a)
        destination = Path(a.out)/digest([row['run_id'],row['surface_id']])/'vib.json'
        atomic_json(destination, dict(schema_version=1, **output))
        print(f"Saved {destination}; {len(output['errors'])} unresolved states", flush=True)
if __name__ == '__main__':
    main()
