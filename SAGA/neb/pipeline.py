"""Batched endpoint and NEB searches with shared-site and independent starts."""
import argparse
import hashlib
import json
import platform
import signal
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# fragments: element list + positions (A), binding atom first
FRAGMENTS = {
    'H': (['H'], [[0, 0, 0]]),
    'N': (['N'], [[0, 0, 0]]),
    'NH': (['N', 'H'], [[0, 0, 0], [0, 0, 1.03]]),
    'NH2': (['N', 'H', 'H'], [[0, 0, 0], [0.81, 0, 0.62], [-0.81, 0, 0.62]]),
    'NH3': (['N', 'H', 'H', 'H'], [[0, 0, 0], [0.94, 0, 0.38], [-0.47, 0.81, 0.38], [-0.47, -0.81, 0.38]]),
    'N2': (['N', 'N'], [[0, 0, 0], [0, 0, 1.12]]),
}
FRAGMENTS.update({
    'O': (['O'], [[0, 0, 0]]),
    'OH': (['O', 'H'], [[0, 0, 0], [0, 0, 0.97]]),
    'H2O': (['O', 'H', 'H'], [[0, 0, 0], [0.76, 0, 0.59], [-0.76, 0, 0.59]]),
    'CO': (['C', 'O'], [[0, 0, 0], [0, 0, 1.13]]),
    'CO2': (['O', 'C', 'O'], [[0, 0, 0], [0, 0, 1.16], [0, 0, 2.32]]),
    'COOH': (['C', 'O', 'O', 'H'], [[0, 0, 0], [1.175, 0, 0], [-0.806, 1.07, 0], [-0.25, 1.94, 0]]),
    'H2(g)': (['H', 'H'], [[0, 0, 0], [0, 0, 0.74]]),
    'O2(g)': (['O', 'O'], [[0, 0, 0], [0, 0, 1.21]]),
})
from .reactions import MECHANISMS

STEPS = {s.tag: (s.reactants, s.products) for m in MECHANISMS.values() for s in m.steps}
LADDER = (5, 7)
CO2_ENDPOINT_LIMITED = {'CO2_H2_ACTIVATION', 'CO2_COOH'}


# ------------------------------------------------------------ geometry ---

def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def oriented(name, rng):
    """Random orientation with the binding atom (index 0) lowest."""
    sym, pos = FRAGMENTS[name]
    pos = np.array(pos, float)
    if name == 'CO2':
        mode = rng.integers(3)
        if mode:
            phi = rng.uniform(0, 2*np.pi)
            axis = np.array([np.cos(phi), np.sin(phi), 0.])
            rise = 0.36 if mode == 1 else 0.
            lateral = np.sqrt(1.18**2 - rise**2)
            return sym, np.array([-lateral*axis + [0,0,rise], [0,0,0], lateral*axis + [0,0,rise]])
    if len(sym) == 1:
        return sym, pos
    for _ in range(200):
        p = pos @ random_rotation(rng).T
        if p[0, 2] <= p[1:, 2].min() - 0.2:
            return sym, p
    return sym, pos


def drop_height(slab, sym, rel, xy, factor):
    """Anchor height where the closest fragment-slab pair touches at factor x covalent sum."""
    from ase.data import atomic_numbers, covalent_radii
    from ase.geometry import find_mic
    ads = rel.copy()
    ads[:, :2] += xy
    d = ads[:, None, :2] - slab.positions[None, :, :2]
    flat = np.concatenate([d.reshape(-1, 2), np.zeros((d.shape[0] * d.shape[1], 1))], axis=1)
    w, _ = find_mic(flat, slab.cell, slab.pbc)
    dxy2 = (w[:, :2] ** 2).sum(1).reshape(len(ads), len(slab))
    rs = (covalent_radii[[atomic_numbers[s] for s in sym]][:, None] + covalent_radii[slab.numbers][None, :]) * factor
    gap = rs ** 2 - dxy2
    h = np.where(gap > 0, slab.positions[None, :, 2] - rel[:, 2][:, None] + np.sqrt(np.clip(gap, 0, None)), -np.inf)
    return h.max() if np.isfinite(h.max()) else slab.positions[:, 2].max() + 2.0


def build(slab, frags, rng, factor=1.05, r_lo=2.0, r_hi=3.5, min_sep=2.0,
          center=None, direction=None, poses=None):
    """One random start: slab + fragments, adsorbate atoms sorted by element."""
    from ase import Atoms
    from ase.geometry import find_mic
    cell2 = np.asarray(slab.cell)[:2, :2]
    top_plane = slab.positions[slab.get_tags() == 1, 2].mean()
    for attempt in range(100):
        xy0 = rng.uniform(0, 1, 2) @ cell2 if center is None else center
        placed = []
        for k, name in enumerate(frags):
            pose = poses.get(name) if poses else None
            sym, rel = pose[:2] if pose is not None else oriented(name, rng)
            if k == 0:
                xy = xy0
            else:
                r, th = np.sqrt(rng.uniform(r_lo ** 2, r_hi ** 2)), rng.uniform(0, 2 * np.pi)
                if direction is not None and attempt == 0:
                    th = direction + (k - 1) * np.pi
                xy = xy0 + r * np.array([np.cos(th), np.sin(th)])
            if name.endswith('(g)'):
                z = slab.positions[:, 2].max() + 6.5 - rel[:, 2].min()
            else:
                z = drop_height(slab, sym, rel, xy, factor)
                z = max(z, top_plane - rel[:, 2].min())
                if pose is not None:
                    z = pose[2][2] if name == 'CO2' and np.allclose(xy, pose[2][:2]) else max(z, pose[2][2])
            p = rel.copy()
            p[:, :2] += xy
            p[:, 2] += z
            placed.append((sym, p))
        pos = np.vstack([p for _, p in placed])
        sym = sum((s for s, _ in placed), [])
        frag_id = np.concatenate([[k] * len(s) for k, (s, _) in enumerate(placed)])
        ok = True
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if frag_id[i] != frag_id[j]:
                    _, d = find_mic(pos[j] - pos[i], slab.cell, slab.pbc)
                    ok &= float(d) >= min_sep
        if ok:
            break
    else:
        raise ValueError(f'Unable to place separated fragments {frags}')
    order = np.argsort([Atoms(s).numbers[0] for s in sym], kind='stable')
    a = slab.copy()
    a += Atoms([sym[i] for i in order], positions=pos[order])
    a.set_constraint([c.copy() for c in slab.constraints])
    a.wrap()
    return a


def saga_poses(path, slab):
    """Read probe fragments from the same evaluation and clean slab arrangement."""
    from ase.geometry import find_mic
    from ase.io import read

    file = Path(path).with_name(f'{Path(path).stem}_probes.extxyz')
    bank = {}
    if not file.is_file() or not file.stat().st_size:
        return bank
    n = len(slab)
    for atoms in read(file, index=':', format='extxyz'):
        species = atoms.info['adsorbate']
        if species not in FRAGMENTS:
            continue
        if not np.array_equal(atoms.numbers[:n], slab.numbers) or not np.allclose(atoms.cell, slab.cell):
            raise ValueError(f'{file}: probe and slab use different atom order or cell')
        fragment = atoms[n:]
        if sorted(fragment.symbols) != sorted(FRAGMENTS[species][0]):
            raise ValueError(f'{file}: probe symbols disagree with {species}')
        anchor = fragment.positions[fragment.positions[:, 2].argmin()]
        relative = find_mic(fragment.positions - anchor, slab.cell, slab.pbc)[0]
        bank.setdefault(species, []).append((fragment.get_chemical_symbols(), relative, anchor))
    return bank


def linked_starts(slab, step, bank, initials, rng, trial):
    """Start opposite endpoints around a shared adsorbate site."""
    from ase.geometry import find_mic
    from types import SimpleNamespace
    from .nitrogen_geometry import place_2n_surface, place_n2_surface

    reactants, products = STEPS[step]
    poses = {species: choices[int(rng.integers(len(choices)))]
             for species, choices in bank.items() if species in reactants + products}
    source = initials[trial % len(initials)][0] if initials else None
    primary = reactants[0]
    use_pose = primary in poses and (source is None or trial % 2 == 0)
    if use_pose:
        center = poses[primary][2][:2]
    elif source is not None:
        adsorbates = source.positions[len(slab):]
        anchor = (source.get_chemical_symbols()[len(slab):].index('C')
                  if primary == 'CO2' else adsorbates[:, 2].argmin())
        center = adsorbates[anchor, :2]
    else:
        center = rng.uniform(0, 1, 2) @ np.asarray(slab.cell)[:2, :2]
    direction = rng.uniform(0, 2 * np.pi)
    if step == 'N2_2N':
        # Reuse the original adjacent-site construction. Unwrap the parent
        # molecule first so its center stays on the same site across a seam.
        config = SimpleNamespace(fragment_separation=3.2)
        if use_pose:
            left = build(slab, reactants, rng, center=center, poses=poses)
        elif source is not None and trial % 4 != 3:
            left = source.copy()
        else:
            left = place_n2_surface(slab, rng, config, trial)
        n = len(slab)
        anchor = left.positions[n].copy()
        left.positions[n:] = anchor + find_mic(left.positions[n:] - anchor, slab.cell, slab.pbc)[0]
        right = place_2n_surface(left, rng, n, config)
        left.wrap()
        right.wrap()
        return left, right
    if source is not None and not use_pose:
        return source.copy(), build(slab, products, rng, center=center, direction=direction, poses=poses)
    return tuple(build(slab, fragments, rng, center=center, direction=direction, poses=poses)
                 for fragments in (reactants, products))


def components(atoms, idx, scale=1.25):
    """Connected adsorbate fragments (bond if d < scale x covalent sum), as lists of atom indices."""
    from ase.data import covalent_radii
    n = len(idx)
    d = atoms.get_all_distances(mic=True)[np.ix_(idx, idx)]
    r = covalent_radii[atoms.numbers[idx]]
    bond = d < scale * (r[:, None] + r[None, :])
    seen, out = set(), []
    for i in range(n):
        if i in seen:
            continue
        stack, comp = [i], []
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            comp.append(j)
            stack += [k for k in range(n) if bond[j, k] and k not in seen]
        out.append([idx[c] for c in comp])
    return out


def formula(atoms, comp):
    symbols = [atoms[i].symbol for i in comp]
    for name, (expected, _) in FRAGMENTS.items():
        if sorted(symbols) != sorted(expected):
            continue
        if name == 'COOH':
            carbon = comp[symbols.index('C')]
            hydrogen = comp[symbols.index('H')]
            oxygen = [i for i in comp if atoms[i].symbol == 'O']
            if (max(atoms.get_distances(carbon, oxygen, mic=True)) > 1.77 or
                    min(atoms.get_distances(hydrogen, oxygen, mic=True)) > 1.21 or
                    atoms.get_distance(carbon, hydrogen, mic=True) < 1.34):
                return 'rearranged'
        return name
    return 'unknown'


def validate(atoms, n_slab, frags, slab_ref, contact=2.7, sink=0.3, slab_move=1.0, details=None):
    """'ok', or why a relaxed endpoint is rejected: wrong fragments, sunk below the top
    layer, a fragment > contact A from every slab atom, or slab atoms moved > slab_move A."""
    from ase.geometry import find_mic
    idx = list(range(n_slab, len(atoms)))
    comps = components(atoms, idx)
    got = sorted(formula(atoms, c) for c in comps)
    if got != sorted(frags):
        return 'fragments:' + '+'.join(got)
    top = atoms.positions[:n_slab, 2].max()
    top_mean = atoms.positions[:n_slab][atoms.positions[:n_slab, 2] > top - 1.0, 2].mean()
    if atoms.positions[idx, 2].min() < top_mean - sink:
        return 'sunk'
    for c in comps:
        _, d = find_mic((atoms.positions[c][:, None, :] - atoms.positions[None, :n_slab, :]).reshape(-1, 3),
                        atoms.cell, atoms.pbc)
        species = formula(atoms, c)
        if species.endswith('(g)'):
            if atoms.positions[c, 2].min() < top + 5.5:
                if details is not None:
                    details.update(rejected_fragment=species, fragment_height_A=float(atoms.positions[c, 2].min() - top))
                return 'gas_too_low'
        elif d.min() > contact:
            if details is not None:
                details.update(rejected_fragment=species, fragment_contact_A=float(d.min()))
            return 'desorbed'
    _, d = find_mic(atoms.positions[:n_slab] - slab_ref.positions, atoms.cell, atoms.pbc)
    if d.max() > slab_move:
        return 'slab_distorted'
    return 'ok'


def same(a, b, n_slab, tol=0.3):
    """Same minimum: per-element matched adsorbate positions all within tol (mic)."""
    from ase.geometry import find_mic
    from scipy.optimize import linear_sum_assignment
    for z in np.unique(a.numbers[n_slab:]):
        ia = n_slab + np.flatnonzero(a.numbers[n_slab:] == z)
        ib = n_slab + np.flatnonzero(b.numbers[n_slab:] == z)
        _, d = find_mic((b.positions[ib][None] - a.positions[ia][:, None]).reshape(-1, 3), a.cell, a.pbc)
        d = d.reshape(len(ia), len(ib))
        r, c = linear_sum_assignment(d)
        if d[r, c].max() > tol:
            return False
    return True


def band_check(images, n_slab, energies=None, slab_move=1.0, clash=1.2, stretch=1.5, spike=2.0):
    """Flags for a converged band: slab atoms pushed away, adsorbate atoms too close
    to slab atoms, an adsorbate bond present at both ends broken along the way, or a
    peak image more than `spike` eV above both neighbours (seen only in broken bands)."""
    from ase.data import covalent_radii
    from ase.geometry import find_mic
    a0, a1 = images[0], images[-1]
    move = max(float(find_mic(im.positions[:n_slab] - a0.positions[:n_slab], a0.cell, a0.pbc)[1].max())
               for im in images)
    close = min(float(im.get_all_distances(mic=True)[n_slab:, :n_slab].min()) for im in images)
    idx = np.arange(n_slab, len(a0))
    r = covalent_radii[a0.numbers[idx]]
    rs = r[:, None] + r[None, :]
    keep = (a0.get_all_distances(mic=True)[np.ix_(idx, idx)] < 1.25 * rs) & \
           (a1.get_all_distances(mic=True)[np.ix_(idx, idx)] < 1.25 * rs)
    np.fill_diagonal(keep, False)
    broke = any((im.get_all_distances(mic=True)[np.ix_(idx, idx)][keep] > stretch * rs[keep]).any() for im in images)
    e = np.array([im.get_potential_energy() for im in images] if energies is None else energies)
    k = int(np.argmax(e))
    jump = float(e[k] - max(e[k - 1], e[k + 1])) if 0 < k < len(e) - 1 else 0.0
    flags = [f for f, bad in (('slab_moved', move > slab_move), ('clash', close < clash), ('bond_broken', broke),
                              ('spike', jump > spike)) if bad]
    return dict(valid=not flags, flags='+'.join(flags), slab_move=round(move, 2), min_ads_slab=round(close, 2))


def ads_hop(a, b, n_slab):
    """Largest adsorbate-atom displacement between IS and FS after atom mapping (A)."""
    from .neb_fast import map_atoms
    x, y = map_atoms(a, b, skip=range(n_slab))
    return float(np.linalg.norm(y.positions[n_slab:] - x.positions[n_slab:], axis=1).max())


# ----------------------------------------------------------------- main ---

def main(argv=None, progress=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('runs/neb'))
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--saga-run', type=Path, help='Completed SAGA run directory')
    inputs.add_argument('--slabs', nargs='+', help='Clean ASE slabs with top-layer tag 1')

    p.add_argument('--model', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--dtype', default='float32', choices=['float32', 'float64'])
    p.add_argument('--endpoint-bank', action='append', default=[], type=Path)
    p.add_argument('--reaction', choices=list(MECHANISMS))
    p.add_argument('--endpoints-only', action='store_true', help='Stop after endpoint relaxation and pairing')
    p.add_argument('--res', type=int, default=3, help='res*res random starts per state and slab')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--relax-fmax', type=float, default=0.05)
    p.add_argument('--relax-steps', type=int, default=750)
    p.add_argument('--linked-starts', type=int, default=8, help='additional shared-site pairs per slab and step')
    p.add_argument('--co2-linked-starts', type=int, default=16,
                   help='shared-site pairs for CO₂ H₂ activation and COOH formation')
    p.add_argument('--hop', type=float, default=4.0, help='max adsorbate-atom displacement for a pair (A)')
    p.add_argument('--max-pairs', type=int, default=12, help='at most this many pairs per slab and step')
    p.add_argument('--order', choices=['floor', 'local', 'random'], default='floor',
                   help='floor: lowest max(E_IS, E_FS) first; local: shortest hop, then a low-energy linked pair; random: shuffled')
    p.add_argument('--stop-valid', type=int, default=2,
                   help='stop a slab+step after this many valid bands (0 = run all pairs)')
    p.add_argument('--ladder', type=int, nargs='+', default=list(LADDER))
    p.add_argument('--neb-steps', type=int, default=750)
    p.add_argument('--stop-stalled', action='store_true', help='Release persistently high-force climbing bands for another pair')
    p.add_argument('--fmax', type=float, default=0.05)
    p.add_argument('--climb-after', type=int, default=20)
    p.add_argument('--climb-fmax', type=float, default=0.0,
                   help='Switch to climbing below this plain-band force (eV/A), or at --climb-after')
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--max-batch', type=int, default=32, help='structures per model call (halved automatically on OOM)')
    p.add_argument('--budget-min', type=float, default=45, help='no new pairs after this (process minutes)')
    p.add_argument('--hard-min', type=float, default=54, help='stop all NEBs after this (process minutes)')
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args(argv)
    if a.out.exists():
        p.error(f'Output directory already exists: {a.out}')
    if a.saga_run:
        from .inputs import finalist
        reaction, name, slab, probes = finalist(a.saga_run)
        if a.reaction and a.reaction != reaction:
            p.error('Reaction differs from the SAGA run')
        a.reaction = reaction
    elif not a.reaction:
        p.error('--slabs requires --reaction')
    a.steps = [s.tag for s in MECHANISMS[a.reaction].steps]
    t_proc = time.time()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    minutes = lambda: (time.time() - t_proc) / 60
    import torch
    torch.set_num_threads(a.threads)
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        sys.exit('CUDA unavailable to PyTorch; select --device cpu or check the GPU installation.')
    from ase.io import read, write
    from saga.chemistry import make_calculator
    from types import SimpleNamespace
    from .neb_fast import BatchedMACE, relax_lockstep, run_nebs_lockstep

    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    if a.saga_run:
        inputs_dir = out / 'inputs'
        inputs_dir.mkdir()
        path = inputs_dir / f'{name}.extxyz'
        write(path, slab)
        if probes:
            write(inputs_dir / f'{name}_probes.extxyz', probes)
        a.slabs = [str(path)]
    for d in ('endpoints', 'logs', 'bands'):
        (out / d).mkdir()
    import ase
    from importlib.metadata import version
    info = dict(args={k: str(v) for k, v in vars(a).items()}, python=platform.python_version(),
                ase=ase.__version__, convergence_metric='max_atom_neb_force_norm_all_interior_v1',
                packages={pkg: version(pkg) for pkg in ('mace-torch', 'e3nn', 'numpy', 'scipy', 'scikit-learn')},
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    save_info = lambda: (out / 'run_info.json').write_text(json.dumps(info, indent=1))

    with Path(a.model).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    info['model_sha256'] = digest.hexdigest()
    info['slab_sha256'] = {Path(path).stem: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                           for path in a.slabs}
    for bank in a.endpoint_bank:
        previous = json.loads((bank / 'run_info.json').read_text())
        if previous.get('model_sha256') != info['model_sha256'] or any(
                previous.get('slab_sha256', {}).get(k) != v for k, v in info['slab_sha256'].items()):
            p.error(f'Endpoint bank contains different inputs: {bank}')
    engine = BatchedMACE(make_calculator(SimpleNamespace(model_path=a.model, device=a.device, precision=a.dtype)))
    info['load_min'] = round(minutes(), 2)
    print(f'[{minutes():5.1f} min] model loaded', flush=True)

    # clean slabs, relaxed together
    slabs = {Path(f).stem: read(f) for f in a.slabs}
    names = list(slabs)

    def top_layer(sl):
        z = sl.positions[:, 2]
        zs = np.sort(z)[::-1]
        gap = np.flatnonzero(-np.diff(zs) > 0.8)          # first gap > 0.8 A below the top
        top = np.array(sl.get_chemical_symbols())[z > (zs[gap[0] + 1] if len(gap) else z.min() - 1)]
        el, c = np.unique(top, return_counts=True)
        q = c / c.sum()
        return dict(formula=sl.get_chemical_formula(), top=' '.join(f'{e}{k}' for e, k in zip(el, c)),
                    S_top=round(float(-(q * np.log(q)).sum()), 2))
    info['slabs'] = {k: top_layer(v) for k, v in slabs.items()}
    rs = relax_lockstep(list(slabs.values()), engine, fmax=a.relax_fmax, steps=a.relax_steps)
    info['slab_relax'] = dict(zip(names, rs))
    print(f'[{minutes():5.1f} min] {len(slabs)} slabs relaxed: ' +
          ', '.join(f"{k} {r['steps']} steps{'' if r['converged'] else ' (NOT converged)'}" for k, r in zip(names, rs)),
          flush=True)

    if not all(r['converged'] for r in rs):
        save_info()
        raise RuntimeError('Clean slab relaxation failed')
    if a.saga_run and rs[0]['steps']:
        relaxed_file = out / 'inputs' / f'{name}_relaxed.extxyz'
        write(relaxed_file, slabs[name])
        info['relaxed_slab_sha256'] = {name: hashlib.sha256(relaxed_file.read_bytes()).hexdigest()}

    # Independent endpoint starts provide both a fallback and relaxed anchors
    # for the linked starts below. Both batches use LBFGS and the same gates.
    rng = np.random.default_rng(a.seed)
    rows, valid, linked_ids = [], {}, {}

    def relax_starts(starts):
        if progress and starts:
            progress(f"relaxing {len(starts)} {starts[0]['mode']} endpoints")
        results = relax_lockstep([start['atoms'] for start in starts], engine,
                                 fmax=a.relax_fmax, steps=a.relax_steps, maxstep=0.15,
                                 max_batch=a.max_batch, optimizer='lbfgs')
        for start, result in zip(starts, results):
            slab_name, step, state = (start[field] for field in ('slab', 'step', 'state'))
            slab = slabs[slab_name]
            atoms, energy = start['atoms'], result['energy']
            frags = STEPS[step][0 if state == 'IS' else 1]
            details = {}
            status = validate(atoms, len(slab), frags, slab, details=details) if result['converged'] else 'unconverged'
            index = None
            if status == 'ok':
                bank = valid.setdefault((slab_name, step, state), [])
                index = next((i for i, (other, e) in enumerate(bank)
                              if abs(e - energy) < 0.05 and same(atoms, other, len(slab))), None)
                if index is None:
                    index = len(bank)
                    bank.append((atoms, energy))
                    write(out / 'endpoints' / f'{slab_name}_{step}_{state}_{index:02d}.extxyz', atoms)
                else:
                    status = 'duplicate'
                if start['mode'] == 'linked':
                    linked_ids.setdefault((slab_name, step, start['trial']), {})[state] = index
            if status not in ('ok', 'duplicate') and step in CO2_ENDPOINT_LIMITED:
                rejected = out / 'rejected'
                rejected.mkdir(exist_ok=True)
                write(rejected / f"{slab_name}_{step}_{state}_{start['mode']}_{start['trial']}.extxyz", atoms)
            rows.append(dict(slab=slab_name, step=step, state=state, trial=start['trial'],
                             mode=start['mode'], endpoint_index=index, status=status,
                             energy=energy, relax_steps=result['steps'], fmax=result['fmax'], **details))

    starts = [dict(slab=sl, step=step, state=state, trial=trial, mode='independent',
                   atoms=build(slabs[sl], frags, rng))
              for sl in names for step in a.steps
              for state, frags in zip(('IS', 'FS'), STEPS[step])
              for trial in range(a.res * a.res)]
    t = time.time()
    print(f'[{minutes():5.1f} min] relaxing {len(starts)} independent starts', flush=True)
    relax_starts(starts)
    starts = []
    poses = {Path(path).stem: saga_poses(path, slabs[Path(path).stem]) for path in a.slabs}
    for sl in names:
        for step in a.steps:
            initials = sorted(valid.get((sl, step, 'IS'), []), key=lambda item: item[1])
            n_trials = a.co2_linked_starts if step in CO2_ENDPOINT_LIMITED else a.linked_starts
            for trial in range(n_trials):
                try:
                    endpoints = linked_starts(slabs[sl], step, poses[sl], initials, rng, trial)
                except ValueError as exc:
                    rows.append(dict(slab=sl, step=step, state='pair', trial=trial, mode='linked',
                                     status='placement_failed', reason=str(exc)))
                    continue
                starts.extend(dict(slab=sl, step=step, state=state, trial=trial, mode='linked', atoms=atoms)
                              for state, atoms in zip(('IS', 'FS'), endpoints))
    print(f'[{minutes():5.1f} min] relaxing {len(starts)} linked starts', flush=True)
    relax_starts(starts)
    # Recover local endpoint partners from this candidate's own relaxed banks.
    from .recovery import ACTIVATION, FORMATION, make_middle, split_gas, make_gas
    for sl in names:
        n = len(slabs[sl])
        starts = []
        def add(step, state, mode, atoms):
            starts.append(dict(slab=sl, step=step, state=state, trial=len(starts),
                               mode=mode, atoms=atoms.copy()))
        if a.reaction != 'co2':
            from .recovery import surface_sites
            for step in a.steps:
                left, right = STEPS[step]
                gas = step in ('2H_H2','2O_O2')
                if not gas and step not in ('N_NH','NH_NH2','NH2_NH3','H2O_OH_H','OH_O_H'):
                    continue
                # Start from the intact molecule for H transfer or two bound atoms for recombination.
                parent_state = 'IS' if gas or a.reaction == 'h2o' else 'FS'
                child_state = 'FS' if parent_state == 'IS' else 'IS'
                parents = valid.get((sl, step, parent_state), [])
                for index in sorted(range(len(parents)), key=lambda i: parents[i][1])[:8]:
                    atoms = parents[index][0]
                    if gas:
                        geoms = make_gas(atoms, n, 0.74 if step == '2H_H2' else 1.21)
                    else:
                        # Move one H from NHx, OH or water to a nearby site.
                        donor = n + index % sum(atoms.numbers[n:] == 1)
                        avoid = [i for i in range(n, len(atoms)) if i != donor]
                        geoms = []
                        for site in surface_sites(atoms, n, atoms.positions[donor], avoid)[:3]:
                            geom = atoms.copy()
                            geom.positions[donor] = site
                            geom.wrap()
                            geoms.append(geom)
                    for geom in geoms:
                        add(step, child_state, 'linked', geom)
                        trial = a.linked_starts + len(starts)
                        starts[-1]['trial'] = trial
                        linked_ids[sl, step, trial] = {parent_state: index}
            relax_starts(starts)
            continue
        if a.endpoint_bank:
            from .recovery import load_parents
            parents = load_parents(a.endpoint_bank, sl, slabs[sl])
            for kind, step, state in [('gas', ACTIVATION, 'IS'), ('middle', ACTIVATION, 'FS'),
                                      ('product', FORMATION, 'FS')]:
                for _, atoms in parents[kind]:
                    add(step, state, 'imported', atoms)
            relax_starts(starts)
            starts = []
        for atoms, _ in valid.get((sl, FORMATION, 'IS'), []):
            add(ACTIVATION, 'FS', 'shared_middle', atoms)
        products = sorted(valid.get((sl, FORMATION, 'FS'), []) +
                          valid.get((sl, 'COOH_CO_OH', 'IS'), []), key=lambda x: x[1])
        for atoms, _ in products[:8]:
            add(FORMATION, 'FS', 'shared_product', atoms)
            for geom in make_middle(atoms, n):
                add(ACTIVATION, 'FS', 'reverse_cooh', geom)
        for atoms, _ in sorted(valid.get((sl, ACTIVATION, 'IS'), []), key=lambda x: x[1])[:8]:
            for geom in split_gas(atoms, n):
                add(ACTIVATION, 'FS', 'split_h2', geom)
        relax_starts(starts)
        starts = []
        middle = valid.get((sl, ACTIVATION, 'FS'), [])
        for atoms, _ in middle:
            add(FORMATION, 'IS', 'shared_middle', atoms)
        for index in sorted(range(len(middle)), key=lambda i: middle[i][1])[:16]:
            for geom in make_gas(middle[index][0], n):
                add(ACTIVATION, 'IS', 'linked', geom)
                trial = a.co2_linked_starts + len(starts)
                starts[-1]['trial'] = trial
                linked_ids[sl, ACTIVATION, trial] = {'FS': index}
        relax_starts(starts)
    info['relax_min'] = round((time.time() - t) / 60, 2)
    if torch.cuda.is_available():
        info['relax_gpu_peak_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    ep = pd.DataFrame(rows)
    ep.to_csv(out / 'endpoints.csv', index=False)
    print(ep.groupby(['slab', 'step', 'state', 'mode']).status.value_counts().unstack(fill_value=0).to_string(),
          flush=True)

    groups = []
    for sl in names:
        n_slab = len(slabs[sl])
        for step in a.steps:
            initial = valid.get((sl, step, 'IS'), [])
            final = valid.get((sl, step, 'FS'), [])
            links = {(ids['IS'], ids['FS']) for (name, tag, _), ids in linked_ids.items()
                     if name == sl and tag == step and ids.keys() == {'IS', 'FS'}}
            gas_step = any(f.endswith('(g)') for state in STEPS[step] for f in state)
            base_hop = 8.0 if gas_step else a.hop
            paired_hop = base_hop
            if gas_step:
                paired_hop = 9.0
            elif step == 'N2_2N':
                paired_hop = max(5.5, a.hop)
            pairs = []
            for i, (left, e_is) in enumerate(initial):
                for j, (right, e_fs) in enumerate(final):
                    linked = (i, j) in links
                    hop = ads_hop(left, right, n_slab)
                    same_site = True
                    if step in CO2_ENDPOINT_LIMITED:
                        from ase.geometry import find_mic
                        carbon = n_slab + 2
                        same_site = float(find_mic(right.positions[carbon] - left.positions[carbon],
                                                   left.cell, left.pbc)[1]) <= 1.5
                    if hop <= (paired_hop if linked else base_hop):
                        pairs.append(dict(slab=sl, step=step, n_slab=n_slab, pair=f'{sl}_{step}_{i:02d}_{j:02d}',
                                          IS=i, FS=j, linked=linked, same_site=same_site, hop=round(hop, 3), E_IS=e_is, E_FS=e_fs,
                                          n_images=a.ladder[0], stage=0))
            rng.shuffle(pairs)
            if a.order == 'floor':
                pairs.sort(key=lambda r: (not r['same_site'], max(r['E_IS'], r['E_FS']), r['hop']))
            paired = [r for r in pairs if r['linked']]
            unpaired = [r for r in pairs if not r['linked']]
            if a.order == 'local':
                group = sorted(pairs, key=lambda r: (not r['same_site'], r['hop'],
                                                      max(r['E_IS'], r['E_FS'])))
                if paired:
                    backup = min(paired, key=lambda r: (not r['same_site'], max(r['E_IS'], r['E_FS']), r['hop']))
                    if backup != group[0]:
                        group.remove(backup)
                        group.insert(1, backup)
            else:
                group = [pool[i] for i in range(max(len(paired), len(unpaired)))
                         for pool in (paired, unpaired) if i < len(pool)]
            group = group[:a.max_pairs]
            groups.append(group)
            print(f'{sl} {step}: {len(initial)} IS x {len(final)} FS, {len(paired)} linked and '
                  f'{len(unpaired)} cross-pairs within the hop limits, queued {len(group)}', flush=True)
    # interleave slabs and steps so every one gets pairs before the budget runs out
    jobs = [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]
    queued = {(sl, step): sum(j['slab'] == sl and j['step'] == step for j in jobs)
              for sl in names for step in a.steps}
    info['pairs_queued'] = len(jobs)
    if a.endpoints_only:
        pd.DataFrame([dict(slab=sl, step=step, pairs_eligible=count)
                      for (sl, step), count in queued.items()]).to_csv(out / 'endpoint_pairs.csv', index=False)
        pd.DataFrame(dict(structures=engine.call_sizes, seconds=engine.call_seconds)).to_csv(out / 'calls.csv', index=False)
        info.update(total_min=round(minutes(), 2), oom_splits=engine.oom_splits,
                    max_batch_that_fit=engine.max_ok)
        save_info()
        print(f'[{minutes():5.1f} min] endpoint search complete. {len(jobs)} eligible pairs within the per-step cap.',
              flush=True)
        return
    save_info()

    # 5. NEB ladder
    neb_rows = []
    n_valid = {}                       # (slab, step) -> valid bands so far
    t_neb = time.time()

    def solved(job):
        return a.stop_valid > 0 and n_valid.get((job['slab'], job['step']), 0) >= a.stop_valid

    def load(job):
        return (valid[(job['slab'], job['step'], 'IS')][job['IS']][0],
                valid[(job['slab'], job['step'], 'FS')][job['FS']][0])

    def on_done(job, r):
        if progress:
            progress(f"{job['step']} · {job['n_images']} images · final force {r['residual']:.3f} eV/Å")
        n = job['n_images']
        name = f"{job['pair']}_{n}"
        pd.DataFrame(r['log']).to_csv(out / 'logs' / f'{name}.csv', index=False)
        chk = dict(valid=None, flags=None, slab_move=None, min_ads_slab=None)
        if r['converged'] and r['images'] is not None:
            write(out / 'bands' / f'{name}.extxyz', r['images'])
            if job['step'] == ACTIVATION:
                from .recovery import activation_profile
                pd.DataFrame(activation_profile(r['images'], r['energies'], job['n_slab'])).to_csv(
                    out / 'bands' / f'{name}_profile.csv', index=False)
            chk = band_check(r['images'], len(slabs[job['slab']]), energies=r['energies'])
            if chk['valid'] and r['resolved']:
                n_valid[(job['slab'], job['step'])] = n_valid.get((job['slab'], job['step']), 0) + 1
        neb_rows.append(dict({k: job[k] for k in ('slab', 'step', 'pair', 'IS', 'FS', 'linked', 'hop', 'E_IS', 'E_FS', 'stage')},
                             n_images=n, converged=r['converged'], resolved=r['resolved'], cut=bool(r['aborted']),
                             stalled=r.get('stalled', False),
                             steps=r['steps'], residual=r['residual'], barrier=r['barrier'],
                             E_TS=max(r['energies']) if r['resolved'] else None, **chk,
                             accepted=bool(r['converged'] and r['resolved'] and chk['valid']),
                             seconds=round(r['seconds'], 1), error=r.get('error'),
                             gpu_structures=(r['steps'] + 1) * (n - 2)))
        pd.DataFrame(neb_rows).to_csv(out / 'nebs.csv', index=False)
        pd.DataFrame(dict(structures=engine.call_sizes, seconds=engine.call_seconds)).to_csv(out / 'calls.csv', index=False)
        if neb_rows[-1]['accepted']:
            verdict = 'accepted'
        elif r['converged']:
            verdict = 'converged, unresolved peak' if not r['resolved'] else 'converged, failed band check'
        elif r['aborted']:
            verdict = 'cut (time)'
        elif r.get('stalled'):
            verdict = 'stalled (high climbing-band forces)'
        elif r.get('error'):
            verdict = r['error']
        else:
            verdict = 'not converged'
        if chk['flags']:
            verdict += f" [{chk['flags']}]"
        print(f"[{minutes():5.1f} min] {job['pair']:34s} {n} images: {verdict} "
              f"steps={r['steps']} force={r['residual']:.3f}/{a.fmax:g} eV/Å", flush=True)
        retry = (not r['converged'] or not r['resolved'] or chk['flags'] == 'spike')
        if (retry and not r['aborted'] and not r.get('stalled') and not r.get('error') and not solved(job)
                and job['stage'] + 1 < len(a.ladder)):
            return dict(job, stage=job['stage'] + 1, n_images=a.ladder[job['stage'] + 1])
        return None

    import threading
    stop_beat = threading.Event()

    def heartbeat():
        while not stop_beat.wait(120):
            mem = (f', GPU memory peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB'
                   if torch.cuda.is_available() else '')
            print(f'[{minutes():5.1f} min] running: {len(neb_rows)} NEB stages done{mem}', flush=True)
    threading.Thread(target=heartbeat, daemon=True).start()
    if progress:
        progress(f'{len(jobs)} candidate bands queued')
    run_nebs_lockstep(jobs, load, engine, concurrency=a.concurrency, fmax=a.fmax, steps=a.neb_steps,
                      climb_fmax=a.climb_fmax, climb_max_steps=a.climb_after, max_batch=a.max_batch,
                      stop_launching=lambda: minutes() > a.budget_min, on_done=on_done,
                      abort=lambda s, res: minutes() > a.hard_min, skip=solved, stop_stalled=a.stop_stalled)
    stop_beat.set()
    coverage = []
    for (sl, step), count in queued.items():
        stages = [r for r in neb_rows if r['slab'] == sl and r['step'] == step]
        accepted = [r for r in stages if r['accepted']]
        selected = min(accepted, key=lambda r: (r['E_TS'], r['pair']), default={})
        coverage.append(dict(slab=sl, step=step, pairs_queued=count,
                             pairs_tried=len({row['pair'] for row in stages}),
                             stages_finished=len(stages), accepted=len(accepted),
                             selected_pair=selected.get('pair'), selected_images=selected.get('n_images'),
                             selected_E_TS_eV=selected.get('E_TS'),
                             forward_barrier_eV=selected.get('barrier')))
    pd.DataFrame(coverage).to_csv(out / 'coverage.csv', index=False)
    info['neb_min'] = round((time.time() - t_neb) / 60, 2)
    info['total_min'] = round(minutes(), 2)
    info['oom_splits'], info['max_batch_that_fit'] = engine.oom_splits, engine.max_ok
    save_info()
    print(f'[{minutes():5.1f} min] done: {len(neb_rows)} NEB stages -> {out}/nebs.csv', flush=True)
    covered = sum(row['accepted'] > 0 for row in coverage)
    print(f'Accepted barriers for {covered}/{len(coverage)} slab–step combinations.', flush=True)


if __name__ == '__main__':
    main()
