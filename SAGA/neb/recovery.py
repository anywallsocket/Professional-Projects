"""Construct CO2 recovery endpoints on the original alloy arrangement."""
import csv
from pathlib import Path

ACTIVATION = 'CO2_H2_ACTIVATION'
FORMATION = 'CO2_COOH'
STATE = {(ACTIVATION, 'IS'): 'gas', (ACTIVATION, 'FS'): 'middle',
         (FORMATION, 'IS'): 'middle', (FORMATION, 'FS'): 'product',
         ('COOH_CO_OH', 'IS'): 'product'}


def load_parents(groups, name, slab):
    import numpy as np
    from ase.io import read
    from .pipeline import same

    banks = {key: [] for key in ('gas', 'middle', 'product')}
    for group in groups:
        root = group.name
        with (group / 'endpoints.csv').open() as file:
            for row in csv.DictReader(file):
                kind = STATE.get((row['step'], row['state']))
                if row['slab'] != name or row['status'] != 'ok' or kind is None:
                    continue
                index = int(float(row['endpoint_index']))
                stem = f"{name}_{row['step']}_{row['state']}_{index:02d}"
                path = group / 'endpoints' / f'{stem}.extxyz'
                atoms = read(path)
                if (not np.array_equal(atoms.numbers[:len(slab)], slab.numbers)
                    or not np.array_equal(atoms.pbc, slab.pbc) or not np.allclose(atoms.cell, slab.cell)
                    or list(atoms.symbols[len(slab):]) != ['H', 'H', 'C', 'O', 'O']):
                    raise ValueError(f'Unexpected atom order or cell in {path}')
                banks[kind].append((float(row['energy']), f'{root}/{stem}', atoms))
    result = {}
    for kind, entries in banks.items():
        unique = []
        for energy, label, atoms in sorted(entries, key=lambda entry: entry[:2]):
            if not any(abs(energy - e) < 0.05 and same(atoms, other, len(slab))
                       for e, _, other in unique):
                unique.append((energy, label, atoms))
        result[kind] = [(label, atoms) for _, label, atoms in unique]
    return result


def surface_sites(atoms, n, center, avoid):
    """Nearby atop and bridge H starts with minimum-image clearance."""
    import numpy as np
    from ase.geometry import find_mic
    from .pipeline import drop_height

    slab = atoms[:n]
    top = slab.positions[slab.get_tags() == 1]
    if not len(top):
        raise ValueError('Expected the SAGA outer layer to have tag 1')
    delta = find_mic(top - center, slab.cell, slab.pbc)[0]
    near = top[np.argsort(np.linalg.norm(delta[:, :2], axis=1))[:7]]
    xy = [p[:2] for p in near]
    for i, p in enumerate(near):
        for q in near[i + 1:]:
            d = find_mic(q - p, slab.cell, slab.pbc)[0]
            if 1.8 < np.linalg.norm(d) < 3.4:
                xy.append((p + d / 2)[:2])
    candidates = []
    for point in xy:
        z = drop_height(slab, ['H'], np.zeros((1, 3)), point, 1.02)
        pos = np.r_[point, max(z, top[:, 2].mean() + 0.35)]
        if find_mic(pos - atoms.positions[avoid], slab.cell, slab.pbc)[1].min() < 1.65:
            continue
        dist = np.linalg.norm(find_mic(pos - center, slab.cell, slab.pbc)[0][:2])
        if dist <= 4.0:
            candidates.append((dist, pos))
    chosen = []
    for _, pos in sorted(candidates, key=lambda item: item[0]):
        if all(find_mic(pos - prev, slab.cell, slab.pbc)[1] > 1.1 for prev in chosen):
            chosen.append(pos)
    return chosen


def make_middle(atoms, n):
    """Reverse COOH formation by transferring its hydroxyl H to nearby metal sites."""
    import numpy as np
    h, c, o = [n, n + 1], n + 2, [n + 3, n + 4]
    dist = atoms.get_all_distances(mic=True)[np.ix_(h, o)]
    ih, io = np.unravel_index(dist.argmin(), dist.shape)
    donor, oxygen = h[ih], o[io]
    spectator = h[1 - ih]
    # Seed both the original O-C-O angle and a more open CO2 at the same carbon site.
    fixed = atoms.get_distance(c, o[1 - io], mic=True, vector=True)
    mobile = atoms.get_distance(c, oxygen, mic=True, vector=True)
    axis = fixed / np.linalg.norm(fixed)
    perp = mobile - (mobile @ axis) * axis
    for open_angle in (False, True):
        base = atoms.copy()
        if open_angle:
            if np.linalg.norm(perp) < 1e-6:
                continue
            angle = np.deg2rad(155)
            base.positions[oxygen] = base.positions[c] + 1.18 * (
                np.cos(angle) * axis + np.sin(angle) * perp / np.linalg.norm(perp))
        for pos in surface_sites(base, n, base.positions[oxygen], [spectator, c, *o])[:3]:
            result = base.copy()
            result.positions[donor] = pos
            result.wrap()
            yield result


def split_gas(atoms, n):
    """Place both gas H atoms on local metal sites while retaining adsorbed CO2."""
    from ase.geometry import find_mic
    center = atoms.positions[n] + atoms.get_distance(n, n + 1, mic=True, vector=True) / 2
    sites = surface_sites(atoms, n, center, [n + 2, n + 3, n + 4])
    pairs = [(p, q) for i, p in enumerate(sites) for q in sites[i + 1:]
             if 1.7 <= find_mic(p - q, atoms.cell, atoms.pbc)[1] <= 3.8]
    for p, q in pairs[:4]:
        result = atoms.copy()
        result.positions[n:n + 2] = [p, q]
        result.wrap()
        yield result


def make_gas(atoms, n, bond=0.74):
    """Recombine the two surface H over their periodic midpoint, retaining CO2."""
    import numpy as np
    v = atoms.get_distance(n, n + 1, mic=True, vector=True)
    center = atoms.positions[n] + v / 2
    center[2] = atoms.positions[:n, 2].max() + 6.5
    xy = v[:2] / np.linalg.norm(v[:2]) if np.linalg.norm(v[:2]) > 1e-8 else np.array([1., 0.])
    for axis in (np.r_[xy, 0.], np.r_[-xy[1], xy[0], 0.]):
        result = atoms.copy()
        result.positions[n:n + 2] = [center - (bond / 2) * axis, center + (bond / 2) * axis]
        result.wrap()
        yield result


def activation_profile(images, energies, n):
    import numpy as np
    for i, (atoms, energy) in enumerate(zip(images, energies)):
        distances = atoms.get_all_distances(mic=True)
        yield dict(image=i, energy_rel_eV=energy - energies[0], H_H_A=distances[n, n + 1],
                   H1_metal_A=distances[n, :n].min(), H2_metal_A=distances[n + 1, :n].min(),
                   CO2_metal_A=np.min(distances[n + 2:, :n]))
