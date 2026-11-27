from itertools import combinations
import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.data import covalent_radii
VERSION = 'nitrogen-local-sites-v1'

def _mic(vectors, slab):
    v = np.asarray(vectors, float)
    return find_mic(v.reshape(-1, 3), slab.cell, slab.pbc)[0].reshape(v.shape)

def surface_sites(slab, cfg):
    normal = np.cross(slab.cell[0], slab.cell[1])
    if abs(normal[2]) / np.linalg.norm(normal) < 0.9999:
        raise ValueError('Nitrogen placement currently requires z-oriented slabs')
    ids = np.flatnonzero(slab.get_tags() == 1)
    per = len(ids)
    if per < 2:
        raise ValueError('At least two top-layer sites with ASE tag 1 are required')
    pos = slab.positions[ids]
    vectors = _mic(pos[:, None, :] - pos[None, :, :], slab)
    lateral = np.linalg.norm(vectors[..., :2], axis=-1)
    np.fill_diagonal(lateral, np.inf)
    nn = float(np.median(lateral.min(axis=1)))
    if not np.isfinite(nn) or nn < 0.5:
        raise ValueError('Invalid lateral top-layer spacing')
    neighbours = lateral < 1.3 * nn
    sites = []

    def add(local, kind):
        coords = pos[local[0]] + _mic(pos[list(local)] - pos[local[0]], slab)
        centre = coords.mean(axis=0)
        sites.append(dict(position=centre, kind=kind, supports=[ids[i] for i in local]))
    for i in range(per):
        add((i,), 'atop')
    for i, j in combinations(range(per), 2):
        if neighbours[i, j]:
            add((i, j), 'bridge')
    for i in range(per):
        near = list(np.flatnonzero(neighbours[i]))
        for j, k in combinations(near, 2):
            if i < j < k and neighbours[j, k]:
                add((i, j, k), 'hollow3')
    for i in range(per):
        near = list(np.flatnonzero(neighbours[i]))
        for j, k in combinations(near, 2):
            if neighbours[j, k]:
                continue
            for l in np.flatnonzero(neighbours[j] & neighbours[k]):
                group = sorted((i, j, k, int(l)))
                if len(set(group)) != 4 or group[0] != i:
                    continue
                sub = neighbours[np.ix_(group, group)]
                if np.all(sub.sum(axis=1) == 2):
                    add(tuple(group), 'hollow4')
    unique = []
    seen = set()
    for site in sites:
        key = tuple(sorted(site['supports']))
        if key not in seen:
            seen.add(key)
            unique.append(site)
    return unique

def _nitrogen_position(slab, site, clearance=1.65):
    xy = site['position'][:2]
    p = np.array([xy[0], xy[1], site['position'][2] + 0.75])
    v = _mic(slab.positions - p, slab)
    radial = np.linalg.norm(v[:, :2], axis=1)
    local = radial < clearance
    if np.any(local):
        p[2] = max(p[2], float(np.max(slab.positions[local, 2] + np.sqrt(clearance ** 2 - radial[local] ** 2))))
    return p

def place_n2_surface(slab, rng, cfg, trial=0):
    sites = surface_sites(slab, cfg)
    kinds = sorted({s['kind'] for s in sites})
    pool = [s for s in sites if s['kind'] == kinds[trial // 3 % len(kinds)]]
    site = pool[int(rng.integers(len(pool)))]
    p = _nitrogen_position(slab, site)
    angle = float(rng.uniform(0, 2 * np.pi))
    tilt = (0.0, np.pi / 4, np.pi / 2)[trial % 3]
    axis = np.array([np.sin(tilt) * np.cos(angle), np.sin(tilt) * np.sin(angle), np.cos(tilt)])
    coords = np.array([p, p + 1.1 * axis])
    for _ in range(40):
        d = np.linalg.norm(_mic(coords[:, None, :] - slab.positions[None, :, :], slab), axis=-1)
        if float(d.min()) >= 1.55:
            break
        coords[:, 2] += 0.05
    out = slab.copy()
    out += Atoms('N2', positions=coords)
    out.info.update(n_slab=len(slab), nitrogen_seed_version=VERSION, nitrogen_site=site['kind'], nitrogen_orientation=trial % 3)
    return out

def place_2n_surface(parent, rng, n_slab, cfg):
    slab = parent[:n_slab]
    sites = surface_sites(slab, cfg)
    anchor = parent.positions[n_slab:].mean(axis=0)
    pairs = []
    positions = np.array([_nitrogen_position(slab, s) for s in sites])
    displacements = _mic(positions[None, :, :] - positions[:, None, :], slab)
    for i, a in enumerate(sites):
        pa = positions[i]
        for j, b in enumerate(sites[i + 1:], i + 1):
            pb = positions[j]
            if a['supports'] == b['supports']:
                continue
            v = displacements[i, j]
            separation = float(np.linalg.norm(v))
            if not 2.3 <= separation <= 4.5:
                continue
            midpoint = pa + 0.5 * v
            distance = float(np.linalg.norm(_mic(midpoint - anchor, slab)[:2]))
            if distance <= 3.5:
                pairs.append((distance, abs(separation - cfg.fragment_separation), pa, pb, a, b))
    if not pairs:
        raise ValueError('No separated neighbouring surface-site pair for 2N; enlarge the slab or inspect reconstruction')
    score = np.array([d + 0.5 * s for d, s, *_ in pairs])
    prob = np.exp(-(score - score.min()) / 1.0)
    prob /= prob.sum()
    _, _, pa, pb, a, b = pairs[int(rng.choice(len(pairs), p=prob))]
    out = slab.copy()
    out += Atoms('N2', positions=[pa, pb])
    out.info.update(n_slab=n_slab, nitrogen_seed_version=VERSION, nitrogen_site_pair=a['kind'] + '+' + b['kind'])
    return out
