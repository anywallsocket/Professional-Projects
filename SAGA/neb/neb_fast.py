"""Faster NEB with MACE: all moving images evaluated in one batched model call.

    from .neb_fast import BatchedMACE, run_neb
    engine = BatchedMACE(mace_calculator)          # wraps an existing MACECalculator
    result = run_neb(initial, final, engine, n_images=5, fmax=0.05, steps=250)

Also: per-element atom mapping before interpolation, residual logged every step,
optional early abort.
"""
import time

import numpy as np


def neb_force_fmax(band):
    """Maximum per-atom NEB force norm, including the climbing image.

    ASE's get_residual() omits the climbing image and uses a different norm;
    it must not decide whether a climbing-image band meets fmax.
    """
    forces = np.asarray(band.get_forces(), dtype=float)
    if not np.isfinite(forces).all():
        return float('inf')
    return float(np.linalg.norm(forces.reshape(-1, 3), axis=1).max())


class BatchedMACE:
    """Evaluate many structures in one MACE forward pass (no stress)."""

    def __init__(self, calc):
        self.calc = calc
        self.model = calc.models[0]
        self.dtype = next(self.model.parameters()).dtype
        self.calls = 0           # batched model calls
        self.structures = 0      # structures evaluated
        self.seconds = 0.0       # total time in evaluate()
        self.prep_seconds = 0.0  # graph building + host->device copy
        self.model_seconds = 0.0 # forward + force backward (synchronized on GPU)
        self.call_seconds = []   # per-call wall time, to spot recompiles
        self.call_sizes = []     # structures per call
        self.oom_splits = 0      # batches halved after CUDA out-of-memory
        self.max_ok = None       # largest batch known to fit after an OOM

    def evaluate(self, atoms_list):
        """Like _evaluate, but on CUDA out-of-memory the batch is halved and retried,
        and later batches are capped at the size that last fit."""
        import torch
        cap = self.max_ok or len(atoms_list)
        if len(atoms_list) > cap:
            return [r for i in range(0, len(atoms_list), cap) for r in self.evaluate(atoms_list[i:i + cap])]
        try:
            return self._evaluate(atoms_list)
        except torch.cuda.OutOfMemoryError:
            if len(atoms_list) == 1:
                raise
            torch.cuda.empty_cache()
            self.oom_splits += 1
            half = (len(atoms_list) + 1) // 2
            self.max_ok = half if self.max_ok is None else min(self.max_ok, half)
            print(f'CUDA out of memory at {len(atoms_list)} structures; using batches of <= {half}', flush=True)
            return self.evaluate(atoms_list[:half]) + self.evaluate(atoms_list[half:])

    def _evaluate(self, atoms_list):
        import torch
        from mace import data as mace_data
        from mace.tools import torch_geometric

        c = self.calc
        t0 = time.perf_counter()
        keyspec = mace_data.KeySpecification(info_keys=c.info_keys, arrays_keys=c.arrays_keys)
        data = [mace_data.AtomicData.from_config(
                    mace_data.config_from_atoms(a, key_specification=keyspec, head_name=c.head),
                    z_table=c.z_table, cutoff=c.r_max, heads=c.available_heads)
                for a in atoms_list]
        for atoms, graph in zip(atoms_list, data):
            if not atoms.pbc.all() and atoms.cell.rank == 3:
                graph.cell = graph.cell.new_tensor(np.asarray(atoms.cell)).reshape(graph.cell.shape)
        batch = next(iter(torch_geometric.dataloader.DataLoader(data, batch_size=len(data), shuffle=False)))
        batch = batch.to(c.device)
        for key in batch.keys:
            v = batch[key]
            if torch.is_tensor(v) and torch.is_floating_point(v):
                batch[key] = v.to(self.dtype)
        cuda = str(c.device).startswith('cuda')
        if cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        out = self.model(batch.to_dict(), compute_stress=False, training=False)
        if cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        e = out['energy'].detach().cpu().double().numpy() * c.energy_units_to_eV
        f = out['forces'].detach().cpu().double().numpy() * (c.energy_units_to_eV / c.length_units_to_A)
        ptr = batch['ptr'].cpu().numpy()
        self.calls += 1
        self.structures += len(atoms_list)
        dt = time.perf_counter() - t0
        self.seconds += dt
        self.prep_seconds += t1 - t0
        self.model_seconds += t2 - t1
        self.call_seconds.append(dt)
        self.call_sizes.append(len(atoms_list))
        return [(float(e[k]), f[ptr[k]:ptr[k + 1]].copy()) for k in range(len(atoms_list))]


def attach(images, engine):
    """Give each image a proxy calculator. The first proxy asked after a position
    update evaluates every stale image in one batch."""
    from ase.calculators.calculator import Calculator, all_changes

    state = {'pos': [None] * len(images), 'res': [None] * len(images)}

    def refresh():
        stale = [k for k, im in enumerate(images)
                 if state['pos'][k] is None or not np.array_equal(state['pos'][k], im.positions)]
        if stale:
            for k, r in zip(stale, engine.evaluate([images[k] for k in stale])):
                state['pos'][k] = images[k].positions.copy()
                state['res'][k] = r

    class Proxy(Calculator):
        implemented_properties = ['energy', 'free_energy', 'forces']

        def __init__(self, k):
            super().__init__()
            self.k = k

        def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            refresh()
            e, f = state['res'][self.k]
            self.results = dict(energy=e, free_energy=e, forces=f.copy())

    for k, im in enumerate(images):
        im.calc = Proxy(k)


def map_atoms(initial, final, skip=()):
    """Reorder same-element atoms in FS to minimise minimum-image displacement
    (Hungarian assignment per element), then unwrap FS onto IS's images."""
    from ase.geometry import find_mic
    from scipy.optimize import linear_sum_assignment

    a, b = initial.copy(), final.copy()
    fixed = set(skip)
    for c in a.constraints:
        fixed.update(int(i) for i in c.get_indices())
    for z in np.unique(a.numbers):
        ids = np.array([i for i in np.flatnonzero(a.numbers == z) if i not in fixed])
        if len(ids) < 2:
            continue
        delta = b.positions[ids][None, :, :] - a.positions[ids][:, None, :]
        _, dist = find_mic(delta.reshape(-1, 3), a.cell, a.pbc)
        r, c = linear_sum_assignment(dist.reshape(len(ids), len(ids)))
        b.positions[ids[r]] = b.positions[ids[c]].copy()
    delta, _ = find_mic(b.positions - a.positions, a.cell, a.pbc)
    b.set_positions(a.positions + delta, apply_constraint=False)
    return a, b


def run_neb(initial, final, engine, n_images=5, fmax=0.05, steps=250, climb_fmax=0.10,
            climb_max_steps=None, abort=None, log=None, mapping=True, progress=None):
    """Two-stage FIRE NEB: plain band until climb_fmax, then climbing image.

    n_images  total images including endpoints
    climb_fmax / climb_max_steps
              the plain stage ends at whichever comes first. climb_fmax=0 with
              climb_max_steps=20 mimics the production 'climb_after=20' setting.
    abort     optional callable(step, residual) -> bool; True stops the run as failed
    log       optional list; receives dicts with step, stage, residual, seconds
    Returns dict(converged, aborted, steps, residual, energies, images, ...)
    """
    from ase.mep import NEB
    from ase.optimize import FIRE

    a, b = map_atoms(initial, final) if mapping else (initial.copy(), final.copy())
    images = [a] + [a.copy() for _ in range(n_images - 2)] + [b]
    for im in images[1:-1]:
        im.set_constraint([c.copy() for c in a.constraints])
    band = NEB(images, method='improvedtangent', climb=False)
    # Use periodic pair distances even after mapping each final atom to the
    # nearest image. Bonded atoms can still straddle the cell boundary.
    band.interpolate(method='idpp', mic=bool(a.pbc.any()), apply_constraint=True)
    attach(images, engine)
    t_start = time.perf_counter()
    status = dict(step=0, aborted=False)

    class Abort(Exception):
        pass

    def observe(stage):
        def cb():
            res = neb_force_fmax(band)
            status['step'] += 1
            if log is not None:
                log.append(dict(step=status['step'], stage=stage, residual=res,
                                seconds=time.perf_counter() - t_start))
            if progress is not None:
                progress(status['step'], res, stage)
            if abort is not None and abort(status['step'], res):
                status['aborted'] = True
                raise Abort
        return cb

    converged = False
    try:
        opt = FIRE(band, logfile=None)
        opt.attach(observe('plain'))
        opt.run(fmax=max(fmax, climb_fmax), steps=climb_max_steps or steps)
        band.climb = True
        opt = FIRE(band, logfile=None)
        opt.attach(observe('climb'))
        converged = bool(opt.run(fmax=fmax, steps=max(1, steps - status['step'])))
    except Abort:
        pass
    e = np.array([im.get_potential_energy() for im in images])
    peak = int(np.argmax(e))
    resolved = bool(converged and 0 < peak < len(e) - 1 and e[peak] > max(e[0], e[-1]))
    return dict(converged=converged, aborted=status['aborted'], resolved=resolved,
                steps=status['step'], residual=neb_force_fmax(band),
                barrier=float(e[peak] - e[0]) if resolved else None,
                energies=e.tolist(), images=images, seconds=time.perf_counter() - t_start)


# ------------------------------------------------------------- lockstep ---
# Many NEBs in one process: at every step, the moving images of all active
# bands are evaluated in one batched MACE call, then each band takes its own
# FIRE step. Finished bands drop out and queued ones take their place, so the
# GPU stays busy and the model is loaded and compiled only once.

class SharedPool:
    """Proxy calculators for images of many bands; refresh() evaluates every
    stale image in batched calls of at most max_batch structures."""

    def __init__(self, engine, max_batch=64):
        self.engine, self.max_batch = engine, max_batch
        self.images, self.pos, self.res = {}, {}, {}
        self.next_id = 0

    def register(self, images):
        from ase.calculators.calculator import Calculator, all_changes
        pool = self

        class Proxy(Calculator):
            implemented_properties = ['energy', 'free_energy', 'forces']

            def __init__(self, key):
                super().__init__()
                self.key = key

            def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                if pool.stale(self.key):
                    pool.refresh()
                e, f = pool.res[self.key]
                self.results = dict(energy=e, free_energy=e, forces=f.copy())

        keys = []
        for im in images:
            key = self.next_id
            self.next_id += 1
            self.images[key] = im
            im.calc = Proxy(key)
            keys.append(key)
        return keys

    def release(self, keys):
        for k in keys:
            for d in (self.images, self.pos, self.res):
                d.pop(k, None)

    def stale(self, key):
        p = self.pos.get(key)
        return p is None or not np.array_equal(p, self.images[key].positions)

    def refresh(self):
        todo = [k for k in self.images if self.stale(k)]
        for i in range(0, len(todo), self.max_batch):
            chunk = todo[i:i + self.max_batch]
            for k, r in zip(chunk, self.engine.evaluate([self.images[k] for k in chunk])):
                self.pos[k] = self.images[k].positions.copy()
                self.res[k] = r


class _Band:
    def __init__(self, job, initial, final, pool, n_images, mapping):
        from ase.mep import NEB
        from ase.optimize import FIRE

        a, b = map_atoms(initial, final, skip=range(job.get('n_slab', 0))) if mapping else (initial.copy(), final.copy())
        seed_path = job.get('initial_path')
        self.images = ([a] + [im.copy() for im in seed_path[1:-1]] + [b] if seed_path is not None
                       else [a] + [a.copy() for _ in range(n_images - 2)] + [b])
        for im in self.images[1:-1]:
            im.set_constraint([c.copy() for c in a.constraints])
        self.neb = NEB(self.images, method='improvedtangent', climb=False)
        if seed_path is None:
            self.neb.interpolate(method='idpp', mic=bool(a.pbc.any()), apply_constraint=True)
        self.keys = pool.register(self.images)
        self.opt = FIRE(self.neb, logfile=None)
        self.job, self.step, self.stage, self.log = job, 0, 'plain', []
        self.climb_start = None
        self.error = None
        self.t0 = time.perf_counter()


def high_force_plateau(log, climb_count, fmax):
    """Check two complete, consecutive 50-sample windows of climbing-band force."""
    if climb_count < 100 or climb_count % 50:
        return False
    last = np.array([row['residual'] for row in log[-100:]])
    earlier, recent = np.median(last.reshape(2, 50), axis=1)
    return bool(last.min() > 4 * fmax and min(earlier, recent) > 10 * fmax and recent >= 0.75 * earlier)


def run_nebs_lockstep(jobs, load, engine, concurrency=8, n_images=9, fmax=0.05, steps=750,
                      climb_fmax=0.0, climb_max_steps=20, max_batch=64, mapping=True,
                      stop_launching=None, on_done=None, abort=None, skip=None, stop_stalled=False):
    """Run NEBs for `jobs` in lockstep batches.

    load(job) -> (initial, final) Atoms
    stop_launching() -> True to stop starting new bands (time budget)
    on_done(job, result) called as each band finishes; result has the same keys
        as run_neb's plus 'log' (list of dicts: step, stage, residual, seconds).
        If it returns a job, that job is queued as a retry: retries start before
        new jobs while the launch budget permits.
    skip(job) -> True drops a queued job or retry without running it.
    A job that is a dict may carry its own 'n_images'.
    abort(step, residual) -> True to stop a band as failed (optional)
    Plain stage ends at climb_max_steps steps or residual < max(fmax, climb_fmax),
    then climbing image until residual < fmax or `steps` total. Residual is the
    maximum per-atom NEB force norm over ALL interior images, including climbing.
    """
    from ase.optimize import FIRE

    pool = SharedPool(engine, max_batch=max_batch)
    queue, retries, active, results = list(jobs), [], [], []

    def finish(job, r):
        results.append((job, r))
        nxt = on_done(job, r) if on_done else None
        if nxt is not None:
            retries.append(nxt)

    while queue or retries or active:
        while len(active) < concurrency and (retries or queue) and not (stop_launching and stop_launching()):
            job = retries.pop(0) if retries else queue.pop(0)
            if skip is not None and skip(job):
                continue
            nim = job.get('n_images', n_images) if isinstance(job, dict) else n_images
            try:
                initial, final = load(job)
                active.append(_Band(job, initial, final, pool, nim, mapping))
            except Exception as exc:
                r = dict(converged=False, aborted=False, resolved=False, steps=0, residual=float('nan'),
                         barrier=None, energies=[], seconds=0.0, log=[], error=repr(exc), images=None)
                finish(job, r)
        if not active:
            break
        pool.refresh()                      # one batched evaluation for every active band
        done = []
        for b in active:
            res = neb_force_fmax(b.neb)
            finished = converged = aborted = False
            if b.stage == 'plain' and (res < max(fmax, climb_fmax) or b.step >= climb_max_steps):
                b.stage, b.neb.climb = 'climb', True
                b.climb_start = b.step
                b.opt = FIRE(b.neb, logfile=None)
                res = neb_force_fmax(b.neb)
            b.log.append(dict(step=b.step, stage=b.stage, residual=res,
                              seconds=time.perf_counter() - b.t0))
            stalled = False
            if not np.isfinite(res):
                finished = True
                b.error = 'nonfinite_neb_force'
            elif b.stage == 'climb' and res < fmax:
                finished = converged = True
            elif b.step >= steps:
                finished = True
            elif abort is not None and abort(b.step, res):
                finished = aborted = True
            elif stop_stalled and b.climb_start is not None:
                stalled = high_force_plateau(b.log, b.step - b.climb_start + 1, fmax)
                finished = stalled
            if finished:
                done.append((b, converged, aborted, stalled, res))
            else:
                b.opt.step()
                b.step += 1
        for b, converged, aborted, stalled, res in done:
            active.remove(b)
            e = np.array([im.get_potential_energy() for im in b.images])
            peak = int(np.argmax(e))
            resolved = bool(converged and 0 < peak < len(e) - 1 and e[peak] > max(e[0], e[-1]))
            r = dict(converged=converged, aborted=aborted, stalled=stalled, resolved=resolved, steps=b.step, residual=res,
                     barrier=float(e[peak] - e[0]) if resolved else None, energies=e.tolist(),
                     seconds=time.perf_counter() - b.t0, log=b.log, error=b.error, images=b.images)
            pool.release(b.keys)
            finish(b.job, r)
    return results


def relax_lockstep(structures, engine, fmax=0.05, steps=300, maxstep=0.1, max_batch=64, optimizer="fire"):
    """Relax many structures together with one batched force call per step.
    Structures are modified in place (keep their constraints).
    Returns a list of dict(converged, steps, energy, fmax)."""
    from ase.optimize import FIRE, LBFGS

    optimizer_class = {'fire': FIRE, 'lbfgs': LBFGS}[optimizer]
    pool = SharedPool(engine, max_batch=max_batch)
    keys = [pool.register([a])[0] for a in structures]
    opts = [optimizer_class(a, logfile=None, maxstep=maxstep) for a in structures]
    out = [None] * len(structures)
    active = list(range(len(structures)))
    n = [0] * len(structures)
    while active:
        pool.refresh()
        still = []
        for i in active:
            a = structures[i]
            f = np.sqrt((a.get_forces() ** 2).sum(1)).max()
            if f < fmax or n[i] >= steps or not np.isfinite(f):
                out[i] = dict(converged=bool(f < fmax), steps=n[i], energy=float(a.get_potential_energy()),
                              fmax=float(f))
                pool.release([keys[i]])
            else:
                opts[i].step()
                n[i] += 1
                still.append(i)
        active = still
    for a in structures:   # detach proxies; leave plain results behind
        from ase.calculators.singlepoint import SinglePointCalculator
        e, f = a.calc.results['energy'], a.calc.results['forces']
        a.calc = SinglePointCalculator(a, energy=e, forces=f)
    return out
