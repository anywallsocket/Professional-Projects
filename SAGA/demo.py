"""Search Cu–Ni surfaces and evaluate ammonia synthesis paths with MACE on CPU."""
import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from saga.config import Config
from saga.optimizer import ActiveLoop


def run_search(root, model, display, generations, seed):
    cfg = Config.for_reaction(
        'nh3', model_path=str(model), engine='ase', device='cpu', precision='float32',
        elements=('Cu','Ni'), slab_size=(3,3,3), facets=(100,111), fix_layers=1,
        adsorbates=('H','N'), objectives={'H': (-0.6,-0.2), 'N': (-1.2,-0.4)},
        references={'H': [('H2',0.5)], 'N': [('N2',0.5)]}, adsorbate_weights={'H':1.0,'N':1.0},
        n_configs=2, min_valid_configs=1, n_probes=2, min_valid_fraction=0.5,
        objective_mode='boltzmann', site_kT=0.05, relax_cell=False, seed=seed,
        bootstrap_size=6, population_size=8, offspring_size=64, n_generations=generations,
        batch_size=2, elite_size=2, reval_elites=1,
        finalist_count=2, finalist_repeats=2, validation_n_probes=4,
        slab_relax_steps=160, ads_relax_steps=200, progress=False, out_dir=str(root))
    task = display.add_task('SAGA · references and initial slabs',
                            total=1 + generations + cfg.finalist_repeats)

    def update(phase, generation, count):
        display.update(task, advance=1, description=f'SAGA · {phase}, generation {generation} ({count} slabs)')

    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        # Kernel bounds are expected in small demo fits. Keep optimizer failures visible.
        warnings.filterwarnings(
            'ignore', category=ConvergenceWarning,
            message=(r'The optimal value found for dimension\s+\d+ of parameter\s+\S+'
                     r'\s+is close to the specified (?:lower|upper) bound\b'),
        )
        report = ActiveLoop(cfg, on_evaluate=update).run()
    if not report['best']:
        raise RuntimeError('No eligible validated slab. See the SAGA report for probe rejections.')
    display.console.print(f"Validated finalist: {report['best']['id']}")


def run_bands(root, out, model, display, threads, minutes, seed):
    from neb.pipeline import main as search

    report = json.loads((root / 'report.json').read_text())
    if seed is None:
        seed = report['config']['seed']
    with model.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != report['model_identity']['sha256']:
        raise ValueError('Use the same model as the SAGA demo.')

    task = display.add_task('NEB · preparing endpoints', total=None)

    def update(message):
        display.update(task, description=f'NEB · {message}')

    search(['--saga-run', str(root), '--model', str(model), '--out', str(out),
            '--device', 'cpu', '--dtype', 'float32', '--threads', str(threads),
            '--seed', str(seed), '--res', '2', '--linked-starts', '4',
            '--concurrency', '2', '--max-pairs', '5', '--stop-valid', '1',
            '--order', 'local', '--ladder', '7', '--neb-steps', '600', '--stop-stalled',
            '--climb-fmax', '0.25', '--climb-after', '100',
            '--budget-min', str(0.90 * minutes if minutes is not None else float('inf')),
            '--hard-min', str(minutes if minutes is not None else float('inf'))], progress=update)
    display.update(task, total=1, completed=1, description='NEB · search complete')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('saga','neb','volcano','all'), default='all', nargs='?')
    p.add_argument('--out', type=Path, default=Path('runs/demo'))
    p.add_argument('--saga-run', type=Path, help='For the neb stage, read this existing SAGA run')
    p.add_argument('--model', type=Path, help='Local MACE checkpoint (default: public MACE-MP small)')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, help='Default: 7 for SAGA; NEB inherits the SAGA seed')
    p.add_argument('--generations', type=int, default=10, help='SAGA generations after bootstrap')
    p.add_argument('--neb-minutes', type=float, help='Optional wall-time limit; default uses a fixed pair budget')
    args = p.parse_args()
    if args.saga_run is not None and args.stage != 'neb':
        p.error('--saga-run applies to the neb stage only.')
    if args.generations < 1 or (args.neb_minutes is not None and not 0 < args.neb_minutes < float('inf')) or args.threads < 1:
        p.error('Use positive generation, time and thread settings.')
    volcano_out = args.out/'volcano'
    coverage = volcano_out/'analysis/coverage.json'
    if args.stage == 'volcano' and coverage.is_file() and json.loads(coverage.read_text()).get('corrected') == 0:
        volcano_out = args.out/'volcano_recovered'
        prior = volcano_out/'analysis/coverage.json'
        if prior.is_file() and json.loads(prior.read_text()).get('corrected') == 0:
            volcano_out = args.out/'volcano_refined'
    for stage in ('saga','neb','volcano') if args.stage == 'all' else (args.stage,):
        destination = volcano_out if stage == 'volcano' else args.out/stage
        if destination.exists():
            p.error(f'Output exists: {destination}. Choose a fresh --out.')
    if args.stage == 'volcano':
        for required in ('saga/report.json', 'neb/coverage.csv'):
            if not (args.out / required).is_file():
                p.error(f'Missing {args.out / required}. Run the saga and neb stages first.')
    os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','1')
    import torch
    torch.set_num_threads(args.threads)
    from mace.calculators.foundations_models import download_mace_mp_checkpoint
    model = args.model or Path(download_mace_mp_checkpoint('small'))
    from analyze import analyze
    with Progress(SpinnerColumn(), TextColumn('{task.description}'), BarColumn(), TimeElapsedColumn()) as display:
        if args.stage in ('all','saga'):
            run_search(args.out/'saga', model, display, args.generations, 7 if args.seed is None else args.seed)
            analyze(args.out/'saga')
        if args.stage in ('all','neb'):
            run_bands(args.saga_run or args.out/'saga', args.out/'neb', model, display, args.threads, args.neb_minutes, args.seed)
            analyze(args.out/'neb')
        if args.stage in ('all','volcano'):
            from volcano.prepare import main as prepare
            from vib.run_vib import main as vibrations
            from vib.apply_to_volcano import main as turnover

            root = volcano_out
            records = str(root/'records')
            vib = str(root/'vib')
            task = display.add_task('Volcano · preparing surface and gas references', total=3)
            prepare([str(args.out), '--model', str(model), '--out', records])
            display.update(task, advance=1, description='Volcano · harmonic vibrations')
            seeded = (Path(records)/'n2_recovery'/'coverage.csv').is_file()
            # The dissociation path can involve a metal displacement. Use the same
            # local metal block for the clean slab, all intermediates and all saddles.
            vib_args = ['--neb-root', records, '--model', str(model), '--device', 'cpu',
                        '--mobile-cut', '3.5' if seeded else '0', '--out', vib]
            vibrations(vib_args)
            from vib.refine_band import refine
            if refine(records, vib, model):
                vibrations(vib_args)
            display.update(task, advance=1, description='Volcano · turnover frequency')
            turnover(['--neb-root', records, '--vib-dir', vib, '--out', str(root/'analysis'), '--tof', '--plots'])
            display.update(task, advance=1, description='Volcano · complete')



if __name__ == '__main__':
    main()
