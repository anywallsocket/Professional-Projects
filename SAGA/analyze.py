"""Write summary tables and PNG figures for a SAGA or NEB run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, path):
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.18)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def saga_results(run, out):
    report = json.loads((run / 'report.json').read_text())
    history = pd.DataFrame(report['generations'])
    history.to_csv(out / 'generations.csv', index=False)
    fig, ax = plt.subplots(figsize=(5, 3))
    if len(history):
        ax.plot(history['gen'], history['best_composite'], marker='o', markersize=3)
    ax.set(xlabel='Generation', ylabel='Fitness', ylim=(-0.03, 1.03))
    save(fig, out / 'fitness.png')

    rows = []
    for candidate in report['finalists']:
        for species, stats in candidate['stats'].items():
            lo, hi = report['config']['objectives'][species]
            rows.append(dict(candidate=candidate['id'], adsorbate=species, energy_eV=stats['mean'],
                             se_eV=stats['se'], lower_eV=lo, upper_eV=hi, valid=stats['n'],
                             attempted=stats['attempted'], eligible=candidate['eligible']))
    table = pd.DataFrame(rows, columns=['candidate','adsorbate','energy_eV','se_eV','lower_eV',
                                        'upper_eV','valid','attempted','eligible'])
    table.to_csv(out / 'finalists.csv', index=False)
    species = report['config']['adsorbates']
    fig, axes = plt.subplots(1, len(species), squeeze=False, sharey=True,
                             figsize=(max(3, 1.8*len(species)), 3), layout='constrained')
    for ax, name in zip(axes[0], species):
        values = table[table.adsorbate == name]
        ax.axhspan(*report['config']['objectives'][name], color='.9')
        valid = values.dropna(subset=['energy_eV'])
        ax.errorbar(np.arange(len(valid)), valid.energy_eV, yerr=valid.se_eV,
                    fmt='o', capsize=3)
        ax.set(title=name, xticks=np.arange(len(valid)), xticklabels=valid.candidate)
        ax.tick_params(axis='x', labelrotation=45)
    axes[0, 0].set_ylabel(r'$E_{\rm ads}$ (eV)')
    save(fig, out / 'adsorption.png')
    return (f"Fitness is the measured score of the current search leader. The finalist panels use "
            f"{report['config']['objective_mode']} scoring. Points show the reported adsorption-energy "
            "estimates with one modeled standard error. Shading marks each target window. The table "
            "counts structurally valid probes and all attempted placements.")


def neb_results(run, out):
    if (run/'result.json').exists():
        result = json.loads((run/'result.json').read_text())
        summary = pd.DataFrame([result])
        profiles = pd.read_csv(run/'profile.csv').assign(path=result['step'])
    else:
        from ase.io import read
        summary = pd.read_csv(run/'coverage.csv')
        frames = []
        for row in summary.dropna(subset=['selected_pair']).itertuples():
            key = f'{row.selected_pair}_{int(row.selected_images)}'
            images = read(run/'bands'/f'{key}.extxyz', ':')
            energy = np.array([image.get_potential_energy() for image in images])
            frames.extend(dict(path=key, image=i, relative_energy_eV=e) for i, e in enumerate(energy-energy[0]))
        profiles = pd.DataFrame(frames, columns=['path','image','relative_energy_eV'])
    summary.to_csv(out/'barriers.csv', index=False)
    profiles.to_csv(out/'profiles.csv', index=False)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, group in profiles.groupby('path',sort=False):
        ax.plot(group.image, group.relative_energy_eV, marker='o', label=name)
    if profiles.empty:
        ax.text(.5, .5, 'No accepted bands', transform=ax.transAxes, ha='center')
    elif profiles.path.nunique() <= 6:
        ax.legend(fontsize=7, frameon=False)
    ax.set(xlabel='Image', ylabel='Relative energy (eV)')
    save(fig, out/'profiles.png')
    return ('Each line starts at the energy of its initial image. For a reaction search, barriers.csv '
            'includes every slab and step. Each selected profile is the accepted band with lowest '
            'transition-state energy in that group. An empty barrier is unresolved.')


def analyze(path, output=None):
    run = Path(path)
    if not (run/'coverage.csv').exists() and (run/'search/coverage.csv').is_file():
        run = run/'search'
    if (run/'report.json').is_file():
        make = saga_results
    elif (run/'coverage.csv').is_file() or (run/'result.json').is_file():
        make = neb_results
    elif (run/'endpoint_pairs.csv').is_file():
        make = endpoint_results
    else:
        raise ValueError(f'No completed SAGA or NEB result in {run}')
    out = Path(output) if output else run/'analysis'
    out.mkdir(parents=True, exist_ok=True)
    (out/'FIGURE_GUIDE.md').write_text(make(run,out)+'\n')
    print(f'Analysis written to {out}')


def endpoint_results(run, out):
    table = pd.read_csv(run/'endpoint_pairs.csv')
    table.to_csv(out/'pairs.csv',index=False)
    fig, ax = plt.subplots(figsize=(6,3.5))
    means = table.groupby('step',sort=False).pairs_eligible.mean()
    ax.bar(means.index,means.values)
    ax.set_ylabel('Mean eligible pairs')
    ax.tick_params(axis='x',labelrotation=35)
    save(fig,out/'pairs.png')
    return 'Bars show the number of queued endpoint pairs per step, averaged over slabs.'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    analyze(args.run, args.out)
