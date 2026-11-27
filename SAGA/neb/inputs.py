"""Read the first saved arrangement of the independently validated winner."""
import json
from pathlib import Path

from ase.io import iread


def finalist(run):
    run = Path(run)
    report = json.loads((run / 'report.json').read_text())
    best = report['best']
    if best is None:
        raise ValueError('SAGA did not find an eligible validated finalist.')
    directory = run / report['config']['collect_dir'] / 'validation'
    for path in sorted(directory.glob('gen_*.extxyz')):
        slab, probes = None, []
        for frame in iread(path):
            info = frame.info
            if info['run_id'] != report['run_id'] or info['candidate'] != best['id']:
                continue
            if slab is None and info['kind'] == 'slab':
                slab = frame
            elif (slab is not None and info['kind'] == 'adsorbate'
                  and info['evaluation_id'] == slab.info['evaluation_id']
                  and info['slab_config'] == slab.info['slab_config']):
                probes.append(frame)
        if slab is not None:
            return report['config']['reaction'], best['id'], slab, probes
    raise ValueError(f'No saved validation slab for {best["id"]}. Enable SAGA collection.')
