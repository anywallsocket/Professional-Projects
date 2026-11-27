"""Validate vibrational provenance and export the existing NEB thermal contract."""
import json
from pathlib import Path
import numpy as np
from volcano.records import file_hash
from .run_vib import ADS, STEPS, GAS

def load_corrections(vib_dir, neb_root, temperature):
    canonical = {}
    for path in sorted(Path(neb_root).rglob('*_full.json')):
        row = json.loads(path.read_text())
        if row.get('reaction') != 'nh3' or row.get('schema_version') != 3:
            continue
        key = (row['run_id'], row['surface_id'])
        if key in canonical:
            raise ValueError('Duplicate canonical NEB scope')
        canonical[key] = (path, row)
    corrections, rows, skipped, seen = [], [], [], set()
    for path in sorted(Path(vib_dir).rglob('vib.json')):
        blob = json.loads(path.read_text())
        if blob.get('schema_version') != 1:
            raise ValueError('Legacy vibration output cannot be applied: '+str(path))
        key = (blob['run_id'],blob['surface_id'])
        if key in seen:
            raise ValueError('Duplicate vibration scope')
        seen.add(key)
        if key not in canonical:
            raise ValueError('Vibration scope is absent from NEB inputs')
        source, row = canonical[key]
        if file_hash(source) != blob['source_sha256'] or row['model_sha256'] != blob['model_sha256']:
            raise ValueError('NEB/model provenance changed; recompute vibrations: '+str(key))
        if not np.isclose(blob['temperature'],temperature,rtol=0,atol=1e-8):
            raise ValueError('Vibration temperature mismatch')
        missing = [name for name in ('adsorbate:'+s for s in ADS) if name not in blob['states']]
        missing += [name for name in ('transition_state:'+s for s in STEPS) if name not in blob['states']]
        missing += ['gas:'+s for s in GAS if s not in blob.get('gas',{})]
        if missing or blob.get('errors'):
            skipped.append(dict(run_id=key[0],surface_id=key[1],missing=missing,errors=blob.get('errors',{})))
            continue
        item = dict(run_id=key[0],surface_id=key[1],temperature=temperature,
                    model_sha256=blob['model_sha256'],source_sha256=blob['source_sha256'],
                    assumptions=blob.get('convention'),settings=blob.get('settings'))
        item['gas'] = {s:float(blob['gas'][s]['correction_eV']) for s in GAS}
        for group,names in (('adsorbate',ADS),('transition_state',STEPS)):
            item[group] = {s:float(blob['states'][group+':'+s]['correction_eV']) for s in names}
        if not all(np.isfinite(v) for group in ('gas','adsorbate','transition_state') for v in item[group].values()):
            raise ValueError('Nonfinite corrections')
        corrections.append(item); rows.append(row)
    return corrections, rows, skipped
