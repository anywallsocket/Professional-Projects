"""Export complete corrections and optionally solve only corrected NH3 rows."""
import argparse
from pathlib import Path
from volcano.records import atomic_json
from .corrections import load_corrections

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vib-dir',required=True)
    p.add_argument('--neb-root',required=True)
    p.add_argument('--out',default='vib_analysis')
    p.add_argument('--temperature',type=float,default=600.)
    p.add_argument('--pressure',type=float,default=150.)
    p.add_argument('--h2-n2-ratio',type=float,default=3.)
    p.add_argument('--nh3-fraction',type=float,default=.001)
    p.add_argument('--tof',action='store_true')
    p.add_argument('--plots',action='store_true')
    a=p.parse_args(argv)
    if a.plots and not a.tof:
        p.error('--plots requires --tof')
    if a.temperature <= 0:
        p.error('Positive temperature required')
    corrections,rows,skipped=load_corrections(a.vib_dir,a.neb_root,a.temperature)
    out=Path(a.out)
    atomic_json(out/'thermal_corrections.json',corrections)
    atomic_json(out/'coverage.json',dict(corrected=len(rows),skipped=skipped,
                                       policy='Only fully corrected rows are solved; no median fill or zero fallback'))
    print(f'{len(rows)} complete correction sets; {len(skipped)} unresolved. See {out}/coverage.json')
    if not corrections:
        raise SystemExit('No complete correction sets; inspect coverage.json and vib.json errors')
    if not a.tof:
        return
    from volcano.config import NebConfig
    from volcano.volcano import compute_volcano,plot_volcano
    cfg=NebConfig(out_dir=str(out),temperature=a.temperature,total_pressure=a.pressure,
                  h2_n2_ratio=a.h2_n2_ratio,nh3_fraction=a.nh3_fraction)
    mapping={(c['run_id'],c['surface_id']):{g:c[g] for g in ('gas','adsorbate','transition_state')}
             for c in corrections}
    before=compute_volcano(rows,cfg,solver='direct',cache=False)
    after=compute_volcano(rows,cfg,solver='direct',cache=False,thermal_corrections=mapping)
    atomic_json(out/'volcano_comparison.json',dict(temperature=a.temperature,pressure=a.pressure,
                                                electronic=before,corrected=after))
    if a.plots:
        plot_volcano(rows,cfg,annotated=after,absolute=True)
    print(f'Corrected results: {out}/volcano_comparison.json; electronic descriptor retained')
if __name__=='__main__':
    main()
