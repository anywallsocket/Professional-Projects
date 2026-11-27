# SAGA

Search Cu–Ni surfaces, find ammonia synthesis pathways on the validated winner, and calculate an NH₃ turnover frequency with MACE on CPU.

## Quick start

From the directory containing this README, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The first run downloads the public **MACE-MP small** checkpoint. All three stages use that checkpoint. The default seed is 7 and the default CPU thread count is 2. For offline use, supply a local checkpoint once with `python demo.py --model model.model`. [MACE foundation models](https://github.com/ACEsuit/mace-foundations)

## Stages and results

| Stage | Calculation | Results under `runs/demo/` |
|---|---|---|
| SAGA | Ten generations of H and N adsorption screening on Cu–Ni (100) and (111), followed by independent finalist validation | `saga/analysis/` contains the fitness and adsorption plots and summary CSVs |
| NEB | Four ammonia synthesis steps on the winner's first saved validation arrangement. Seven-image bands use an adaptive step budget and a 0.05 eV/Å convergence target | `neb/analysis/` contains selected barriers and energy profiles; `neb/bands/` holds the converged geometries |
| Volcano | Same-model harmonic corrections for six isolated adsorbates, four transition states and three gases, followed by the direct mean-field solve at 600 K, 150 atm, H₂:N₂ = 3 and NH₃ mole fraction 0.001 | `volcano/analysis/volcano_comparison.json` compares electronic and corrected turnover; `volcano/analysis/plots/volcano.png` shows the corrected point |

To run the same workflow in separate sessions, run these commands from this directory:

```bash
python demo.py saga
python demo.py neb
python demo.py volcano
```

Each stage reads the previous outputs automatically. For a second run use `python demo.py --out runs/example --seed 8`. When running stages individually with a custom output root, give each stage the same `--out`. Existing stage outputs are protected from overwrite.

The validated seed-7 example took about 27 minutes for SAGA and 25 minutes for NEB on its original CPU. Hardware, dependency versions and float32 optimization can change timing and results. The kinetics stage uses float64 for finite differences and checks the model digest. A corrected point requires all four accepted bands and a complete set of passing vibrational checks. Inspect `neb/coverage.csv` for missing paths and `volcano/analysis/coverage.json` for vibration exclusions once the corrections have been assessed.

If the five standard pairs leave N₂ dissociation unresolved on a matching 3 × 3 Cu–Ni(100) demo cell, the volcano stage makes one additional attempt. Its initial geometry comes from the seven-image seed-7 c000022 path. Only geometric offsets, the reference cell and layer tags are bundled. Both endpoints relax on the current slab, and all image forces and energies are recomputed using its checkpoint. For this recovery the established 3.5 Å mobile-metal option includes the same nearby metal atoms in the clean slab, all surface minima and all saddles, with clean-slab subtraction. Endpoint, band, vibration and kinetic checks apply as usual. The additional band and force history are recorded in the volcano records directory. Other facets or incompatible supercells skip this attempt.

If a previous volcano stage wrote a coverage report with zero complete sets, run `python demo.py volcano` again with the updated code. It reads the existing SAGA/NEB outputs and writes to `runs/demo/volcano_recovered/`. With a custom run directory, pass the same `--out` as before. A fresh full demo uses `runs/demo/volcano/`.

If an accepted band has exactly two imaginary modes at its peak, the volcano stage tries displacing the interior images along the unstable mode least aligned with the reaction path. The endpoints stay fixed. It tries the opposite direction if the first trial fails, with a limit of two trials per affected band. A replacement needs a converged climbing band (0.015 eV/Å), valid geometry, and a peak with exactly one imaginary mode aligned with the path. The thermal corrections are then computed against the revised record. The original NEB band remains in the NEB output. If both previous volcano output directories contain zero complete sets, the volcano command writes to `volcano_refined/`.

The volcano descriptor is the lower of the molecular N₂ adsorption energy and twice the isolated atomic N adsorption energy. Vibrational corrections shift the turnover frequency at the same electronic descriptor. Each finalist arrangement contributes one point.

## Run a reaction search

Supply a local MACE checkpoint appropriate for your elements, adsorbates and gas references. The reaction presets are `nh3`, `co2` and `h2o`. The example below searches slabs with exactly two elements across all layers.

```bash
python -m saga --model model.model --reaction nh3 --elements Cu Ni Pd \
    --max-components 2 --component-mode exact --device cpu --precision float32 \
    --boltzmann --n-probes 2 --out-dir runs/saga

python -m neb --saga-run runs/saga --model model.model --device cpu --out runs/neb
```

SAGA defaults to an arithmetic mean over valid placements. The example enables Boltzmann weighting within each arrangement at 0.05 eV. Use `--objective-mode probe_window` for per-placement window scoring. Override preset windows, species or reference reservoirs through `--recipe settings.json` using fields from `saga/config.py`. Set the adsorbates, objectives, references and weights together when changing the species set. Use `python -m saga --help` and `python -m neb --help` for search and compute budgets. Full reaction searches have larger budgets than the CPU demo.

NEB reads the validated winner from `report.json`, takes its first saved validation slab and reuses probes from that same evaluation and arrangement. SAGA collection and finalist validation must be enabled. NEB relaxes candidate endpoints, checks fragment identity and surface contact, and attempts bands starting with five images, with seven-image retries. For CO₂, adjacent steps can share validated endpoint states. To evaluate several supplied clean slabs, use `--slabs slab1.extxyz slab2.extxyz --reaction co2` in place of `--saga-run`. Use distinct file stems, slab atoms in layer order, ASE surface tags (outer layer 1), fixed bottom atoms and periodicity in the surface plane.

## Analyze a run

```bash
python analyze.py runs/saga
python analyze.py runs/neb
```

Pass a run directory directly or give `--out DIRECTORY` to choose the analysis destination. For SAGA, `generations.csv` and `fitness.png` track the search leader. `finalists.csv` and `adsorption.png` show rechecked adsorption energies, their uncertainty and the target windows. For NEB, `barriers.csv` summarizes the result for each slab and step. `profiles.csv` and `profiles.png` show image energies relative to their initial state. Endpoint-only searches produce a table and plot of eligible pairs. Each analysis writes a figure guide with the aggregation details. Inspect the band geometries before assigning an energy maximum to a particular bond change.
