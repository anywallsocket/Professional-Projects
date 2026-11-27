# SAGA (Surrogate Assisted Genetic Algorithm)

SAGA was designed to be a generalizable package for searching catalytic surfaces to optimize specific reaction-pathway adsorption energies. The principal problem SAGA solves is the fact that many important chemical reactions (such as ammonia synthesis) demand a diverse range of reactivity, which single-alloy surfaces do not natively support (without defects). Hence SAGA is designed to search the vast chemical spaces available to multi-element surfaces, and is built to be customizable both for the surface (composition, stoichiometry, facet, etc.) as well as for the reaction itself (adsorbates, adsorption energy windows). This design allows one to specify their target application, and to let SAGA do the optimization for them. 

A demonstration, including the results obtained by the default seed are available. The algorithm is designed to be compatible with foundational MACE [1]models, but anything compatible with the Atomic Simulations Environment [2] should work. Hence while SAGA and its extensions are best used on GPUs, for serious search throughput, the demo uses a small CPU-compatible run.

However, optimizing slabs to satisfy multiple adsorption energy windows simultaneously does not itself imply catalytic performance. Hence, after SAGA runs, there are available attachments to extend the application towards more realistic catalytic expectations. The first of which is the nudged elastic band [3] method, which enables us to find transition states (TS) between initial and final states (IS, FS). For instance, ammonia synthesis requires N2 dissociation, and so while SAGA will find the surface on which N2 and N bind with the desired strength, NEB will proceed to find the barriers associated with nitrogen dissociation (N2->2N) on the surface. Given the multi-element catalyst, many possible pathways exist, and so the algorithm is designed to test many possibilities before giving up.

Finally, there are micro-kinetic corrections available [4]. That is, rather than relying on purely electronic energies, we can add thermal and vibrational corrections, once we have found successful NEB pathways. This in turn allows the algorithm to generate turn-over-frequency (volcano) plots for predicting the catalyst's performance under more realistic experimental conditions for facilitating the production of the intended chemical product [5].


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
| Volcano | Same-model harmonic corrections for six isolated adsorbates, four transition states and three gases, followed by the direct mean-field solve at 600 K, 150 atm, H2:N2 = 3 and NH₃ mole fraction 0.001 | `volcano/analysis/volcano_comparison.json` compares electronic and corrected turnover; `volcano/analysis/plots/volcano.png` shows the corrected point |

To run the same workflow in separate sessions, run these commands from this directory:

```bash
python demo.py saga
python demo.py neb
python demo.py volcano
```

Each stage reads the previous outputs automatically. For a second run use `python demo.py --out runs/example --seed 8`. When running stages individually with a custom output root, give each stage the same `--out`. Existing stage outputs are protected from overwrite.

The validated seed-7 example took about 27 minutes for SAGA and 25 minutes for NEB on its original CPU. Hardware, dependency versions and float32 optimization can change timing and results. The kinetics stage uses float64 for finite differences and checks the model digest. A corrected point requires all four accepted bands and a complete set of passing vibrational checks. Inspect `neb/coverage.csv` for missing paths and `volcano/analysis/coverage.json` for vibration exclusions once the corrections have been assessed.

If the five standard pairs leave N2 dissociation unresolved on a matching 3 × 3 Cu–Ni(100) demo cell, the volcano stage makes one additional attempt. Its initial geometry comes from the seven-image seed-7 c000022 path. Only geometric offsets, the reference cell and layer tags are bundled. Both endpoints relax on the current slab, and all image forces and energies are recomputed using its checkpoint. For this recovery the established 3.5 Å mobile-metal option includes the same nearby metal atoms in the clean slab, all surface minima and all saddles, with clean-slab subtraction. Endpoint, band, vibration and kinetic checks apply as usual. The additional band and force history are recorded in the volcano records directory. Other facets or incompatible supercells skip this attempt.

If a previous volcano stage wrote a coverage report with zero complete sets, run `python demo.py volcano` again with the updated code. It reads the existing SAGA/NEB outputs and writes to `runs/demo/volcano_recovered/`. With a custom run directory, pass the same `--out` as before. A fresh full demo uses `runs/demo/volcano/`.

If an accepted band has exactly two imaginary modes at its peak, the volcano stage tries displacing the interior images along the unstable mode least aligned with the reaction path. The endpoints stay fixed. It tries the opposite direction if the first trial fails, with a limit of two trials per affected band. A replacement needs a converged climbing band (0.015 eV/Å), valid geometry, and a peak with exactly one imaginary mode aligned with the path. The thermal corrections are then computed against the revised record. The original NEB band remains in the NEB output. If both previous volcano output directories contain zero complete sets, the volcano command writes to `volcano_refined/`.

The volcano descriptor is the lower of the molecular N2 adsorption energy and twice the isolated atomic N adsorption energy. Vibrational corrections shift the turnover frequency at the same electronic descriptor. Each finalist arrangement contributes one point.

## Run a reaction search

Supply a local MACE checkpoint appropriate for your elements, adsorbates and gas references. The reaction presets are `nh3`, `co2` and `h2o`. The example below searches slabs with exactly two elements across all layers.

```bash
python -m saga --model model.model --reaction nh3 --elements Cu Ni Pd \
    --max-components 2 --component-mode exact --device cpu --precision float32 \
    --boltzmann --n-probes 2 --out-dir runs/saga

python -m neb --saga-run runs/saga --model model.model --device cpu --out runs/neb
```

SAGA defaults to an arithmetic mean over valid placements. The example enables Boltzmann weighting within each arrangement at 0.05 eV. Use `--objective-mode probe_window` for per-placement window scoring. Override preset windows, species or reference reservoirs through `--recipe settings.json` using fields from `saga/config.py`. Set the adsorbates, objectives, references and weights together when changing the species set. Use `python -m saga --help` and `python -m neb --help` for search and compute budgets. Full reaction searches have larger budgets than the CPU demo.

NEB reads the validated winner from `report.json`, takes its first saved validation slab and reuses probes from that same evaluation and arrangement. SAGA collection and finalist validation must be enabled. NEB relaxes candidate endpoints, checks fragment identity and surface contact, and attempts bands starting with five images, with seven-image retries. For CO2, adjacent steps can share validated endpoint states. To evaluate several supplied clean slabs, use `--slabs slab1.extxyz slab2.extxyz --reaction co2` in place of `--saga-run`. Use distinct file stems, slab atoms in layer order, ASE surface tags (outer layer 1), fixed bottom atoms and periodicity in the surface plane.

## Analyze a run

```bash
python analyze.py runs/saga
python analyze.py runs/neb
```

Pass a run directory directly or give `--out DIRECTORY` to choose the analysis destination. For SAGA, `generations.csv` and `fitness.png` track the search leader. `finalists.csv` and `adsorption.png` show rechecked adsorption energies, their uncertainty and the target windows. For NEB, `barriers.csv` summarizes the result for each slab and step. `profiles.csv` and `profiles.png` show image energies relative to their initial state. Endpoint-only searches produce a table and plot of eligible pairs. Each analysis writes a figure guide with the aggregation details. Inspect the band geometries before assigning an energy maximum to a particular bond change.


# References

[1]

I. Batatia; D. P. Kovács; G. N. C. Simm; C. Ortner; G. Csányi. MACE: Higher order equivariant message passing neural networks for fast and accurate force fields. Advances in Neural Information Processing Systems 35, 11423–11436 (2022).


[2]

 A. H. Larsen; J. J. Mortensen; J. Blomqvist; I. E. Castelli; R. Christensen; M. Dułak; J. Friis; M. N. Groves; B. Hammer; C. Hargus; E. D. Hermes; P. C. Jennings; P. B. Jensen; J. R. Kermode; J. R. Kitchin; E. L. Kolsbjerg; J. Kubal; K. Kaasbjerg; S. Lysgaard; J. B. Maronsson; T. Maxson; T. Olsen; L. Pastewka; A. A. Peterson; C. Rostgaard; J. Schiøtz; O. Schütt; M. Strange; K. S. Thygesen; T. Vegge; L. Vilhelmsen; M. Walter; Z. Zeng; K. W. Jacobsen. The atomic simulation environment—A Python library for working with atoms. Journal of Physics: Condensed Matter 29, 273002 (2017).

[3]

G. Henkelman; B. P. Uberuaga; H. Jónsson. A climbing image nudged elastic band method for finding saddle points and minimum energy paths. The Journal of Chemical Physics 113, 9901–9904 (2000).

[4]

A. H. Motagamwala; J. A. Dumesic. Microkinetic modeling: A tool for rational catalyst design. Chemical Reviews 121, 1049–1076 (2021).

[5]

J. K. Honkala; A. Hellman; I. N. Remediakis; Á. Logadóttir; A. Carlsson; S. Dahl; C. H. Christensen; J. K. Nørskov. Ammonia synthesis from first-principles calculations. Science 307, 555–558 (2005).
