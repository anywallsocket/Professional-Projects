"""Ammonia-synthesis volcano and per-step barrier plots.

For each screened surface the microkinetic model is solved (explicit barriers,
no scaling relations) and the net NH3 turnover frequency is plotted against

    descriptor = min(E_NN, 2*E_N)          (cheapest way to hold two N)

on a log scale, normalised to a reference surface (Fe fcc 111 by default).
Points are coloured by their rate-limiting step.  A companion figure plots each
elementary barrier against the same descriptor.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import List, Optional

import numpy as np

from .diagnostics import _style
from . import microkinetics_direct
from .microkinetics_direct import descriptor, partial_pressures

# reaction step key -> short label + colour
STEPS = [
    ("N2_2N", "N$_2$ dissociation"),
    ("N_NH", "N + H $\\rightarrow$ NH"),
    ("NH_NH2", "NH + H $\\rightarrow$ NH$_2$"),
    ("NH2_NH3", "NH$_2$ + H $\\rightarrow$ NH$_3$"),
]
# Vivid, maximally-distinct hues (red / green / blue / pink) so the four
# rate-limiting steps stay separable even with mild protan colour blindness,
# where the muted tab:red / tab:green / tab:orange trio collapses together.
RLS_COLORS = {
    "N2_dis": "red",
    "N_NH": "green",
    "NH_NH2": "blue",
    "NH2_NH3": "pink",
    "N2_ads": "orange",
    "NH3_des": "purple",
}
# facet -> marker shape; the pure-metal vs HEA distinction rides on the fill
# (filled = pure metal, hollow = HEA) instead of a second shape axis.
# Facet 110 is retired (it collapses on relaxation), so only 100 and 111 remain.
FACET_MARKERS = {100: "o", 111: "^"}


def solve_row(row,T,p_n2,p_h2,p_nh3,E_mace=None,vib_corrections=None,thermal_corrections=None,**kwargs):
    """Adapt schema-3 raw energies to the explicitly ideal mean-field model."""
    issues=[]
    if row.get('reaction','nh3')!='nh3':issues.append('NH3 kinetics cannot analyze this reaction; use neb.analyze')
    if row.get('schema_version')!=3:issues.append('legacy row: migrate explicit energy references first')
    if any(row.get('stage_status',{}).get(str(i))!='complete' for i in range(5)):issues.append('incomplete or failed stages')
    gas=row.get('gas_refs') or E_mace
    if E_mace and row.get('gas_refs') and any(not np.isclose(E_mace[k],gas[k],atol=1e-8,rtol=0) for k in gas):issues.append('gas references disagree with this row')
    if not gas:issues.append('missing gas references')
    if issues:
        return dict(tof=np.nan,net_rate=np.nan,descriptor=descriptor(row.get('E_ads') or {}),converged=False,trustworthy=False,model_valid=False,model_issues=issues)
    # Ea_ideal comes directly from the actual TS and saved isolated states.
    # Passing no coadsorbed E_IS avoids any guessed slab recovery/correction.
    for tag in microkinetics_direct.STEP_KEYS:
        step=row.get('steps',{}).get(tag,{})
        if not step.get('converged'):issues.append(tag+': no converged transition state')
        try:
            checks=[(step['Ea'],step['E_TS']-step['E_IS']),
                    (step['Ea_reverse'],step['E_TS']-step['E_FS']),
                    (step['Ea_ideal'],step['E_TS']-step['E_ideal_IS']),
                    (step['Ea_reverse_ideal'],step['E_TS']-step['E_ideal_FS']),
                    (row['Ea_ideal'][tag],step['Ea_ideal'])]
            if any(not np.isfinite([x,y]).all() or not np.isclose(x,y,atol=1e-7,rtol=0) for x,y in checks):issues.append(tag+': inconsistent stored energy identity')
        except KeyError:issues.append(tag+': incomplete energy provenance')
        if step.get('Ea_reverse_ideal',-1)<-1e-8 or step.get('Ea_ideal',-1)<-1e-8:issues.append(tag+': ideal-state reference inconsistent with transition state')
    if issues:
        return dict(tof=np.nan,net_rate=np.nan,descriptor=descriptor(row['E_ads']),converged=False,trustworthy=False,model_valid=False,model_issues=issues)
    if vib_corrections:
        raise ValueError('Unspecified adsorption corrections are ambiguous. Use thermal_corrections with gas, adsorbate, and transition_state absolute corrections.')
    ads=dict(row['E_ads']);ea=dict(row['Ea_ideal']);effective_gas=dict(gas)
    if thermal_corrections:
        from .thermo import CHE_REFERENCES
        gas_c=thermal_corrections.get('gas',{})
        ads_c=thermal_corrections.get('adsorbate',{})
        ts_c=thermal_corrections.get('transition_state',{})
        if set(gas_c)!={'H2','N2','NH3'} or set(ads_c)!=set(microkinetics_direct.ADS_KEYS) or set(ts_c)!=set(microkinetics_direct.STEP_KEYS):
            raise ValueError('Thermal corrections must explicitly specify every gas, adsorbate, and transition state; use explicit zeros for approximations')
        if any(not np.isfinite(v) for table in (gas_c,ads_c,ts_c) for v in table.values()):raise ValueError('Nonfinite thermal correction')
        effective_gas={k:gas[k]+gas_c[k] for k in gas}
        ads={sp:ads[sp]+ads_c[sp]-sum(c*gas_c[g] for g,c in refs) for sp,refs in CHE_REFERENCES.items()}
        ea['N2_2N']+=ts_c['N2_2N']-ads_c['N2']
        for tag,parent in [('N_NH','N'),('NH_NH2','NH'),('NH2_NH3','NH2')]:ea[tag]+=ts_c[tag]-ads_c[parent]-ads_c['H']
    res=microkinetics_direct.solve(ads,{}, {},T,p_n2,p_h2,p_nh3,Ea=ea,E_mace=effective_gas,coads_clamp=None,**kwargs).as_legacy_dict()
    res['descriptor']=descriptor(row['E_ads'])
    res['model_valid']=not res.get('inconsistent') and not res.get('coads_clamped')
    res['model_issues']=list(res.get('inconsistent') or [])
    rate=res.get('net_rate',np.nan)
    res['direction']='synthesis' if rate>0 else 'decomposition' if rate<0 else 'equilibrium' if rate==0 else 'unresolved'
    return res


def _solve_legacy(E_ads, E_TS, E_IS, T, p_n2, p_h2, p_nh3, Ea, E_mace,
                  vib_corrections=None):
    """The inherited solver (:mod:`neb.microkinetics`).

    Kept only so the old numbers stay reproducible from the command line
    (`--mk legacy`); it is not part of the default pipeline.  Imported lazily so
    that nothing in the normal path touches it.
    """
    from .microkinetics import compute_tof
    return compute_tof(E_ads, E_TS, E_IS, T, p_n2, p_h2, p_nh3,
                       Ea=Ea, E_mace=E_mace, vib_corrections=vib_corrections)


def _solve_direct(E_ads, E_TS, E_IS, T, p_n2, p_h2, p_nh3, Ea, E_mace,
                  vib_corrections=None):
    """The first-principles solver (:mod:`neb.microkinetics_direct`)."""
    res = microkinetics_direct.solve(E_ads, E_TS, E_IS, T, p_n2, p_h2, p_nh3,
                                     Ea=Ea, E_mace=E_mace,
                                     vib_corrections=vib_corrections)
    return res.as_legacy_dict()


#: name -> solver adapter, so the volcano can be built on either model
SOLVERS = {"legacy": _solve_legacy, "direct": _solve_direct}

#: fields of a solve result worth persisting
_CACHED_FIELDS = ("net_rate", "model_valid", "direction", "model_issues", "descriptor", "tof", "coverages", "rate_limiting", "barriers",
                  "converged", "residual", "site_balance", "n_solutions",
                  "multistable", "inconsistent", "coads_clamped",
                  "tof_cancellation", "flux_consistency", "flux_consistency_double", "precise",
                  "trustworthy", "drc")

#: sources that define the kinetics.  Hashing their *contents* means the cache
#: invalidates itself the moment the model is edited: a stale cache quietly
#: serving numbers from an older model would be worse than no cache at all.
_SOLVER_SOURCES = ("volcano.py", "microkinetics_direct.py", "microkinetics.py",
                   "thermo.py")

CACHE_VERSION = 1


def solver_fingerprint() -> str:
    """Content hash of the microkinetic solver sources."""
    h = hashlib.sha1()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in _SOLVER_SOURCES:
        path = os.path.join(here, name)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                h.update(name.encode())
                h.update(f.read())
    return h.hexdigest()[:16]


def _row_key(row, solver, thermo, fingerprint, vib=None):
    """Everything the *solve* depends on for one row, as a single hash.

    Built from the inputs only.  The post-solve filters (`max_tof`,
    `descriptor_abs_max`) are deliberately excluded: they are applied fresh on
    every load, so retuning them must not invalidate a single solve.  ``vib`` is
    the per-row vibrational correction, so a solve with and without it never
    share a cache entry.
    """
    payload = {
        "solver": solver,
        "fp": fingerprint,
        "thermo": thermo,
        "E_ads": row.get("E_ads") or {},
        "E_TS": row.get("E_TS") or {},
        "E_IS": row.get("E_IS") or {},
        "Ea": row.get("Ea") or {},
        "Ea_ideal": row.get("Ea_ideal") or {},
        "schema_version": row.get("schema_version"),
        "steps": row.get("steps") or {},
        "model_sha256": row.get("model_sha256"),
        "vib": vib or {},
    }
    return hashlib.sha1(
        json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def load_microkinetics_cache(path):
    """Read a cache file, returning ``{}`` for anything unusable."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            blob = json.load(f)
    except (ValueError, OSError):
        return {}
    if not isinstance(blob, dict) or blob.get("version") != CACHE_VERSION:
        return {}
    entries = blob.get("entries")
    return entries if isinstance(entries, dict) else {}


def save_microkinetics_cache(path, entries):
    """Write atomically, so an interrupted run cannot leave a half file."""
    if not path:
        return
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": CACHE_VERSION,
                       "fingerprint": solver_fingerprint(),
                       "entries": entries}, f)
        os.replace(tmp, path)
    except OSError:
        pass


def compute_volcano(rows: List[dict], config, E_mace: dict = None,
                    solver: str = "direct", progress: bool = False,
                    cache: bool = True, cache_path: str = None,
                    vib_corrections: dict = None, thermal_corrections: dict = None) -> List[dict]:
    """Attach ``descriptor`` and ``tof`` to every row; return the annotated list.

    ``E_mace`` is ``{N2, H2, NH3: E}`` -- the MACE gas-phase energies written by
    ``run_neb.py`` -- so every reference stays on the same network.  ``solver``
    selects ``"legacy"`` (``compute_tof``) or ``"direct"``
    (``microkinetics_direct``); the direct solver additionally carries
    ``converged``, ``residual``, ``flux_consistency``, ``trustworthy`` and
    ``inconsistent`` so a plot can mark the rows whose TOF is not meaningful.

    ``vib_corrections`` is an optional ``{(surface_id, species): dG_vib_eV}``
    mapping (from ``vib/apply_to_volcano.py``).  For each row the entries whose
    surface id matches are folded into the adsorbate free energies inside the
    solver, so the *TOF* is corrected while the descriptor stays on the bare
    electronic ``E_ads`` (it is a screening coordinate, not a rate).

    Solves are memoised in ``microkinetics_cache.json`` under ``config.out_dir``
    (see :func:`_row_key`).  The first-principles solve is ~1 s per row, and
    re-running an analysis to adjust a figure otherwise re-derived numbers that
    had not changed; with the cache a load takes well under a second.  Pass
    ``cache=False`` to force a clean recompute, or ``cache_path`` to put the
    file elsewhere.  Editing any solver source invalidates the whole cache
    automatically.
    """
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; expected one of "
                         f"{sorted(SOLVERS)}")
    solve = SOLVERS[solver]
    p_n2, p_h2, p_nh3 = partial_pressures(config.total_pressure,
                                          config.h2_n2_ratio,
                                          config.nh3_fraction)
    # only what the solve itself depends on: T, the three partial pressures,
    # the gas references and the row's energies.  Changing max_tof or
    # descriptor_abs_max must not invalidate a single solve.
    thermo = {"T": config.temperature, "p_n2": p_n2, "p_h2": p_h2,
              "p_nh3": p_nh3, "E_mace": E_mace}
    fingerprint = solver_fingerprint()
    path = cache_path or os.path.join(config.out_dir, "microkinetics_cache.json")
    entries = load_microkinetics_cache(path) if cache else {}
    n_hit = n_miss = 0

    out = []
    n = len(rows)
    for i, r in enumerate(rows):
        if progress and (i % 25 == 0 or i == n - 1):
            # The first-principles solve is ~1 s per row, so a silent loop looks
            # like a hang for minutes on a full sweep.
            print(f"[neb]   {solver} microkinetics: {i + 1}/{n} rows", flush=True)
        row = dict(r)
        E_ads = row.get("E_ads") or {}
        E_TS = row.get("E_TS") or {}
        E_IS = row.get("E_IS") or {}
        Ea = row.get("Ea") or {}
        # Per-row vibrational correction: only the entries whose surface id
        # matches this row.  None for a row with no correction, so the solve
        # falls back to the electronic-only model (and the cache key reflects
        # that difference).
        row_vib = None
        if vib_corrections:
            sid = str(row.get("surface_id", ""))
            scope=row.get('run_id') or row.get('_dir')
            row_vib={}
            for vk,v in vib_corrections.items():
                if len(vk)==3:
                    match=vk[0]==scope and vk[1]==sid;sp=vk[2]
                elif len(vk)==2:
                    if sum(str(x.get('surface_id',''))==sid for x in rows)>1:raise ValueError('Ambiguous unscoped vibration correction')
                    match=vk[0]==sid;sp=vk[1]
                else:raise ValueError('Invalid vibration correction key')
                if match and v is not None and np.isfinite(v):row_vib[sp]=float(v)
            row_vib=row_vib or None
        row_thermal=(thermal_corrections or {}).get((row.get('run_id') or row.get('_dir'),row.get('surface_id')))
        key = _row_key(row, solver, thermo, fingerprint, vib={'legacy':row_vib,'absolute':row_thermal}) if cache else None
        res = entries.get(key) if key else None
        if res is not None:
            n_hit += 1
        else:
            n_miss += 1
            if solver == 'direct':
                res = solve_row(row,config.temperature,p_n2,p_h2,p_nh3,E_mace,row_vib,thermal_corrections=row_thermal)
            else:
                res = solve(E_ads,E_TS,E_IS,config.temperature,p_n2,p_h2,p_nh3,Ea if Ea else None,E_mace,vib_corrections=row_vib)
                res['model_valid']=False
                res['model_issues']=['legacy solver: historical comparison only']
            if key:
                entries[key] = {k: res[k] for k in _CACHED_FIELDS if k in res}
        row["descriptor"] = res["descriptor"]
        row["tof"] = res["tof"]
        row["coverages"] = res.get("coverages")
        row["rate_limiting"] = res.get("rate_limiting")
        row["barriers"] = res.get("barriers")
        for extra in _CACHED_FIELDS:
            if extra in res:
                row[extra] = res[extra]
        # A descriptor this far from zero comes from a broken adsorption
        # geometry (adsorbate drifted or desorbed during the NEB relaxation),
        # not real chemistry; drop it before it flattens every other point.
        d = row["descriptor"]
        if np.isfinite(d) and abs(d) >= config.descriptor_abs_max:
            row["descriptor_raw"] = float(d)
            row["descriptor_filtered"] = True
            row["descriptor"] = float("nan")
        tof = row["tof"]
        if np.isfinite(tof) and tof > config.max_tof:
            row["tof_raw"] = float(tof)
            row["tof_filtered"] = True
            row["tof"] = float("nan")
        out.append(row)

    if cache:
        save_microkinetics_cache(path, entries)
        if n_hit or n_miss:
            print(f"[neb] microkinetics ({solver}): {n_hit} cached, "
                  f"{n_miss} solved  -> {path}", flush=True)
    return out


def _hea_dominant_element(layers) -> str:
    """Most-represented element across all slab layers (fractions summed)."""
    totals = {}
    for comp in (layers or {}).values():
        for el, f in (comp or {}).items():
            totals[el] = totals.get(el, 0.0) + float(f)
    if not totals:
        return "HEA"
    # deterministic tie-break: highest total, then alphabetical
    return min(totals, key=lambda el: (-totals[el], el))


def _site_kind(adspos) -> Optional[str]:
    """top/bridge/hollow from the sorted anchor-element list (1/2/3 atoms)."""
    if not adspos:
        return None
    return ("top", "bridge", "hollow")[min(max(len(adspos), 1), 3) - 1]


def _descriptor_site(row: dict) -> Optional[str]:
    """Site of the descriptor's active N-binding branch (N* vs N2*)."""
    sites = row.get("sites") or {}
    ads = row.get("E_ads") or {}
    e_n, e_nn = ads.get("N"), ads.get("N2")
    both = (e_n is not None and e_nn is not None
            and np.isfinite(e_n) and np.isfinite(e_nn))
    if both:
        primary, secondary = ("N", "N2") if 2.0 * e_n < e_nn else ("N2", "N")
    else:
        primary, secondary = "N", "N2"
    return _site_kind(sites.get(primary)) or _site_kind(sites.get(secondary))


def _point_label(row: dict) -> str:
    """Short point label: element (pure) / dominant element (HEA) + N-site.

    Facet is already encoded by the marker shape, so only the chemical identity
    (element) and the N-binding site (top/bridge/hollow) go in the text.
    """
    label = row.get("element") or _hea_dominant_element(row.get("layers"))
    site = _descriptor_site(row)
    return f"{label}·{site}" if site else label


def _valid_rows(annotated):
    """Rows with a real descriptor and a positive turnover.

    Both fields can legitimately be ``None`` -- ``compute_volcano`` leaves them
    unset for a row it could not solve -- and ``np.isfinite(None)`` raises
    ``TypeError`` rather than returning False, so they are filtered by hand.
    """
    out = []
    for r in annotated:
        try:
            d = float(r.get("descriptor"))
            t = float(r.get("tof"))
        except (TypeError, ValueError):
            continue
        if r.get("trustworthy",False) and r.get("model_valid",False) and not r.get("multistable",False) and np.isfinite(d) and np.isfinite(t) and t > 0:
            out.append(r)
    return out


def _inactive_rows(annotated):
    """Rows the microkinetic model *solved* but which yield no net NH3.

    ``compute_tof`` clamps the net rate at zero, so these are solved zeros rather
    than missing data: the reaction is either blocked (a weak binder cannot
    dissociate N2) or the surface is poisoned (a strong binder holds N*).  They
    are the volcano's flanks -- and because ``log10(0)`` is undefined they were
    silently invisible, leaving only the volcano's interior on the plot.
    """
    return [r for r in annotated
            if r.get("trustworthy",False) and r.get("model_valid",False) and r.get("net_rate",np.nan)==0 and np.isfinite(r.get("descriptor", np.nan))
            and r.get("tof", np.nan) == 0.0]


def _legend_volcano(ax, rls_keys):
    """Legend: colour = rate-limiting step, fill = material, shape = facet.

    No title -- the encoding is self-explanatory.  Rows whose rate-limiting step
    is unknown (None) are drawn grey but deliberately excluded from the key.
    """
    from matplotlib.lines import Line2D
    handles = []
    for rls in rls_keys:
        if rls not in RLS_COLORS:
            continue
        c = RLS_COLORS[rls]
        handles.append(Line2D([0], [0], marker="o", color="w",
                              markerfacecolor=c, markeredgecolor=c,
                              label=rls, markersize=7))
    handles += [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor="0.35", label="pure (open)", markersize=7),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="0.35",
               markeredgecolor="0.35", label="HEA (filled)", markersize=7),
    ]
    handles += [
        Line2D([0], [0], marker=mk, color="w", markerfacecolor="none",
               markeredgecolor="0.35", label=f"facet {f}", markersize=7)
        for f, mk in sorted(FACET_MARKERS.items())
    ]
    ax.legend(handles=handles, loc="lower left", ncol=2)


def _legend_barriers(fig):
    """Figure-level legend: marker shape = facet, fill = pure vs HEA."""
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker=mk, color="w", markerfacecolor="0.15",
                      markeredgecolor="0.15", label=f"facet {f}", markersize=7)
               for f, mk in sorted(FACET_MARKERS.items())]
    handles += [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor="0.15", label="pure metal (open)", markersize=7),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="0.15",
               markeredgecolor="0.15", label="HEA (filled)", markersize=7),
    ]
    fig.subplots_adjust(bottom=0.13)  # make room for the bottom legend
    fig.legend(handles=handles, title="shape = facet · fill = material",
               loc="lower left", ncol=5)


def _reference_tof(rows: List[dict], config) -> Optional[float]:
    """The configured reference surface's own turnover, from **every** row.

    Resolution must not run against the *plotted* subset.  ``--min-tof`` (default
    ``1e-15 s^-1``) removes rows from the figures, and the FT run's pure Fe(111)
    sits at 3.2e-20 -- below it.  Looking the reference up among plotted rows
    therefore missed it and fell through to ``max(plotted TOF)``, drawing the
    dash-dot line at the best HEA point (2.2e5, i.e. 5.34) while still labelling
    it "Fe(111)": the line then sits above everything by construction and reads
    as "no alloy beats iron".  The reference is a property of the run, not of the
    figure's filter, so it is resolved here against all rows.
    """
    if not config.reference_surface:
        return None
    best = None
    for r in _valid_rows(rows):
        if r.get("element") != config.reference_surface:
            continue
        if r.get("facet") != config.reference_facet:
            continue
        t = r.get("tof")
        if t is None or not np.isfinite(t) or t <= 0:
            continue
        if best is None or t > best:
            best = float(t)
    return best


def plot_volcano(rows: List[dict], config, out_path: Optional[str] = None,
                 reference_tof: Optional[float] = None, E_mace: dict = None,
                 solver: str = "direct",
                 annotated: Optional[List[dict]] = None,
                 envelope_alpha: Optional[float] = None,
                 absolute: bool = True) -> str:
    """Render the volcano plot (coloured by rate-limiting step).

    ``annotated`` lets a caller reuse an annotation it already has, which matters
    because the first-principles solve costs ~2 s per row.  ``envelope_alpha``
    (0..1) draws the upper convex hull (skyline) of the points and fills below
    it with that alpha, so the volcano's ridge is visible through the scatter.
    ``absolute`` (default) puts ``log10(TOF / s^-1)`` on the y-axis; pass
    ``False`` for the old ``log10(TOF / TOF_ref)`` normalisation.

    The reference comes from ``rows`` (all of them, see :func:`_reference_tof`),
    never from the filtered ``annotated`` subset -- otherwise a plotting filter
    silently redefines the yardstick.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    if annotated is None:
        annotated = compute_volcano(rows, config, E_mace=E_mace, solver=solver)

    if reference_tof is None:
        reference_tof = _reference_tof(rows, config)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    _draw_volcano_panel(ax, annotated, config, reference_tof,
                        envelope_alpha=envelope_alpha, absolute=absolute)

    if out_path is None:
        plots_dir = os.path.join(config.out_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        out_path = os.path.join(plots_dir, "volcano.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _upper_hull(xs, ys):
    """Upper convex hull (skyline) of the ``(descriptor, log TOF)`` points.

    This is the empirical "volcano edge": the best TOF actually reached at each
    descriptor, traced through *real data points*.  It is deliberately NOT a
    curve fit and NOT an imposed triangle — if the data are triangular the hull
    is a triangle; if they are a broad cloud the hull is that cloud's ceiling.
    The hull is what the data supports, nothing more.
    """
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    # collapse near-duplicate descriptors to the highest point (the skyline)
    seen = {}
    for x, y in zip(xs, ys):
        seen[round(float(x), 6)] = max(seen.get(round(float(x), 6), -np.inf), y)
    pts = sorted(seen.items())
    if len(pts) < 2:
        return ([p[0] for p in pts], [p[1] for p in pts]) if pts else ([], [])

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    upper = []
    for p in pts:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) >= 0:
            upper.pop()
        upper.append(p)
    return [p[0] for p in upper], [p[1] for p in upper]


def _draw_volcano_panel(ax, annotated, config, reference_tof=None,
                        envelope_alpha=None, absolute=True):
    """Draw one volcano panel; returns the reference TOF used for normalisation.

    ``envelope_alpha`` (0..1) fills the upper convex hull (skyline) of the
    points with that alpha, so the volcano ridge is visible through the scatter.

    ``absolute`` (the default) plots ``log10(TOF / s^-1)`` directly and draws
    the reference surface as a labelled horizontal line.  Normalising by it --
    ``log10(TOF / TOF_ref)`` -- makes every number depend on one model output
    that is known to be extreme and run-dependent (Fe(111) spans 13 orders of
    magnitude across runs, and here even Fe(100) sits 13 dex above Fe(111)), so
    the absolute axis is the honest default; pass ``absolute=False`` for the
    old relative axis.
    """
    valid = _valid_rows(annotated)

    # `reference_tof` arrives already resolved against every row (see
    # `_reference_tof`).  Anything found here is a last-resort fallback and must
    # NOT be drawn as if it were the reference surface.
    ref_tof = reference_tof
    ref_is_reference = reference_tof is not None
    if ref_tof is None and config.reference_surface:
        for r in valid:
            if r.get("element") == config.reference_surface and \
               r.get("facet") == config.reference_facet:
                ref_tof = r["tof"]
                ref_is_reference = True
                break
    if not absolute and ref_tof is None:
        raise ValueError("Relative volcano requires a valid, explicitly identified reference TOF")

    def norm_tof(v):
        if absolute or not ref_tof:
            return np.log10(v)
        return np.log10(v / ref_tof)

    groups = {}
    for r in valid:
        groups.setdefault(r.get("rate_limiting") or "?", []).append(r)

    for rls, pts in sorted(groups.items()):
        color = RLS_COLORS.get(rls, "gray")
        for p in pts:
            mk = FACET_MARKERS.get(int(p.get("facet", 0)), "o")
            filled = not p.get("element")   # HEA filled, pure metal hollow
            ax.scatter(p["descriptor"], norm_tof(p["tof"]), marker=mk, s=70,
                       zorder=3, edgecolors=color, alpha=0.6,
                       facecolors=(color if filled else "none"))
        #for p in pts:
        #    ax.annotate(_point_label(p), (p["descriptor"], norm_tof(p["tof"])),
        #                textcoords="offset points", xytext=(5, 4))

    # ---- the volcano's ridge (optional) --------------------------------- #
    # The upper convex hull (skyline) of the points, filled at low alpha, so
    # the scattered cloud reads as a volcano shape.  It passes through real
    # data points -- it is the achievable frontier, not a fit.
    if envelope_alpha and len(valid) >= 3:
        xs = np.array([r["descriptor"] for r in valid])
        ys = np.array([norm_tof(r["tof"]) for r in valid])
        xe, ye = _upper_hull(xs, ys)
        bottom = (min(ys) - 1.5) if len(ys) else 0.0
        ax.fill_between(xe, bottom, ye, color="0.55", alpha=envelope_alpha,
                        linewidth=0, zorder=1)
        ax.plot(xe, ye, color="0.35", lw=1.2,
                alpha=min(1.0, envelope_alpha + 0.25), zorder=2)

    if absolute:
        # Reference surface as a labelled horizontal line, not a divisor -- but
        # only when it IS the reference and it lands inside the plotted range.
        # A line labelled Fe(111) that is actually `max(plotted TOF)` is worse
        # than no line: it reads as a result rather than a fallback.
        if ref_tof and ref_is_reference:
            y_ref = float(np.log10(ref_tof))
            ax.autoscale_view()          # limits must be final before the test
            lo, hi = ax.get_ylim()
            name = (f"{config.reference_surface or 'ref'}"
                    f"({config.reference_facet})")
            if lo <= y_ref <= hi:
                ax.axhline(y_ref, color="0.45", lw=1.0, ls="-.", zorder=1)
                ax.annotate(name, xy=(0.995, y_ref),
                            xycoords=("axes fraction", "data"),
                            xytext=(0, 3), textcoords="offset points",
                            ha="right", va="bottom", fontsize=7, color="0.35")
            else:
                # Off-scale is a result, not a reason to draw nothing: the FT
                # run's pure Fe(111) is 3.2e-20, below every plotted row, which
                # is precisely the comparison the figure is being read for.
                below = y_ref < lo
                ax.annotate(f"{name} = {ref_tof:.1e} s$^{{-1}}$  "
                            f"({'below' if below else 'above'} axis)",
                            xy=(0.005, 0.02 if below else 0.98),
                            xycoords="axes fraction",
                            ha="left", va="bottom" if below else "top",
                            fontsize=7, color="0.35")
    else:
        ax.axhline(0.0, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("N-binding descriptor  min(E$_{N_2}$, 2·E$_N$)  (eV)")
    ax.set_ylabel("log$_{10}$(turnover)" if absolute
                  else "log$_{10}$(TOF / TOF$_{ref}$)")
    if groups:
        _legend_volcano(ax, sorted(groups))
    return ref_tof


def plot_volcano_compare(rows: List[dict], config,
                         out_path: Optional[str] = None,
                         E_mace: dict = None,
                         solvers: tuple = ("legacy", "direct"),
                         annotated: Optional[dict] = None) -> str:
    """Side-by-side volcano from two solvers, on shared axes.

    The point is to make the solver's effect on the published figure visible
    rather than argued about: same data, same conditions, same colour/marker
    encoding, two models.  Each panel is annotated with how many rows reached a
    *trustworthy* answer, so a panel that is mostly guesswork cannot pass for a
    result.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    labels = {"legacy": "inherited compute_tof", "direct": "first-principles"}
    if annotated is None:
        annotated = {s: compute_volcano(rows, config, E_mace=E_mace, solver=s)
                     for s in solvers}

    fig, axes = plt.subplots(1, len(solvers), figsize=(6.0 * len(solvers), 4.8),
                            sharex=True, sharey=True)
    if len(solvers) == 1:
        axes = [axes]
    # Resolve once against every row (not against the panel's own subset) and
    # share it across panels, so the two solvers are compared against the same
    # yardstick -- and the same one the single-panel figure uses.
    ref = _reference_tof(rows, config)
    for ax, s in zip(axes, solvers):
        ref = _draw_volcano_panel(ax, annotated[s], config, ref)
        ax.set_title(f"{labels.get(s, s)}")
        n = len(annotated[s])
        if annotated[s] and "converged" in annotated[s][0]:
            n_ok = sum(1 for r in annotated[s] if r.get("trustworthy"))
            n_conv = sum(1 for r in annotated[s] if r.get("converged"))
            box = f"steady state {n_conv}/{n}\ntrustworthy  {n_ok}/{n}"
        else:
            # the inherited solver reports no convergence flag at all -- which is
            # precisely the problem this panel exists to show
            box = f"rows {n}\n(no convergence check)"
        ax.text(0.02, 0.02, box, transform=ax.transAxes, va="bottom",
                ha="left", bbox=dict(boxstyle="round", fc="w", ec="0.7",
                                     alpha=0.85))
    axes[0].set_ylabel("log$_{10}$(TOF / TOF$_{ref}$)")
    if out_path is None:
        plots_dir = os.path.join(config.out_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        out_path = os.path.join(plots_dir, "volcano_compare.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_tof_compare(rows: List[dict], config, out_path: Optional[str] = None,
                     E_mace: dict = None,
                     annotated: Optional[dict] = None) -> str:
    """Scatter of the two solvers' TOFs, marking which numbers can be believed.

    Both axes are ``log10(TOF)`` with zero parked on a shared floor, because
    "no net production" and "1e-22 s^-1" are the same statement physically and
    should not be told apart by an axis limit.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    if annotated is None:
        annotated = {s: compute_volcano(rows, config, E_mace=E_mace, solver=s)
                     for s in ("legacy", "direct")}
    legacy, direct = annotated["legacy"], annotated["direct"]
    by_id = {str(r.get("surface_id")): r for r in legacy}

    pairs = []
    for d in direct:
        l = by_id.get(str(d.get("surface_id")))
        if l is not None:
            pairs.append((l, d))

    def finite(rs):
        return [r["tof"] for r in rs
                if np.isfinite(r.get("tof", np.nan)) and r["tof"] > 0]

    pos = finite([p[0] for p in pairs]) + finite([p[1] for p in pairs])
    floor = (min(np.log10(pos)) - 1.5) if pos else -1.0

    def y(v):
        if v is None or not np.isfinite(v) or v <= 0:
            return floor
        return float(np.log10(v))

    groups = {
        "trustworthy": ("0.25", "o", 0.6, "first-principles trustworthy"),
        "untrusted": ("crimson", "x", 0.75,
                      "first-principles NOT trustworthy"),
        "no number": ("tab:blue", "s", 0.6, "first-principles gave no number"),
    }
    fig, ax = plt.subplots(figsize=(6, 5.0))
    for name, (color, marker, alpha, label) in groups.items():
        pts = [(y(l.get("tof")), y(d.get("tof"))) for l, d in pairs
               if (("trustworthy" if d.get("trustworthy")
                    else "no number" if not d.get("converged")
                    else "untrusted") == name)]
        if not pts:
            continue
        ax.scatter([a for a, _ in pts], [b for _, b in pts], marker=marker,
                   s=36, color=color, alpha=alpha, label=label)
    lim = [floor - 0.6, max(2.0, floor + 6.0)]
    ax.plot(lim, lim, color="0.75", lw=0.8, ls="--")
    ax.axhline(floor, color="0.85", lw=0.8, ls=":")
    ax.axvline(floor, color="0.85", lw=0.8, ls=":")
    if floor < 0:
        ax.text(lim[0], floor, "  no net production", va="center", ha="left",
                color="0.45")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("inherited solver:  log$_{10}$(turnover)")
    ax.set_ylabel("first-principles:  log$_{10}$(turnover)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    if out_path is None:
        plots_dir = os.path.join(config.out_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        out_path = os.path.join(plots_dir, "tof_compare.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_barriers(rows: List[dict], config, out_path: Optional[str] = None,
                  E_mace: dict = None,
                  annotated: Optional[List[dict]] = None) -> str:
    """Render one panel per elementary barrier vs the N-descriptor.

    Optional, and off by default in ``analyze_neb.py``: the descriptor is the
    volcano's *rate* axis, and in these runs it does not order the barriers
    (R^2 <= 0.08 in all eight panels across both models, against 0.38-0.47 for
    the two hard steps in ``bep.png``, which uses each step's own dE).  Kept
    because a barrier volcano is a standard construction -- pass ``annotated``
    to reuse an already-filtered row set so this figure agrees with the others.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    if annotated is None:
        annotated = compute_volcano(rows, config, E_mace=E_mace)
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6))

    for ax, (key, label) in zip(axes.ravel(), STEPS):
        for r in annotated:
            d = r.get("descriptor", np.nan)
            ea = (r.get("Ea") or {}).get(key, np.nan)
            if not (np.isfinite(d) and np.isfinite(ea)):
                continue
            mk = FACET_MARKERS.get(int(r.get("facet", 0)), "o")
            filled = not r.get("element")   # HEA filled, pure metal hollow
            ax.scatter(d, ea, marker=mk, s=55, zorder=3, edgecolors="0.15",
                       alpha=0.6, facecolors=("0.15" if filled else "none"))
        ax.set_xlabel("descriptor  min(E$_{N_2}$, 2·E$_N$)  (eV)")
        ax.set_ylabel("$E_a$ (eV)")
        ax.set_title(label)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    _legend_barriers(fig)
    if out_path is None:
        plots_dir = os.path.join(config.out_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        out_path = os.path.join(plots_dir, "barriers.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
