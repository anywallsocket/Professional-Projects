"""Pre-microkinetics diagnostics for NEB screening output.

These plots characterise the raw ``E_ads`` / ``E_TS`` / ``Ea`` data coming out of
``run_neb.py`` *before* the microkinetic model is solved -- the NEB analogue of
``analyze.py`` for SAGA.  Nothing here needs the gas references or the volcano:
it is pure quality-control + physics inspection.

Figures (all written into ``<out_dir>/plots/``):

* ``completeness``   -- surface x quantity heatmap (present / anomalous / missing)
* ``adsorption``     -- E_ads distributions per adsorbate (with outlier counts)
* ``scaling``        -- E_ads(NH/NH2/NH3/N2) vs E_ads(N) scaling relations
* ``bep``            -- barrier vs reaction energy (Bronsted-Evans-Polanyi)
* ``barriers``       -- barrier distributions per elementary step
* ``facet``          -- E_ads(N) and E_ads(N2) grouped by facet (pure vs HEA)
* ``reproducibility``-- run-vs-run scatter when >=2 result dirs are supplied
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np

from .reader import layers_key, merge_stage_rows

ADS = ["H", "N", "N2", "NH", "NH2", "NH3"]
STEPS = ["N2_2N", "N_NH", "NH_NH2", "NH2_NH3"]
STEP_LABELS = {
    "N2_2N": "N$_2$ $\\rightarrow$ 2N",
    "N_NH": "N + H $\\rightarrow$ NH",
    "NH_NH2": "NH + H $\\rightarrow$ NH$_2$",
    "NH2_NH3": "NH$_2$ + H $\\rightarrow$ NH$_3$",
}

# A physical adsorption energy / barrier is within a few eV of zero.  Values
# beyond this come from a broken slab or adsorbate relaxation (the data contain
# e.g. +23 000 eV outliers); they are flagged rather than allowed to flatten axes.
SANITY = 10.0  # eV


# --------------------------------------------------------------------------- #
# loading + small helpers
# --------------------------------------------------------------------------- #
def load_rows(dirs: List[str]) -> List[dict]:
    """Glob + merge per-surface rows from one or more result directories.

    Each row is tagged with the directory it came from, because surface ids are
    only unique *within* a directory: every ``k`` subdirectory names its own
    ``hea000100``.  Merging on the id alone would silently collapse distinct
    surfaces from different k levels onto one row, so the merge groups on
    ``(directory, surface_id)``.
    """
    files: List[str] = []
    for d in dirs:
        files += glob.glob(os.path.join(d, "*_stage*.json"))
        files += glob.glob(os.path.join(d, "*_full.json"))
    files = sorted(files)
    if not files:  # backward-compat: pre-collision-free aggregate
        for d in dirs:
            files += glob.glob(os.path.join(d, "neb_rows*.json"))
        files = sorted(files)
    if not files:
        raise SystemExit(f"no neb rows found in {dirs} (run run_neb.py first)")
    rows: List[dict] = []
    for fp in files:
        data = json.load(open(fp))
        for r in (data if isinstance(data, list) else [data]):
            r = dict(r)
            r.setdefault("_dir", os.path.dirname(fp))
            rows.append(r)
    return merge_stage_rows(rows)


def _sane(v, bound: float = SANITY) -> bool:
    return v is not None and np.isfinite(v) and abs(float(v)) <= bound


def _sid(r: dict) -> str:
    return str(r.get("surface_id")
               or f"{r.get('element', 'HEA')}{r.get('facet', '')}")


def _stable_key(r: dict):
    """Identity that survives across runs/checkpoints.

    Pure metals are keyed by (element, facet); HEAs by their *composition*
    (``layers``) + facet, because the ``heaNNN`` index is just a rank in the
    top-N list and can point at different compositions between SAGA runs.
    """
    if r.get("element"):
        return ("el", r["element"], r.get("facet"))
    return ("hea", layers_key(r.get("layers")), r.get("facet"))


def union_rows(rows_by_dir: List[List[dict]]) -> List[dict]:
    """Concatenate per-dir rows, deduplicating on the stable identity.

    This avoids the trap of merging two *different* HEA compositions that happen
    to share a ``heaNNN`` index (composition from one dir + energies from another).
    """
    seen, order = {}, []
    for rows in rows_by_dir:
        for r in rows:
            k = _stable_key(r)
            if k not in seen:
                seen[k] = r
                order.append(k)
    return [seen[k] for k in order]


def _is_hea(r: dict) -> bool:
    return not r.get("element")


def _sorted_rows(rows: List[dict]) -> List[dict]:
    return sorted(rows, key=lambda r: (_is_hea(r), r.get("element") or "",
                                       int(r.get("facet", 0)), _sid(r)))


def _reaction_energies(r: dict) -> Dict[str, float]:
    """Reaction energies paired to the same local barriers in BEP plots.

    Canonical rows retain the actual coadsorbed endpoints. For older isolated
    adsorption data the last hydrogenation requires a gas-reference correction:
    NH3 uses NH3(g), whereas NH2 and H use N2/H2 formation references.
    """
    de = {}
    for tag, step in (r.get("steps") or {}).items():
        value = step.get("delta_E")
        if value is not None and np.isfinite(value):
            de[tag] = float(value)
    ads = r.get("E_ads") or {}
    g = ads.get
    if all(_sane(g(a)) for a in ("N", "N2")):
        de.setdefault("N2_2N", 2.0 * g("N") - g("N2"))
    if all(_sane(g(a)) for a in ("N", "H", "NH")):
        de.setdefault("N_NH", g("NH") - g("N") - g("H"))
    if all(_sane(g(a)) for a in ("NH", "H", "NH2")):
        de.setdefault("NH_NH2", g("NH2") - g("NH") - g("H"))
    gas = r.get("gas_refs") or {}
    if all(_sane(g(a)) for a in ("NH2", "H", "NH3")) and all(
            gas.get(a) is not None and np.isfinite(gas[a])
            for a in ("NH3", "N2", "H2")):
        correction = gas["NH3"] - 0.5 * gas["N2"] - 1.5 * gas["H2"]
        de.setdefault("NH2_NH3", g("NH3") - g("NH2") - g("H") + correction)
    return de


PURE_COLOR = "#2b6cb0"
HEA_COLOR = "#c53030"

# One uniform font size for every text element, so subplot titles, axis labels,
# ticks and legends all match and the (small) panels do not look crowded.
# Change this single value to resize all text in every NEB figure.
FONT_SIZE = 7


def _style():
    """Apply the shared font size (idempotent -- call once per figure)."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
    })


def _scatter_pair(ax, x, y, is_hea, color_pure=PURE_COLOR, color_hea=HEA_COLOR,
                  s=40, zorder=3):
    """Scatter pure (o) vs HEA (^) with empty/filled not needed here."""
    x, y = np.asarray(x), np.asarray(y)
    h = np.asarray(is_hea, dtype=bool)
    if (~h).any():
        ax.scatter(x[~h], y[~h], c=color_pure, marker="o", s=s, zorder=zorder,
                   alpha=0.6, label="pure metal")
    if h.any():
        ax.scatter(x[h], y[h], c=color_hea, marker="^", s=s, zorder=zorder,
                   alpha=0.6, label="HEA")


def _fit_group(ax, x, y, color, label, yfrac=0.95):
    """Least-squares line + coloured slope/R^2 annotation for one group."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return None
    a, b = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a * xs + b, color=color, lw=1.2, ls="--", zorder=2)
    ax.annotate(f"{label}: slope={a:+.2f}  $R^2$={r2:.2f}", xy=(0.03, yfrac),
                xycoords="axes fraction", va="top", color=color,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color,
                          lw=0.6, alpha=0.85))
    return a, r2


def _fit_both(ax, xs, ys, is_hea):
    """Separate pure/HEA least-squares fits so their slopes can be compared."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    h = np.asarray(is_hea, dtype=bool)
    _fit_group(ax, xs[~h], ys[~h], PURE_COLOR, "pure", yfrac=0.95)
    _fit_group(ax, xs[h], ys[h], HEA_COLOR, "HEA", yfrac=0.85)


def _legend_pure_hea(fig, loc="upper center"):
    """One figure-level key for the pure-metal / HEA marker fills.

    Repeating the same two handles in every subplot crowded the panels; a single
    figure-level legend takes the place of the (removed) figure title.
    """
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PURE_COLOR,
               markeredgecolor=PURE_COLOR, label="pure metal", markersize=7),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=HEA_COLOR,
               markeredgecolor=HEA_COLOR, label="HEA", markersize=7),
    ]
    fig.legend(handles=handles, loc=loc, ncol=2, frameon=False)


# --------------------------------------------------------------------------- #
# figure 1: completeness heatmap
# --------------------------------------------------------------------------- #
def plot_completeness(rows: List[dict], out_dir: str, label: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()
    from matplotlib.colors import ListedColormap

    cols = ADS + STEPS
    col_labels = [f"$E$({a})" for a in ADS] + [f"$E_a$ {s}" for s in STEPS]
    rrs = _sorted_rows(rows)
    M = np.zeros((len(rrs), len(cols)), dtype=int)  # 0 missing, 1 bad, 2 ok
    for i, r in enumerate(rrs):
        for j, q in enumerate(cols):
            d = r.get("E_ads", {}) if q in ADS else r.get("Ea", {})
            v = d.get(q)
            if not _sane(v):
                M[i, j] = 1 if (v is not None and np.isfinite(v)) else 0
            else:
                M[i, j] = 2

    n_ok = int((M == 2).sum())
    n_bad = int((M == 1).sum())
    n_miss = int((M == 0).sum())

    h = max(2.2, 0.19 * len(rrs))
    fig, ax = plt.subplots(figsize=(5.5, h))
    cmap = ListedColormap(["#d9d9d9", "#e8836b", "#5aa469"])
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=2,
                   interpolation="nearest")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(rrs)))
    ax.set_yticklabels([_sid(r) for r in rrs])
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(rrs) - 0.5, -0.5)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, ticks=[0.33, 1, 1.67], pad=0.02)
    cbar.ax.set_yticklabels(["missing", "anomalous", "ok"])
    title = (f"NEB completeness{('  (' + label + ')') if label else ''}: "
             f"{n_ok} ok, {n_bad} anomalous, {n_miss} missing")
    ax.set_title(title)
    fig.tight_layout()
    path = os.path.join(out_dir, "completeness.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 2: adsorption-energy distributions
# --------------------------------------------------------------------------- #
def plot_adsorption(rows: List[dict], out_dir: str, label: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.5))
    for ax, a in zip(axes.ravel(), ADS):
        vals = np.array([r["E_ads"][a] for r in rows
                         if (r.get("E_ads", {}).get(a) is not None
                             and np.isfinite(r["E_ads"][a]))], dtype=float)
        sane = vals[np.abs(vals) <= SANITY]
        if len(sane):
            ax.hist(sane, bins=min(25, max(5, len(sane) // 3)), color="#2b6cb0",
                    edgecolor="white")
        ax.set_title(f"$E_{{ads}}$({a})   [{len(sane)}/{len(vals)}]")
        ax.set_xlabel("eV")
        ax.set_ylabel("count")
        ax.axvline(0.0, color="0.6", lw=0.8, ls="--")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(out_dir, "adsorption.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 3: scaling relations
# --------------------------------------------------------------------------- #
def plot_scaling(rows: List[dict], out_dir: str, label: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    targets = [("NH", "NH"), ("NH2", "NH$_2$"), ("NH3", "NH$_3$"), ("N2", "N$_2$")]
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 4.5))
    for ax, (key, name) in zip(axes.ravel(), targets):
        xs, ys, hea = [], [], []
        for r in rows:
            ads = r.get("E_ads", {})
            if not (_sane(ads.get("N")) and _sane(ads.get(key))):
                continue
            xs.append(ads["N"])
            ys.append(ads[key])
            hea.append(_is_hea(r))
        if xs:
            _scatter_pair(ax, xs, ys, hea)
            _fit_both(ax, xs, ys, hea)
        ax.set_xlabel("$E_{ads}$(N)  (eV)")
        ax.set_ylabel(f"$E_{{ads}}$({name})  (eV)")
        ax.axline((0, 0), slope=1.0, color="0.75", lw=0.8, ls=":")
        ax.grid(alpha=0.25)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _legend_pure_hea(fig)
    path = os.path.join(out_dir, "scaling.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# quantitative scaling-relation report
# --------------------------------------------------------------------------- #
def scaling_summary(rows: List[dict]) -> List[dict]:
    """Quantitative scaling-relation fits.

    For each of NH/NH2/NH3/N2 vs N, fit ``E_ads(species) = slope*E_ads(N) +
    intercept`` on the sane points, separately for pure metals, HEAs, and the
    combined set.  R^2 measures how linear the relation is (1 = perfect scaling,
    0 = none); RMSE is the residual spread in eV (how far a point misses the
    scaling prediction).
    """
    targets = ["NH", "NH2", "NH3", "N2"]
    out = []
    for key in targets:
        for grp, pred in [("pure", lambda r: bool(r.get("element"))),
                          ("hea", lambda r: not r.get("element")),
                          ("all", lambda r: True)]:
            xs, ys = [], []
            for r in rows:
                ads = r.get("E_ads") or {}
                if not pred(r):
                    continue
                if _sane(ads.get("N")) and _sane(ads.get(key)):
                    xs.append(ads["N"])
                    ys.append(ads[key])
            if len(xs) < 3:
                continue
            x = np.asarray(xs, dtype=float)
            y = np.asarray(ys, dtype=float)
            a, b = np.polyfit(x, y, 1)
            r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
            rmse = float(np.sqrt(np.mean((y - (a * x + b)) ** 2)))
            out.append({"species": key, "group": grp, "n": len(xs),
                        "slope": float(a), "intercept": float(b),
                        "R2": r2, "RMSE": rmse})
    return out


def write_scaling_report(rows: List[dict], out_dir: str, label: str = "") -> str:
    """Write a human-readable scaling-relation report (``scaling_report.txt``)."""
    summary = scaling_summary(rows)
    lines = [f"# N-scaling relations{('  (' + label + ')') if label else ''}",
             "# E_ads(species) = slope * E_ads(N) + intercept",
             "# R^2 -> 1 = clean linear scaling; RMSE = residual spread (eV).",
             ""]
    lines.append(f"{'species':<8}{'group':<6}{'n':>4}  "
                 f"{'slope':>8}{'intercept':>10}{'R2':>8}{'RMSE(eV)':>10}")
    lines.append("-" * 62)
    for r in summary:
        lines.append(f"{r['species']:<8}{r['group']:<6}{r['n']:>4}  "
                     f"{r['slope']:>+8.3f}{r['intercept']:>+10.3f}"
                     f"{r['R2']:>8.2f}{r['RMSE']:>10.3f}")
    lines.append("")
    lines.append("# 'extent of scaling' (combined R^2 per species):")
    for key in ["NH", "NH2", "NH3", "N2"]:
        row = next((r for r in summary
                    if r["species"] == key and r["group"] == "all"), None)
        if row:
            verdict = ("strong" if row["R2"] > 0.7 else
                       "moderate" if row["R2"] > 0.4 else "weak/none")
            lines.append(f"  {key:>4s}: R2={row['R2']:.2f} ({verdict})  "
                         f"slope={row['slope']:+.2f}  RMSE={row['RMSE']:.3f} eV")
    text = "\n".join(lines) + "\n"
    path = os.path.join(out_dir, "scaling_report.txt")
    with open(path, "w") as f:
        f.write(text)
    return path


# --------------------------------------------------------------------------- #
# figure 4: BEP (barrier vs reaction energy)
# --------------------------------------------------------------------------- #
def plot_bep(rows: List[dict], out_dir: str, label: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6))
    for ax, step in zip(axes.ravel(), STEPS):
        xs, ys, hea = [], [], []
        for r in rows:
            ea = (r.get("Ea") or {}).get(step)
            de = _reaction_energies(r).get(step)
            if _sane(ea) and de is not None and np.isfinite(de):
                xs.append(de)
                ys.append(ea)
                hea.append(_is_hea(r))
        if xs:
            _scatter_pair(ax, xs, ys, hea)
            _fit_both(ax, xs, ys, hea)
        ax.set_xlabel("$\\Delta E$ (eV)")
        ax.set_ylabel("$E_a$ (eV)")
        ax.set_title(STEP_LABELS[step])
        ax.axvline(0.0, color="0.75", lw=0.8, ls=":")
        ax.grid(alpha=0.25)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _legend_pure_hea(fig)
    path = os.path.join(out_dir, "bep.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 5: barrier distributions
# --------------------------------------------------------------------------- #
def plot_barriers(rows: List[dict], out_dir: str, label: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6))
    for ax, step in zip(axes.ravel(), STEPS):
        vals = np.array([r["Ea"][step] for r in rows
                         if (r.get("Ea", {}).get(step) is not None
                             and np.isfinite(r["Ea"][step]))], dtype=float)
        sane = vals[(vals >= 0.0) & (vals <= SANITY)]
        if len(sane):
            ax.hist(sane, bins=min(25, max(5, len(sane) // 3)), color="#2f855a",
                    edgecolor="white")
        ax.set_title(f"{STEP_LABELS[step]}   [{len(sane)}/{len(vals)}]")
        ax.set_xlabel("$E_a$ (eV)")
        ax.set_ylabel("count")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(out_dir, "barriers.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 6: facet dependence of the key N adsorbates
# --------------------------------------------------------------------------- #
def plot_facet(rows: List[dict], out_dir: str, label: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    species = [("N", "N"), ("N2", "N$_2$")]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))
    for ax, (key, name) in zip(axes, species):
        # pure / hea -> facet -> values
        data = {"pure": {}, "hea": {}}
        for r in rows:
            v = (r.get("E_ads") or {}).get(key)
            if not _sane(v):
                continue
            fac = int(r.get("facet", -1))
            data["hea" if _is_hea(r) else "pure"].setdefault(fac, []).append(v)
        positions = []
        boxes, colors, labels = [], [], []
        for i, (kind, color) in enumerate([("pure", "#2b6cb0"), ("hea", "#c53030")]):
            for j, fac in enumerate(sorted(data[kind])):
                vals = data[kind][fac]
                pos = j * 3 + i  # 3 facets per kind, offset within facet group
                positions.append(pos)
                boxes.append(vals)
                colors.append(color)
                labels.append(f"{fac}" if i == 0 else "")
        if boxes:
            bp = ax.boxplot(boxes, positions=positions, widths=0.6,
                            patch_artist=True, showfliers=True,
                            flierprops=dict(markersize=3))
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
            for el in ("whiskers", "caps", "medians"):
                for ln in bp[el]:
                    ln.set_color("0.2")
            ax.set_xticks([j * 3 + 0.5 for j in range(len(sorted(
                {f for k in data for f in data[k]})))])
            ax.set_xticklabels(sorted({f for k in data for f in data[k]}))
            ax.set_xlabel("facet")
        else:
            ax.text(0.5, 0.5, "no sane values", transform=ax.transAxes,
                    ha="center", va="center", color="0.5")
        ax.set_ylabel(f"$E_{{ads}}$({name})  (eV)")
        ax.axhline(0.0, color="0.6", lw=0.8, ls="--")
        ax.grid(alpha=0.25, axis="y")
        # one legend for pure/HEA
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color="#2b6cb0", label="pure metal"),
                           Patch(color="#c53030", label="HEA")])
    fig.tight_layout()
    path = os.path.join(out_dir, "facet.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# figure 7: run-vs-run reproducibility (>=2 dirs)
# --------------------------------------------------------------------------- #
def plot_reproducibility(by_dir: Dict[str, List[dict]], out_dir: str,
                         labels: Dict[str, str] = None) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style()

    dirs = list(by_dir.keys())
    if len(dirs) < 2:
        return []
    labels = labels or {d: d for d in dirs}
    base = dirs[0]
    paths: List[str] = []
    for other in dirs[1:]:
        a_rows = {_stable_key(r): r for r in by_dir[base]}
        b_rows = {_stable_key(r): r for r in by_dir[other]}
        common = sorted(set(a_rows) & set(b_rows), key=str)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        # panel 1: adsorption energies (all species overlaid)
        ax = axes[0]
        for a in ADS:
            xs, ys = [], []
            for k in common:
                va = a_rows[k].get("E_ads", {}).get(a)
                vb = b_rows[k].get("E_ads", {}).get(a)
                if _sane(va) and _sane(vb):
                    xs.append(va)
                    ys.append(vb)
            if xs:
                ax.scatter(xs, ys, s=28, alpha=0.7, label=a)
        lim = _square_lim(ax)
        ax.plot(lim, lim, color="0.3", lw=0.8, ls="--")
        ax.set_xlabel(f"{labels[base]}  $E_{{ads}}$ (eV)")
        ax.set_ylabel(f"{labels[other]}  $E_{{ads}}$ (eV)")
        ax.set_title(f"adsorption energies ({len(common)} shared surfaces)")
        ax.legend(ncol=2)
        ax.grid(alpha=0.25)

        # panel 2: barriers
        ax = axes[1]
        for s in STEPS:
            xs, ys = [], []
            for k in common:
                va = a_rows[k].get("Ea", {}).get(s)
                vb = b_rows[k].get("Ea", {}).get(s)
                if _sane(va) and _sane(vb):
                    xs.append(va)
                    ys.append(vb)
            if xs:
                ax.scatter(xs, ys, s=28, alpha=0.7, label=s)
        lim = _square_lim(ax)
        ax.plot(lim, lim, color="0.3", lw=0.8, ls="--")
        ax.set_xlabel(f"{labels[base]}  $E_a$ (eV)")
        ax.set_ylabel(f"{labels[other]}  $E_a$ (eV)")
        ax.set_title("barriers")
        ax.legend(ncol=2)
        ax.grid(alpha=0.25)

        fig.tight_layout()
        path = os.path.join(
            out_dir,
            f"reproducibility_{os.path.basename(base)}_{os.path.basename(other)}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(path)
    return paths


def _square_lim(ax):
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    return [lo, hi]
