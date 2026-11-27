"""First-principles mean-field microkinetics for the Haber-Bosch volcano.

This is an independent reimplementation of the dissociative Haber-Bosch network
used for the volcano, written because the incumbent (:mod:`neb.microkinetics`)
does not solve the equations it states: it clips every coverage to ``[0, 0.999]``
and floors ``theta_*`` at ``1e-12`` *inside* its residual, so past a bound the
residual is constant, the Jacobian is singular, hybr gives up -- and the caller
reports that leftover iterate as the answer.  ``check_microkinetics.py`` measures
this: on the ``newNEB``/``newNH3`` sweep 102 of 142 rows fail both hybr calls, and
at the reported point ``max|residual| / max|flux|`` is ~1.0 (median) for 140 of
142 rows.  Those TOFs are not properties of the surfaces.

What is different here
----------------------

**No clamps, site balance exact.**  The unknowns are the six bounded log-coverages
``y = ln(theta)`` for ``N2*, N*, NH*, NH2*, NH3*, *``.  Positivity is automatic
and the site balance is an explicit equation,

    1 = theta_* + theta_H + sum_i theta_i,        theta_H = k_h * theta_*

so ``sum_i theta_i <= 1`` cannot be violated by construction.  The H2
quasi-equilibrium is folded in through ``k_h`` exactly as in the incumbent (no
H2 dissociation barrier exists in the NEB dataset, so this assumption is forced
by the data -- see :func:`sensitivity` for how much the answer depends on it).

**Residuals are term-scaled.**  The flux through the network spans 20+ orders of
magnitude, so a raw residual is uninformative.  Each steady-state equation is
divided by the largest of the terms composing it, making every equation O(1) and
the convergence test meaningful.

**Thermodynamic consistency by construction, and checked.**  The reverse barrier
is ``Ea_rev = Ea_fwd - dG`` with no clamping, so ``kf/kr = exp(-dG_standard/kT)`` before gas activities. Gas activities
multiply N2 adsorption and NH3 readsorption in their respective directions.  If
``Ea_rev < 0`` the *input* NEB barrier is inconsistent (a true transition state
must lie above both states); that is recorded in ``inconsistent`` rather than
papered over.

**Failure is reported, never hidden.**  Every result carries ``converged``, the
scaled residual at the returned point, the site-balance gap, and the number of
*distinct* steady states found; multistability is stated rather than resolved
silently.

**Rate-limiting step from degree of rate control.**  ``X_i = -(kT/r) dr/dEa_i``
by central differences, instead of the incumbent's "smallest forward rate"
heuristic, which mislabels the RLS whenever coverages differ between steps.

The network (all steps reversible except the H2 quasi-equilibrium)::

    1.  N2(g) + *   <-> N2*
    2.  N2* + *     <-> 2N*
    3.  N* + H*     <-> NH* + *
    4.  NH* + H*    <-> NH2* + *
    5.  NH2* + H*   <-> NH3* + *
    6.  NH3*        <-> NH3(g) + *
    7.  H2(g) + 2*  <-> 2H*        (quasi-equilibrium, k_h)

Free energies come from :mod:`neb.thermo` (CHE + NIST Shomate), gas references
and adsorption energies from the same MACE model, so the reaction free energy is
MACE-consistent.  ZPE and adsorbate entropy are neglected by default (the
standard first-order volcano approximation, and the incumbent makes it too, so
it does not confound the comparison), but they can be supplied through
``vib_corrections``, a per-species ``dG_vib`` from
``vib.vib_thermo.adsorption_correction``.  The correction is added in
:func:`neb.thermo.species_gibbs`, i.e. to the adsorbate's free energy only; the
gas chemical potential already carries the full Shomate entropy, so the gas side
owes only its ZPE and thermal energy, which ``adsorption_correction`` has already
subtracted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from .thermo import CHE_REFERENCES, gas_chemical_potentials, species_gibbs

__all__ = ["descriptor", "partial_pressures", "solve", "MicrokineticsResult",
           "sensitivity"]

KB = 8.617333262e-5                # eV / K
PLANCK = 4.135667696e-15           # eV s

# solution species in the order used everywhere in this module
SPECIES = ("N2", "N", "NH", "NH2", "NH3")
ADS_KEYS = ("H", "N", "N2", "NH", "NH2", "NH3")
STEP_KEYS = ("N2_2N", "N_NH", "NH_NH2", "NH2_NH3")

# step index -> (rate-limiting label, forward barrier, step dG key)
STEP_LABELS = {
    1: "N2_ads",
    2: "N2_dis",
    3: "N_NH",
    4: "NH_NH2",
    5: "NH2_NH3",
    6: "NH3_des",
}

# Acceptance level for a candidate root in *double* precision.  Levenberg-
# Marquardt can legitimately stall with a max-abs scaled residual of ~1e-10 on
# this ill-conditioned system, so this is deliberately loose: the accuracy that
# matters comes from the extended-precision refinement, and a candidate that
# cannot be refined is flagged through ``flux_consistency``/``precise`` rather
# than silently accepted.
DEFAULT_TOL = 1e-8
# log-coverage box used only to stop exp() overflowing mid-iteration.  The site
# balance confines any root to theta_i <= 1 (y_i <= 0), so this box contains no
# root and never clips one.
Y_BOX = (-250.0, 20.0)


# ---------------------------------------------------------------------------
# thermodynamics and rate constants
# ---------------------------------------------------------------------------

def _finite(v) -> bool:
    return v is not None and np.isfinite(v)


def descriptor(E_ads: Dict[str, float]) -> float:
    """Volcano descriptor: the cheapest way to hold 2 N, molecular or split."""
    e_nn = E_ads.get("N2", np.nan)
    e_n = E_ads.get("N", np.nan)
    if not (_finite(e_nn) and _finite(e_n)):
        return float("nan")
    return float(min(e_nn, 2.0 * e_n))


def partial_pressures(total_pressure: float, h2_n2_ratio: float,
                      nh3_fraction: float):
    """Split total pressure (atm) into P_N2, P_H2, P_NH3 (atm)."""
    p_nh3 = total_pressure * nh3_fraction
    rest = total_pressure * (1.0 - nh3_fraction)
    p_n2 = rest / (1.0 + h2_n2_ratio)
    p_h2 = rest * h2_n2_ratio / (1.0 + h2_n2_ratio)
    return p_n2, p_h2, p_nh3


def build_thermo(E_ads: dict, E_mace: dict, T: float, p_n2: float, p_h2: float,
                 p_nh3: float, vib: Optional[Dict[str, float]] = None
                 ) -> Tuple[Dict[str, float], float]:
    """Step Gibbs energies (products - reactants, G(*) = 0) and ``k_h``.

    ``vib`` is an optional ``{species: dG_vib_eV}`` vibrational free-energy
    correction on adsorption (see :func:`neb.thermo.species_gibbs`).
    """
    mu = gas_chemical_potentials(E_mace, T, p_n2, p_h2, p_nh3)
    g = species_gibbs(E_ads, E_mace, vib=vib)
    dG = {
        "1": g["N2"] - mu["N2"],
        "2": 2.0 * g["N"] - g["N2"],
        "3": g["NH"] - g["N"] - g["H"],
        "4": g["NH2"] - g["NH"] - g["H"],
        "5": g["NH3"] - g["NH2"] - g["H"],
        "6": mu["NH3"] - g["NH3"],
    }
    kT = KB * T
    # H2(g) + 2* <-> 2H*  =>  (theta_H/theta_*)^2 = exp(-2 dG_H / kT)
    dG_H = g["H"] - 0.5 * mu["H2"]
    # At T = 0 (the electronic ladder) dG_H/kT is a division by zero.  k_h is
    # NOT used by the ladder -- profiles.staircase takes only dG -- so the
    # T=0 limit is reported as infinite instead of crashing the plotter.
    k_h = (float(np.exp(np.clip(-dG_H / kT, -700.0, 700.0))) if kT > 0
           else float("inf"))
    return dG, k_h


def _coadsorption_correction(E_ads: dict, E_IS: dict, E_mace: dict) -> dict:
    """Co-adsorption interaction energy per hydrogenation step, eV.

    The NEB's IS for steps 3-5 is the *co-adsorbed* parent+H, so its raw energy
    includes the adsorbate-adsorbate interaction (measured here at +0.4 to +1.1
    eV of repulsion).  The microkinetics' ``dG`` is instead built from ideal,
    non-interacting ``E_ads`` (the CHE / entropy-loss approximation), so a barrier
    measured against the co-adsorbed IS is systematically too small by exactly
    this interaction -- which is what produces the "impossible barrier"
    (``Ea_rev = Ea - dG < 0``) when the repulsion exceeds the real barrier.

    Returning ``{step: interaction}`` lets :func:`build_barriers` add it back,
    re-referencing each hydrogenation barrier to the *ideal* IS so ``Ea >= dG``
    holds.  The clean-slab energy is recovered from the N2* IS (a single
    adsorbate, so no co-adsorption), and gas references from the same ``E_mace``
    the thermo already uses.
    """
    if not E_mace or not E_IS or "N2_2N" not in E_IS:
        return {}
    ref = {sp: sum(c * float(E_mace[sym]) for sym, c in CHE_REFERENCES[sp])
           for sp in CHE_REFERENCES}
    e_n2 = E_ads.get("N2")
    if e_n2 is None or not np.isfinite(e_n2):
        return {}
    e_slab = float(E_IS["N2_2N"]) - ref["N2"] - float(e_n2)
    out = {}
    for tag, parent in (("N_NH", "N"), ("NH_NH2", "NH"), ("NH2_NH3", "NH2")):
        if tag not in E_IS or parent not in E_ads or "H" not in E_ads:
            continue
        e_is_ideal = (e_slab + ref[parent] + ref["H"]
                      + float(E_ads[parent]) + float(E_ads["H"]))
        out[tag] = float(E_IS[tag]) - e_is_ideal
    return out


def build_barriers(E_ads: dict, E_TS: dict, E_IS: dict, Ea: Optional[dict],
                   dG: dict, n2_barrier: Optional[float] = None,
                   desorption_barrier: Optional[float] = None,
                   coads: Optional[dict] = None,
                   coads_clamp: Optional[float] = None) -> Dict[int, float]:
    """Forward electronic barriers for the six steps, eV.

    Steps 2-5 come from the NEB screen (``Ea`` when complete, else
    ``E_TS - E_IS``/``E_ads``).  For the hydrogenation steps (3-5) ``coads``
    (from :func:`_coadsorption_correction`) re-references the barrier to the
    ideal non-interacting IS, which is the same reference ``dG`` uses -- without
    it ``Ea`` is measured against the co-adsorbed IS and can fall below ``dG``.

    ``coads_clamp`` (eV, default 1.0) bounds the correction.  The recovered
    interaction is only as good as the assumption that the NEB's co-adsorbed IS
    sits where the separate ``E_ads`` were measured; where it does not, the
    difference mixes a site mismatch into the "interaction" and can reach
    several eV.  Clamping keeps such a row's barrier physically plausible
    instead of letting a bookkeeping artifact dominate it; :func:`solve` records
    which steps were clamped.  Pass ``None`` to disable clamping.
    Steps 1 (N2 adsorption) and 6 (NH3 desorption) are not in the NEB dataset at
    all, so their barriers must be assumed.  Both are taken as
    ``max(0, dG)``: no barrier when that direction is downhill, and a barrier
    equal to the (uphill) free-energy change when it is not.  This is the
    thermodynamically consistent choice, and it is what keeps every forward rate
    constant at or below ``kT/h``.  Hard-coding ``Ea1 = 0`` instead would make the
    reverse barrier ``-dG1``, and whenever N2 adsorption is unfavourable
    (``dG1 > 0``, common here because the adsorption entropy loss is large), that
    puts ``kr1`` *above* ``kT/h`` -- an unphysical rate constant.  Both barriers
    remain overridable for the sensitivity analysis.
    """
    coads = coads or {}

    def _c(tag: str) -> float:
        v = float(coads.get(tag, 0.0))
        return v if coads_clamp is None else max(-coads_clamp,
                                                 min(coads_clamp, v))

    ea = {1: max(0.0, dG["1"]) if n2_barrier is None else float(n2_barrier)}
    if Ea is not None and all(_finite(Ea.get(k)) for k in STEP_KEYS):
        ea[2] = float(Ea["N2_2N"])
        ea[3] = float(Ea["N_NH"]) + _c("N_NH")
        ea[4] = float(Ea["NH_NH2"]) + _c("NH_NH2")
        ea[5] = float(Ea["NH2_NH3"]) + _c("NH2_NH3")
    else:
        ea[2] = float(E_TS["N2_2N"]) - float(E_ads["N2"])
        ea[3] = float(E_TS["N_NH"]) - float(E_IS["N_NH"]) + _c("N_NH")
        ea[4] = float(E_TS["NH_NH2"]) - float(E_IS["NH_NH2"]) + _c("NH_NH2")
        ea[5] = float(E_TS["NH2_NH3"]) - float(E_IS["NH2_NH3"]) + _c("NH2_NH3")
    ea[6] = max(0.0, dG["6"]) if desorption_barrier is None \
        else float(desorption_barrier)
    return ea


def rate_constants(ea: Dict[int, float], dG: dict, T: float,
                   prefactor_scale: Optional[Dict[int, float]] = None, gas_activities=None):
    """``kf``, ``kr`` (1/s) plus the reverse barriers.

    ``Ea_rev = Ea_fwd - dG`` with no clamping, so ``kf/kr == exp(-dG/kT)`` for
    every step.  A negative reverse barrier means the supplied forward barrier is
    below the step's own product state -- thermodynamically impossible, and
    reported rather than clamped.

    ``prefactor_scale`` multiplies *both* directions of a step by a factor
    ``a_i`` (default 1).  Because ``kf`` and ``kr`` are scaled together the
    equilibrium constant ``kf/kr`` is untouched, so the network stays
    thermodynamically consistent and only that step's intrinsic rate changes.
    This is how a measured sticking coefficient is imposed: published Ru work
    fits an effective prefactor of ``2.1e-5`` for N2 dissociation, five orders
    below the transition-state-theory value ``kT/h`` used here by default.
    """
    kT = KB * T
    pref = KB * T / PLANCK
    kf, kr, ea_rev = {}, {}, {}
    for i in range(1, 7):
        a = 1.0 if prefactor_scale is None else float(prefactor_scale.get(i, 1.0))
        ea_rev[i] = ea[i] - dG[str(i)]
        kf[i] = a * pref * np.exp(-ea[i] / kT)
        kr[i] = a * pref * np.exp(-ea_rev[i] / kT)
    if gas_activities is not None:
        kf[1] *= gas_activities[0]
        kr[6] *= gas_activities[1]
    return kf, kr, ea_rev


# ---------------------------------------------------------------------------
# residual
# ---------------------------------------------------------------------------

def _step_terms(th: np.ndarray, th_star: float, th_h: float,
                kf: Dict[int, float], kr: Dict[int, float]) -> List[List[float]]:
    """Signed terms of the five steady-state equations.

    Keeping the terms separate (instead of forming each net rate first) is what
    lets the residual be scaled by the largest term, so cancellation between
    huge forward and reverse rates stays visible.
    """
    n2, n, nh, nh2, nh3 = th
    s = th_star
    h = th_h
    # eq1: r1 = r2
    e1 = [kf[1] * s, -kr[1] * n2, -kf[2] * n2 * s, kr[2] * n * n]
    # eq2: 2 r2 = r3
    e2 = [2.0 * kf[2] * n2 * s, -2.0 * kr[2] * n * n, -kf[3] * n * h, kr[3] * nh * s]
    # eq3: r3 = r4
    e3 = [kf[3] * n * h, -kr[3] * nh * s, -kf[4] * nh * h, kr[4] * nh2 * s]
    # eq4: r4 = r5
    e4 = [kf[4] * nh * h, -kr[4] * nh2 * s, -kf[5] * nh2 * h, kr[5] * nh3 * s]
    # eq5: r5 = r6
    e5 = [kf[5] * nh2 * h, -kr[5] * nh3 * s, -kf[6] * nh3, kr[6] * s]
    return [e1, e2, e3, e4, e5]


def _net_rates(th: np.ndarray, th_star: float, th_h: float,
               kf: Dict[int, float], kr: Dict[int, float]):
    """Net rates r1..r6 from the term lists.

    ``terms[4]`` holds the *equation* ``r5 - r6``, so its last two entries are
    ``-r6``; r6 must be negated when it is read back out.
    """
    terms = _step_terms(th, th_star, th_h, kf, kr)
    r1 = terms[0][0] + terms[0][1]
    r2 = terms[1][0] / 2.0 + terms[1][1] / 2.0
    r3 = terms[2][0] + terms[2][1]
    r4 = terms[3][0] + terms[3][1]
    r5 = terms[4][0] + terms[4][1]
    r6 = -(terms[4][2] + terms[4][3])
    return np.array([r1, r2, r3, r4, r5, r6], float), terms


def _scaled_residual(y: np.ndarray, kf, kr, k_h: float):
    """Six scaled equations: five steady states + the site balance."""
    th = np.exp(y[:5])
    th_star = float(np.exp(y[5]))
    th_h = k_h * th_star
    _, terms = _net_rates(th, th_star, th_h, kf, kr)
    g = np.empty(6)
    for j in range(5):
        t = terms[j]
        scale = max(abs(v) for v in t)
        g[j] = sum(t) / scale if scale > 0.0 else 0.0
    # site balance, and theta_H must be expressible at all
    g[5] = (th_star + th_h + th.sum() - 1.0)
    return g


def _residual_at(y, kf, kr, k_h):
    return _scaled_residual(np.asarray(y, float), kf, kr, k_h)


# ---------------------------------------------------------------------------
# solution
# ---------------------------------------------------------------------------

@dataclass
class MicrokineticsResult:
    """One solved surface.  ``tof`` is NaN if nothing converged."""

    tof: float
    descriptor: float
    coverages: Dict[str, float] = field(default_factory=dict)
    dG: Dict[str, float] = field(default_factory=dict)
    barriers: Dict[str, float] = field(default_factory=dict)
    ea_reverse: Dict[str, float] = field(default_factory=dict)
    rate_limiting: Optional[str] = None
    drc: Dict[str, float] = field(default_factory=dict)
    net_rate: float = float("nan")
    # honesty fields
    converged: bool = False
    residual: float = float("nan")
    site_balance: float = float("nan")
    n_solutions: int = 0
    multistable: bool = False
    all_tofs: Tuple[float, ...] = ()
    inconsistent: Tuple[str, ...] = ()
    #: hydrogenation steps whose co-adsorption correction had to be clamped
    coads_clamped: Tuple[str, ...] = ()
    tof_cancellation: float = float("nan")
    flux_consistency: float = float("nan")
    flux_consistency_double: float = float("nan")
    precise: bool = False
    precision_dps: int = 0
    note: str = ""

    @property
    def trustworthy(self) -> bool:
        """Is the reported net rate a meaningful number?

        Either it was obtained/verified in extended precision (``precise``), or
        double precision already resolves the flux balance far better than the
        net rate itself (``flux_consistency < 1e-6``).  Anything else means the
        reported rate -- and possibly its sign -- is round-off, which is exactly
        the failure mode of the incumbent solver.
        """
        if not self.converged:
            return False
        if self.precise:
            return True
        return bool(np.isfinite(self.flux_consistency)
                    and self.flux_consistency < 1e-6)

    def as_legacy_dict(self) -> dict:
        """Shape-compatible with :func:`neb.microkinetics.compute_tof`."""
        return {
            "tof": self.tof,
            "net_rate": self.net_rate,
            "descriptor": self.descriptor,
            "coverages": self.coverages,
            "dG": self.dG,
            "barriers": self.barriers,
            "rate_limiting": self.rate_limiting,
            "drc": self.drc,
            "converged": self.converged,
            "residual": self.residual,
            "site_balance": self.site_balance,
            "n_solutions": self.n_solutions,
            "multistable": self.multistable,
            "all_tofs": self.all_tofs,
            "inconsistent": self.inconsistent,
            "coads_clamped": self.coads_clamped,
            "tof_cancellation": self.tof_cancellation,
            "flux_consistency": self.flux_consistency,
            "flux_consistency_double": self.flux_consistency_double,
            "precise": self.precise,
            "trustworthy": self.trustworthy,
        }


def _starts(u0: Optional[np.ndarray], n_start: int, seed: int,
            k_h: float) -> List[np.ndarray]:
    """Starting points in log-coverage space.

    Every start satisfies the site balance *by construction* --
    ``theta_* = (1 - S)/(1 + k_h)`` for the chosen ``S = sum(theta_i)`` -- because
    the site balance is one of the six equations here rather than a substitution.
    Starting from a point that already violates it wastes the solve, and the
    near-equilibrium roots at ``S ~ 1e-7`` (where the net rate is smallest and the
    incumbent solver is least reliable) are only reachable this way.
    """
    rng = np.random.default_rng(seed)
    out: List[np.ndarray] = []

    def pack(s_total: float, w: np.ndarray) -> np.ndarray:
        w = np.asarray(w, float)
        th = s_total * w / w.sum() if w.sum() > 0 else np.full(5, s_total / 5.0)
        th = np.maximum(th, 5e-324)
        s_star = max((1.0 - s_total) / (1.0 + k_h), 5e-324)
        return np.concatenate([np.log(th), [np.log(s_star)]])

    if u0 is not None and np.all(np.asarray(u0) > 0):
        u0 = np.asarray(u0, float)
        s_total = float(u0[:5].sum())
        if s_total < 1.0:
            out.append(np.log(u0))

    # one dominant adsorbate, or an even spread, at a range of total coverages
    for s_total in (0.99, 0.9, 0.5, 0.1, 1e-2, 1e-4, 1e-6, 1e-9, 1e-12):
        out.append(pack(s_total, np.ones(5)))
        for i in range(5):
            w = np.full(5, 1e-6)
            w[i] = 1.0
            out.append(pack(s_total, w))
    # log-uniform splits, still on the site balance
    for _ in range(n_start):
        out.append(pack(10.0 ** rng.uniform(-14.0, -0.01),
                        10.0 ** rng.uniform(-4.0, 0.0, 5)))
    return out


def _solve_root(fun, y0: np.ndarray, tol: float):
    """One local least-squares solve; returns (y, max|g|, converged)."""
    try:
        sol = least_squares(fun, np.clip(np.asarray(y0, float), Y_BOX[0]+1e-8, Y_BOX[1]-1e-8), method="trf", bounds=Y_BOX,
                            ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=20000)
    except Exception:                                  # pragma: no cover
        return None, np.inf, False
    g = fun(sol.x)
    r = float(np.max(np.abs(g)))
    return sol.x, r, bool(np.isfinite(r) and r < tol)


def solve(E_ads: dict, E_TS: dict, E_IS: dict, T: float, p_n2: float, p_h2: float,
          p_nh3: float, Ea: Optional[dict] = None, E_mace: Optional[dict] = None,
          *, n2_barrier: Optional[float] = None,
          prefactor_scale: Optional[Dict[int, float]] = None,
          desorption_barrier: Optional[float] = None, k_h_shift: float = 0.0,
          tol: float = DEFAULT_TOL, n_start: int = 24, seed: int = 0,
          u0: Optional[Sequence[float]] = None, drc: bool = True,
          high_precision: bool = True, dps: int = 50,
          vib_corrections: Optional[Dict[str, float]] = None,
          coads_clamp: Optional[float] = None
          ) -> MicrokineticsResult:
    """Solve the network for one surface and return the net NH3 TOF (1/s).

    ``vib_corrections`` is an optional ``{species: dG_vib_eV}`` from
    ``vib.vib_thermo.adsorption_correction``; it is folded into the adsorbate
    free energies by :func:`neb.thermo.species_gibbs`.

    Returns ``converged=False`` with ``tof = NaN`` rather than an iterate when no
    steady state can be found.  When several distinct steady states exist the
    active (highest net rate) one is reported and ``multistable`` is set.
    """
    if not E_mace:
        raise ValueError("solve requires E_mace (MACE gas-phase energies for "
                         "N2/H2/NH3) to stay self-consistent")
    desc = descriptor(E_ads)
    if any(not _finite(E_ads.get(a, np.nan)) for a in ADS_KEYS):
        return MicrokineticsResult(tof=np.nan, descriptor=desc,
                                   note="missing E_ads")
    for k in STEP_KEYS:
        if not _finite(E_TS.get(k, np.nan)) and not (Ea and _finite(Ea.get(k))):
            return MicrokineticsResult(tof=np.nan, descriptor=desc,
                                       note="missing NEB barrier")

    if not np.isfinite([T,p_n2,p_h2,p_nh3]).all() or T<=0 or p_n2<=0 or p_h2<=0 or p_nh3<0:
        raise ValueError("Require T, P_N2, P_H2 > 0 and P_NH3 >= 0")
    gas_activities=(float(p_n2),float(p_nh3))
    dG, k_h = build_thermo(E_ads, E_mace, T, 1.0, p_h2, 1.0,
                           vib=vib_corrections)
    if k_h_shift:
        k_h = float(np.exp(np.clip(np.log(max(k_h, 1e-300)) + k_h_shift,
                                   -700.0, 700.0)))
    coads = _coadsorption_correction(E_ads, E_IS, E_mace)
    coads_clamped = tuple(
        f"{tag} ({v:+.2f} eV)" for tag, v in sorted(coads.items())
        if coads_clamp is not None and abs(v) > coads_clamp)
    ea = build_barriers(E_ads, E_TS, E_IS, Ea, dG,
                        n2_barrier=n2_barrier,
                        desorption_barrier=desorption_barrier,
                        coads=coads, coads_clamp=coads_clamp)
    ea_rev={i:ea[i]-dG[str(i)] for i in ea}

    inconsistent = tuple(f"step {i} (Ea_rev = {ea_rev[i]:+.3f} eV)"
                         for i in range(1, 7) if ea_rev[i] < -1e-9)

    if inconsistent or any(v < -1e-9 or not np.isfinite(v) for v in ea.values()):
        return MicrokineticsResult(tof=np.nan,descriptor=desc,dG=dG,barriers={str(i):ea[i] for i in ea},ea_reverse={str(i):ea_rev[i] for i in ea_rev},inconsistent=inconsistent or ("negative/nonfinite forward barrier",),note="inconsistent transition-state references")
    kf, kr, ea_rev = rate_constants(ea, dG, T, prefactor_scale, gas_activities)
    fun = lambda y: _scaled_residual(y, kf, kr, k_h)     # noqa: E731
    starts = _starts(np.asarray(u0, float) if u0 is not None else None,
                     n_start, seed, k_h)

    roots: List[np.ndarray] = []
    best_res = np.inf
    for y0 in starts:
        y, r, ok = _solve_root(fun, y0, tol)
        if not ok:
            best_res = min(best_res, r)
            continue
        if not any(np.max(np.abs(y - z)) < 1e-6 for z in roots):
            roots.append(y)

    if not roots:
        return MicrokineticsResult(
            tof=float("nan"), descriptor=desc, dG=dG,
            barriers={str(i): ea[i] for i in ea},
            ea_reverse={str(i): ea_rev[i] for i in ea_rev},
            converged=False, residual=best_res,
            inconsistent=inconsistent, coads_clamped=coads_clamped,
            note=f"no steady state found (best scaled residual {best_res:.2e})")

    # collect the candidates
    cands = []
    for y in roots:
        th = np.exp(y[:5])
        th_star = float(np.exp(y[5]))
        th_h = k_h * th_star
        rates, terms = _net_rates(th, th_star, th_h, kf, kr)
        g = fun(y)
        r6 = float(rates[5])
        # how badly does r6 cancel?
        big = max(abs(terms[4][2]), abs(terms[4][3]))
        canc = big / abs(r6) if r6 != 0.0 else float("inf")
        cands.append({
            "y": y, "th": th, "th_star": th_star, "th_h": th_h,
            "r6": r6, "res": float(np.max(np.abs(g))),
            "site": float(abs(g[5])), "canc": canc,
        })
    cands.sort(key=lambda c: -c["r6"])
    best = cands[0]

    # The double-precision root only fixes the basin.  Where the net rate sits
    # below the round-off floor of the step terms it must be refined at higher
    # precision, otherwise |r6| and even its sign are noise.
    precise = False
    used_dps = 0
    # Extended precision is only needed when the double-precision answer cannot
    # resolve its own net rate.  Deciding this *first* matters: refinement is
    # ~1 s per call and the DRC below makes twelve more, so refining rows that
    # are already fine costs ~30 s each for nothing.
    if "flux_cons" not in best:
        rates_d, _ = _net_rates(best["th"], best["th_star"], best["th_h"], kf, kr)
        best["flux_cons"] = _flux_consistency(rates_d, best["r6"])
    need_hp = bool(high_precision and not (
        np.isfinite(best["flux_cons"]) and best["flux_cons"] < 1e-6))
    if need_hp:
        r6hp, yhp, ok, hpinfo = _hp_refine(best["y"], ea, dG, k_h, T, dps=dps,
                                   prefactor_scale=prefactor_scale, gas_activities=gas_activities)
        if ok:
            th_hp = np.exp(np.array(yhp[:5]))
            rates_hp, _ = _net_rates(th_hp, float(np.exp(yhp[5])),
                                     k_h * float(np.exp(yhp[5])), kf, kr)
            flux_cons = _flux_consistency(rates_hp, r6hp)
            best = {
                "y": np.array(yhp), "th": th_hp,
                "th_star": float(np.exp(yhp[5])),
                "th_h": k_h * float(np.exp(yhp[5])),
                "r6": float(r6hp), "res": float(np.max(np.abs(fun(np.array(yhp))))), "site": float(abs(fun(np.array(yhp))[5])),
                "canc": best["canc"],
            }
            best["flux_cons_double"] = flux_cons
            best["flux_cons"] = hpinfo["flux_consistency"]
            best["res"] = hpinfo["residual"]
            best["site"] = hpinfo["site_balance"]
            precise, used_dps = True, hpinfo["dps"]
    if "flux_cons" not in best:
        rates_d, _ = _net_rates(best["th"], best["th_star"], best["th_h"], kf, kr)
        best["flux_cons"] = _flux_consistency(rates_d, best["r6"])
    # Double precision is trustworthy only while the flux imbalance is small
    # *relative to the net rate*; otherwise the extended-precision pass is what
    # makes the number meaningful.
    if not precise:
        precise = bool(np.isfinite(best["flux_cons"]) and best["flux_cons"] < 1e-6)

    th = best["th"]
    cov = {sp: float(th[i]) for i, sp in enumerate(SPECIES)}
    cov["*"] = best["th_star"]
    cov["H"] = best["th_h"]

    # Degrees of rate control are difference quotients on the net rate, so on a
    # row whose rate is below its own round-off floor they are noise -- and
    # refining twelve perturbations that cannot be refined costs ~25 s for a
    # number nobody should use.  `trustworthy` says exactly whether the rate is
    # resolved; reuse it as the gate.
    trustworthy = bool(precise or (
        np.isfinite(best["flux_cons"]) and best["flux_cons"] < 1e-6))
    drc_vals = {}
    if drc and best["r6"] != 0.0 and trustworthy:
        drc_vals = _degree_of_rate_control(
            best, ea, dG, T, n2_barrier, desorption_barrier, k_h, tol, seed, u0,
            prefactor_scale, high_precision=need_hp, dps=dps, gas_activities=gas_activities)
    rls = max(drc_vals, key=drc_vals.get) if drc_vals else None

    cands[0]=best
    return MicrokineticsResult(
        tof=float(max(best["r6"], 0.0)),
        descriptor=desc, coverages=cov, dG=dG,
        barriers={str(i): ea[i] for i in ea},
        ea_reverse={str(i): ea_rev[i] for i in ea_rev},
        rate_limiting=rls, drc=drc_vals,
        net_rate=float(best["r6"]),
        converged=True, residual=best["res"], site_balance=best["site"],
        n_solutions=len(cands), multistable=len(cands) > 1,
        all_tofs=tuple(float(c["r6"]) for c in cands),
        inconsistent=inconsistent, coads_clamped=coads_clamped,
        tof_cancellation=float(best["canc"]),
        flux_consistency=float(best["flux_cons"]),
        flux_consistency_double=float(best.get("flux_cons_double",best["flux_cons"])),
        precise=precise, precision_dps=used_dps,
        note="" if len(cands) == 1 else f"{len(cands)} distinct steady states",
    )


def _flux_consistency(rates, r6) -> float:
    """Largest flux imbalance relative to the net rate.

    The steady state demands ``r1 = r2`` and ``2 r2 = r3 = ... = r6`` (step 2
    makes two N per N2, and every N ends in one NH3).  Scaling that imbalance by
    ``|r6|`` -- not by the step terms -- is what detects a net rate that has sunk
    below the round-off floor.
    """
    r1, r2, r3, r4, r5, r6b = (float(v) for v in rates)
    scale = max(abs(float(r6)), 1e-300)
    return float(max(abs(r1 - r2), abs(2.0 * r2 - r3), abs(r3 - r4),
                     abs(r4 - r5), abs(r5 - r6b)) / scale)


def _degree_of_rate_control(best, ea, dG, T, n2_barrier, desorption_barrier, k_h,
                            tol, seed, u0, prefactor_scale=None,
                            high_precision: bool = True,
                            dps: int = 50, gas_activities=None) -> Dict[str, float]:
    """``X_i = -(kT/r) dr/dEa_i`` by central differences on the barrier of step i.

    Perturbing a forward barrier while holding the step's ``dG`` fixed is exactly
    a transition-state-energy perturbation, so ``X_i`` is Campbell's degree of
    rate control.  A step with ``X ~ 1`` alone controls the rate.

    Each perturbed rate is re-solved *and* re-refined in extended precision.  It
    has to be: the perturbed net rate is as cancellation-prone as the
    unperturbed one, so a double-precision difference quotient on a
    precision-limited row produces derivatives of order 1e10 that look like
    physics and are not.
    """
    d = 1.0e-3                                        # eV
    kT = KB * T
    r0 = best["r6"]
    out: Dict[str, float] = {}
    for i in range(1, 7):
        vals = []
        for sign in (+1.0, -1.0):
            ea_p = dict(ea)
            ea_p[i] = ea[i] + sign * d
            kf, kr, _ = rate_constants(ea_p, dG, T, prefactor_scale, gas_activities)
            fun = lambda y: _scaled_residual(y, kf, kr, k_h)   # noqa: E731
            y, _, ok = _solve_root(fun, best["y"], tol)
            if not ok:
                vals = []
                break
            th = np.exp(y[:5])
            ts = float(np.exp(y[5]))
            r6 = float(_net_rates(th, ts, k_h * ts, kf, kr)[0][5])
            if high_precision:
                r6hp, _, okhp, _hpinfo = _hp_refine(y, ea_p, dG, k_h, T, dps=dps,
                                           prefactor_scale=prefactor_scale, gas_activities=gas_activities)
                if okhp:
                    r6 = r6hp
                else:
                    vals=[]
                    break
            else:
                rates,_=_net_rates(th,ts,k_h*ts,kf,kr)
                if _flux_consistency(rates,r6)>=1e-6:
                    vals=[]
                    break
            vals.append(r6)
        if len(vals) != 2:
            continue
        drde = (vals[0] - vals[1]) / (2.0 * d)
        out[STEP_LABELS[i]] = float(-kT * drde / r0)
    return out


def sensitivity(E_ads: dict, E_TS: dict, E_IS: dict, T: float, p_n2: float,
                p_h2: float, p_nh3: float, Ea: Optional[dict] = None,
                E_mace: Optional[dict] = None, **kw) -> Dict[str, float]:
    """How much does the TOF depend on the assumptions the NEB data cannot pin?

    Returns ``{variation: tof}`` for the defaults and for perturbed variants:

    ``H2 quasi-equilibrium``  ``k_h`` shifted by 1e+-3 (the H2 binding energy the
    dataset never measured);  ``N2 adsorption``  step-1 barrier forced to 0 and
    0.25 eV;  ``NH3 desorption``  step-6 barrier forced to 0 and dG6 + 0.5 eV.

    A TOF that barely moves is trustworthy despite the assumptions; one that
    swings by orders of magnitude is not, and that is worth knowing before the
    volcano is believed.
    """
    base = solve(E_ads, E_TS, E_IS, T, p_n2, p_h2, p_nh3, Ea=Ea, E_mace=E_mace,
                 **_drop(kw, "drc"))
    out = {"default": base.tof}
    variants = [
        ("H2 qe: k_h x1e-3", dict(k_h_shift=-np.log(1e3))),
        ("H2 qe: k_h x1e+3", dict(k_h_shift=+np.log(1e3))),
        ("N2 ads barrier 0 eV", dict(n2_barrier=0.0)),
        ("N2 ads barrier 0.25 eV", dict(n2_barrier=0.25)),
        ("NH3 des barrier 0 eV", dict(desorption_barrier=0.0)),
    ]
    dg6 = build_thermo(E_ads, E_mace, T, p_n2, p_h2, p_nh3)[0]["6"]
    variants.append(("NH3 des barrier dG6+0.5 eV",
                     dict(desorption_barrier=max(0.0, dg6) + 0.5)))
    for name, kw2 in variants:
        merged = {**_drop(kw, "drc"), **kw2, "drc": False}
        try:
            out[name] = solve(E_ads, E_TS, E_IS, T, p_n2, p_h2, p_nh3, Ea=Ea,
                              E_mace=E_mace, **merged).tof
        except Exception:                              # pragma: no cover
            out[name] = float("nan")
    return out


def _drop(d: dict, *keys) -> dict:
    return {k: v for k, v in (d or {}).items() if k not in keys}


# ---------------------------------------------------------------------------
# high-precision refinement
# ---------------------------------------------------------------------------

def _hp_refine(y0, ea, dG, k_h, T, dps: int = 60, iters: int = 300,
               prefactor_scale: Optional[Dict[int, float]] = None, gas_activities=None):
    """Re-solve from ``y0`` in extended precision; returns (r6, y, converged).

    Double precision is not sufficient for this network.  The net rate is the
    common flux through six steps, while each step's forward and reverse terms
    can exceed it by 15+ orders of magnitude (``tof_cancellation``).  Once that
    ratio passes ~1e16 the residual test ``|eq|/|terms| < eps`` is satisfied by
    *any* point on the noise floor, and the reported net rate is round-off of the
    wrong sign -- which is exactly what the incumbent solver does.  Refining in
    extended precision costs ~0.1 s per row and removes the problem.

    A few ``(dps, iters)`` rungs are tried because the Newton step is damped and
    some rows need more headroom than others.  ``converged=False`` means mpmath
    is unavailable, so the caller falls back to the double-precision answer and
    flags it via ``flux_consistency``.
    """
    try:
        import mpmath as mp
    except Exception:                                  # pragma: no cover
        return None, None, False, {}

    # Two rungs, but the retry must not be much dearer than the first: a row
    # that cannot be refined at all was paying (dps+20, iters+200) -- ~2.6 s per
    # call, thirteen calls per row.
    for rung_dps, rung_iters in ((dps, iters), (dps + 10, iters)):
        out = _hp_refine_once(mp, y0, ea, dG, k_h, T, rung_dps, rung_iters,
                              prefactor_scale, gas_activities)
        if out[2]:
            return out
    return None, None, False, {}


def _hp_refine_once(mp, y0, ea, dG, k_h, T, dps: int, iters: int,
                    prefactor_scale: Optional[Dict[int, float]] = None, gas_activities=None):
    with mp.workdps(dps):
        kb = mp.mpf("8.617333262e-5")
        planck = mp.mpf("4.135667696e-15")
        kT = kb * mp.mpf(T)
        pref = kb * mp.mpf(T) / planck
        dGm = {k: mp.mpf(repr(float(v))) for k, v in dG.items()}
        eam = {i: mp.mpf(repr(float(v))) for i, v in ea.items()}
        kfm, krm = {}, {}
        for i in range(1, 7):
            a = mp.mpf(1) if prefactor_scale is None \
                else mp.mpf(repr(float(prefactor_scale.get(i, 1.0))))
            kfm[i] = a * pref * mp.exp(-eam[i] / kT)
            krm[i] = a * pref * mp.exp(-(eam[i] - dGm[str(i)]) / kT)
        if gas_activities is not None:
            kfm[1] *= mp.mpf(repr(float(gas_activities[0])))
            krm[6] *= mp.mpf(repr(float(gas_activities[1])))
        khm = mp.mpf(repr(float(k_h)))
        kw = dict(kfm=kfm, krm=krm, khm=khm)

        def scal(p):
            """Term-scaled residual + the absolute net rate (conditioned like the
            double-precision residual, so the two agree on what a root is)."""
            th = [mp.exp(v) for v in p[:5]]
            ss = mp.exp(p[5])
            hh = khm * ss
            n2, n, nh, nh2, nh3 = th
            t1 = [kfm[1] * ss, -krm[1] * n2, -kfm[2] * n2 * ss, krm[2] * n * n]
            t2 = [2 * kfm[2] * n2 * ss, -2 * krm[2] * n * n,
                  -kfm[3] * n * hh, krm[3] * nh * ss]
            t3 = [kfm[3] * n * hh, -krm[3] * nh * ss,
                  -kfm[4] * nh * hh, krm[4] * nh2 * ss]
            t4 = [kfm[4] * nh * hh, -krm[4] * nh2 * ss,
                  -kfm[5] * nh2 * hh, krm[5] * nh3 * ss]
            t5 = [kfm[5] * nh2 * hh, -krm[5] * nh3 * ss, -kfm[6] * nh3, krm[6] * ss]
            g = []
            for t in (t1, t2, t3, t4, t5):
                sc = max(abs(v) for v in t)
                g.append(sum(t) / sc if sc > 0 else mp.mpf(0))
            g.append(ss + hh + n2 + n + nh + nh2 + nh3 - 1)
            r6 = -(t5[2] + t5[3])
            return g, r6

        y = [mp.mpf(repr(float(v))) for v in y0]
        tol = mp.mpf(10) ** (-min(40, dps - 15))
        converged = False
        for _ in range(iters):
            g, _ = scal(y)
            gn = max(abs(v) for v in g)
            if not mp.isfinite(gn):
                return None, None, False
            if gn < tol:
                converged = True
                break
            h = mp.mpf(10) ** (-(dps // 2))
            J = mp.matrix(6, 6)
            for j in range(6):
                yp = list(y)
                yp[j] += h
                ym = list(y)
                ym[j] -= h
                gp, _ = scal(yp)
                gm, _ = scal(ym)
                for i in range(6):
                    J[i, j] = (gp[i] - gm[i]) / (2 * h)
            try:
                dy = mp.lu_solve(J, mp.matrix(g))
            except Exception:
                return None, None, False
            step = mp.mpf(1)
            for _ in range(60):
                trial = [y[i] - step * dy[i] for i in range(6)]
                if all(Y_BOX[0] < v < Y_BOX[1] for v in trial):
                    try:
                        gt, _ = scal(trial)
                        if mp.isfinite(max(abs(v) for v in gt)):
                            break
                    except Exception:
                        pass
                step /= 2
            y = [y[i] - step * dy[i] for i in range(6)]
        if not converged:
            return None, None, False
        _, r6 = scal(y)
        n2,n,nh,nh2,nh3,ss=[mp.exp(v) for v in y]
        hh=khm*ss
        rates=[kfm[1]*ss-krm[1]*n2,kfm[2]*n2*ss-krm[2]*n*n,kfm[3]*n*hh-krm[3]*nh*ss,kfm[4]*nh*hh-krm[4]*nh2*ss,kfm[5]*nh2*hh-krm[5]*nh3*ss,r6]
        flux=max(abs(rates[0]-rates[1]),abs(2*rates[1]-rates[2]),abs(rates[2]-rates[3]),abs(rates[3]-rates[4]),abs(rates[4]-rates[5]))
        if flux > mp.mpf('1e-8')*max(abs(r6),mp.mpf('1e-300')):
            return None,None,False
        return (float(r6), [float(v) for v in y], True, dict(flux_consistency=float(flux/max(abs(r6),mp.mpf("1e-300"))),residual=float(gn),site_balance=float(abs(scal(y)[0][5])),dps=dps))
