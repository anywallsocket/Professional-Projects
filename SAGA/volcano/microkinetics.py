"""Dissociative Haber-Bosch microkinetic model (mean-field, no scaling relations).

The network (per surface, all reversible; H2 -> 2H is quasi-equilibrated):

    1.  N2(g) + *  <-> N2*
    2.  N2* + *    <-> 2N*
    3.  N* + H*    <-> NH* + *
    4.  NH* + H*   <-> NH2* + *
    5.  NH2* + H*  <-> NH3* + *
    6.  NH3*       <-> NH3(g) + *
    7.  H2(g) + 2* <-> 2H*        (quasi-equilibrium)

Free energies come from :mod:`neb.thermo` (CHE + NIST Shomate).  Transition
states come from the NEB screen: the dissociation barrier is ``E_TS_N2 -
E_ads(N2)`` and each hydrogenation barrier is ``E_TS - E_IS``.  Adsorption
(step 1) is treated as non-activated; NH3 desorption (step 6) uses
``max(0, dG6)``.  Transition-state thermal corrections are neglected (the
electronic barrier is used directly), which is the standard first-principles
volcano approximation.

The steady-state coverage vector is solved numerically (5 unknowns; H* follows
the H2 quasi-equilibrium), and the net NH3 production rate is the TOF.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .thermo import gas_chemical_potentials, species_gibbs
from .microkinetics_direct import _coadsorption_correction

KB_EV = 8.617333262e-5
PLANCK = 4.135667696e-15        # eV s
KB = KB_EV

HYDROGENATION_KEYS = [("N", "NH"), ("NH", "NH2"), ("NH2", "NH3")]


def _finite(v) -> bool:
    """None-safe finiteness test (JSON round-trips NaN to None)."""
    return v is not None and np.isfinite(v)


def descriptor(E_ads: Dict[str, float]) -> float:
    """Volcano descriptor: the cheapest way to hold 2 N (molecular vs split)."""
    e_nn = E_ads.get("N2", np.nan)
    e_n = E_ads.get("N", np.nan)
    if not (_finite(e_nn) and _finite(e_n)):
        return float("nan")
    return float(min(e_nn, 2.0 * e_n))


def compute_tof(E_ads: Dict[str, float], E_TS: Dict[str, float],
                E_IS: Dict[str, float], T: float, p_n2: float, p_h2: float,
                p_nh3: float, Ea: Dict[str, float] = None,
                E_mace: Dict[str, float] = None,
                vib_corrections: Dict[str, float] = None) -> Dict[str, float]:
    """Solve the microkinetic model and return the net NH3 TOF (1/s) + diags.

    ``Ea`` (optional) holds the forward barriers computed at screen time; when
    present they are used directly (they are unaffected by the later SAGA join,
    which overwrites ``E_ads``).  Otherwise the barriers are derived from
    ``E_TS``/``E_IS``.

    ``E_mace`` is ``{N2, H2, NH3: E}`` -- the gas-phase total energies from the
    *same* MACE model, so the reaction free energy is MACE-consistent (never an
    experimental/DFT formation enthalpy).  Required for a physical TOF.
    """
    if not E_mace:
        raise ValueError("compute_tof requires E_mace (MACE gas-phase energies "
                         "for N2/H2/NH3) to stay self-consistent")
    ads = ["H", "N", "N2", "NH", "NH2", "NH3"]
    if any(not _finite(E_ads.get(a, np.nan)) for a in ads):
        return {"tof": np.nan, "descriptor": descriptor(E_ads)}
    for k in ["N2_2N", "N_NH", "NH_NH2", "NH2_NH3"]:
        if not _finite(E_TS.get(k, np.nan)) and not (Ea and _finite(Ea.get(k))):
            return {"tof": np.nan, "descriptor": descriptor(E_ads)}

    kT = KB * T
    mu = gas_chemical_potentials(E_mace, T, p_n2, p_h2, p_nh3)
    g = species_gibbs(E_ads, E_mace, vib=vib_corrections)  # relative to clean slab

    # step Gibbs energies (products - reactants; G(*) = 0)
    dG = {}
    dG["1"] = g["N2"] - mu["N2"]
    dG["2"] = 2.0 * g["N"] - g["N2"]
    dG["3"] = g["NH"] - g["N"] - g["H"]
    dG["4"] = g["NH2"] - g["NH"] - g["H"]
    dG["5"] = g["NH3"] - g["NH2"] - g["H"]
    dG["6"] = mu["NH3"] - g["NH3"]

    # forward electronic barriers.  The hydrogenation steps (3-5) are
    # re-referenced to the ideal non-interacting IS (the same reference dG
    # uses), so Ea >= dG; without it the NEB's co-adsorbed IS makes Ea too small.
    coads = _coadsorption_correction(E_ads, E_IS, E_mace)
    ea = {}
    ea["1"] = 0.0                                        # non-activated adsorption
    if Ea is not None and all(_finite(Ea.get(k)) for k in
                              ["N2_2N", "N_NH", "NH_NH2", "NH2_NH3"]):
        ea["2"] = Ea["N2_2N"]
        ea["3"] = Ea["N_NH"] + coads.get("N_NH", 0.0)
        ea["4"] = Ea["NH_NH2"] + coads.get("NH_NH2", 0.0)
        ea["5"] = Ea["NH2_NH3"] + coads.get("NH2_NH3", 0.0)
    else:
        ea["2"] = E_TS["N2_2N"] - E_ads["N2"]
        ea["3"] = E_TS["N_NH"] - E_IS["N_NH"] + coads.get("N_NH", 0.0)
        ea["4"] = E_TS["NH_NH2"] - E_IS["NH_NH2"] + coads.get("NH_NH2", 0.0)
        ea["5"] = E_TS["NH2_NH3"] - E_IS["NH2_NH3"] + coads.get("NH2_NH3", 0.0)
    ea["6"] = max(0.0, dG["6"])                          # desorption barrier

    # forward + reverse rate constants.  Barriers are clamped to >= 0 and the
    # reverse barrier is Ea_fwd - dG, so we never form K = exp(-dG/kT) (which
    # overflowed for strongly exothermic steps and underflowed for strongly
    # endothermic ones, producing the inf/NaN rates and zero-TOF cluster).
    prefactor = KB * T / PLANCK
    kf = {i: prefactor * np.exp(-max(ea[i], 0.0) / kT) for i in ea}
    kr = {i: prefactor * np.exp(-max(ea[i] - dG[i], 0.0) / kT) for i in ea}

    # H coverage follows the H2 quasi-equilibrium: theta_H / theta_* = exp(-dG_H)
    dG_H = g["H"] - 0.5 * mu["H2"]
    k_h = float(np.exp(-np.clip(dG_H / kT, -50.0, 50.0)))

    def _residuals(x):
        t_n2, t_n, t_nh, t_nh2, t_nh3 = x
        t_n2 = max(0.0, min(0.999, t_n2))
        t_n = max(0.0, min(0.999, t_n))
        t_nh = max(0.0, min(0.999, t_nh))
        t_nh2 = max(0.0, min(0.999, t_nh2))
        t_nh3 = max(0.0, min(0.999, t_nh3))
        s5 = t_n2 + t_n + t_nh + t_nh2 + t_nh3
        denom = 1.0 + k_h
        t_star = (1.0 - s5) / denom
        t_h = (1.0 - s5) * k_h / denom
        t_star = max(t_star, 1e-12)
        t_h = max(t_h, 0.0)

        r1 = kf["1"] * t_star - kr["1"] * t_n2
        r2 = kf["2"] * t_n2 * t_star - kr["2"] * t_n * t_n
        r3 = kf["3"] * t_n * t_h - kr["3"] * t_nh * t_star
        r4 = kf["4"] * t_nh * t_h - kr["4"] * t_nh2 * t_star
        r5 = kf["5"] * t_nh2 * t_h - kr["5"] * t_nh3 * t_star
        r6 = kf["6"] * t_nh3 - kr["6"] * t_star

        return [
            r1 - r2,
            2.0 * r2 - r3,
            r3 - r4,
            r4 - r5,
            r5 - r6,
        ]

    # solve the steady state
    from scipy.optimize import root
    x0 = np.array([1e-4, 1e-3, 1e-4, 1e-4, 1e-4])
    sol = root(_residuals, x0, method="hybr", options={"maxfev": 4000})
    if not sol.success:
        # retry from a slightly different guess before giving up
        sol = root(_residuals, np.array([0.01, 0.01, 0.01, 0.01, 0.01]),
                   method="hybr", options={"maxfev": 4000})

    t_n2, t_n, t_nh, t_nh2, t_nh3 = np.clip(sol.x, 0.0, 0.999)
    s5 = t_n2 + t_n + t_nh + t_nh2 + t_nh3
    denom = 1.0 + k_h
    t_star = max((1.0 - s5) / denom, 1e-12)
    t_h = max((1.0 - s5) * k_h / denom, 0.0)

    r6 = kf["6"] * t_nh3 - kr["6"] * t_star
    tof = float(max(r6, 0.0)) if np.isfinite(r6) else float("nan")

    return {
        "tof": tof,
        "descriptor": descriptor(E_ads),
        "coverages": {"*": float(t_star), "N2": float(t_n2), "N": float(t_n),
                      "H": float(t_h), "NH": float(t_nh), "NH2": float(t_nh2),
                      "NH3": float(t_nh3)},
        "dG": dG,
        "barriers": ea,
        "rate_limiting": _rate_limiting(kf, t_star, t_h, t_n2, t_n, t_nh,
                                        t_nh2, t_nh3),
    }


def _rate_limiting(kf, ts, th, t_n2, t_n, t_nh, t_nh2, t_nh3):
    """Identify the step with the smallest forward rate (degree of rate control
    proxy: smallest forward rate)."""
    rates = {
        "N2_ads": kf["1"] * ts,
        "N2_dis": kf["2"] * t_n2 * ts,
        "N_NH": kf["3"] * t_n * th,
        "NH_NH2": kf["4"] * t_nh * th,
        "NH2_NH3": kf["5"] * t_nh2 * th,
        "NH3_des": kf["6"] * t_nh3,
    }
    return min(rates, key=rates.get)


def partial_pressures(total_pressure: float, h2_n2_ratio: float,
                      nh3_fraction: float) -> Tuple[float, float, float]:
    """Split total pressure (atm) into P_N2, P_H2, P_NH3 (atm)."""
    p_nh3 = total_pressure * nh3_fraction
    rest = total_pressure * (1.0 - nh3_fraction)
    p_n2 = rest / (1.0 + h2_n2_ratio)
    p_h2 = rest * h2_n2_ratio / (1.0 + h2_n2_ratio)
    return p_n2, p_h2, p_nh3
