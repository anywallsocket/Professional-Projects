"""Electronic gas references plus Shomate gas entropy and pressure activity.

Default adsorbate energies are electronic. Canonical NEB analysis accepts a
separate explicit absolute correction for every gas (ZPE + thermal enthalpy),
adsorbate, and TS via volcano.solve_row(thermal_corrections=...). Gas entropy
is already included here and must not be added a second time. The retained
species_gibbs(vib=...) argument adds absolute adsorbate corrections only.
The supplied single Shomate coefficient sets are intended for the common
500-1000 K operating range; outside that range use appropriate piecewise data.
"""

from __future__ import annotations

import numpy as np

KB_EV = 8.617333262e-5          # eV / K
EV_PER_KJ = 0.010364269         # 1 eV == 96.485 kJ/mol
P0_ATM = 1.0

# NIST JANAF Shomate coefficients (gas, 100-6000 K) -- used ONLY for the gas
# entropy S(T) = A ln t + B t + C t^2/2 + D t^3/3 - E/(2 t^2) + G  [J/mol/K].
# The enthalpy / formation coefficients (F, H) are deliberately NOT used: the
# electronic reference comes from MACE gas energies, not experiment.
SHOMATE = {
    "N2":  (26.09200, 8.218801, -1.976141, 0.159274, 0.044434,
            -7.989230, 221.8870, 0.000000),
    "H2":  (33.066178, -11.363417, 11.432816, -2.772874, -0.158558,
            -9.980797, 172.707974, 0.000000),
    "NH3": (19.99563, 49.77119, -15.37599, 1.921168, 0.189174,
            -53.30667, 203.8591, -45.89806),
}

# CHE reference coefficients: species -> list of (gas symbol, coefficient).
CHE_REFERENCES = {
    "H":   [("H2", 0.5)],
    "N":   [("N2", 0.5)],
    "N2":  [("N2", 1.0)],
    "NH":  [("N2", 0.5), ("H2", 0.5)],
    "NH2": [("N2", 0.5), ("H2", 1.0)],
    "NH3": [("NH3", 1.0)],
}


def gas_entropy(T: float, species: str) -> float:
    """Shomate gas entropy in eV/K (converted from J/mol/K).

    ``T = 0`` returns zero rather than raising: the Shomate polynomial has a
    ``ln(T/1000)`` term that is undefined there, but it is only ever used as
    ``T * S(T)``, so the correct limit is 0.  That makes the electronic
    (no-thermal-correction) limit of the whole thermodynamics reachable by
    evaluating it at T = 0, instead of needing a second code path that could
    drift away from this one.
    """
    if T <= 0.0:
        return 0.0
    A, B, C, D, E, _F, G, _H = SHOMATE[species]
    t = T / 1000.0
    S_jk = A * np.log(t) + B * t + C * t * t / 2.0 + D * t ** 3 / 3.0 \
        - E / (2.0 * t * t) + G
    return S_jk * 1e-3 * EV_PER_KJ


def gas_chemical_potentials(E_mace: dict, T: float, p_n2: float, p_h2: float,
                            p_nh3: float) -> dict:
    """{symbol: mu} for N2/H2/NH3: MACE electronic energy + entropy + pressure."""
    if not np.isfinite(T) or T<0: raise ValueError("invalid temperature")
    mu = {}
    for sp, P in [("N2", p_n2), ("H2", p_h2), ("NH3", p_nh3)]:
        mu[sp] = float(E_mace[sp]) - T * gas_entropy(T, sp)
        if not np.isfinite(P) or P<0: raise ValueError("pressure must be nonnegative and finite")
        if T>0:
            mu[sp] += KB_EV*T*np.log(P/P0_ATM) if P>0 else -np.inf
    return mu


def species_gibbs(E_ads: dict, E_mace: dict, vib: dict = None) -> dict:
    """Electronic adsorbate energy relative to clean slab, plus optional
    absolute adsorbate free-energy correction (not an adsorption difference).
    """
    vib = vib or {}
    out = {}
    for sp, refs in CHE_REFERENCES.items():
        e = E_ads.get(sp, np.nan)
        if e is None or not np.isfinite(e):
            out[sp] = np.nan
            continue
        g = float(e)
        for sym, c in refs:
            g += c * float(E_mace[sym])
        dg = vib.get(sp)
        if dg is not None and np.isfinite(dg):
            g += float(dg)
        out[sp] = g
    return out
