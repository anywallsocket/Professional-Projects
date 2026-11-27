"""Gas-phase references and the CHE bookkeeping behind E_ads.

Every gas reference is relaxed with the *same* model that produced the
adsorption energies (computational-hydrogen-electrode convention), so a
reaction energy is always internally consistent.  The counterparts that
built one serial calculator per call live in the parent REACT copy; here
every evaluation goes through the batched engine instead.
"""
from __future__ import annotations

from typing import Dict

from ase import Atoms
from ase.build import molecule


def reference_molecule(symbol: str) -> Atoms:
    """A gas-phase molecule in a large non-periodic box."""
    at = molecule(symbol)
    at.cell = [15.0, 15.0, 15.0]
    at.pbc = False
    at.center()
    return at


# CHE reference coefficients: species -> list of (gas symbol, coefficient).
# E_ads(species) is measured against this gas-phase combination.
CHE_REFERENCES: Dict[str, list] = {
    "H":   [("H2", 0.5)],
    "N":   [("N2", 0.5)],
    "N2":  [("N2", 1.0)],
    "NH":  [("N2", 0.5), ("H2", 0.5)],
    "NH2": [("N2", 0.5), ("H2", 1.0)],
    "NH3": [("NH3", 1.0)],
}


def reference_energy(species: str, gas: Dict[str, float]) -> float:
    """Gas-phase reference energy for one adsorbate (CHE convention)."""
    return float(sum(c * gas[s] for s, c in CHE_REFERENCES[species]))


CHE_REFERENCES.update({
    'CO2': [('CO2',1.)], 'COOH': [('CO2',1.),('H2',.5)],
    'CO': [('CO2',1.),('H2',1.),('H2O',-1.)],
    'OH': [('H2O',1.),('H2',-.5)], 'O': [('H2O',1.),('H2',-1.)],
    'H2O': [('H2O',1.)],
})

def required_species(reaction='nh3') -> list:
    """Every gas species the CHE references can need."""
    out = set()
    from .reactions import mechanism
    spec=mechanism(reaction)
    out.update(spec.net_gas)
    for ads in spec.adsorbates:
        lst=CHE_REFERENCES[ads]
        out.update(s for s, _ in lst)
    return sorted(out)
