from __future__ import annotations
from ase import Atoms
from ase.build import molecule
_EXPLICIT = {'COOH': Atoms(symbols='COOH', positions=[(0.0, 0.0, 0.0), (1.175, 0.0, 0.0), (-0.806, 1.07, 0.0), (-0.25, 1.94, 0.0)]), 'OOH': Atoms(symbols='OOH', positions=[(0.0, 0.0, 0.0), (1.33, 0.0, 0.0), (1.565, 0.941, 0.0)])}
_G2_ALIASES = {'CHO': 'HCO', 'CH2O': 'H2CO', 'CH2OH': 'H2COH', 'CH3O': 'CH3O'}

def build_adsorbate(name: str) -> Atoms:
    if name in _EXPLICIT:
        return _EXPLICIT[name].copy()
    g2 = _G2_ALIASES.get(name, name)
    return molecule(g2)

def radical_adsorbates() -> tuple:
    return tuple(_EXPLICIT) + tuple(_G2_ALIASES)
