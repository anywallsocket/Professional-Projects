"""The three supported mechanisms. These are explicit neutral surface models."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Step:
    tag: str
    reactants: tuple
    products: tuple

@dataclass(frozen=True)
class Mechanism:
    name: str
    adsorbates: tuple
    steps: tuple
    net_gas: dict
    description: str

MECHANISMS = {
    'nh3': Mechanism('nh3', ('H','N','N2','NH','NH2','NH3'), (
        Step('N2_2N',('N2',),('N','N')),
        Step('N_NH',('N','H'),('NH',)),
        Step('NH_NH2',('NH','H'),('NH2',)),
        Step('NH2_NH3',('NH2','H'),('NH3',))),
        {'N2':-1,'H2':-3,'NH3':2}, 'Dissociative thermal ammonia synthesis'),
    'co2': Mechanism('co2', ('H','CO2','COOH','CO','OH','H2O'), (
        Step('CO2_COOH',('CO2','H'),('COOH',)),
        Step('COOH_CO_OH',('COOH',),('CO','OH')),
        Step('OH_H2O',('OH','H'),('H2O',))),
        {'CO2':-1,'H2':-1,'CO':1,'H2O':1},
        'Neutral CO2 hydrogenation to CO and water through COOH (thermal RWGS surrogate)'),
    'h2o': Mechanism('h2o', ('H','OH','O','H2O'), (
        Step('H2O_OH_H',('H2O',),('OH','H')),
        Step('OH_O_H',('OH',),('O','H')),
        Step('2H_H2',('H','H'),('H2(g)',)),
        Step('2O_O2',('O','O'),('O2(g)',))),
        {'H2O':-2,'H2':2,'O2':1},
        'Neutral thermal water decomposition; O recombination, no OOH/PCET/OER model'),
}

def family(name):
    name = str(name).removesuffix('_full')
    if name not in MECHANISMS: raise ValueError('Supported reaction families: nh3, co2, h2o')
    return name

def mechanism(name): return MECHANISMS[family(name)]

def assumptions(name):
    return [mechanism(name).description,
        'Neutral electronic potential-energy surfaces; no applied potential, pH or solvent',
        'Fixed alloy arrangement and slab constraints; no oxide phase search or site abundance weighting',
        'Isolated minima define ideal references; actual coadsorbed endpoint energies retained',
        'Converged bands require an interior maximum; unresolved/no-peak bands are not assigned barriers',
        'Model accuracy for each intermediate and transition state requires independent validation']
