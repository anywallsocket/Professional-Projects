from typing import Tuple
REACTIONS = {'nh3': {'adsorbates': ('H', 'N', 'N2', 'NH3'), 'objectives': {'H': (-0.6, -0.2), 'N': (-1.2, -0.4), 'N2': (-0.8, -0.2), 'NH3': (-0.6, -0.1)}, 'references': {'H': [('H2', 0.5)], 'N': [('N2', 0.5)], 'N2': [('N2', 1.0)], 'NH3': [('NH3', 1.0)]}, 'adsorbate_weights': {'H': 1.0, 'N': 1.0, 'N2': 1.0, 'NH3': 1.0}, 'notes': {'convention': 'Electronic energy relative to the specified gas reservoirs. Targets are screening assumptions, not demonstrated kinetic optima.'}}, 'co2': {'adsorbates': ('H', 'CO2', 'COOH', 'CO'), 'objectives': {'H': (-0.5, -0.2), 'CO2': (-0.5, -0.2), 'COOH': (-0.3, 0.1), 'CO': (-0.5, -0.1)}, 'references': {'H': [('H2', 0.5)], 'CO2': [('CO2', 1.0)], 'COOH': [('CO2', 1.0), ('H2', 0.5)], 'CO': [('CO2', 1.0), ('H2', 1.0), ('H2O', -1.0)]}, 'adsorbate_weights': {'H': 1.0, 'CO2': 1.0, 'COOH': 1.0, 'CO': 1.0}, 'notes': {'convention': 'Electronic energy relative to the specified gas reservoirs. Targets are screening assumptions, not demonstrated kinetic optima.'}}, 'h2o': {'adsorbates': ('H', 'OH', 'O', 'H2O'), 'objectives': {'H': (-0.25, 0.05), 'OH': (-0.6, 0.0), 'O': (1.0, 1.6), 'H2O': (-0.8, -0.3)}, 'references': {'H': [('H2', 0.5)], 'OH': [('H2O', 1.0), ('H2', -0.5)], 'O': [('H2O', 1.0), ('H2', -1.0)], 'H2O': [('H2O', 1.0)]}, 'adsorbate_weights': {'H': 1.0, 'OH': 1.0, 'O': 1.5, 'H2O': 1.0}, 'notes': {'convention': 'Electronic energy relative to the specified gas reservoirs. Targets are screening assumptions, not demonstrated kinetic optima.'}}}

def preset_names() -> Tuple[str, ...]:
    return tuple(REACTIONS)

def validate_preset(preset: dict) -> None:
    ads = tuple(preset['adsorbates'])
    for field in ('objectives', 'references', 'adsorbate_weights'):
        keys = set(preset[field])
        missing = [a for a in ads if a not in keys]
        extra = [k for k in keys if k not in ads]
        if missing or extra:
            raise ValueError(f'preset field {field!r} does not match adsorbates: missing={missing} extra={extra}')
    for ads_name, lst in preset['references'].items():
        for entry in lst:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2 or (not isinstance(entry[0], str)):
                raise ValueError(f'preset reference {ads_name!r} entry {entry!r} is not a (gas_species, coefficient) pair')

def validate_all_presets() -> None:
    for name, preset in REACTIONS.items():
        validate_preset(preset)
