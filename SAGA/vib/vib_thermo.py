"""Strict harmonic thermochemistry; inputs are signed mode energies in eV."""
import numpy as np
KB = 8.617333262145e-5
CM1_EV = 1.239841984332e-4

def physical_modes(energies, saddle=False, floor_cm1=0.):
    e = np.asarray(energies, dtype=float)
    if e.ndim != 1 or not np.all(np.isfinite(e)):
        raise ValueError('Invalid mode energies')
    if floor_cm1 < 0 or not np.isfinite(floor_cm1):
        raise ValueError('Invalid frequency floor')
    negative = e < 0
    if negative.sum() != int(saddle):
        raise ValueError(f'Expected {int(saddle)} imaginary modes, found {negative.sum()}')
    e = e[~negative]
    if np.any(e <= 0) and floor_cm1 == 0:
        raise ValueError('Zero modes require an explicit positive frequency floor')
    return np.maximum(e, floor_cm1 * CM1_EV)

def harmonic(energies, temperature):
    e = np.asarray(energies, dtype=float)
    if temperature <= 0 or not np.isfinite(temperature) or np.any(e <= 0) or not np.all(np.isfinite(e)):
        raise ValueError('Positive temperature and real positive modes required')
    x = e / (KB * temperature)
    # exp(-x) form is stable for both soft modes and large vibrational quanta.
    occupation = np.exp(-x) / (-np.expm1(-x))
    zpe = .5 * e.sum()
    u = (e * occupation).sum()
    f = zpe + KB * temperature * np.log(-np.expm1(-x)).sum()
    return dict(zpe_eV=float(zpe), thermal_energy_eV=float(u),
                entropy_eV_per_K=float((zpe + u - f) / temperature),
                free_energy_eV=float(f))

def gas_enthalpy(energies, temperature, nonlinear=False):
    """ZPE + vibrational excitation + ideal-gas translation/rotation/PV.

    No entropy: neb.thermo already supplies full Shomate gas entropy.
    """
    h = harmonic(energies, temperature)
    return h['zpe_eV'] + h['thermal_energy_eV'] + (4. if nonlinear else 3.5) * KB * temperature
