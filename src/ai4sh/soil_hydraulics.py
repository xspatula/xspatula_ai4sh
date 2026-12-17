'''
Soil hydraulics - soil water capacity from BEST (Beerkan) results with Monte Carlo uncertainty, and the texture
conversion needed by the euptfv2 pedotransfer functions.

Pure calculation (numpy, no database). The process soil_water_capacity (src/ai4sh/calculate_soil_hydraulics.py) reads the raw
Beerkan tests and texture from the database and calls these functions; euptfv2 is applied in src/ai4sh/euptf.py.

Monte Carlo: every test is re-run N times through best_infiltration.Run_best with perturbed inputs (normal errors):
initial and final soil moisture, bulk density, texture class percentages (renormalised by Cumulative_psd) and the
pour times. A measured standard deviation in the test record (theta_0_sd, theta_final_sd, bulk_density_sd) replaces
the default sigma of that input; none is recorded yet (2026-12-17), the hook is for future data.

Retention curve (BEST, van Genuchten with Burdine m = 1 - 2/n and theta_r = 0):
theta(h) = theta_s * [1 + (h/hg)^n]^-m. Field capacity at 330 cm, wilting point at 15000 cm (settings of BEST).

Created on 17 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import math

# Third-party imports
import numpy as np

# Application package imports
from src.ai4sh import best_infiltration as best

# Default Monte Carlo settings; process parameters mc_* override them
MC_D = {'runs': 500,
        'seed': 42,
        'sigma_theta_0': 0.02,          # vol*vol^-1 (absolute)
        'sigma_theta_final': 0.02,      # vol*vol^-1 (absolute)
        'sigma_bulk_density': 0.05,     # g*cm^-3
        'sigma_texture': 2.0,           # percentage points per class (classes renormalised to 100)
        'sigma_pour_s': 2.0,            # s per pour (timing error of the stopwatch)
        'quantiles': (0.05, 0.5, 0.95)}

# Suction grid for the retention curves: log10 |h| (m) from -2 to 3, as in the slides
H_GRID_M = np.logspace(-2, 3, 101)

# Result keys (indicator names of Run_best, plus wilting point)
MC_KEYS = ('saturated water content', 'saturated hydraulic conductivity', 'hg water pressure head scale parameter',
           'n shape parameter of retention curve', 'field capacity', 'wilting point', 'plant available water')

# USDA sand/silt limit (mm), used by euptfv2 (USSAND > 0.05 mm, USSILT 0.002-0.05 mm, USCLAY < 0.002 mm)
USDA_SAND_LIMIT_MM = 0.05


def Quantile_label(q):
    '''0.05 -> p05, 0.5 -> p50, 0.95 -> p95.'''

    return 'p%02d' % int(round(q * 100))


def Usda_texture(fractions_D):
    '''USDA sand/silt/clay percentages (sand/silt limit 0.05 mm) from the PSD classes of the database.

    The cumulative fraction at 0.05 mm is interpolated linearly in log10(D) between the measured class limits around
    it (five classes: 0.02 and 0.06 mm; three classes: 0.002 and 0.06 mm). Returns {USSAND, USSILT, USCLAY} summing
    to 100, or None if the PSD classes are missing.
    '''
    three = not all(fractions_D.get(c) is not None for c, _ in best.PSD_CLASS_LIMITS)

    try:
        D, F = best.Cumulative_psd(fractions_D, three=three)

    except ValueError:
        return None

    f_005 = float(np.interp(math.log10(USDA_SAND_LIMIT_MM), np.log10(D), F))

    clay = float(F[0]) * 100.0

    return {'USSAND': 100.0 - f_005 * 100.0, 'USSILT': f_005 * 100.0 - clay, 'USCLAY': clay}


def Theta_curve(h_m, theta_s, hg_m, n, m):
    '''BEST van Genuchten water content at suctions h_m (m, positive).'''

    return theta_s * (1.0 + (np.asarray(h_m, dtype=float) / hg_m) ** n) ** (-m)


def Theta_vg(h_cm, theta_r, theta_s, alpha_per_cm, n):
    '''van Genuchten (Mualem, m = 1 - 1/n) water content at suctions h_cm (cm, positive), as predicted by euptfv2.'''

    m = 1.0 - 1.0 / n

    return theta_r + (theta_s - theta_r) * (1.0 + (alpha_per_cm * np.asarray(h_cm, dtype=float)) ** n) ** (-m)


def Best_values(values_D, settings_D):
    '''Run_best values plus wilting point (theta at the wilting point head); None where the fit failed.'''

    out_D = {k: values_D.get(k) for k in MC_KEYS}

    if out_D['field capacity'] is not None and out_D['plant available water'] is not None:
        out_D['wilting point'] = out_D['field capacity'] - out_D['plant available water']

    return out_D


def _Sigma(test_D, key, mc_D):
    '''Measured standard deviation of the test if recorded, else the default sigma.'''

    sd = test_D.get('%s_sd' % key)

    if sd is not None and isinstance(sd, (int, float)) and math.isfinite(sd) and sd >= 0:
        return float(sd), 'measured'

    return float(mc_D['sigma_%s' % key]), 'default'


def Perturb(test_D, fractions_D, mc_D, rng):
    '''One Monte Carlo draw of the test and texture inputs.'''

    t_D = dict(test_D)

    s0, _ = _Sigma(test_D, 'theta_0', mc_D)

    sf, _ = _Sigma(test_D, 'theta_final', mc_D)

    sb, _ = _Sigma(test_D, 'bulk_density', mc_D)

    bd = float(np.clip(test_D['bulk_density'] + rng.normal(0.0, sb), 0.3, 2.4))

    theta_final = float(np.clip(test_D['theta_final'] + rng.normal(0.0, sf), 0.02, 0.95))

    theta_0 = float(np.clip(test_D['theta_0'] + rng.normal(0.0, s0), 0.001, theta_final - 0.01))

    pours = np.asarray(test_D['pour_seconds'], dtype=float)

    pours = np.clip(pours + rng.normal(0.0, mc_D['sigma_pour_s'], size=len(pours)), 1.0, None)

    t_D.update(bulk_density=bd, theta_final=theta_final, theta_0=theta_0, pour_seconds=list(pours))

    f_D = {c: (max(0.1, float(v) + rng.normal(0.0, mc_D['sigma_texture'])) if v is not None else None)
           for c, v in fractions_D.items()}

    return t_D, f_D


def Monte_carlo_best(test_D, fractions_D, settings_D, mc_D=None):
    '''Monte Carlo of BEST for one test.

    Returns a dict:
      runs, n_ok (runs with a BEST fit), sigma (sigmas used and their source), quantiles {key: {pXX: value}},
      curve {pXX: theta array on H_GRID_M} (quantiles of theta(h) over the successful runs), samples {key: array}.
    '''
    mc_D = dict(MC_D, **(mc_D or {}))

    rng = np.random.default_rng(int(mc_D['seed']))

    samples_D = {k: [] for k in MC_KEYS}

    curves = []

    for _ in range(int(mc_D['runs'])):

        t_D, f_D = Perturb(test_D, fractions_D, mc_D, rng)

        try:
            values_D, _diag = best.Run_best(t_D, f_D, settings_D)

        except (ValueError, RuntimeError, ZeroDivisionError, FloatingPointError):
            continue

        v_D = Best_values(values_D, settings_D)

        if v_D['saturated hydraulic conductivity'] is None:
            continue

        for k in MC_KEYS:
            samples_D[k].append(v_D[k])

        curves.append(Theta_curve(H_GRID_M, v_D['saturated water content'],
                                  v_D['hg water pressure head scale parameter'],
                                  v_D['n shape parameter of retention curve'],
                                  values_D['m shape parameter of retention curve']))

    samples_D = {k: np.asarray(v, dtype=float) for k, v in samples_D.items()}

    n_ok = len(curves)

    quantiles = list(mc_D['quantiles'])

    q_D, curve_D = {}, {}

    if n_ok:

        for k, arr in samples_D.items():
            q_D[k] = {Quantile_label(q): float(np.quantile(arr, q)) for q in quantiles}

        curve_arr = np.vstack(curves)

        curve_D = {Quantile_label(q): np.quantile(curve_arr, q, axis=0) for q in quantiles}

    sigma_D = {}

    for key in ('theta_0', 'theta_final', 'bulk_density'):

        sigma_D[key] = dict(zip(('sigma', 'source'), _Sigma(test_D, key, mc_D)))

    sigma_D['texture'] = {'sigma': mc_D['sigma_texture'], 'source': 'default'}

    sigma_D['pour_s'] = {'sigma': mc_D['sigma_pour_s'], 'source': 'default'}

    return {'runs': int(mc_D['runs']), 'n_ok': n_ok, 'sigma': sigma_D, 'quantiles': q_D, 'curve': curve_D,
            'samples': samples_D}
