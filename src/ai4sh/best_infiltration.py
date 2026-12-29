'''
BEST - Beerkan Estimation of Soil Transfer parameters, variants BEST-steady and BEST-slope.

Pure calculation (numpy/scipy, no database). From one Beerkan single ring infiltration test and the particle size
distribution (PSD) of the same sample it estimates the van Genuchten (Burdine) water retention curve
theta(h) = theta_s * [1 + (h/hg)^n]^-m, m = 1 - 2/n, and the Brooks-Corey conductivity K(theta) = Ks*(theta/theta_s)^eta.

References
- Lassabatere L, Angulo-Jaramillo R, Soria Ugalde JM, Cuenca R, Braud I, Haverkamp R (2006). Beerkan estimation of
  soil transfer parameters through infiltration experiments - BEST. Soil Sci. Soc. Am. J. 70: 521-532.
- Bagarello V, Di Prima S, Iovino M (2014). Comparing alternative algorithms to analyze the Beerkan infiltration
  experiment. Soil Sci. Soc. Am. J. 78: 724-736 (BEST-steady).
  BEST-slope: Lassabatere et al. (2006) as above.
- Haverkamp R, Ross PJ, Smettem KRJ, Parlange JY (1994). Three-dimensional analysis of infiltration from the disc
  infiltrometer. Water Resour. Res. 30: 2931-2935.
- van Genuchten MTh (1980). A closed-form equation for predicting the hydraulic conductivity of unsaturated
  soils. Soil Sci. Soc. Am. J. 44: 892-898.

Infiltration suction and depths come from Philip's two-term equation I = a*sqrt(t) + b*t (a, b >= 0) fitted to
all points through the origin: suction = a, gravity rate = b, depth at t = I(t).

Validated 2026-12-16 against the partner's BEST results for se-loennstorp 2024 (261026 delivery): with the defaults
(best-steady, last 4 points, five texture classes, theta_s = final soil moisture, 8 cm ring) every indicator agrees
within 2 %, most at 1.000.

Internal units: time s, length mm (I, hg, r), rates mm/s; Run_best converts to the units of the BEST indicators
(m*day^-1, m*day^-(1/2), m, cm, vol*vol^-1).

Created on 16 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import math

# Third-party imports
import numpy as np
from scipy.optimize import brentq, least_squares, nnls
from scipy.special import gammaln

# Default settings; the process may override any of them (written to the sidecar of every run)
SETTINGS_D = {'variant': 'best-steady',      # 'best-steady' | 'best-slope'
              'theta_s_source': 'final',    # 'final' (final soil moisture of the test) | 'porosity'
              'psd_classes': 'all',         # 'all' (five classes) | 'three' (clay, silt, sand)
              'min_pours': 5,               # fewer pours: no BEST fit (only porosity, theta_s, n, m, two-term fit) ...
              'short_min_pours': 3,         # ... unless >= short_min_pours and the linear fit on all pours has
              'short_steady_points': 3,     # short test: the steady line on its last k pours (at most all; >= 3).
                                            # 4 = all pours of a short test (with min_pours 5). Fewer (3): a test
                                            # passing only on the shorter tail is flagged as such (uncertain)
              'short_max_nrmse': 0.06,      # nRMSE <= short_max_nrmse: BEST on all pours, results flagged uncertain
                                            # (0 = off). nRMSE = RMSE / depth of one pour. Loennstorp 2026-12-16:
                                            # full tests 0.007-0.029; 0.06 passes 5-a (0.052), 79-d, 80-d, not
                                            # 9-sand (0.143, rate still halving per pour)
              'particle_density': 2.65,     # g*cm^-3, for porosity = 1 - bulk density / particle density
              'beta': 0.6,                  # integral shape parameter (Haverkamp et al. 1994)
              'gamma': 0.75,                # proportionality constant for the lateral (3D) flow
              'tortuosity_p': 1,            # Burdine: eta = 2/(m*n) + 2 + p
              'field_capacity_head_cm': 330,
              'wilting_point_head_cm': 15000,
              'steady_points': 4,           # steady state: the last k points (fixed); 0 = automatic (below)
              'steady_min_points': 3,       # automatic: the last k >= min points ...
              'steady_r2': 0.98,            # ... with a linear fit r2 >= this, longest such tail wins
              'transient_min_points': 3,    # BEST-slope: fewest early points for the sorptivity fit
              'transient_tmax_check': True, # BEST-slope: keep only fits whose last point is <= t_max
              'depth_times_s': (100, 1000),
              'depth_beyond_test': 'uncertain',   # infiltration depth at a time after the end of the test (from
                                            # the two-term fit): 'extrapolate' (as the partner results), 'uncertain'
                                            # (the same value, stored ?value) or 'none' (left out)
              'min_pour_seconds': 5}        # pours of the steady line faster than this on average: rate-based
                                            # values uncertain (hand-timing error), 0 = off

# Indicators that depend on the BEST fit: flagged uncertain for a short test
UNCERTAIN_INDICATORS = ('final infiltration rate', 'sorptivity', 'saturated hydraulic conductivity',
                        'hg water pressure head scale parameter', 'field capacity', 'wilting point',
                        'plant available water')

# PSD class upper limits (mm) of the wetlab indicators, in order
PSD_CLASS_LIMITS = [('clay', 0.002), ('fine silt', 0.02), ('coarse silt', 0.06), ('fine sand', 0.2),
                    ('coarse sand', 2.0)]

# Three class version (as used by the partner): clay, silt, sand
PSD_THREE_LIMITS = [('clay', 0.002), ('silt', 0.06), ('sand', 2.0)]


def Cumulative_infiltration(pour_seconds, water_volume_ml, ring_diameter_cm):
    '''Cumulative time t (s) and infiltration I (mm) after each pour.

    Every pour is the same water volume; it adds V / (pi r^2) to I. pour_seconds are the times of the single pours
    (not cumulative).
    '''
    pour_s = np.asarray(pour_seconds, dtype=float)

    radius_mm = ring_diameter_cm * 10.0 / 2.0

    depth_mm = water_volume_ml * 1000.0 / (math.pi * radius_mm ** 2)

    t = np.cumsum(pour_s)

    infiltration = depth_mm * np.arange(1, len(pour_s) + 1)

    return t, infiltration, depth_mm


def Cumulative_psd(fractions_D, three=False):
    '''Diameters D (mm) and cumulative fractions F(D) (0-1) from the PSD class percentages.

    fractions_D: {class: percent}; with three=True silt and sand are used (summed from fine + coarse if needed).
    The percentages are normalised to 100.
    '''
    f_D = dict(fractions_D)

    if three:

        if 'silt' not in f_D and 'fine silt' in f_D and 'coarse silt' in f_D:
            f_D['silt'] = f_D['fine silt'] + f_D['coarse silt']

        if 'sand' not in f_D and 'fine sand' in f_D and 'coarse sand' in f_D:
            f_D['sand'] = f_D['fine sand'] + f_D['coarse sand']

        limits = PSD_THREE_LIMITS

    else:
        limits = PSD_CLASS_LIMITS

    missing = [c for c, _ in limits if f_D.get(c) is None]

    if missing:
        raise ValueError('PSD class(es) missing: %s' % missing)

    values = np.array([float(f_D[c]) for c, _ in limits])

    total = values.sum()

    if total <= 0:
        raise ValueError('PSD fractions sum to %s' % total)

    return np.array([d for _, d in limits]), np.cumsum(values) / total


def Psd_shape(diameters, cumulative):
    '''Fit F(D) = [1 + (Dg/D)^N]^-M, M = 1 - 2/N, to the cumulative PSD. Returns (N, M, Dg, r2).'''

    def _Residuals(x):
        N = 2.0 + math.exp(x[0])
        M = 1.0 - 2.0 / N
        Dg = math.exp(x[1])
        return (1.0 + (Dg / diameters) ** N) ** (-M) - cumulative

    best = None

    for n0 in (2.2, 3.0, 5.0):

        for dg0 in (np.median(diameters), 0.01, 0.1):

            fit = least_squares(_Residuals, [math.log(n0 - 2.0), math.log(dg0)], method='lm')

            if best is None or fit.cost < best.cost:
                best = fit

    N = 2.0 + math.exp(best.x[0])

    M = 1.0 - 2.0 / N

    Dg = math.exp(best.x[1])

    ss_res = float(np.sum(best.fun ** 2))

    ss_tot = float(np.sum((cumulative - cumulative.mean()) ** 2))

    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')

    return N, M, Dg, r2


def Retention_shape(N, M, porosity, tortuosity_p=1):
    '''Shape parameters n, m, eta of the retention and conductivity curves from the PSD shape (Lassabatere 2006).

    pM = M*N/(1+M); fractal dimension s from (1-eps)^s + eps^(2s) = 1; kappa = (2s-1)/(2s(1-s)); pm = pM/(1+kappa).
    With m = 1 - 2/n and pm = m*n/(1+m): n = 1 + pm + sqrt(1 + pm^2).
    eta = 2/(m*n) + 2 + p.
    '''
    eps = porosity

    pM = M * N / (1.0 + M)

    s = brentq(lambda x: (1.0 - eps) ** x + eps ** (2.0 * x) - 1.0, 0.5 + 1e-9, 1.0 - 1e-9)

    kappa = (2.0 * s - 1.0) / (2.0 * s * (1.0 - s))

    pm = pM * (1.0 + kappa) ** -1.0

    n = 1.0 + pm + math.sqrt(1.0 + pm ** 2)

    m = 1.0 - 2.0 / n

    eta = 2.0 / (m * n) + 2.0 + tortuosity_p

    return n, m, eta, s


def Cp(n, m, eta):
    '''Constant c_p of the sorptivity relation (Haverkamp et al. 1994; Burdine/Brooks-Corey).'''

    def _G(a, b):
        return math.exp(gammaln(a) - gammaln(b))

    return math.exp(gammaln(1.0 + 1.0 / n)) * (_G(m * eta - 1.0 / n, m * eta) + _G(m * eta + m - 1.0 / n, m * eta + m))


def Steady_state(t, infiltration, min_points=3, r2_min=0.98, fixed_points=0):
    '''Linear fit I = is*t + b to the steady state tail.

    fixed_points > 0: the last fixed_points points (None if the test has fewer). Otherwise automatic: the longest
    tail of >= min_points with r2 >= r2_min. Returns (is, b, k, r2) or None when no tail qualifies.
    '''
    best = None

    if fixed_points:

        if len(t) < fixed_points:
            return None

        k_range = [fixed_points]

        r2_min = -np.inf

    else:
        k_range = range(min_points, len(t) + 1)

    for k in k_range:

        tt, ii = t[-k:], infiltration[-k:]

        slope, intercept = np.polyfit(tt, ii, 1)

        pred = slope * tt + intercept

        ss_tot = float(np.sum((ii - ii.mean()) ** 2))

        r2 = 1.0 - float(np.sum((ii - pred) ** 2)) / ss_tot if ss_tot > 0 else 0.0

        if r2 >= r2_min:
            best = (float(slope), float(intercept), k, r2)

    return best


def Steady_nrmse(t, infiltration, k, pour_mm):
    '''Normalised RMSE of the linear fit on the last k points: RMSE (mm) / depth of one pour (mm). Dimensionless, so
    independent of ring diameter and water volume; 0 = perfectly linear (constant infiltration rate).'''

    tt, ii = t[-k:], infiltration[-k:]

    slope, intercept = np.polyfit(tt, ii, 1)

    return float(np.sqrt(np.mean((ii - (slope * tt + intercept)) ** 2)) / pour_mm)


def _No_steady_message(set_D):

    if set_D['steady_points']:
        return 'no steady state (fewer than %s pours)' % set_D['steady_points']

    return 'no steady state (fewer than %s points with r2 >= %s)' % (set_D['steady_min_points'], set_D['steady_r2'])


def Best_steady(t, infiltration, theta_0, theta_s, n, m, eta, ring_radius_mm, settings_D=None):
    '''BEST-steady (Bagarello et al. 2014): S, Ks and hg from the steady state slope and intercept.

    Steady state: I = is*t + b with is = A*S^2 + Ks and b = C*S^2/Ks, so S = sqrt(is/(A + C/b)), Ks = C*S^2/b.
    A = gamma/(r*(theta_s - theta_0)); C = ln(1/beta) / (2*(1-beta)*(1 - (theta_0/theta_s)^eta)).
    hg from S^2 = cp*theta_s*(1 - theta_0/theta_s)*(1 - (theta_0/theta_s)^eta)*Ks*hg.

    Returns a dict (S mm/s^0.5, Ks mm/s, hg mm, is mm/s, b mm, k, r2, flags).
    '''
    set_D = dict(SETTINGS_D, **(settings_D or {}))

    result_D = {'flags': []}

    if not theta_s > theta_0:

        result_D['flags'].append('theta_s <= theta_0')

        return result_D

    steady = Steady_state(t, infiltration, set_D['steady_min_points'], set_D['steady_r2'], set_D['steady_points'])

    if steady is None:

        result_D['flags'].append(_No_steady_message(set_D))

        return result_D

    i_s, b, k, r2 = steady

    result_D.update(is_=i_s, b=b, k=k, r2=r2)

    if b <= 0:

        result_D['flags'].append('intercept b <= 0: S and Ks can not be estimated')

        return result_D

    beta, gamma = set_D['beta'], set_D['gamma']

    ratio_eta = (theta_0 / theta_s) ** eta

    A = gamma / (ring_radius_mm * (theta_s - theta_0))

    C = math.log(1.0 / beta) / (2.0 * (1.0 - beta) * (1.0 - ratio_eta))

    S = math.sqrt(i_s / (A + C / b))

    Ks = C * S ** 2 / b

    cp = Cp(n, m, eta)

    hg = S ** 2 / (cp * theta_s * (1.0 - theta_0 / theta_s) * (1.0 - ratio_eta) * Ks)

    result_D.update(S=S, Ks=Ks, hg=hg, A=A, C=C, cp=cp)

    if Ks <= 0:
        result_D['flags'].append('Ks <= 0')

    return result_D


def Best_slope(t, infiltration, theta_0, theta_s, n, m, eta, ring_radius_mm, settings_D=None):
    '''BEST-slope (Lassabatere et al. 2006): S from the transient fit, Ks = is - A*S^2, hg as in BEST-steady.

    Transient: I(t) = S*sqrt(t) + (A*(1-B)*S^2 + B*is)*t over the first k points, with is the steady state slope.
    B = (2-beta)/3 * (1 - (theta_0/theta_s)^eta) + (theta_0/theta_s)^eta.
    Validity: t_k <= t_max = (S/Ks)^2 / (4*(1-B)^2) and Ks > 0. The largest valid k wins; with
    transient_tmax_check False the largest k with Ks > 0 wins (all points when possible).

    Returns a dict (S mm/s^0.5, Ks mm/s, hg mm, is mm/s, b mm, k steady points, k_transient, t_max s, flags).
    '''
    set_D = dict(SETTINGS_D, **(settings_D or {}))

    result_D = {'flags': []}

    if not theta_s > theta_0:

        result_D['flags'].append('theta_s <= theta_0')

        return result_D

    steady = Steady_state(t, infiltration, set_D['steady_min_points'], set_D['steady_r2'], set_D['steady_points'])

    if steady is None:

        result_D['flags'].append(_No_steady_message(set_D))

        return result_D

    i_s, b, k, r2 = steady

    result_D.update(is_=i_s, b=b, k=k, r2=r2)

    beta, gamma = set_D['beta'], set_D['gamma']

    ratio_eta = (theta_0 / theta_s) ** eta

    A = gamma / (ring_radius_mm * (theta_s - theta_0))

    B = (2.0 - beta) / 3.0 * (1.0 - ratio_eta) + ratio_eta

    cp = Cp(n, m, eta)

    chosen = None

    for kt in range(len(t), set_D['transient_min_points'] - 1, -1):

        tt, ii = t[:kt], infiltration[:kt]

        # Least squares for S: residual(S) = S*sqrt(t) + (A*(1-B)*S^2 + B*is)*t - I, start from I ~ S*sqrt(t)
        s0 = max(float(np.mean((ii - B * i_s * tt) / np.sqrt(tt))), 1e-6)

        fit = least_squares(lambda x: x[0] * np.sqrt(tt) + (A * (1.0 - B) * x[0] ** 2 + B * i_s) * tt - ii,
                            [s0], bounds=([1e-9], [np.inf]))

        S = float(fit.x[0])

        Ks = i_s - A * S ** 2

        if Ks <= 0:
            continue

        t_max = (S / Ks) ** 2 / (4.0 * (1.0 - B) ** 2)

        if set_D['transient_tmax_check'] and tt[-1] > t_max:
            continue

        chosen = (kt, S, Ks, t_max)

        break

    if chosen is None:

        result_D['flags'].append('no valid transient fit (Ks <= 0 or t > t_max for every k >= %s)' % (
            set_D['transient_min_points']))

        return result_D

    kt, S, Ks, t_max = chosen

    hg = S ** 2 / (cp * theta_s * (1.0 - theta_0 / theta_s) * (1.0 - ratio_eta) * Ks)

    result_D.update(S=S, Ks=Ks, hg=hg, A=A, B=B, cp=cp, k_transient=kt, t_max=t_max)

    return result_D


def Theta(h, theta_s, hg, n, m):
    '''van Genuchten water content at suction h (same length unit as hg, positive).'''

    return theta_s * (1.0 + (h / hg) ** n) ** (-m)


def Infiltration_depths(values_D, diag_D, a, b, test_seconds, set_D):
    '''Cumulative infiltration depth (cm) at the depth_times_s from the two-term fit I = a sqrt(t) + b t.

    A time after the end of the test is an extrapolation of the fit (hr-neretva 5-r: a 15 s test, depth at 1000 s
    x67 in time). depth_beyond_test: extrapolate = the value as is (the partner results); uncertain = the value,
    listed in diag_D['uncertain_values'] (exported as ?value); none = left out. Extrapolated times are listed in
    diag_D['depth_extrapolated_s'].'''

    mode = str(set_D.get('depth_beyond_test', 'uncertain')).lower()

    if mode not in ('extrapolate', 'uncertain', 'none'):
        raise ValueError('depth_beyond_test must be extrapolate, uncertain or none, got %s' % mode)

    extrapolated = []

    for t_query in set_D['depth_times_s']:

        indicator = 'infiltration depth %ss' % t_query

        if t_query > test_seconds:

            extrapolated.append(t_query)

            if mode == 'none':
                continue

            if mode == 'uncertain':
                diag_D.setdefault('uncertain_values', []).append(indicator)

        values_D[indicator] = (a * math.sqrt(t_query) + b * t_query) / 10.0   # mm -> cm

    if extrapolated:

        diag_D['depth_extrapolated_s'] = extrapolated

        diag_D['flags'].append('infiltration depth at %s s beyond the end of the test (%.0f s): %s' % (
            ', '.join(str(x) for x in extrapolated), test_seconds,
            {'extrapolate': 'extrapolated', 'uncertain': 'extrapolated, uncertain', 'none': 'left out'}[mode]))


def Run_no_texture(test_D, settings_D=None):
    '''The texture-independent values of a test without a particle size distribution (no BEST fit): porosity,
    saturated water content (final soil moisture, or porosity), infiltration suction and the infiltration depths
    from the two-term fit. Returns (values_D, diagnostics_D) as Run_best; status partial.'''

    set_D = dict(SETTINGS_D, **(settings_D or {}))

    diag_D = {'flags': ['no texture: texture-independent values only (no BEST fit)'], 'uncertain': False}

    t, infiltration, pour_mm = Cumulative_infiltration(test_D['pour_seconds'], test_D['water_volume_ml'],
                                                       test_D['ring_diameter_cm'])

    porosity = 1.0 - test_D['bulk_density'] / set_D['particle_density']

    theta_s_source = test_D.get('theta_s_source') or set_D['theta_s_source']

    theta_s = porosity if theta_s_source == 'porosity' else test_D['theta_final']

    diag_D.update(n_pours=len(t), test_seconds=float(t[-1]), pour_depth_mm=pour_mm, porosity=porosity,
                  theta_s=theta_s, theta_s_source=theta_s_source, theta_0=test_D['theta_0'],
                  variant=set_D['variant'])

    values_D = {'porosity': porosity, 'saturated water content': theta_s}

    a, b = Two_term(t, infiltration)

    diag_D.update(two_term_a_mm_s05=a, two_term_b_mm_s=b, gravity_rate_m_day=b * 86.4)

    values_D['infiltration suction'] = a * 1e-3 * math.sqrt(86400.0)        # mm/s^0.5 -> m/day^0.5

    Infiltration_depths(values_D, diag_D, a, b, float(t[-1]), set_D)

    return values_D, diag_D


def Two_term(t, infiltration):
    '''Philip two-term fit I = a*sqrt(t) + b*t through the origin, all points, a and b >= 0 (non-negative least
    squares). Returns (a mm/s^0.5, b mm/s).'''

    (a, b), _ = nnls(np.column_stack([np.sqrt(t), t]), np.asarray(infiltration, dtype=float))

    return float(a), float(b)


def Run_best(test_D, fractions_D, settings_D=None):
    '''Full BEST chain for one test (variant from settings: best-steady or best-slope).

    test_D: pour_seconds, water_volume_ml, ring_diameter_cm, theta_0, theta_final, bulk_density (dry, g*cm^-3),
            theta_s_source ('final' | 'porosity'; optional, else from settings).
    fractions_D: PSD class percentages (see PSD_CLASS_LIMITS); settings_D: overrides of SETTINGS_D (+ 'psd_classes').

    Returns (values_D, diagnostics_D): values_D in output units keyed by indicator name; the BEST indicators are
    missing when the fit fails (see the flags). diagnostics_D['uncertain'] True: the BEST indicators (UNCERTAIN_
    INDICATORS) come from a short test and are uncertain.
    '''
    set_D = dict(SETTINGS_D, **(settings_D or {}))

    diag_D = {'flags': []}

    t, infiltration, pour_mm = Cumulative_infiltration(test_D['pour_seconds'], test_D['water_volume_ml'],
                                                       test_D['ring_diameter_cm'])

    porosity = 1.0 - test_D['bulk_density'] / set_D['particle_density']

    theta_s_source = test_D.get('theta_s_source') or set_D['theta_s_source']

    theta_s = porosity if theta_s_source == 'porosity' else test_D['theta_final']

    diag_D.update(n_pours=len(t), test_seconds=float(t[-1]), pour_depth_mm=pour_mm, porosity=porosity,
                  theta_s=theta_s, theta_s_source=theta_s_source, theta_0=test_D['theta_0'],
                  variant=set_D['variant'])

    three = str(set_D.get('psd_classes', 'all')).lower() == 'three'

    D, F = Cumulative_psd(fractions_D, three=three)

    N, M, Dg, psd_r2 = Psd_shape(D, F)

    n, m, eta, s = Retention_shape(N, M, porosity, set_D['tortuosity_p'])

    diag_D.update(psd_N=N, psd_M=M, psd_Dg_mm=Dg, psd_r2=psd_r2, fractal_s=s, eta=eta)

    variant = str(set_D['variant']).lower()

    if variant not in ('best-steady', 'best-slope'):
        raise ValueError('unknown BEST variant: %s' % set_D['variant'])

    Best = Best_slope if variant == 'best-slope' else Best_steady

    k_steady = min(set_D['steady_points'] or len(t), len(t))

    nrmse = Steady_nrmse(t, infiltration, k_steady, pour_mm) if k_steady >= 3 else float('nan')

    diag_D.update(steady_nrmse=nrmse, uncertain=False)

    run_set_D = set_D

    if len(t) < set_D['min_pours']:

        # Short test: the steady line on its last k_short pours (default 3, which leaves out the first, transient
        # pour of a 4-pour test). All pours of the test are the reference: a test that passes only on a shorter tail
        # is flagged as such
        k_default = len(t)

        k_short = max(3, min(int(set_D.get('short_steady_points') or SETTINGS_D['short_steady_points']), len(t)))

        if len(t) >= 3:

            nrmse = Steady_nrmse(t, infiltration, k_short, pour_mm)

            diag_D.update(steady_nrmse=nrmse, short_steady_points=k_short)

        short_ok = (set_D['short_max_nrmse'] and len(t) >= max(set_D['short_min_pours'], 3)
                    and nrmse <= set_D['short_max_nrmse'])

        if short_ok:

            run_set_D = dict(set_D, steady_points=k_short)

            diag_D['uncertain'] = True

            if k_short == len(t):

                diag_D['flags'].append('short test (%s < %s pours), nRMSE %.3f <= %s: BEST on all pours, uncertain' % (
                    len(t), set_D['min_pours'], nrmse, set_D['short_max_nrmse']))

            else:

                nrmse_default = Steady_nrmse(t, infiltration, k_default, pour_mm)

                diag_D['steady_nrmse_default'] = nrmse_default

                passes = nrmse_default <= set_D['short_max_nrmse']

                diag_D['flags'].append(
                    'short test (%s < %s pours), steady state on the last %s pours, nRMSE %.3f <= %s%s: uncertain' % (
                        len(t), set_D['min_pours'], k_short, nrmse, set_D['short_max_nrmse'],
                        '' if passes else ' (fails on the last %s: nRMSE %.3f)' % (k_default, nrmse_default)))

            best_D = Best(t, infiltration, test_D['theta_0'], theta_s, n, m, eta,
                          test_D['ring_diameter_cm'] * 10.0 / 2.0, run_set_D)

        else:
            if len(t) < max(set_D['short_min_pours'], 3):

                reason = 'fewer than %s pours for the steady line' % max(set_D['short_min_pours'], 3)

            else:

                reason = 'nRMSE %.3f on the last %s, short limit %s' % (nrmse, k_short, set_D['short_max_nrmse'])

            best_D = {'flags': ['too few pours for BEST (%s < %s; %s)' % (len(t), set_D['min_pours'], reason)]}

    else:
        best_D = Best(t, infiltration, test_D['theta_0'], theta_s, n, m, eta,
                      test_D['ring_diameter_cm'] * 10.0 / 2.0, set_D)

    diag_D['flags'].extend(best_D.pop('flags'))

    if best_D.get('k') is not None and best_D['k'] >= len(t) and not diag_D['uncertain']:
        diag_D['flags'].append('steady state fitted on all %s pours (no transient part separated)' % len(t))

    diag_D.update({k: v for k, v in best_D.items()})

    values_D = {}

    # Values that do not need a successful BEST fit
    values_D['porosity'] = porosity

    values_D['saturated water content'] = theta_s

    values_D['n shape parameter of retention curve'] = n

    values_D['m shape parameter of retention curve'] = m

    a, b = Two_term(t, infiltration)

    diag_D.update(two_term_a_mm_s05=a, two_term_b_mm_s=b, gravity_rate_m_day=b * 86.4)

    values_D['infiltration suction'] = a * 1e-3 * math.sqrt(86400.0)        # mm/s^0.5 -> m/day^0.5

    Infiltration_depths(values_D, diag_D, a, b, float(t[-1]), set_D)

    i_s = best_D.get('is_')

    if i_s is not None:
        values_D['final infiltration rate'] = i_s * 86.4               # mm/s -> m/day

    if 'Ks' in best_D and best_D['Ks'] > 0:

        hg_mm = best_D['hg']

        values_D['sorptivity'] = best_D['S'] * 1e-3 * math.sqrt(86400.0)      # mm/s^0.5 -> m/day^0.5

        values_D['saturated hydraulic conductivity'] = best_D['Ks'] * 86.4    # mm/s -> m/day

        values_D['hg water pressure head scale parameter'] = hg_mm / 1000.0   # mm -> m

        fc = Theta(set_D['field_capacity_head_cm'] * 10.0, theta_s, hg_mm, n, m)

        wp = Theta(set_D['wilting_point_head_cm'] * 10.0, theta_s, hg_mm, n, m)

        values_D['field capacity'] = fc

        values_D['wilting point'] = wp

        values_D['plant available water'] = fc - wp

    # Very fast pours: a hand-timed pour of a few seconds has a large relative timing error (+-0.5-1 s on 3 s is
    # 15-30 % of the rate), so the rate-based values (UNCERTAIN_INDICATORS) are flagged uncertain when the pours of
    # the steady line take on average less than min_pour_seconds (0 = off). hr-neretva 5-r: pours of 2-4 s, final
    # infiltration rate 220 m/day
    min_pour_s = float(set_D.get('min_pour_seconds') or 0)

    k_used = int(best_D.get('k') or k_steady or len(t))

    pours = [float(x) for x in test_D['pour_seconds']][-max(1, min(k_used, len(test_D['pour_seconds']))):]

    mean_pour_s = float(np.mean(pours)) if pours else float('nan')

    diag_D['steady_mean_pour_seconds'] = mean_pour_s

    if min_pour_s > 0 and mean_pour_s < min_pour_s and any(k in values_D for k in UNCERTAIN_INDICATORS):

        diag_D['uncertain'] = True

        diag_D['flags'].append('fast pours: the last %d pours take %.1f s on average (< %g s), timing error large: '
                               'uncertain' % (len(pours), mean_pour_s, min_pour_s))

    return values_D, diag_D
