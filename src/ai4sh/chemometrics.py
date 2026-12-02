'''
Created on 24 April 2026

@author: thomasgumbricht
'''

import os
import json

import numpy as np
import pandas as pd
from scipy.stats import boxcox
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, normalize
from sklearn.decomposition import PCA
from src.ai4sh.project_paths import Default_fpn
from src.ai4sh.ml_setting import Load_settings

_DEFAULT_STANDARDISE_FPN = Default_fpn('transform', 'indicator_standardise_default.json')

_DEFAULT_TRANSFORMATION_FPN = Default_fpn('transform', 'indicator_transformation_default.json')


def _load_transform_config(param, default_fpn, verbose, family='transformation'):
    '''param: none | default | parameter set name (ml_setting) | path to a transformation / standardise JSON.

    None for none. Raises FileNotFoundError (missing file) or ValueError (unknown parameter set name): the caller
    reports the error and stops instead of silently using no transformation.'''
    return Load_settings(family, param, default_fpn, verbose=verbose)


def _snv(X):
    out = np.zeros_like(X, dtype=float)
    for i in range(X.shape[0]):
        out[i, :] = (X[i, :] - np.mean(X[i, :])) / np.std(X[i, :])
    return out


def _detrend(X, order=2):
    '''Subtract a polynomial (default 2nd order) fitted to each spectrum against band position (Barnes et al. 1989).'''
    X = np.asarray(X, dtype=float)
    x = np.linspace(-1.0, 1.0, X.shape[1])
    coefs = np.polyfit(x, X.T, order)
    return X - (np.vander(x, order + 1) @ coefs).T


# Scatter corrections (per spectrum) and their file abbreviations; sequences concatenate (snv+detrend → snvdt)
SCATTER_CORRECTIONS = ['l1', 'l2', 'max', 'snv', 'msc', 'detrend']
_SCATTER_ABBREV = {'detrend': 'dt'}


def Scatter_abbrev(scalers):
    '''File abbreviation of a scatter correction sequence: ["snv", "detrend"] → "snvdt".'''
    if isinstance(scalers, str):
        scalers = scalers.split('+')
    return ''.join(_SCATTER_ABBREV.get(sc, sc) for sc in scalers)


def Scatter_sequence_warnings(scalers):
    '''Messages for steps in a scatter correction sequence that have no effect on the result.

    snv removes any per-spectrum offset and scale, so l1, l2, max, snv and msc before a later snv change nothing
    (identical result). l1, l2 and max (a per-spectrum scale only) before a later msc are nearly redundant: msc
    removes the scale of each spectrum, only its reference (mean) spectrum changes slightly. detrend changes the
    spectral shape and is never redundant.
    '''
    msgs = []
    for i, sc in enumerate(scalers):
        later = scalers[i + 1:]
        if sc in ('l1', 'l2', 'max', 'snv', 'msc') and 'snv' in later:
            msgs.append('%s before snv has no effect: snv removes the offset and scale of each spectrum, '
                        'the result equals the sequence without %s.' % (sc, sc))
        elif sc in ('l1', 'l2', 'max') and 'msc' in later:
            msgs.append('%s before msc has almost no effect: msc removes the scale of each spectrum, '
                        'only the msc reference spectrum changes slightly.' % sc)
    return msgs


def _msc(X, reference=None):
    X = X.copy().astype(float)
    for i in range(X.shape[0]):
        X[i, :] -= X[i, :].mean()
    ref = np.mean(X, axis=0) if reference is None else reference
    out = np.zeros_like(X)
    for i in range(X.shape[0]):
        fit = np.polyfit(ref, X[i, :], 1, full=True)
        out[i, :] = (X[i, :] - fit[0][1]) / fit[0][0]
    return out, ref


# ---------------------------------------------------------------------------
# Indicator (lab data) transformations
# ---------------------------------------------------------------------------

def _Mask_outside_domain(series, outside, col, transform, condition):
    '''Return series as float with values outside the transform's domain set to NaN (with a warning),
    so that e.g. log(0) gives a missing value instead of -inf that breaks plots and models.'''
    series = series.astype(float)
    n_outside = int(outside.sum())
    if n_outside:
        print('    ⚠️  %s: %s value(s) %s cannot be %s-transformed, set to missing' % (col, n_outside, condition, transform))
        series = series.mask(outside)
    return series


def apply_transformations(df, indicators, param, verbose=0):
    '''Apply per-indicator transformations to a copy of df.

    param: 'default' | 'none' | parameter set name | path to transformation JSON
    Returns (df_out, transform_dict) where transform_dict[col] names the applied transform.
    '''
    transform_dict = {col: 'linear' for col in indicators}

    raw = _load_transform_config(param, _DEFAULT_TRANSFORMATION_FPN, verbose)
    if raw is None:
        return df.copy(), transform_dict

    config = raw.get('transformation', {})
    df_out = df.copy()

    for col in indicators:
        # Nominal (class) columns can not be transformed or standardised
        if col not in df_out.columns or not pd.api.types.is_numeric_dtype(df_out[col]):
            continue

        col_cfg = config.get(col, {})
        series = df_out[col].dropna()

        if col_cfg.get('log'):
            df_out[col] = np.log(_Mask_outside_domain(df_out[col], df_out[col] <= 0, col, 'log', '<= 0'))
            transform_dict[col] = 'log'

        elif col_cfg.get('sqrt'):
            df_out[col] = np.sqrt(_Mask_outside_domain(df_out[col], df_out[col] < 0, col, 'sqrt', '< 0'))
            transform_dict[col] = 'sqrt'

        elif col_cfg.get('reciprocal'):
            df_out[col] = np.reciprocal(_Mask_outside_domain(df_out[col], df_out[col] == 0, col, 'reciprocal', '= 0'))
            transform_dict[col] = 'reciprocal'

        elif col_cfg.get('boxcox'):
            try:
                transformed, _ = boxcox(series)
                df_out.loc[series.index, col] = transformed
                transform_dict[col] = 'boxcox'
            except Exception:
                if verbose >= 1:
                    print('    Warning: boxcox failed for %s — keeping linear.' % col)

        elif col_cfg.get('yeojohnson'):
            try:
                pt = PowerTransformer(method='yeo-johnson')
                vals = df_out[[col]].copy()
                df_out[col] = pt.fit_transform(vals).flatten()
                transform_dict[col] = 'yeojohnson'
            except Exception:
                if verbose >= 1:
                    print('    Warning: yeojohnson failed for %s — keeping linear.' % col)

        elif col_cfg.get('quantile'):
            try:
                qt = QuantileTransformer(output_distribution='normal', random_state=0)
                vals = df_out[[col]].copy()
                df_out[col] = qt.fit_transform(vals).flatten()
                transform_dict[col] = 'quantile'
            except Exception:
                if verbose >= 1:
                    print('    Warning: quantile transform failed for %s — keeping linear.' % col)

        if verbose >= 2 and transform_dict[col] != 'linear':
            print('    Transform %s → %s' % (col, transform_dict[col]))

    return df_out, transform_dict


def apply_standardisation(df, indicators, param, verbose=0):
    '''Apply z-score standardisation to a copy of df for selected indicators.

    param: 'default' | 'none' | parameter set name | path to standardisation JSON
    Returns (df_out, standard_dict) where standard_dict[col] is a stats dict or 'none'.
    '''
    standard_dict = {col: 'none' for col in indicators}

    raw = _load_transform_config(param, _DEFAULT_STANDARDISE_FPN, verbose, 'standardisation')
    if raw is None:
        return df.copy(), standard_dict

    config = raw.get('standardise', {})
    df_out = df.copy()

    for col in indicators:
        # Nominal (class) columns can not be transformed or standardised
        if col not in df_out.columns or not pd.api.types.is_numeric_dtype(df_out[col]):
            continue

        if not config.get(col, False):
            continue

        mean = df_out[col].mean()
        std = df_out[col].std()

        if std == 0:
            if verbose >= 1:
                print('    Warning: std=0 for %s — skipping standardisation.' % col)
            continue

        df_out[col] = (df_out[col] - mean) / std
        standard_dict[col] = {'scaler': 'standardscaler', 'mean': float(mean), 'std': float(std)}

        if verbose >= 2:
            print('    Standardised %s  mean=%.4f  std=%.4f' % (col, mean, std))

    return df_out, standard_dict


# ---------------------------------------------------------------------------
# Spectral (chemometric) transformations
# ---------------------------------------------------------------------------

WAVELET_MODES = ('denoise', 'coefficients')


def Wavelet_settings(cfg):
    '''Validated wavelet settings {mode, wavelet, level, details}; raises ValueError.

    mode: denoise (same bands) or coefficients (features wt1 .. wtn). wavelet: a discrete PyWavelets wavelet (db4,
    sym8, coif3, haar ...). level: decomposition levels. details: coefficients only — the number of detail levels kept
    next to the approximation, coarsest first (0 = approximation only).
    '''
    try:
        import pywt
    except ImportError:
        raise ValueError('wavelets need the PyWavelets package: pip install PyWavelets')
    cfg = cfg or {}
    mode = str(cfg.get('mode', 'denoise')).strip().lower()
    if mode not in WAVELET_MODES:
        raise ValueError('wavelet mode %s: use %s' % (mode, ' or '.join(WAVELET_MODES)))
    wavelet = str(cfg.get('wavelet', 'db4')).strip().lower()
    if wavelet not in pywt.wavelist(kind='discrete'):
        raise ValueError('wavelet %s: use a discrete wavelet, e.g. db4, sym8, coif3, haar' % wavelet)
    level = int(cfg.get('level', 3))
    details = int(cfg.get('details', 0))
    if level < 1:
        raise ValueError('wavelet level must be ≥ 1')
    if not 0 <= details <= level:
        raise ValueError('wavelet details must be between 0 and level (%d)' % level)
    return {'mode': mode, 'wavelet': wavelet, 'level': level, 'details': details}


def Wavelet_abbrev(cfg):
    '''File abbreviation with the settings that change the output, so runs do not overwrite each other:
    wd<level> (denoise) or wt<level>[d<details>] (coefficients), plus -<wavelet> when not db4.
    E.g. wd3, wt3, wt4d1, wt3-sym8, wt3-bior1p3 (a dot in the wavelet name becomes p, since . separates steps).
    The level is the requested one (apply_wavelet may cap it).
    '''
    s = Wavelet_settings(cfg)
    if s['mode'] == 'denoise':
        abbrev = 'wd%d' % s['level']
    else:
        abbrev = 'wt%d' % s['level'] + ('d%d' % s['details'] if s['details'] else '')
    return abbrev if s['wavelet'] == 'db4' else '%s-%s' % (abbrev, s['wavelet'].replace('.', 'p'))


def apply_wavelet(df, columns, cfg):
    '''Discrete wavelet transform (DWT) of every spectrum. Returns (df_out, columns_out, label).

    denoise: the detail coefficients are soft-thresholded with the universal threshold (noise sigma from the median
    absolute deviation of the finest details; Donoho & Johnstone 1994) and the spectrum is reconstructed: same bands.
    coefficients: the approximation coefficients at `level` (+ `details` detail levels, coarsest first) are the
    features, columns wt1 .. wtn. The level is capped to the maximum the number of bands allows.
    '''
    import pywt
    s = Wavelet_settings(cfg)
    X = df[columns].values.astype(float)
    n = X.shape[1]
    level = min(s['level'], pywt.dwt_max_level(n, s['wavelet']))
    if level < 1:
        raise ValueError('wavelet %s: %d bands are too few for one decomposition level' % (s['wavelet'], n))
    coeffs = pywt.wavedec(X, s['wavelet'], level=level, axis=1, mode='symmetric')
    tag = '%s, level %d%s' % (s['wavelet'], level, ' (capped from %d)' % s['level'] if level < s['level'] else '')
    if s['mode'] == 'denoise':
        sigma = np.median(np.abs(coeffs[-1]), axis=1, keepdims=True) / 0.6745
        thr = sigma * np.sqrt(2.0 * np.log(n))
        coeffs = [coeffs[0]] + [np.sign(c) * np.maximum(np.abs(c) - thr, 0.0) for c in coeffs[1:]]
        out = pywt.waverec(coeffs, s['wavelet'], axis=1, mode='symmetric')[:, :n]
        return pd.DataFrame(out, columns=list(columns), index=df.index), list(columns), 'wavelet denoise (%s)' % tag
    kept = coeffs[:1 + min(s['details'], level)]
    keep = np.concatenate(kept, axis=1)
    cols = ['wt%d' % (i + 1) for i in range(keep.shape[1])]
    out = pd.DataFrame(keep, columns=cols, index=df.index)
    # Blocks for plots: A<level> (approximation), D<level>, D<level-1> ... (details, coarsest first)
    out.attrs['wavelet_blocks'] = [('A%d' % level, kept[0].shape[1])] + [
        ('D%d' % (level - j), c.shape[1]) for j, c in enumerate(kept[1:])]
    return out, cols, 'wavelet coefficients (%s, %d detail level(s))' % (tag, min(s['details'], level))

def apply_derivative(df, columns, cfg):
    '''Apply nth-order finite-difference derivative to spectral DataFrame.

    Columns must be numeric wavelengths (int) or 'd<int>' strings from a prior derivative step.
    Returns (df_out, columns_out, label).
    '''
    derive = int(cfg.get('derivative', cfg.get('derive', 1)))
    if derive == 0:
        return df[columns].copy(), list(columns), 'raw'

    work_df = df[columns].copy()
    work_cols = list(columns)

    for _ in range(derive):
        diff_df = work_df.diff(axis=1, periods=1).iloc[:, 1:]
        try:
            nums = [int(str(c).lstrip('d')) for c in work_cols]
        except (ValueError, TypeError):
            nums = list(range(len(work_cols)))
        new_cols = ['d%d' % int((nums[i] + nums[i + 1]) / 2) for i in range(len(nums) - 1)]
        diff_df.columns = new_cols
        work_df = diff_df
        work_cols = new_cols

    return work_df, work_cols, 'derivative (order %d)' % derive


def apply_scatter_correction(df, columns, cfg):
    '''Apply one or more scatter corrections in series to spectral DataFrame.

    cfg['scaler']: single string or list — 'l1', 'l2', 'max', 'snv', 'msc', 'detrend'.
    Chained scalers are applied left-to-right, each using the previous output as input; a warning is printed
    for a step that has no effect on the result (Scatter_sequence_warnings).
    Returns (df_out, columns_out, label).
    '''
    scalers = cfg.get('scaler', ['snv'])
    if isinstance(scalers, str):
        scalers = [scalers]

    for msg in Scatter_sequence_warnings(scalers):
        print('    Warning: %s' % msg)

    work = df[columns].copy()

    for sc in scalers:
        X = np.array(work, dtype=float)
        if sc in ('l1', 'l2', 'max'):
            X = normalize(X, norm=sc)
        elif sc == 'snv':
            X = _snv(X)
        elif sc == 'msc':
            X, _ = _msc(X)
        elif sc == 'detrend':
            X = _detrend(X)
        else:
            raise ValueError('unknown scatter correction "%s"; use %s' % (sc, ', '.join(SCATTER_CORRECTIONS)))
        work = pd.DataFrame(data=X, columns=columns, index=df.index)

    return work, list(columns), '+'.join(scalers)


def Scaling_parameters(X, method):
    '''Return (mean, scale) per band for a spectral scaling method; scaled = (X - mean) / scale.

    meancentring: mean, 1 | autoscaling: mean, std | paretoscaling: mean, sqrt(std) |
    poissonscaling: 0, sqrt(mean) | anything else: 0, 1. A zero scale is set to 1.
    '''
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    ones = np.ones(X.shape[1])

    if method == 'meancentring':
        center, scale = mean, ones
    elif method == 'autoscaling':
        center, scale = mean, std
    elif method == 'paretoscaling':
        center, scale = mean, np.sqrt(std)
    elif method == 'poissonscaling':
        # Divides each band by sqrt of its mean — Poisson noise model
        center, scale = np.zeros(X.shape[1]), np.sqrt(mean)
    else:
        center, scale = np.zeros(X.shape[1]), ones

    scale = np.where((scale == 0) | ~np.isfinite(scale), 1.0, scale)
    return center, scale


def apply_scaling(df, columns, cfg):
    '''Apply one scaling method to spectral DataFrame.

    cfg['method']: 'meancentring' | 'autoscaling' | 'paretoscaling' | 'poissonscaling'
    Returns (df_out, columns_out, label).
    '''
    method = cfg.get('method', 'meancentring')
    X = df[columns].values.astype(float)
    center, scale = Scaling_parameters(X, method)

    df_out = pd.DataFrame(data=(X - center) / scale, columns=columns, index=df.index)
    return df_out, list(columns), method


def apply_decomposition(df, columns, cfg):
    '''Decompose spectral DataFrame (PCA or future methods).

    Returns (df_out, columns_out, label).
    Output columns are named 'pc1', 'pc2', ... for PCA.
    '''
    method = cfg.get('method', 'pca').lower()
    n_components = int(cfg.get('n_components', 5))

    X = df[columns].values.astype(float)

    if method == 'pca':
        n_components = min(n_components, X.shape[0], X.shape[1])
        X_out = PCA(n_components=n_components).fit_transform(X)
        new_cols = ['pc%d' % (i + 1) for i in range(X_out.shape[1])]
        label = 'pca (%d components)' % X_out.shape[1]
    else:
        X_out = X.copy()
        new_cols = list(columns)
        label = method

    df_out = pd.DataFrame(data=X_out, columns=new_cols, index=df.index)
    return df_out, new_cols, label
