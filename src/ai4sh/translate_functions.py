'''
Created on 30 December 2026

@author: thomasgumbricht

Function translations between analysis methods (observation_utility.analysis_method_translate.translate_function).

A translation row with translate_function 'none' is the formula (value * factor + addon) ** exponent
(src/ai4sh/harmonise.py). Any other value names a function in TRANSLATE_FUNCTIONS, for a translation that one formula
can not express, e.g. one that depends on the texture of the sample.

Signature: fn(values, row_D, context) -> (values, detail_D)
    values   pandas Series (or scalar) in the target unit (the unit is translated first)
    row_D    {'factor', 'addon', 'exponent'} of the DB row: the fallback formula when the function lacks its input
    context  {'sample_ids': list aligned with values or None, 'provision': provision name of the values,
              'texture': callable(sample_ids, provision) -> {sample_id: (sand, silt, clay)}}
    detail_D what was applied, added to the harmonisation report (method_translation)
'''

# Standard library imports
import json

# Third-party imports
import numpy as np
import pandas as pd

# Application package imports
from src.ai4sh.project_paths import Default_fpn
from src.ai4sh.import_data.nominal_classification import usda_by_tg

EC_FACTORS_FPN = Default_fpn('harmonise', 'ec_saturated_paste_factors.json')

_cache_D = {}


def Formula(values, row_D):
    '''(values * factor + addon) ** exponent of a translation row (None: 1, 0, 1).'''

    factor = 1.0 if row_D.get('factor') is None else float(row_D['factor'])

    addon = 0.0 if row_D.get('addon') is None else float(row_D['addon'])

    exponent = 1.0 if row_D.get('exponent') is None else float(row_D['exponent'])

    return (values * factor + addon) ** exponent


def Load_ec_factors(fpn=None):
    '''{'heavy_clay_limit': clay %, 'factors': {USDA class or 'heavy clay': f}} with ECe = f * EC1:5 (cached).'''

    fpn = fpn or EC_FACTORS_FPN

    if fpn not in _cache_D:

        with open(fpn) as f:
            _cache_D[fpn] = json.load(f)

    return _cache_D[fpn]


def Texture_class(sand, silt, clay, heavy_clay_limit=None):
    '''USDA texture class (nominal_classification.usda_by_tg) of fractions normalised to 100 %; 'heavy clay' if clay
    is at or above heavy_clay_limit. None if a fraction is missing.'''

    if None in (sand, silt, clay):
        return None

    total = float(sand) + float(silt) + float(clay)

    if total <= 0:
        return None

    sand, silt, clay = (100.0 * float(x) / total for x in (sand, silt, clay))

    if heavy_clay_limit is not None and clay >= heavy_clay_limit:
        return 'heavy clay'

    return usda_by_tg(sand, silt, clay)


def Ece_to_ec15_texture(values, row_D, context):
    '''EC 1:5 from saturated paste EC (ECe): EC1:5 = ECe / f, f from the texture class of the same sample
    (Slavich & Petterson 1993, Aust. J. Soil Res. 31:73-81; the classes mapped to USDA in
    default/harmonise/ec_saturated_paste_factors.json). A sample without texture, or a class without a factor, gets
    the row formula (factor 0.125 = ECe / 8).'''

    return _Ec_texture(values, row_D, context, inverse=False)


def Ec15_to_ece_texture(values, row_D, context):
    '''Saturated paste EC (ECe) from EC 1:5: ECe = f * EC1:5, the inverse of Ece_to_ec15_texture (same factors). A
    sample without texture gets the row formula (factor 8).'''

    return _Ec_texture(values, row_D, context, inverse=True)


def _Ec_texture(values, row_D, context, inverse):
    '''values / f (inverse False) or values * f (inverse True), f by the texture class of each sample.'''

    settings_D = Load_ec_factors()

    factors_D = settings_D['factors']

    limit = settings_D.get('heavy_clay_limit')

    sample_ids = (context or {}).get('sample_ids')

    if sample_ids is None or not hasattr(values, '__len__'):

        n = int(len(values)) if hasattr(values, '__len__') else 1

        return Formula(values, row_D), {'n_default': n, 'note': 'no sample ids: row formula used'}

    texture_D = context['texture'](list(sample_ids), context.get('provision')) or {}

    f_L, n_class_D, n_default = [], {}, 0

    for sample_id in sample_ids:

        cls = Texture_class(*texture_D[sample_id], heavy_clay_limit=limit) if sample_id in texture_D else None

        if cls in factors_D:

            f_L.append(float(factors_D[cls]))

            n_class_D[cls] = n_class_D.get(cls, 0) + 1

        else:

            f_L.append(np.nan)

            n_default += 1

    f_A = np.array(f_L, dtype=float)

    values_S = pd.Series(np.asarray(values, dtype=float), index=getattr(values, 'index', None))

    out_S = values_S * f_A if inverse else values_S / f_A

    default_mask = np.isnan(f_A)

    if default_mask.any():
        out_S[default_mask] = Formula(values_S[default_mask], row_D)

    detail_D = {'n_by_texture_class': dict(sorted(n_class_D.items())),
                'factors': {c: factors_D[c] for c in sorted(n_class_D)},
                'n_default': n_default}

    return out_S, detail_D


TRANSLATE_FUNCTIONS = {
    'ece_to_ec15_texture': Ece_to_ec15_texture,
    'ec15_to_ece_texture': Ec15_to_ece_texture,
}
