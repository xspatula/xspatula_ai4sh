'''
euptfv2 - European hydraulic pedotransfer functions with prediction uncertainty (Szabó, Weynants & Weber 2021,
Geosci. Model Dev. 14: 151-175, https://doi.org/10.5194/gmd-14-151-2021), applied through the R package euptf2
(https://github.com/tkdweber/euptf2) with Rscript; the R side is src/ai4sh/r/euptf2_predict.R.

Install (one time):
    brew install r
    Rscript -e 'install.packages(c("remotes","ranger","glue","Rdpack","data.table"), repos="https://cloud.r-project.org"); \
                remotes::install_github("tkdweber/euptf2")'
    (Linux: apt install r-base r-base-dev build-essential; Windows: R + matching Rtools, Rscript on PATH)
A package library outside the default R library is passed with the process parameter r_library (or the
environment variable EUPTF2_LIB); default ~/Library/R/library when it exists.

Predictors (columns of the input DataFrame): USSAND, USSILT, USCLAY (USDA, sand > 0.05 mm, weight %), DEPTH_M (mean
sample depth, cm), optional OC (weight %), BD (g*cm^-3), CACO3 (weight %), PH_H2O, CEC (cmol*kg^-1). Per row the PTF
is chosen from the optional predictors that are present (euptfv2 has a PTF for every combination).

Targets: THS, FC (330 cm), WP (15000 cm), AWC (FC - WP), KS (cm/day, converted to m/day here) and VG (THS, THR,
ALP 1/cm, N; van Genuchten m = 1 - 1/n).

Created on 17 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import shutil
import subprocess
import tempfile

# Third-party imports
import pandas as pd

R_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r', 'euptf2_predict.R')

REQUIRED_PREDICTORS = ['USSAND', 'USSILT', 'USCLAY', 'DEPTH_M']

SUPPORT_PREDICTORS = ['OC', 'BD', 'CACO3', 'PH_H2O', 'CEC']

TARGETS = ['THS', 'FC', 'WP', 'AWC', 'KS', 'VG']

INSTALL_HINT = ("install R and euptf2: brew install r; Rscript -e 'install.packages(c(\"remotes\",\"ranger\",\"glue\","
                "\"Rdpack\",\"data.table\"), repos=\"https://cloud.r-project.org\"); "
                "remotes::install_github(\"tkdweber/euptf2\")'")


def _R_library(r_library=''):

    lib = r_library or os.environ.get('EUPTF2_LIB', '')

    if not lib:

        default = os.path.expanduser('~/Library/R/library')

        lib = default if os.path.isdir(default) else ''

    return os.path.expanduser(lib)


def Predict_euptf(pred_df, targets=None, quantiles=(0.05, 0.5, 0.95), r_library='', verbose=0):
    '''Run euptfv2 on pred_df (one row per observation, column OBS_ID + predictors).

    Returns (long DataFrame [OBS_ID, target, param, ptf, stat, value], info dict with R / euptf2 versions and the PTF
    used per predictor combination). stat is 'pred' or a quantile label pXX. KS is returned in m/day.
    Raises FileNotFoundError when Rscript is missing and RuntimeError when the R script fails.
    '''
    rscript = shutil.which('Rscript')

    if rscript is None:
        raise FileNotFoundError('Rscript not found; %s' % INSTALL_HINT)

    missing = [c for c in ['OBS_ID'] + REQUIRED_PREDICTORS if c not in pred_df.columns]

    if missing:
        raise RuntimeError('euptfv2 predictor column(s) missing: %s' % missing)

    cols = ['OBS_ID'] + REQUIRED_PREDICTORS + [c for c in SUPPORT_PREDICTORS if c in pred_df.columns]

    targets = list(targets or TARGETS)

    env = dict(os.environ)

    lib = _R_library(r_library)

    if lib:
        env['EUPTF2_LIB'] = lib

    with tempfile.TemporaryDirectory() as tmp:

        in_fpn, out_fpn, info_fpn = (os.path.join(tmp, f) for f in ('in.csv', 'out.csv', 'info.csv'))

        pred_df[cols].to_csv(in_fpn, index=False, na_rep='NA')

        cmd = [rscript, '--vanilla', R_SCRIPT, in_fpn, out_fpn, info_fpn, ','.join(str(q) for q in quantiles),
               ','.join(targets)]

        res = subprocess.run(cmd, capture_output=True, text=True, env=env)

        if verbose > 1 or res.returncode != 0:
            print(res.stdout)

        if res.returncode != 0:
            raise RuntimeError('Rscript failed (%s):\n%s\n%s' % (res.returncode, res.stderr.strip()[-2000:],
                                                                 INSTALL_HINT if 'euptf2' in res.stderr else ''))

        long_df = pd.read_csv(out_fpn)

        info_df = pd.read_csv(info_fpn)

    ks = long_df['target'] == 'KS'

    long_df.loc[ks, 'value'] = long_df.loc[ks, 'value'] / 100.0      # cm/day -> m/day

    info_D = {'r_version': str(info_df['r_version'].iloc[0]), 'euptf2_version': str(info_df['euptf2_version'].iloc[0]),
              'ptf_used': info_df[['predictors', 'target', 'ptf', 'n']].to_dict('records'),
              'quantiles': list(quantiles), 'ks_unit': 'm*day^-1'}

    return long_df, info_D


def Wide_predictions(long_df):
    '''One row per OBS_ID: ptf_{target} (prediction), ptf_{target}_pXX (quantiles), ptf_id_{target}; VG parameters
    as ptf_vg_{param} (prediction) and ptf_vg_{param}_pXX.'''

    long_df = long_df.copy()

    is_vg = long_df['target'] == 'VG'

    base = long_df['target'].str.lower()

    base[is_vg] = 'vg_' + long_df.loc[is_vg, 'param'].str.lower()

    long_df['col'] = 'ptf_' + base + long_df['stat'].map(lambda s: '' if s == 'pred' else '_%s' % s)

    wide = long_df.pivot_table(index='OBS_ID', columns='col', values='value', aggfunc='first')

    ids = long_df.drop_duplicates(['OBS_ID', 'target']).pivot(index='OBS_ID', columns='target', values='ptf')

    ids.columns = ['ptf_id_%s' % c.lower() for c in ids.columns]

    wide = wide.join(ids)

    wide.index = wide.index.astype(int)

    wide.columns.name = None

    return wide
