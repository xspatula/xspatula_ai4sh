'''
Plot process correlate_features (root plot): Spearman and/or Pearson correlation of target indicators (e.g. the
enzyme activity rates) against features from a second selection: numeric indicators (e.g. eDNA diversity or
functional indexes, select_indicator_only) or eDNA taxa (select_edna_asv, role edna_asv), with p-values and
Benjamini-Hochberg false discovery rate.

Target input (target_root_fp + target_dataframe): any selected Parquet. Rows are averaged per sample_id, so a
select_observations file (one row per observation; below-DL/uncertain values already left out when the selection
set exclude_below_dl/exclude_uncertain) gives the mean per sample.

Feature input (feature_root_fp + feature_dataframe):
- wide (indicator) Parquet, e.g. an indicator selection or a identify_covariates values file (role covariate_values,
  one column per {indicator}@{provision}): feature_array (names or glob patterns; empty = all numeric non-key
  columns) minus exclude_feature_array (names or glob patterns), averaged per sample_id
- edna_asv Parquet (long): abundance (rel_abundance or read_count) summed to taxon_rank (asv, species, genus,
  family, order, class, phylum) from the lineage, averaged over the observations of a sample (absent = 0), kept if
  present in at least min_prevalence of the eDNA samples. Pearson uses the centred log-ratio (clr) over all taxa of
  the rank (pseudocount clr_pseudocount, default half the smallest non-zero abundance); Spearman the abundance.

Each target-feature pair uses the samples where both have values (pairwise, so n differs between targets); pairs
with fewer than min_n samples are not tested. The test_size holdout (Holdout_test_mask on the target samples, as in
plot_correlation_matrix) is left out, so features chosen here for modelling never saw the test samples.
p from the t distribution with n-2 degrees of freedom (as scipy spearmanr/pearsonr); q = Benjamini-Hochberg per
target and method (fdr none: q = p). A pair is significant when q of the primary method (spearman if on, else
pearson) < alpha.

report:
- matrix  heatmap targets x features (r, * where q < alpha), all pairs listed; for few features (indexes)
- top     per target the top_n significant features by |r| as bars (0 = all significant); for taxa.
          positive_correlations_first ranks by signed r instead: highest positive first, the most negative last
          (negative ones then only enter the top_n when there are fewer significant positive ones).
          positive_only never ranks or selects a negative correlation (it stays in the csv, significant but unranked)
- auto    matrix up to MATRIX_MAX_FEATURES features, else top

The json also records the feature source (feature_root_fp, feature_dataframe, feature_role, method_pipeline for eDNA
taxa; read by select_correlated) and the holdout test sample ids (holdout.test_sample_ids; reused by
identify_covariates so later modelling keeps the same test set).

Output (save true) in output_root_fp: {output_name}.csv (every tested pair: r, p, q, n per method, significant,
rank), {output_name}.json (parameters and the selected features per target, for later modelling) and the plot as
{output_name}.png/.pdf/.svg (plot_format, one or several; default png; pdf and svg are vector).

Created on 17 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import json
import textwrap
from fnmatch import fnmatchcase

# Third-party imports
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats

# Application package imports
from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json

from src.ai4sh.parquet_units import Read_parquet_with_units

from src.ai4sh.ml_transformers import Holdout_test_mask

from src.ai4sh.machine_learning_preprocess import _resolve_dataframe

# Lineage rank prefixes (k__fungi|p__ascomycota|...|s__cladosporioides), kingdom downwards
LINEAGE_RANKS = [('kingdom', 'k'), ('phylum', 'p'), ('class', 'c'), ('order', 'o'), ('family', 'f'),
                 ('genus', 'g'), ('species', 's')]

TAXON_RANKS = ['asv'] + [r for r, _ in LINEAGE_RANKS[1:]]

# Never correlated (identifiers, location, depth, flags)
SKIP_COLS = ('sample_id', 'sample_name', 'campaign_tag', 'sampling_log_tag', 'campaign_name', 'dataset_tag',
             'latitude_dd', 'longitude_dd', 'profile_min', 'profile_max', 'observation_id', 'observation_log_name',
             'observation_log_tag', 'provision_serial_nr', 'subsample', 'replicate', 'observed_at')

FLAG_PREFIXES = ('below_dl__', 'uncertain__', 'class_')

MATRIX_MAX_FEATURES = 40

# File formats of the saved plot (plot_format)
PLOT_FORMATS = ('png', 'pdf', 'svg')

DEFAULT_COLORMAP = 'Spectral'

COLOR_POSITIVE = '#2a78d6'

COLOR_NEGATIVE = '#e34948'


def Correlate(y, X, method):
    '''Correlation of y (n) with every column of X (n x m), pairwise complete.

    method spearman (Pearson of average ranks) or pearson. Returns (r, p, n) arrays of length m; r and p are NaN
    where fewer than 3 samples or a constant column. p two-sided from t with n-2 degrees of freedom.
    '''
    y = np.asarray(y, dtype=float)

    X = np.asarray(X, dtype=float)

    if X.ndim == 1:
        X = X[:, None]

    m = X.shape[1]

    r, n = np.full(m, np.nan), np.zeros(m, dtype=int)

    ok_y = ~np.isnan(y)

    Xy = X[ok_y]

    complete = ~np.isnan(Xy).any(axis=0)

    if complete.any():

        r[complete] = _Corr_block(y[ok_y], Xy[:, complete], method)

        n[complete] = int(ok_y.sum())

    for j in np.where(~complete)[0]:

        mask = ok_y & ~np.isnan(X[:, j])

        n[j] = int(mask.sum())

        if n[j] >= 3:
            r[j] = _Corr_block(y[mask], X[mask, j:j + 1], method)[0]

    r[n < 3] = np.nan

    with np.errstate(divide='ignore', invalid='ignore'):

        df = n - 2

        t = r * np.sqrt(df / np.clip(1.0 - r ** 2, 0, None))

        p = 2 * stats.t.sf(np.abs(t), np.maximum(df, 1))

    p[np.isnan(r)] = np.nan

    return r, p, n


def _Corr_block(y, X, method):
    '''Correlation of y with each column of X, no missing values. Constant columns → NaN.'''

    if method == 'spearman':

        y = stats.rankdata(y)

        X = stats.rankdata(X, axis=0)

    yc = y - y.mean()

    Xc = X - X.mean(axis=0)

    with np.errstate(divide='ignore', invalid='ignore'):

        r = (yc @ Xc) / (np.sqrt((yc ** 2).sum()) * np.sqrt((Xc ** 2).sum(axis=0)))

    return np.clip(r, -1, 1)


def Plural(n, word):
    '''"1 positive", "2 positives".'''

    return '%d %s%s' % (n, word, '' if n == 1 else 's')


def Wrap_to_figure(text, fig, fontsize):
    '''text wrapped (at word boundaries, each line separately) to fit the width of fig at fontsize.'''

    # average glyph width ~0.6 em; 10 % margin for the axes padding
    width = max(20, int(0.9 * fig.get_size_inches()[0] * 72 / (0.6 * fontsize)))

    return '\n'.join(textwrap.fill(line, width, break_on_hyphens=False) for line in str(text).split('\n'))


def Bh_fdr(p):
    '''Benjamini-Hochberg q-values of p (NaN kept as NaN).'''

    p = np.asarray(p, dtype=float)

    q = np.full(p.shape, np.nan)

    ok = ~np.isnan(p)

    if ok.any():
        q[ok] = stats.false_discovery_control(p[ok], method='bh')

    return q


def Lineage_at_rank(lineage, rank):
    '''(feature id, label) of a lineage (k__...|p__...|...) at rank. An empty name at the rank gives
    "<prefix>: unclassified (<deepest named prefix>: <name>)"; species are labelled with their genus.'''

    parts = {}

    for part in str(lineage).split('|'):

        part = part.strip()

        if len(part) > 3 and part[1:3] == '__':
            parts[part[0]] = part[3:].strip()

    order = [pfx for _, pfx in LINEAGE_RANKS]

    pfx = dict(LINEAGE_RANKS)[rank]

    name = parts.get(pfx, '')

    if name:

        if pfx == 's' and parts.get('g') and not name.startswith(parts['g']):
            name = '%s %s' % (parts['g'], name)

        return '%s: %s' % (pfx, name), '%s: %s' % (pfx, name)

    above = [q for q in order[:order.index(pfx)] if parts.get(q)]

    parent = '%s: %s' % (above[-1], parts[above[-1]]) if above else 'unassigned'

    key = '%s: unclassified (%s)' % (pfx, parent)

    return key, key


def Deepest_label(lineage):
    '''The deepest named rank of a lineage, e.g. "g: cladosporium".'''

    for rank, _ in reversed(LINEAGE_RANKS):

        key, _ = Lineage_at_rank(lineage, rank)

        if 'unclassified' not in key:
            return key

    return 'unassigned'


def Resolve_colormap(name):
    """Matplotlib colormap name matching name case-insensitively (process text parameters arrive lowercased,
    e.g. spectral for Spectral); default/unknown → DEFAULT_COLORMAP (unknown with a warning)."""

    name = str(name or '').strip()

    if name.lower() in ('', 'default'):
        return DEFAULT_COLORMAP

    if name in matplotlib.colormaps:
        return name

    match = {c.lower(): c for c in matplotlib.colormaps}.get(name.lower())

    if match:
        return match

    print('    ⚠️  Unknown colormap "%s" - using %s' % (name, DEFAULT_COLORMAP))

    return DEFAULT_COLORMAP


def Taxa_tables(df, sample_ids, rank, abundance, min_prevalence, pseudocount):
    '''Wide taxa tables (samples x taxa) from a long edna_asv frame, restricted to sample_ids.

    Returns (abund_df, clr_df, info_D, label_D, lineage_D) or None (message printed). abund_df and clr_df hold
    the taxa that pass min_prevalence; the clr is computed over all taxa of the rank. Absent = 0 (abundance), the
    clr of an absent taxon uses the pseudocount. The clr of a sample uses only that sample's taxa (no leakage
    between samples); the default pseudocount is half the smallest non-zero abundance of sample_ids.
    Shared by correlate_features and compile_model_data.
    '''
    if abundance not in ('rel_abundance', 'read_count'):

        print('    ❌ ERROR: abundance <%s> - use rel_abundance or read_count' % abundance)

        return None

    df = df[df['sample_id'].isin(sample_ids)].copy()

    df = df[pd.to_numeric(df[abundance], errors='coerce').fillna(0) > 0]

    if df.empty:

        print('    ⚠️  No eDNA abundances for the target samples')

        return None

    df[abundance] = df[abundance].astype(float)

    lineage_D = df.drop_duplicates('lineage').set_index('lineage')

    if rank == 'asv':

        df['feature'] = df['asv_key']

        first = df.drop_duplicates('asv_key').set_index('asv_key')['lineage']

        label_D = {k: '%s %s' % (k, Deepest_label(v)) for k, v in first.items()}

        lineage_out_D = first.to_dict()

    else:

        at_rank_D = {lin: Lineage_at_rank(lin, rank)[0] for lin in lineage_D.index}

        df['feature'] = df['lineage'].map(at_rank_D)

        label_D = {f: f for f in df['feature'].unique()}

        # the lineage down to the rank, for the output table
        cut = [pfx for _, pfx in LINEAGE_RANKS][:[r for r, _ in LINEAGE_RANKS].index(rank) + 1]

        lineage_out_D = {}

        for lin, feature in at_rank_D.items():
            lineage_out_D.setdefault(feature, '|'.join(
                p for p in str(lin).split('|') if p.strip()[:1] in cut))

    # sum per observation and taxon, then mean over the observations of a sample (absent = 0)
    obs_df = df.groupby(['sample_id', 'observation_id', 'feature'], as_index=False)[abundance].sum()

    n_obs = obs_df.groupby('sample_id')['observation_id'].nunique()

    long_df = obs_df.groupby(['sample_id', 'feature'], as_index=False)[abundance].sum()

    long_df[abundance] = long_df[abundance] / long_df['sample_id'].map(n_obs)

    samples = sorted(long_df['sample_id'].unique())

    n_samples, n_taxa = len(samples), int(long_df['feature'].nunique())

    prevalence = long_df.groupby('feature')['sample_id'].nunique() / n_samples

    kept = sorted(prevalence.index[prevalence >= min_prevalence])

    info_D = {'n_edna_samples': n_samples, 'n_taxa': n_taxa, 'n_taxa_kept': len(kept),
              'n_samples_with_replicates': int((n_obs > 1).sum())}

    if not kept:

        print('    ⚠️  No taxon at rank %s present in >= %.0f%% of %d samples' % (rank, 100 * min_prevalence,
                                                                                n_samples))

        return None

    # clr over all taxa of the rank: log(x + pc) - mean over the n_taxa taxa of log(x + pc), absent = pc
    if pseudocount in (None, '', 0, 'default'):
        pc = 0.5 * float(long_df[abundance].min())
    else:
        pc = float(pseudocount)

    info_D['clr_pseudocount'] = pc

    log_x = np.log(long_df[abundance] + pc)

    sum_log = log_x.groupby(long_df['sample_id']).sum()

    nnz = long_df.groupby('sample_id').size()

    mean_log = (sum_log + (n_taxa - nnz) * np.log(pc)) / n_taxa

    kept_df = long_df[long_df['feature'].isin(kept)]

    abund_df = kept_df.pivot(index='sample_id', columns='feature', values=abundance).reindex(
        index=samples, columns=kept).fillna(0.0)

    clr_df = np.log(abund_df + pc).sub(mean_log.reindex(samples), axis=0)

    return abund_df, clr_df, info_D, label_D, lineage_out_D


class Correlate_features_mixin:
    '''correlate_features process; mixin of Process_plot.'''

    # ------------------------------------------------------------------ parameters

    def _Cf_param(self, name, default):

        value = getattr(self.process_S.process.parameters, name, default)

        if value is None or (isinstance(value, str) and value.strip() in ('', 'default')):
            return default

        return value.strip() if isinstance(value, str) else value

    def _Cf_bool(self, name, default):

        value = self._Cf_param(name, default)

        if isinstance(value, str):
            return value.lower() in ('true', '1', 'yes')

        return bool(value)

    def _Cf_path(self, fp):

        fp = str(fp).strip()

        return fp if os.path.isabs(fp) else Get_project_path(self.project_root_FP, fp)

    def _Cf_load(self, root_param, dataframe_param):
        '''Return (df, companion_D, stem, parquet_fpn) of a selected Parquet, or None (error printed).'''

        root = self._Cf_param(root_param, '')

        if not root:

            print('    ❌ ERROR: %s is required' % root_param)

            return None

        root = self._Cf_path(root)

        if not os.path.exists(root):

            print('    ❌ ERROR: %s not found: %s' % (root_param, root))

            return None

        fpn = _resolve_dataframe(root, self._Cf_param(dataframe_param, 'raw'))

        if fpn is None:
            return None

        df, _ = Read_parquet_with_units(fpn)

        companion_D = {}

        companion_fpn = os.path.splitext(fpn)[0] + '.json'

        if os.path.exists(companion_fpn):

            with open(companion_fpn) as f:
                companion_D = json.load(f)

        return df, companion_D, os.path.splitext(os.path.basename(fpn))[0], fpn

    def _Cf_columns(self, df, raw):
        '''Numeric columns of df named in raw (names or glob patterns; empty = all numeric non-key columns).'''

        tokens = self._Parse_chemometrics_array(raw)

        candidates = [c for c in df.columns if c not in SKIP_COLS and not str(c).startswith(FLAG_PREFIXES)
                      and pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool]

        if not tokens:
            return candidates

        columns = []

        for token in tokens:

            hits = [c for c in candidates if fnmatchcase(str(c), token)] if any(ch in token for ch in '*?[') \
                else ([token] if token in candidates else [])

            if not hits:
                print('    ⚠️  "%s" not found as a numeric column — skipped' % token)

            columns.extend(c for c in hits if c not in columns)

        return columns

    # ------------------------------------------------------------------ feature tables

    def _Cf_taxa(self, df, sample_ids, rank, abundance, min_prevalence, pseudocount):
        '''Taxa_tables, keeping the lineage per taxon (self.cf_lineage_D) for the output table.'''

        taxa = Taxa_tables(df, sample_ids, rank, abundance, min_prevalence, pseudocount)

        if taxa is None:
            return None

        self.cf_lineage_D = taxa[4]

        return taxa[:4]

    # ------------------------------------------------------------------ main

    def _Correlate_features(self):

        p = self.process_S.process.parameters

        methods = [m for m in ('spearman', 'pearson') if self._Cf_bool(m, True)]

        if not methods:

            print('    ❌ ERROR: set spearman and/or pearson to true')

            return

        primary = methods[0]

        min_n = int(self._Cf_param('min_n', 10))

        alpha = float(self._Cf_param('alpha', 0.05))

        fdr = str(self._Cf_param('fdr', 'bh')).lower()

        top_n = int(self._Cf_param('top_n', 10))

        positive_first = self._Cf_bool('positive_correlations_first', False)

        positive_only = self._Cf_bool('positive_only', False)

        test_size = float(self._Cf_param('test_size', 0.2) or 0)

        show, save = self._Cf_bool('show', True), self._Cf_bool('save', False)

        # ---- target: mean per sample ----
        loaded = self._Cf_load('target_root_fp', 'target_dataframe')

        if loaded is None:
            return

        t_df, t_companion_D, t_stem, _ = loaded

        targets = self._Cf_columns(t_df, getattr(p, 'target_array', ''))

        if not targets:

            print('    ❌ ERROR: no numeric target columns in %s' % t_stem)

            return

        target_df = t_df.groupby('sample_id')[targets].mean()

        target_df = target_df[target_df.notna().any(axis=1)]

        if test_size > 0:

            mask, _ = Holdout_test_mask(target_df.reset_index(), test_size)

            # The test samples are stored in the json: Holdout_test_mask ranks the hashes of the samples passed in,
            # so a later data set with another sample set gets another split - Part 2 must reuse these ids
            test_ids = [int(i) for i in target_df.index[mask]]

            target_df = target_df.loc[~mask]

            holdout_txt = 'holdout %.0f%%' % (100 * test_size)

        else:
            holdout_txt = 'no holdout'

            test_ids = []

        # ---- features ----
        loaded = self._Cf_load('feature_root_fp', 'feature_dataframe')

        if loaded is None:
            return

        f_df, f_companion_D, f_stem, _ = loaded

        is_taxa = f_companion_D.get('role') == 'edna_asv' or {'asv_key', 'lineage'} <= set(f_df.columns)

        self.cf_lineage_D = {}

        info_D = {}

        if is_taxa:

            rank = str(self._Cf_param('taxon_rank', 'asv')).lower()

            if rank not in TAXON_RANKS:

                print('    ❌ ERROR: taxon_rank <%s> - use %s' % (rank, ', '.join(TAXON_RANKS)))

                return

            taxa = self._Cf_taxa(f_df, set(target_df.index), rank, self._Cf_param('abundance', 'rel_abundance'),
                                 float(self._Cf_param('min_prevalence', 0.2)), self._Cf_param('clr_pseudocount', 0))

            if taxa is None:
                return

            abund_df, clr_df, info_D, label_D = taxa

            feature_D = {'spearman': abund_df, 'pearson': clr_df}

            features = list(abund_df.columns)

            pipeline = f_companion_D.get('method_pipeline', f_stem)

            group_txt = '%s taxa at rank %s (%d of %d present in >= %.0f%% of %d eDNA samples)' % (
                pipeline, rank, info_D['n_taxa_kept'], info_D['n_taxa'],
                100 * float(self._Cf_param('min_prevalence', 0.2)), info_D['n_edna_samples'])

        else:

            rank = ''

            features = self._Cf_columns(f_df, getattr(p, 'feature_array', ''))

            features = [c for c in features if c not in targets]

            # exclude_feature_array: names or glob patterns never correlated (e.g. covered by another run)
            excluded = self._Parse_chemometrics_array(getattr(p, 'exclude_feature_array', ''))

            if excluded:

                n_before = len(features)

                features = [c for c in features if not any(fnmatchcase(str(c), pat) for pat in excluded)]

                print('    Excluded by exclude_feature_array: %d features' % (n_before - len(features)))

            if not features:

                print('    ❌ ERROR: no numeric feature columns in %s' % f_stem)

                return

            wide = f_df.groupby('sample_id')[features].mean()

            feature_D = {m: wide for m in methods}

            label_D = {c: c for c in features}

            group_txt = '%d features from %s' % (len(features), f_stem)

        # ---- correlate: pairwise per target and method ----
        rows = []

        for target in targets:

            y_all = target_df[target].dropna()

            for method in methods:

                X = feature_D[method].reindex(y_all.index)

                if is_taxa:
                    # samples without eDNA are missing, not zero
                    X = X[X.index.isin(feature_D[method].index)]

                y = y_all.reindex(X.index)

                r, pv, n = Correlate(y.values, X.values, method)

                tested = n >= min_n

                pv = np.where(tested, pv, np.nan)

                q = Bh_fdr(pv) if fdr == 'bh' else pv.copy()

                for j, feature in enumerate(features):
                    rows.append((target, feature, method, r[j] if tested[j] else np.nan, pv[j], q[j], int(n[j])))

        long_res = pd.DataFrame(rows, columns=['target', 'feature', 'method', 'r', 'p', 'q', 'n'])

        res = long_res.pivot(index=['target', 'feature'], columns='method', values=['r', 'p', 'q', 'n'])

        res.columns = ['%s_%s' % (v, m) for v, m in res.columns]

        res = res.reset_index()

        res['label'] = res['feature'].map(label_D)

        if self.cf_lineage_D:
            res['lineage'] = res['feature'].map(self.cf_lineage_D)

        res['significant'] = res['q_%s' % primary] < alpha

        # Ranking key: |r| (strongest first, either sign), or with positive_correlations_first the signed r
        # (highest positive first, through no correlation, to the most negative last)
        res['abs_r'] = res['r_%s' % primary] if positive_first else res['r_%s' % primary].abs()

        res = res[res['n_%s' % primary].fillna(0) >= min_n]

        res = res.sort_values(['target', 'significant', 'abs_r'], ascending=[True, False, False])

        res['rank'] = np.nan

        selected_D = {}

        for target in targets:

            sig = res[(res['target'] == target) & res['significant']]

            # positive_only: negative correlations stay in the csv (significant, but no rank) and are never selected
            if positive_only:
                sig = sig[sig['r_%s' % primary] > 0]

            chosen = sig if top_n <= 0 else sig.head(top_n)

            res.loc[chosen.index, 'rank'] = np.arange(1, len(chosen) + 1)

            selected_D[target] = [{'feature': f, 'label': label_D[f], 'r': round(float(r_), 4),
                                   'q': float(q_), 'n': int(n_)} for f, r_, q_, n_ in
                                  zip(chosen['feature'], chosen['r_%s' % primary], chosen['q_%s' % primary],
                                      chosen['n_%s' % primary])]

        # ---- report ----
        report = str(self._Cf_param('report', 'auto')).lower()

        if report == 'auto':
            report = 'matrix' if len(features) <= MATRIX_MAX_FEATURES else 'top'

        output_name = self._Cf_param('output_name', '%s__%s%s' % (t_stem, f_stem, '_%s' % rank if rank else ''))

        out_dir = self._Cf_path(self._Cf_param('output_root_fp', './data/correlation'))

        if save:
            os.makedirs(out_dir, exist_ok=True)

        ann = '%s; %s; min_n %d; %s q < %.2f (%s)' % (group_txt, holdout_txt, min_n, primary, alpha,
                                                       'Benjamini-Hochberg' if fdr == 'bh' else 'no FDR')

        print('    %s vs %s' % (t_stem, group_txt))

        print('    %s' % ann)

        for target in targets:

            sub = res[res['target'] == target]

            n_rng = sub['n_%s' % primary]

            n_sig = int(sub['significant'].sum())

            n_pos = int((sub['significant'] & (sub['r_%s' % primary] > 0)).sum())

            print('\n    %s: n %s, %d tested, %s' % (
                target, '%d-%d' % (n_rng.min(), n_rng.max()) if len(sub) else '-', len(sub),
                '%d significant %s' % (n_pos, 'positive' if n_pos == 1 else 'positives') if positive_only
                else '%d significant [%s]' % (n_sig, Plural(n_pos, 'positive'))))

            show_df = sub if report == 'matrix' else sub[sub['rank'].notna()]

            for _, row in show_df.iterrows():

                txt = '  '.join('%s r %+.2f q %.3g' % (m[:2], row['r_%s' % m], row['q_%s' % m]) for m in methods)

                print('        %s %-45s n %3d  %s' % ('*' if row['significant'] else ' ', str(row['label'])[:45],
                                                    row['n_%s' % primary], txt))

        if report == 'matrix':
            self._Cf_plot_matrix(res, targets, features, label_D, methods, alpha, primary, ann, t_stem, f_stem,
                                 show, save, out_dir, output_name)
        else:
            self._Cf_plot_top(res, targets, methods, primary, ann, f_stem, show, save, out_dir, output_name,
                              positive_only)

        if save:

            csv_fpn = os.path.join(out_dir, '%s.csv' % output_name)

            res.drop(columns='abs_r').to_csv(csv_fpn, index=False, float_format='%.6g')

            Dump_json(os.path.join(out_dir, '%s.json' % output_name), {
                'process': 'correlate_features',
                'target': t_stem, 'feature': f_stem, 'targets': targets,
                'feature_root_fp': str(self._Cf_param('feature_root_fp', '')),
                'feature_dataframe': str(self._Cf_param('feature_dataframe', 'raw')),
                'feature_role': 'edna_asv' if is_taxa else f_companion_D.get('role', 'indicator'),
                'method_pipeline': f_companion_D.get('method_pipeline', '') if is_taxa else '',
                'methods': methods, 'primary_method': primary, 'taxon_rank': rank,
                'abundance': self._Cf_param('abundance', 'rel_abundance') if is_taxa else '',
                'min_prevalence': float(self._Cf_param('min_prevalence', 0.2)) if is_taxa else None,
                'test_size': test_size, 'min_n': min_n, 'alpha': alpha, 'fdr': fdr, 'top_n': top_n,
                'positive_correlations_first': positive_first, 'positive_only': positive_only,
                'holdout': {'rule': 'Holdout_test_mask on the target samples (rows with any target value)',
                            'n_target_samples': len(target_df) + len(test_ids), 'n_test': len(test_ids),
                            'test_sample_ids': test_ids},
                'info': info_D, 'selected': selected_D}, verbose=self.verbose)

            if self.verbose >= 1:
                print('    Saved %s (+ .json)' % csv_fpn)

        self.cf_result_df = res

        return res

    # ------------------------------------------------------------------ plots

    def _Cf_plot_formats(self):
        """File formats of the saved plot from plot_format: png, pdf, svg or several (e.g. "png, pdf"); default png.
        Unknown formats are skipped with a warning."""

        raw = getattr(self.process_S.process.parameters, 'plot_format', '')

        formats = [f.lower().lstrip('.') for f in self._Parse_chemometrics_array(raw)] or ['png']

        unknown = [f for f in formats if f not in PLOT_FORMATS]

        if unknown:
            print('    ⚠️  Unknown plot_format %s - use %s' % (unknown, ', '.join(PLOT_FORMATS)))

        return [f for f in dict.fromkeys(formats) if f in PLOT_FORMATS] or ['png']

    def _Cf_finish(self, fig, show, save, out_dir, stem):

        if save:

            for fmt in self._Cf_plot_formats():

                fpn = os.path.join(out_dir, '%s.%s' % (stem, fmt))

                # dpi only affects raster output (png); pdf and svg are vector
                fig.savefig(fpn, dpi=150, bbox_inches='tight')

                if self.verbose >= 1:
                    print('    Plot saved: %s' % fpn)

        if show:
            plt.show()
        else:
            plt.close(fig)

    def _Cf_plot_matrix(self, res, targets, features, label_D, methods, alpha, primary, ann, t_stem, f_stem,
                        show, save, out_dir, output_name):
        '''Heatmap targets (rows) x features (columns) per method; r in the cells, * where q < alpha.'''

        cmap = plt.get_cmap(Resolve_colormap(self._Cf_param('colormap', DEFAULT_COLORMAP))).copy()

        cmap.set_bad('#dddddd')

        nt, nf = len(targets), len(features)

        width = max(6.0, 0.6 * nf + 4.0)

        fig, axes = plt.subplots(len(methods), 1, figsize=(width, (0.55 * nt + 2.6) * len(methods)), squeeze=False)

        idx = res.set_index(['target', 'feature'])

        for ax, method in zip(axes[:, 0], methods):

            mat = np.full((nt, nf), np.nan)

            star = np.zeros((nt, nf), dtype=bool)

            for i, t in enumerate(targets):

                for j, f in enumerate(features):

                    if (t, f) in idx.index:

                        mat[i, j] = idx.at[(t, f), 'r_%s' % method]

                        star[i, j] = idx.at[(t, f), 'q_%s' % method] < alpha

            im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=-1, vmax=1, aspect='auto')

            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='%s r' % method)

            n_txt = {}

            for t in targets:

                n = res.loc[res['target'] == t, 'n_%s' % primary]

                n_txt[t] = ('n=%d' % n.min() if n.min() == n.max() else 'n=%d-%d' % (n.min(), n.max())) if len(n) \
                    else 'n<min'

            ax.set_yticks(range(nt))

            ax.set_yticklabels(['%s (%s)' % (t, n_txt[t]) for t in targets], fontsize=9)

            ax.set_xticks(range(nf))

            ax.set_xticklabels([label_D[f] for f in features], rotation=90, fontsize=8)

            for i in range(nt):

                for j in range(nf):

                    v = mat[i, j]

                    if np.isnan(v):
                        continue

                    ax.text(j, i, '%.2f%s' % (v, '*' if star[i, j] else ''), ha='center', va='center', fontsize=7,
                            color='white' if abs(v) > 0.6 else 'black', fontweight='bold' if star[i, j] else 'normal')

            ax.set_title('%s: %s vs %s' % (method.capitalize(), t_stem, f_stem), fontsize=10)

        axes[-1, 0].set_xlabel(Wrap_to_figure(ann, fig, 7), fontsize=7)

        plt.tight_layout()

        self._Cf_finish(fig, show, save, out_dir, output_name)

    def _Cf_plot_top(self, res, targets, methods, primary, ann, f_stem, show, save, out_dir, output_name,
                     positive_only=False):
        '''Per target the selected (ranked) features as horizontal bars of r (primary method); the other method
        as a black dot. Every tested target gets a panel; one without selected features says so.

        Title: (n=x, y significant positives of z tested) with positive_only, else
        (n=x, y significant [m positives] of z tested); "positive" when the count is 1. The footer is wrapped to the
        figure width.'''

        chosen = res[res['rank'].notna()]

        plot_targets = [t for t in targets if (res['target'] == t).any()]

        if not plot_targets:

            print('\n    No target-feature pair tested — nothing to plot')

            return

        heights = [max(1, int((chosen['target'] == t).sum())) for t in plot_targets]

        fig, axes = plt.subplots(len(plot_targets), 1, figsize=(9, 0.32 * sum(heights) + 1.4 * len(plot_targets)),
                                 gridspec_kw={'height_ratios': heights}, squeeze=False)

        other = [m for m in methods if m != primary]

        legend_done = False

        for ax, target in zip(axes[:, 0], plot_targets):

            tested = res[res['target'] == target]

            sig = tested[tested['significant']]

            n_pos = int((sig['r_%s' % primary] > 0).sum())

            n = tested['n_%s' % primary]

            n_txt = '%d' % n.min() if n.min() == n.max() else '%d-%d' % (n.min(), n.max())

            if positive_only:
                count_txt = '%d significant %s' % (n_pos, 'positive' if n_pos == 1 else 'positives')
            else:
                count_txt = '%d significant [%s]' % (len(sig), Plural(n_pos, 'positive'))

            ax.set_title('%s (n=%s, %s of %d tested)' % (target, n_txt, count_txt, len(tested)), fontsize=9)

            ax.axvline(0, color='grey', linewidth=0.8)

            ax.set_xlim(-1, 1)

            sub = chosen[chosen['target'] == target].sort_values('rank', ascending=False)

            if sub.empty:

                ax.set_yticks([])

                ax.text(0, 0.5, 'no significant %scorrelation' % ('positive ' if positive_only else ''),
                        transform=ax.get_xaxis_transform(), ha='center', va='center', fontsize=8, color='grey')

                continue

            r = sub['r_%s' % primary].values

            pos = np.arange(len(sub))

            ax.barh(pos, r, color=[COLOR_POSITIVE if v > 0 else COLOR_NEGATIVE for v in r], height=0.7)

            if other:
                ax.plot(sub['r_%s' % other[0]].values, pos, 'o', color='black', markersize=3,
                        label='%s r' % other[0])

            ax.set_yticks(pos)

            ax.set_yticklabels([str(lbl)[:60] for lbl in sub['label']], fontsize=7)

            if other and not legend_done:

                ax.legend(fontsize=7, loc='lower right')

                legend_done = True

        axes[-1, 0].set_xlabel(Wrap_to_figure('%s r — %s\n%s' % (primary, f_stem, ann), fig, 7), fontsize=7)

        plt.tight_layout()

        self._Cf_finish(fig, show, save, out_dir, output_name)
