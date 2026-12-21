'''
Select process compile_model_data (root select_data, no database): builds the modelling Parquet of one target from
the outputs of identify_covariates and select_correlated, for regression_modeling.

Inputs:
- target_source     Parquet with the target column (e.g. bob_enzymes_good.parquet); rows averaged per sample_id
- samples_source    identify_covariates sample-set output {name}__{target}_samples.parquet: the rows (samples) and is_test
                    (the holdout of the correlation step); its json maps each covariate token to its members
- values_source     identify_covariates values file (role covariate_values, one column per {indicator}@{provision})
- selection_array   select_correlated jsons (e.g. eDNA features and other covariates); their selection for target
- correlation_root_fp  the correlate_features outputs named as groups in the selections; an eDNA taxa group gives
                    the edna_asv Parquet (feature_root_fp, feature_dataframe), taxon_rank, abundance and the clr
                    pseudocount

Features: the selected features of target that the sample set kept:
- a covariate key {indicator}@{provision} -> its values column
- an indicator name (an OR-group in the sample set) -> its members coalesced in member order (first with a value)
- an eDNA taxon (group with feature_role edna_asv) -> abundance at taxon_rank from the edna_asv Parquet, averaged
  over the observations of a sample (absent = 0); edna_transform clr (default) uses the centred log-ratio over all
  taxa of the rank of that sample (as correlate_features for Pearson), abundance the abundance itself
A selected feature that the sample-set step dropped, or that has no values, is reported and left out. The rest are ranked by
|r| of the selection and cut to max_features (-1 = auto: max(2, n_train // 5); 0 = all), so few samples get few
features.

Output: {output_root_fp}/{target with - for spaces}/{output_name}.parquet with the key columns, is_test, the target
and the features (units kept), and a companion json with covariate_array (regression_modeling covariate_array
["all"]), the source of each feature, n_train/n_test and the test sample ids. regression_modeling uses the is_test
column as its test set.

Created on 18 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import json

# Third-party imports
import numpy as np
import pandas as pd

# Application package imports
from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json

from src.ai4sh.parquet_units import Read_parquet_with_units, Save_parquet_with_units

from src.ai4sh.correlate_features import Taxa_tables

from src.ai4sh.machine_learning_preprocess import HOLDOUT_COLUMN

KEY_COLS = ('sample_id', 'sample_name', 'campaign_tag', 'sampling_log_tag', 'latitude_dd', 'longitude_dd',
            'profile_min', 'profile_max')

EDNA_TRANSFORMS = ('clr', 'abundance')


def Auto_max_features(n_train):
    '''Default feature cap for n_train training samples: one feature per five samples, at least two.'''

    return max(2, int(n_train) // 5)


def Rank_and_cap(features, max_features, n_train):
    '''features: list of dicts with r; returns (kept, cut, cap) ranked by |r|, cap as applied (0 = all).'''

    cap = Auto_max_features(n_train) if int(max_features) < 0 else int(max_features)

    ranked = sorted(features, key=lambda f: -abs(f['r'] if f['r'] is not None else 0.0))

    if cap <= 0:
        return ranked, [], 0

    return ranked[:cap], ranked[cap:], cap


def Coalesce(values_df, members):
    '''First member with a value, per row (member order); None if no member is a column.'''

    cols = [m for m in members if m in values_df.columns]

    if not cols:
        return None

    out = values_df[cols[0]].astype(float)

    for c in cols[1:]:
        out = out.fillna(values_df[c].astype(float))

    return out


class Compile_model_data_mixin:
    '''compile_model_data process; mixin of Process_select.'''

    def _Cmd_path(self, fp):

        fp = str(fp).strip()

        return fp if os.path.isabs(fp) or not self.project_root_FP else Get_project_path(self.project_root_FP, fp)

    def _Cmd_read(self, param):
        '''(df, units_D, companion_D) of a Parquet parameter, or None (error printed).'''

        raw = self._Param(param, '')

        if not raw:

            print('    ❌ ERROR: %s is required' % param)

            return None

        fpn = self._Cmd_path(raw)

        fpn = fpn if fpn.endswith('.parquet') else fpn + '.parquet'

        if not os.path.exists(fpn):

            print('    ❌ ERROR: %s not found: %s' % (param, fpn))

            return None

        df, units_D = Read_parquet_with_units(fpn)

        companion_D = {}

        if os.path.exists(fpn[:-8] + '.json'):

            with open(fpn[:-8] + '.json') as f:
                companion_D = json.load(f)

        return df, units_D, companion_D

    def _Cmd_taxa(self, group_meta, features, sample_ids, transform):
        '''Samples x taxa (the given features) of one eDNA group; None on error (printed).'''

        root = self._Cmd_path(group_meta.get('feature_root_fp', ''))

        fpn = os.path.join(root, str(group_meta.get('feature_dataframe', '')) + '.parquet')

        if not os.path.exists(fpn):

            print('    ❌ ERROR: edna_asv Parquet of the correlation not found: %s' % fpn)

            return None

        asv_df, _ = Read_parquet_with_units(fpn)

        rank = group_meta.get('taxon_rank', 'asv')

        abundance = group_meta.get('abundance', 'rel_abundance')

        pc = (group_meta.get('info') or {}).get('clr_pseudocount')

        taxa = Taxa_tables(asv_df, sample_ids, rank, abundance, 0.0, pc)

        if taxa is None:
            return None

        abund_df, clr_df = taxa[0], taxa[1]

        pc = taxa[2]['clr_pseudocount']

        # A selected taxon absent from all these samples: abundance 0; its clr is log(pc) minus the sample's mean log
        mean_log = np.log(abund_df.iloc[:, 0] + pc) - clr_df.iloc[:, 0]

        out = {}

        for f in features:

            if f in abund_df.columns:
                out[f] = clr_df[f] if transform == 'clr' else abund_df[f]
            else:
                out[f] = (np.log(pc) - mean_log) if transform == 'clr' else pd.Series(0.0, index=abund_df.index)

        return pd.DataFrame(out), pc, rank, abundance

    def _Compile_model_data(self):

        target = self._Param('target', '')

        if not target:

            print('    ❌ ERROR: target is required')

            return

        transform = (self._Param('edna_transform', 'clr') or 'clr').lower()

        if transform not in EDNA_TRANSFORMS:

            print('    ❌ ERROR: edna_transform <%s> - use %s' % (transform, ' or '.join(EDNA_TRANSFORMS)))

            return

        max_features = int(self._Param('max_features', -1) if self._Param('max_features', '') != '' else -1)

        # ---- inputs ----
        loaded = [self._Cmd_read(p) for p in ('target_source', 'samples_source', 'values_source')]

        if any(x is None for x in loaded):
            return

        (target_df, target_units, _), (samples_df, _, samples_meta), (values_df, values_units, _) = loaded

        if target not in target_df.columns:

            print('    ❌ ERROR: target "%s" not a column of target_source' % target)

            return

        if HOLDOUT_COLUMN not in samples_df.columns:

            print('    ❌ ERROR: samples_source has no %s column (an identify_covariates sample-set output?)' % HOLDOUT_COLUMN)

            return

        if samples_meta.get('target') not in (None, target):
            print('    ⚠️  samples_source was made for "%s", not "%s"' % (samples_meta.get('target'), target))

        token_D = samples_meta.get('covariates') or {}

        member_of = {m: tok for tok, members in token_D.items() for m in members}

        corr_root = self._Cmd_path(self._Param('correlation_root_fp', '') or './data/correlation')

        # ---- the selection of this target ----
        selected, group_meta = [], {}

        for fp in self._Parse_array('selection_array'):

            fpn = self._Cmd_path(fp)

            fpn = fpn if fpn.endswith('.json') else fpn + '.json'

            if not os.path.exists(fpn):

                print('    ❌ ERROR: selection not found: %s' % fpn)

                return

            with open(fpn) as f:
                sel_D = json.load(f)

            rows = (sel_D.get('selected') or {}).get(target, [])

            if not rows:
                print('    ⚠️  %s: nothing selected for %s' % (os.path.basename(fpn), target))

            for row in rows:

                group = row['group']

                if group not in group_meta:

                    g_fpn = os.path.join(corr_root, group + '.json')

                    if not os.path.exists(g_fpn):

                        print('    ❌ ERROR: correlation json of group %s not found: %s' % (group, g_fpn))

                        return

                    with open(g_fpn) as f:
                        group_meta[group] = json.load(f)

                selected.append(dict(row, source=os.path.basename(fpn)))

        if not selected:

            print('    ❌ ERROR: no features selected for %s in selection_array' % target)

            return

        # ---- samples: the sample-set rows, the target averaged per sample ----
        keys = [c for c in KEY_COLS if c in samples_df.columns]

        out_df = samples_df[keys + [HOLDOUT_COLUMN]].drop_duplicates('sample_id').reset_index(drop=True)

        out_df[HOLDOUT_COLUMN] = out_df[HOLDOUT_COLUMN].astype(bool)

        y = target_df.groupby('sample_id')[target].mean()

        out_df[target] = out_df['sample_id'].map(y).astype(float)

        n_no_target = int(out_df[target].isna().sum())

        if n_no_target:
            print('    ⚠️  %d sample(s) of samples_source without a %s value' % (n_no_target, target))

        sample_ids = out_df['sample_id'].tolist()

        values_df = values_df.drop_duplicates('sample_id').set_index('sample_id').reindex(sample_ids)

        # ---- features ----
        feature_cols, feature_D, dropped, edna = {}, {}, [], {}

        for row in selected:

            f, group = row['feature'], row['group']

            meta = group_meta[group]

            if f in feature_D:
                continue

            role = meta.get('feature_role') or ('edna_asv' if meta.get('taxon_rank') else 'indicator')

            if role == 'edna_asv':

                token = 'edna@%s' % meta.get('method_pipeline', '')

                if token not in token_D:

                    dropped.append((row, 'eDNA %s not in the sample set' % token))

                    continue

                edna.setdefault(group, []).append(row)

                continue

            token = f if f in token_D else member_of.get(f)

            if token is None:

                dropped.append((row, 'dropped by the sample-set step'))

                continue

            members = token_D[token] if f == token else [f]

            values = Coalesce(values_df, members)

            if values is None or values.isna().all():

                dropped.append((row, 'no values in values_source'))

                continue

            feature_cols[f] = values.values

            units = {values_units.get(m) for m in members if values_units.get(m)}

            feature_D[f] = {'group': group, 'kind': 'covariate', 'members': members, 'r': row.get('r'),
                            'q': row.get('q'), 'n': row.get('n'), 'unit': units.pop() if len(units) == 1 else None}

        for group, rows in edna.items():

            taxa = self._Cmd_taxa(group_meta[group], [r['feature'] for r in rows], sample_ids, transform)

            if taxa is None:
                return

            taxa_df, pc, rank, abundance = taxa

            taxa_df = taxa_df.reindex(sample_ids)

            for r in rows:

                feature_cols[r['feature']] = taxa_df[r['feature']].values

                feature_D[r['feature']] = {'group': group, 'kind': 'edna_taxon', 'label': r.get('label'),
                                           'pipeline': group_meta[group].get('method_pipeline'), 'rank': rank,
                                           'abundance': abundance, 'transform': transform,
                                           'clr_pseudocount': pc if transform == 'clr' else None,
                                           'r': r.get('r'), 'q': r.get('q'), 'n': r.get('n'), 'unit': None}

        # ---- rank and cap ----
        has_y = out_df[target].notna().values

        n_train = int((has_y & ~out_df[HOLDOUT_COLUMN].values).sum())

        n_test = int((has_y & out_df[HOLDOUT_COLUMN].values).sum())

        kept, cut, cap = Rank_and_cap([dict(v, feature=k) for k, v in feature_D.items()], max_features, n_train)

        print('    %s: %d samples (%d train, %d test), %d selected feature(s), %d available, %s' % (
            target, int(has_y.sum()), n_train, n_test, len(selected), len(feature_D),
            'all kept' if cap == 0 else 'max %d kept%s' % (cap, ' (auto: max(2, n_train // 5))' if max_features < 0 else '')))

        for row, why in dropped:
            print('        left out  %-32s %-44s %s' % (row['group'][:32], str(row.get('label') or row['feature'])[:44],
                                                        why))

        if cut and getattr(self, 'verbose', 1) < 2:
            print('        cut       %d feature(s) below the cap (listed at verbose 2 and in the json)' % len(cut))

        for f in (cut if getattr(self, 'verbose', 1) >= 2 else []):
            print('        cut       %-32s %-44s r %+.2f' % (f['group'][:32], str(f.get('label') or f['feature'])[:44],
                                                          f['r'] or 0.0))

        for f in kept:
            print('        kept      %-32s %-44s r %+.2f n %s' % (
                f['group'][:32], str(f.get('label') or f['feature'])[:44], f['r'] or 0.0, f['n']))

        if not kept:

            print('    ❌ ERROR: no feature left for %s' % target)

            return

        covariate_array = [f['feature'] for f in kept]

        for c in covariate_array:
            out_df[c] = feature_cols[c]

        n_missing = int(out_df[covariate_array].isna().any(axis=1).sum())

        if n_missing:
            print('    ⚠️  %d sample(s) without a value for every kept feature (regression_modeling skips them)'
                  % n_missing)

        # ---- save ----
        out_root = self._Cmd_path(self._Param('output_root_fp', '') or './data/model')

        out_dir = os.path.join(out_root, target.replace(' ', '-'))

        output_name = self._Param('output_name', '') or 'model_data'

        os.makedirs(out_dir, exist_ok=True)

        units_D = {target: target_units.get(target)}

        units_D.update({c: feature_D[c]['unit'] for c in covariate_array})

        fpn = os.path.join(out_dir, output_name + '.parquet')

        Save_parquet_with_units(out_df, fpn, units_D)

        Dump_json(os.path.join(out_dir, output_name + '.json'), {
            'process': 'compile_model_data', 'role': 'model_data', 'target': target,
            'target_source': self._Param('target_source', ''), 'samples_source': self._Param('samples_source', ''),
            'values_source': self._Param('values_source', ''), 'selection_array': self._Parse_array('selection_array'),
            'edna_transform': transform, 'max_features': max_features, 'feature_cap': cap,
            'n_samples': int(has_y.sum()), 'n_train': n_train, 'n_test': n_test,
            'test_sample_ids': out_df.loc[out_df[HOLDOUT_COLUMN], 'sample_id'].tolist(),
            'covariate_array': covariate_array,
            'features': {c: feature_D[c] for c in covariate_array},
            'left_out': [{'feature': r['feature'], 'group': r['group'], 'reason': why} for r, why in dropped],
            'cut': [f['feature'] for f in cut]})

        print('    Saved %s (%d rows, %d features) + .json' % (fpn, len(out_df), len(covariate_array)))
