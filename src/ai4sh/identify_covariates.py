'''
Select process identify_covariates (root select_data): which covariates are available for the samples of a target
(e.g. the enzyme activity rates), how many samples they share with the target, and - for a chosen set - how many
samples have all of them, with a search for the covariates to drop when that is too few.

The database is queried once per data kind (SOURCE_KINDS: measurement, classification, spectra, edna) for the target
samples; the unfiltered rows are saved as {output_name}_presence.parquet and reused while scope, targets, kinds and the
exclude flags are unchanged (query_hash in {output_name}_presence.json). The provider/provision/method/indicator
filters and the feature key are applied to these rows, so changing them needs no new query. Every further step works
on the resulting boolean presence matrix (sample x feature), without the database.

Feature key: {indicator}@{source}, source by feature_level: provision (tag, default), provider (alias or name) or
indicator (no @, all provisions merged). Spectra are spectra@{provision}, eDNA edna@{method pipeline}. The same
indicator from two laboratories is two features (ph-h2o@lab-a, ph-h2o@lab-b).

Two steps, set by covariate_array:
- empty    overview: per feature the number of samples shared with each target (csv + printed)
- filled   sample set: the chosen covariates (+ required_array) - names, glob patterns (expanded to separate features)
           or lists (OR-groups: present when any member is present, e.g. the same indicator from two laboratories).
           Joint n per target; below min_samples, greedy backward elimination (Greedy_drop) drops the covariate
           whose removal gains most samples, never a required one, and the whole path is reported. The final sample
           set is saved as {output_name}__{target}_samples.parquet (sample_id + key columns + is_test), usable as
           sample_source of the select processes.

Below-DL and uncertain covariate values (observation_measurement.below_dl / uncertain) are left out by default
(exclude_below_dl, exclude_uncertain true): they count as absent and do not enter the values.

Holdout: holdout_source (a correlate_features json) gives the test sample ids (holdout.test_sample_ids); the joint n
is reported as train/test and the samples parquet flags is_test, so later modelling keeps the same test set.

match_level: only sample (covariates on the same sample_id) is implemented; site/location matching is to be added in
_Match_key.

Created on 18 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import json
import hashlib
from fnmatch import fnmatchcase

# Third-party imports
import numpy as np
import pandas as pd

# Application package imports
from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json

from src.ai4sh.parquet_units import Save_parquet_with_units, Read_parquet_with_units

SOURCE_KINDS = ('measurement', 'classification', 'spectra', 'edna')

FEATURE_LEVELS = ('provision', 'provider', 'indicator')

MATCH_LEVELS = ('sample',)

DEFAULT_MIN_SAMPLES = 30

PRESENCE_COLUMNS = ['sample_id', 'indicator_name', 'indicator_alias', 'provision_tag', 'provision_name',
                    'provision_alias', 'provider_name', 'provider_alias', 'method']

# Columns of a target_source never taken as target (keys, flags)
TARGET_SKIP_COLS = ('sample_id', 'sample_name', 'campaign_tag', 'sampling_log_tag', 'campaign_name', 'dataset_tag',
                    'latitude_dd', 'longitude_dd', 'profile_min', 'profile_max', 'observation_id',
                    'observation_log_name', 'observation_log_tag', 'provision_serial_nr', 'subsample', 'replicate',
                    'observed_at')


def Greedy_drop(presence, covariates, required=(), min_n=DEFAULT_MIN_SAMPLES):
    '''Greedy backward elimination of covariates until at least min_n samples have all of them.

    presence: boolean DataFrame (samples x covariates). covariates: the columns to start from; required: columns
    never dropped. At each step the covariate whose removal gives the most samples with all remaining covariates is
    dropped (ties: the one present in fewest samples). The path continues until only required covariates remain,
    so the whole trade-off is shown.

    Returns (path, stop): path = list of {step, dropped, n, covariates}; step 0 is the start. stop = index in path of
    the first step with n >= min_n, or None if never reached.
    '''
    left = list(covariates)

    def joint(cols):
        return int(presence[cols].all(axis=1).sum()) if cols else int(len(presence))

    single = presence[left].sum() if left else pd.Series(dtype=int)

    path = [{'step': 0, 'dropped': None, 'n': joint(left), 'covariates': list(left)}]

    droppable = [c for c in left if c not in required]

    while droppable:

        best = max(droppable, key=lambda c: (joint([x for x in left if x != c]), -int(single[c])))

        left.remove(best)

        droppable.remove(best)

        path.append({'step': len(path), 'dropped': best, 'n': joint(left), 'covariates': list(left)})

    stop = next((i for i, s in enumerate(path) if s['n'] >= min_n), None)

    return path, stop


class Identify_covariates_mixin:
    '''identify_covariates process; mixin of Process_select.'''

    # ------------------------------------------------------------------ helpers

    def _Ic_path(self, fp):

        return fp if os.path.isabs(fp) or not self.project_root_FP else Get_project_path(self.project_root_FP, fp)

    def _Ic_raw_array(self, parameter):
        '''Array parameter keeping nested lists (OR-groups); a csv string gives a flat list.'''

        raw = getattr(self.process_S.process.parameters, parameter, '')

        if isinstance(raw, list):
            return [x for x in raw if x not in ('', None, [])]

        return self._Parse_array(parameter)

    def _Match_key(self, df):
        '''The key covariates are matched on. Only sample (sample_id) is implemented; site/location matching
        (e.g. sampling_log + location or plot) is to be added here.'''

        return df['sample_id']

    def _Ic_targets(self, scope_D):
        '''Return a boolean DataFrame (sample_id index x target) of the target samples, or None.

        From target_source (a selected Parquet; rows with a value per target column, averaged per sample by the
        presence) or else from target_array indicators in the database.
        '''
        source = self._Param('target_source')

        targets = self._Parse_array('target_array')

        if source:

            fpn = self._Ic_path(source if source.endswith('.parquet') else source + '.parquet')

            if not os.path.exists(fpn):

                print('    ❌ ERROR: target_source not found: %s' % fpn)

                return None

            df, _ = Read_parquet_with_units(fpn)

            columns = targets or [c for c in df.columns if c not in TARGET_SKIP_COLS
                                  and not str(c).startswith(('below_dl__', 'uncertain__', 'class_'))
                                  and pd.api.types.is_numeric_dtype(df[c]) and df[c].dtype != bool]

            missing = [c for c in columns if c not in df.columns]

            if missing:

                print('    ❌ ERROR: target column(s) not in %s: %s' % (fpn, missing))

                return None

            present = df[columns].notna()

            present['sample_id'] = self._Match_key(df)

            target_df = present.groupby('sample_id').any()

        else:

            if not targets:

                print('    ❌ ERROR: give target_array (indicators) or target_source (a selected Parquet)')

                return None

            features, not_found = self._Resolve_features(targets)

            if not_found:

                print('    ❌ ERROR: target indicator(s) not found: %s' % not_found)

                return None

            label_D = {f['id']: f['label'] for f in features if f['kind'] == 'measurement'}

            recs = self.pg_ai4sh_C._Retrieve_measurements_for_scope(scope_D, list(label_D), self.pg_session_C)

            if not recs:

                print('    ⚠️  No target values in scope')

                return None

            long_df = pd.DataFrame([(r[0], label_D[r[1]]) for r in recs if r[2] is not None],
                                   columns=['sample_id', 'target']).drop_duplicates()

            target_df = pd.crosstab(long_df['sample_id'], long_df['target']).astype(bool)

            target_df = target_df[[t for t in targets if t in target_df.columns]]

        if scope_D.get('sample_ids'):
            target_df = target_df[target_df.index.isin(scope_D['sample_ids'])]

        target_df = target_df[target_df.any(axis=1)]

        return target_df if len(target_df) else None

    def _Ic_filters(self):
        '''The filter parameters, lowercased.'''

        return {p: [v.lower() for v in self._Parse_array(p)] for p in
                ('provider_array', 'provision_array', 'analysis_method_array', 'indicator_array',
                 'exclude_indicator_array')}

    def _Ic_query(self, scope_D, target_df, kinds, exclude_D):
        '''Query the presence rows of every kind for the target samples, unfiltered (the filters and the feature key
        are applied by _Ic_filter, so changing them needs no new query).'''

        scope_D = dict(scope_D, sample_ids=[int(i) for i in target_df.index])

        from src.ai4sh.select import MISSING_VALUE_CODES

        frames = []

        for kind in kinds:

            recs = self.pg_ai4sh_C._Retrieve_presence_for_scope(scope_D, kind, self.pg_session_C,
                                                                 sorted(MISSING_VALUE_CODES), **exclude_D)

            if recs:

                df = pd.DataFrame(recs, columns=PRESENCE_COLUMNS)

                df['kind'] = kind

                frames.append(df)

            if self.verbose:
                print('    %-15s %d sample/feature rows' % (kind, len(recs)))

        if not frames:
            return pd.DataFrame(columns=PRESENCE_COLUMNS + ['kind'])

        return pd.concat(frames, ignore_index=True)

    def _Ic_filter(self, df, feature_level, filter_D):
        '''Apply the provider/provision/method/indicator filters to the raw presence rows and add the feature key.
        Returns the long presence DataFrame (one row per sample and feature).'''

        if df.empty:
            return df.assign(indicator=[], source=[], feature=[])

        df = df.copy()

        lower = lambda col: df[col].fillna('').astype(str).str.lower()

        def match(values, cols):
            if not values:
                return pd.Series(True, index=df.index)
            hit = pd.Series(False, index=df.index)
            for col in cols:
                hit |= lower(col).isin(values)
            return hit

        keep = match(filter_D['provider_array'], ['provider_name', 'provider_alias'])

        keep &= match(filter_D['provision_array'], ['provision_tag', 'provision_name', 'provision_alias'])

        keep &= match(filter_D['analysis_method_array'], ['method'])

        keep &= match(filter_D['indicator_array'], ['indicator_name', 'indicator_alias'])

        if filter_D['exclude_indicator_array']:
            keep &= ~(lower('indicator_name').isin(filter_D['exclude_indicator_array']) |
                      lower('indicator_alias').isin(filter_D['exclude_indicator_array']))

        df = df[keep].copy()

        df['indicator'] = df['indicator_alias'].where(df['indicator_alias'].notna() & (df['indicator_alias'] != ''),
                                                      df['indicator_name'])

        if feature_level == 'provision':
            df['source'] = df['provision_tag'].fillna('unknown')
        elif feature_level == 'provider':
            df['source'] = df['provider_alias'].where(df['provider_alias'].notna() & (df['provider_alias'] != ''),
                                                      df['provider_name']).fillna('unknown')
        else:
            df['source'] = ''

        # spectra and eDNA always carry their provision/pipeline: they are not one data set across instruments
        always = df['kind'].isin(['spectra', 'edna'])

        df.loc[always, 'source'] = df.loc[always, 'provision_tag'].fillna('unknown')

        df['feature'] = np.where(df['source'] != '', df['indicator'] + '@' + df['source'], df['indicator'])

        return df

    def _Ic_expand(self, entries, features):
        '''Resolve covariate entries to covariates: {name: [member features]}.

        A string is a feature key, a glob (expanded to one covariate per feature) or an indicator name or alias
        without @ (an OR-group of all provisions of that indicator, e.g. as listed by select_correlated); a list is an
        OR-group (its members may be any of these).'''

        indicator_D = getattr(self, 'sc_indicator_D', {})

        def expand(token):
            token = str(token).strip()
            if any(ch in token for ch in '*?['):
                return [f for f in features if fnmatchcase(f, token)]
            if token in features:
                return [token]
            if '@' not in token:
                return [f for f in indicator_D.get(token.lower(), []) if f in features]
            return []

        def is_indicator(token):
            token = str(token).strip()
            return token not in features and '@' not in token and not any(ch in token for ch in '*?[') \
                and token.lower() in indicator_D

        covariates, unknown = {}, []

        for entry in entries:

            if isinstance(entry, list):

                members = []

                for token in entry:
                    hits = expand(token)
                    if not hits:
                        unknown.append(str(token))
                    members.extend(h for h in hits if h not in members)

                if members:
                    covariates[' | '.join(members)] = members

            else:

                hits = expand(entry)

                if not hits:
                    unknown.append(str(entry))

                elif is_indicator(entry):
                    covariates.setdefault(str(entry).strip(), hits)

                else:
                    for h in hits:
                        covariates.setdefault(h, [h])

        return covariates, unknown

    # ------------------------------------------------------------------ main

    def _Identify_covariates(self):

        match_level = (self._Param('match_level', 'sample') or 'sample').lower()

        if match_level not in MATCH_LEVELS:

            print('    ❌ ERROR: match_level <%s> not implemented yet (available: %s)' % (
                match_level, ', '.join(MATCH_LEVELS)))

            return

        feature_level = (self._Param('feature_level', 'provision') or 'provision').lower()

        if feature_level not in FEATURE_LEVELS:

            print('    ❌ ERROR: feature_level <%s> - use %s' % (feature_level, ', '.join(FEATURE_LEVELS)))

            return

        kinds = [k.lower() for k in self._Parse_array('kind_array')] or list(SOURCE_KINDS)

        unknown = [k for k in kinds if k not in SOURCE_KINDS]

        if unknown:

            print('    ❌ ERROR: kind_array %s - use %s' % (unknown, ', '.join(SOURCE_KINDS)))

            return

        min_samples = self._Param('min_samples', DEFAULT_MIN_SAMPLES)

        min_samples = int(min_samples) if str(min_samples).strip() not in ('', 'default') else DEFAULT_MIN_SAMPLES

        scope_D = self._Resolve_scope()

        if not scope_D:
            return

        target_df = self._Ic_targets(scope_D)

        if target_df is None:
            return

        targets = list(target_df.columns)

        # ---- output paths ----
        root_fp = self._Param('output_root_fp', 'default')

        root_fp = self._Ic_path('./data' if root_fp in ('', 'default') else root_fp)

        sub_fp = self._Param('output_sub_fp', 'default')

        out_dir = os.path.join(root_fp, 'identify' if sub_fp in ('', 'default') else sub_fp)

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):
            output_name = 'covariates_%s' % '-'.join(t.split()[0] for t in targets)[:60]

        os.makedirs(out_dir, exist_ok=True)

        stem = os.path.join(out_dir, output_name)

        # ---- presence matrix (cached while the query is unchanged) ----
        filter_D = self._Ic_filters()

        # below-DL / uncertain covariate values: left out by default (as in the good enzyme selection)
        exclude_D = {flag: self._Param_bool(flag) if getattr(self.process_S.process.parameters, flag, None)
                     is not None else True for flag in ('exclude_below_dl', 'exclude_uncertain')}

        # The DB query depends only on scope, targets, kinds and the exclude flags; the filters and the feature key
        # are applied to the stored rows, so changing them needs no new query
        query_D = {'scope': [scope_D['dataset'][2], (scope_D['campaign'] or [None, None, ''])[2],
                             (scope_D['sampling_log'] or [None, None, ''])[2], scope_D.get('profile'),
                             scope_D['sample_names'], scope_D['sample_filter']],
                   'targets': sorted(int(i) for i in target_df.index), 'kinds': kinds, 'match_level': match_level,
                   'exclude': exclude_D}

        query_hash = hashlib.md5(json.dumps(query_D, sort_keys=True, default=str).encode()).hexdigest()[:12]

        # the values depend also on the filters and the feature key (they select the columns)
        values_hash = hashlib.md5(json.dumps([query_hash, filter_D, feature_level], sort_keys=True,
                                             default=str).encode()).hexdigest()[:12]

        presence_fpn, info_fpn = stem + '_presence.parquet', stem + '_presence.json'

        reuse = False

        if os.path.exists(presence_fpn) and os.path.exists(info_fpn) and not self.process_S.process.overwrite:

            with open(info_fpn) as f:
                reuse = json.load(f).get('query_hash') == query_hash

        if reuse:

            raw_df = pd.read_parquet(presence_fpn)

            print('    Presence reused (same query): %s' % presence_fpn)

        else:

            print('    Querying %s for %d target samples' % (', '.join(kinds), len(target_df)))

            raw_df = self._Ic_query(scope_D, target_df, kinds, exclude_D)

            raw_df.to_parquet(presence_fpn, index=False)

            Dump_json(info_fpn, {'query_hash': query_hash, 'query': query_D}, verbose=self.verbose)

        long_df = self._Ic_filter(raw_df, feature_level, filter_D)

        presence = pd.crosstab(long_df['sample_id'], long_df['feature']).astype(bool) if len(long_df) \
            else pd.DataFrame(index=pd.Index([], name='sample_id'))

        presence = presence.reindex(target_df.index, fill_value=False)

        features = list(presence.columns)

        # ---- holdout ----
        test_ids = set()

        holdout_source = self._Param('holdout_source')

        if holdout_source:

            fpn = self._Ic_path(holdout_source)

            if not os.path.exists(fpn):

                print('    ❌ ERROR: holdout_source not found: %s' % fpn)

                return

            with open(fpn) as f:
                test_ids = set(int(i) for i in json.load(f).get('holdout', {}).get('test_sample_ids', []))

            if not test_ids:
                print('    ⚠️  holdout_source has no holdout.test_sample_ids — no test split reported')

        is_test = pd.Series(target_df.index.isin(test_ids), index=target_df.index)

        def n_txt(mask):
            n = int(mask.sum())
            return '%d (train %d, test %d)' % (n, int((mask & ~is_test).sum()), int((mask & is_test).sum())) \
                if test_ids else '%d' % n

        print('\n    Target samples: %s' % ', '.join('%s %s' % (t, n_txt(target_df[t])) for t in targets))

        # indicator name or alias (lowercase) -> its features, for tokens without @
        self.sc_indicator_D = {}

        for col in ('indicator_name', 'indicator_alias'):
            for name, group in long_df.dropna(subset=[col]).groupby(long_df[col].dropna().str.lower()):
                self.sc_indicator_D.setdefault(name, [])
                self.sc_indicator_D[name].extend(f for f in group['feature'].unique()
                                                 if f not in self.sc_indicator_D[name])

        entries = self._Ic_raw_array('covariate_array')

        if not entries:

            self._Ic_overview(long_df, presence, target_df, targets, min_samples, stem, n_txt)

            if self._Param_bool('save_values') if getattr(self.process_S.process.parameters, 'save_values', None) \
                    is not None else True:
                self._Ic_values(scope_D, target_df, long_df, feature_level, kinds, stem, values_hash, exclude_D)
        else:
            self._Ic_sample_set(entries, presence, target_df, targets, features, min_samples, stem, n_txt, is_test,
                             scope_D, query_hash)

    # ------------------------------------------------------------------ step 1

    def _Ic_overview(self, long_df, presence, target_df, targets, min_samples, stem, n_txt):
        '''Per feature the samples shared with each target; printed grouped by kind and saved as csv.'''

        if presence.empty or not len(presence.columns):

            print('    ⚠️  No covariates found for the target samples with these filters')

            return

        def joined(values):
            return ', '.join(sorted({str(v) for v in values if isinstance(v, str) and v}))

        meta_df = long_df.assign(provider=long_df['provider_alias'].where(
            long_df['provider_alias'].fillna('') != '', long_df['provider_name']))

        # a feature merged over provisions (feature_level indicator) lists all its providers/provisions/methods
        meta = meta_df.groupby('feature').agg({'kind': 'first', 'indicator_name': 'first', 'provider': joined,
                                               'provision_tag': joined, 'method': joined})

        rows = []

        for feature in presence.columns:

            m = meta.loc[feature]

            row = {'feature': feature, 'kind': m['kind'], 'indicator': m['indicator_name'],
                   'provider': m['provider'], 'provision': m['provision_tag'], 'method': m['method']}

            for t in targets:

                n = int((presence[feature] & target_df[t]).sum())

                row['n %s' % t] = n

                row['pct %s' % t] = round(100.0 * n / max(1, int(target_df[t].sum())), 1)

            rows.append(row)

        report = pd.DataFrame(rows)

        n_cols = ['n %s' % t for t in targets]

        report['n max'] = report[n_cols].max(axis=1)

        report = report.sort_values(['kind', 'n max', 'feature'], ascending=[True, False, True])

        report.drop(columns='n max').to_csv(stem + '_overlap.csv', index=False)

        print('\n    Covariates and samples shared with each target (⚠️ = below min_samples %d):' % min_samples)

        print('        %-50s %s' % ('feature', '  '.join('%8s' % t.split()[0][:8] for t in targets)))

        for kind, group in report.groupby('kind', sort=False):

            print('\n      %s (%d)' % (kind, len(group)))

            for _, r in group.iterrows():

                cells = '  '.join('%7d%s' % (r['n %s' % t], '⚠️' if r['n %s' % t] < min_samples else ' ')
                                  for t in targets)

                print('        %-50s %s' % (str(r['feature'])[:50], cells))

        print('\n    Saved %s' % (stem + '_overlap.csv'))

        print('    Next: list the covariates for the sample set in covariate_array (names, glob patterns or lists for '
              'OR-groups) and run again')

    # ------------------------------------------------------------------ values for correlation

    def _Ic_values(self, scope_D, target_df, long_df, feature_level, kinds, stem, query_hash, exclude_D):
        '''Save the numeric covariate values of the overview features as {stem}_values.parquet: sample_id + one
        column per feature {indicator}@{provision}, averaged per sample (input of correlate_features).

        Only measurement features and feature_level provision: one column = one provision = one unit.'''

        if 'measurement' not in kinds:
            return

        if feature_level != 'provision':

            print('    ⚠️  save_values needs feature_level provision (one column per provision and unit) - no values saved')

            return

        values_fpn, info_fpn = stem + '_values.parquet', stem + '_values.json'

        if os.path.exists(values_fpn) and os.path.exists(info_fpn) and not self.process_S.process.overwrite:

            with open(info_fpn) as f:

                if json.load(f).get('query_hash') == query_hash:

                    print('    Values reused (same query): %s' % values_fpn)

                    return

        from src.ai4sh.select import MISSING_VALUE_CODES

        features = set(long_df.loc[long_df['kind'] == 'measurement', 'feature'])

        recs = self.pg_ai4sh_C._Retrieve_values_for_scope(dict(scope_D, sample_ids=[int(i) for i in target_df.index]),
                                                          self.pg_session_C, sorted(MISSING_VALUE_CODES), **exclude_D)

        df = pd.DataFrame(recs, columns=['sample_id', 'indicator_name', 'indicator_alias', 'provision_tag', 'value'])

        indicator = df['indicator_alias'].where(df['indicator_alias'].fillna('') != '', df['indicator_name'])

        df['feature'] = indicator + '@' + df['provision_tag'].fillna('unknown')

        df = df[df['feature'].isin(features)]

        df['value'] = pd.to_numeric(df['value'], errors='coerce')

        wide = df.pivot_table(index='sample_id', columns='feature', values='value', aggfunc='mean')

        wide.columns.name = None

        wide = wide.reset_index()

        Save_parquet_with_units(wide, values_fpn, {})

        Dump_json(info_fpn, {'role': 'covariate_values', 'query_hash': query_hash, 'n_samples': len(wide),
                             'features': [c for c in wide.columns if c != 'sample_id']}, verbose=self.verbose)

        print('    Saved values of %d covariates for %d samples: %s' % (wide.shape[1] - 1, len(wide), values_fpn))

    # ------------------------------------------------------------------ step 2

    def _Ic_sample_set(self, entries, presence, target_df, targets, features, min_samples, stem, n_txt, is_test,
                    scope_D, query_hash):
        '''Joint n of the chosen covariates per target, greedy drop search below min_samples, save the samples.'''

        from src.ai4sh.select import KEY_COLUMNS

        covariates, unknown = self._Ic_expand(entries, features)

        required, unknown_req = self._Ic_expand(self._Ic_raw_array('required_array'), features)

        if unknown or unknown_req:
            print('    ⚠️  Not found among the features (see the overview csv): %s' % (unknown + unknown_req))

        for name, members in required.items():
            covariates.setdefault(name, members)

        if not covariates:

            print('    ❌ ERROR: none of the covariates found')

            return

        # one column per covariate; an OR-group is present when any member is
        cov_df = pd.DataFrame({name: presence[members].any(axis=1) for name, members in covariates.items()},
                              index=presence.index)

        keys_df = pd.DataFrame(self.pg_ai4sh_C._Retrieve_sample_keys_for_scope(
            dict(scope_D, sample_ids=[int(i) for i in target_df.index]), self.pg_session_C), columns=KEY_COLUMNS)

        result_D = {'process': 'identify_covariates', 'query_hash': query_hash, 'min_samples': min_samples,
                    'covariates': covariates, 'required': list(required), 'unknown': unknown + unknown_req,
                    'targets': {}}

        for target in targets:

            sub = cov_df[target_df[target]]

            print('\n    %s: %d target samples' % (target, len(sub)))

            print('        %-55s %s' % ('covariate', 'samples with target'))

            for name in covariates:
                print('        %-55s %s' % (name[:55], n_txt(sub[name].reindex(target_df.index, fill_value=False))))

            path, stop = Greedy_drop(sub, list(covariates), list(required), min_samples)

            print('\n        All %d covariates: %d samples' % (len(covariates), path[0]['n']))

            if stop == 0:
                print('        Enough samples (>= %d) with all covariates - nothing dropped' % min_samples)

            elif len(path) > 1:

                print('        Drop path (greedy; * = first step with >= %d samples):' % min_samples)

                for i, step in enumerate(path[1:], start=1):
                    print('          %s %2d  drop %-45s → %4d samples, %d covariates' % (
                        '*' if i == stop else ' ', step['step'], str(step['dropped'])[:45], step['n'],
                        len(step['covariates'])))

            if stop is None:

                print('        ⚠️  min_samples %d not reached, even with only the required covariates' % min_samples)

                chosen = path[-1]['covariates']

            else:
                chosen = path[stop]['covariates']

            mask = sub[chosen].all(axis=1) if chosen else pd.Series(True, index=sub.index)

            sample_ids = list(sub.index[mask])

            mask_all = pd.Series(target_df.index.isin(sample_ids), index=target_df.index)

            print('        Selected: %d covariates, %s samples' % (len(chosen), n_txt(mask_all)))

            # ---- save the samples (usable as sample_source); per OR-group the first member present ----
            out = keys_df[keys_df['sample_id'].isin(sample_ids)].copy()

            out['is_test'] = out['sample_id'].map(is_test).fillna(False).astype(bool)

            for name in chosen:

                members = covariates[name]

                if len(members) > 1:
                    out['source__%s' % members[0].split('@')[0]] = out['sample_id'].map(
                        presence[members].apply(lambda r: next((m for m in members if r[m]), None), axis=1))

            safe = ''.join(c if c.isalnum() or c in '-_' else '-' for c in target)

            samples_fpn = '%s__%s_samples.parquet' % (stem, safe)

            Save_parquet_with_units(out.reset_index(drop=True), samples_fpn, {})

            Dump_json(samples_fpn[:-len('.parquet')] + '.json', {
                'role': 'sample_select', 'target': target, 'covariates': {c: covariates[c] for c in chosen},
                'n_samples': len(out), 'n_test': int(out['is_test'].sum()), 'min_samples': min_samples,
                'query_hash': query_hash}, verbose=self.verbose)

            result_D['targets'][target] = {
                'n_target': len(sub), 'path': path, 'stop': stop, 'selected': chosen,
                'n_selected': len(out), 'n_test': int(out['is_test'].sum()), 'samples': os.path.basename(samples_fpn)}

            print('        Saved %s' % samples_fpn)

        Dump_json(stem + '.json', result_D, verbose=self.verbose)
