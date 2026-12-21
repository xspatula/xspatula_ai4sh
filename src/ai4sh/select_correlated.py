'''
Select process select_correlated (root select_data, no database): selects features from the output of one or more
correlate_features runs and prints them as a covariate_array ready to paste into an identify_covariates job.

Each correlate_features output ({name}.csv + {name}.json in correlation_root_fp) is one group, e.g. the Part 1 eDNA
groups (prokaryotes/fungi x diversity/function/taxa) or the enzyme vs covariate correlations.

Per target (e.g. enzyme) and group:
- select_specific_array set: exactly these features (feature or label), significant or not; overrides the rest
- otherwise the significant features (q of the primary method < alpha, column significant), only positive r when
  only_positives, ranked by r (only_positives) or |r|, at most select_n_best per group (0 = all significant)

covariate_array (the union over targets) translates the selection to identify_covariates tokens:
- an eDNA taxa group (feature_role edna_asv) gives one token edna@{method_pipeline}: identify_covariates sees eDNA
  as present or not, the taxa themselves are kept in the json for the modelling
- any other feature is passed as it is: an indicator name (resolved by identify_covariates to all its provisions) or
  a covariate key {indicator}@{provision} from an identify_covariates values file

Output: {output_name}.json in output_root_fp (default {correlation_root_fp}/selection) with the selection per target
and group, the covariate_array and covariate_array_by_target.

Created on 18 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import json

# Third-party imports
import pandas as pd

# Application package imports
from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json


def Select_correlated(res, primary, n_best=0, only_positives=True, specific=()):
    '''Select rows of a correlate_features result (one group, one target) - see the module docstring.

    res: DataFrame with feature, label, significant, r_{primary}, q_{primary}, n_{primary}. Returns the selected rows.
    '''
    r_col = 'r_%s' % primary

    if specific:

        specific = set(specific)

        return res[res['feature'].isin(specific) | res['label'].isin(specific)]

    sel = res[res['significant'].astype(bool)]

    if only_positives:
        sel = sel[sel[r_col] > 0]

    order = sel[r_col] if only_positives else sel[r_col].abs()

    sel = sel.loc[order.sort_values(ascending=False).index]

    return sel.head(int(n_best)) if int(n_best) > 0 else sel


class Select_correlated_mixin:
    '''select_correlated process; mixin of Process_select.'''

    def _Select_correlated(self):

        root = self._Param('correlation_root_fp', '') or './data/correlation'

        root = root if os.path.isabs(root) or not self.project_root_FP else Get_project_path(self.project_root_FP, root)

        groups = self._Parse_array('select_group_array')

        if not groups:

            groups = sorted(f[:-4] for f in os.listdir(root) if f.endswith('.csv')
                            and os.path.exists(os.path.join(root, f[:-4] + '.json'))) if os.path.isdir(root) else []

        if not groups:

            print('    ❌ ERROR: no correlate_features output (csv + json) in %s' % root)

            return

        n_best = int(self._Param('select_n_best', 0) or 0)

        only_positives = self._Param_bool('only_positives') if getattr(
            self.process_S.process.parameters, 'only_positives', None) is not None else True

        specific = self._Parse_array('select_specific_array')

        targets_wanted = self._Parse_array('target_array')

        # ---- read the groups ----
        group_D = {}

        for group in groups:

            csv_fpn, json_fpn = os.path.join(root, group + '.csv'), os.path.join(root, group + '.json')

            if not (os.path.exists(csv_fpn) and os.path.exists(json_fpn)):

                print('    ❌ ERROR: correlate_features output not found: %s(.csv/.json)' % os.path.join(root, group))

                return

            with open(json_fpn) as f:
                meta = json.load(f)

            res = pd.read_csv(csv_fpn)

            role = meta.get('feature_role') or ('edna_asv' if meta.get('taxon_rank') else 'indicator')

            if role == 'edna_asv' and not meta.get('method_pipeline'):

                print('    ❌ ERROR: %s is an eDNA taxa correlation without method_pipeline in its json - rerun that '
                      'correlate_features job (it now records the pipeline)' % group)

                return

            group_D[group] = {'res': res, 'primary': meta.get('primary_method', 'spearman'), 'role': role,
                              'pipeline': meta.get('method_pipeline', '')}

        targets = []

        for g in group_D.values():
            targets.extend(t for t in g['res']['target'].unique() if t not in targets)

        if targets_wanted:
            targets = [t for t in targets if t in targets_wanted]

        mode = 'specific %s' % specific if specific else 'significant%s, %s' % (
            ', positive only' if only_positives else '', 'all' if n_best <= 0 else 'max %d per group' % n_best)

        print('    Selecting from %d groups in %s (%s)' % (len(group_D), root, mode))

        # ---- select per target and group ----
        selected_D, tokens_by_target = {}, {}

        for target in targets:

            rows, tokens = [], []

            print('\n    %s' % target)

            for group, g in group_D.items():

                res = g['res'][g['res']['target'] == target]

                sel = Select_correlated(res, g['primary'], n_best, only_positives, specific)

                p = g['primary']

                for _, r in sel.iterrows():

                    rows.append({'group': group, 'feature': r['feature'], 'label': r['label'],
                                 'r': round(float(r['r_%s' % p]), 4), 'q': float(r['q_%s' % p]),
                                 'n': int(r['n_%s' % p]) if pd.notna(r['n_%s' % p]) else None})

                    print('        %-32s %-50s r %+.2f q %.3g n %s' % (
                        group[:32], str(r['label'])[:50], r['r_%s' % p], r['q_%s' % p], rows[-1]['n']))

                if len(sel):

                    if g['role'] == 'edna_asv':
                        new = ['edna@%s' % g['pipeline']]
                    else:
                        new = list(sel['feature'])

                    tokens.extend(t for t in new if t not in tokens)

                elif not specific:
                    print('        %-32s (none selected)' % group[:32])

            selected_D[target] = rows

            tokens_by_target[target] = tokens

        union = []

        for tokens in tokens_by_target.values():
            union.extend(t for t in tokens if t not in union)

        # ---- save + copy-paste block ----
        out_root = self._Param('output_root_fp', '')

        out_dir = os.path.join(root, 'selection') if out_root in ('', 'default') else (
            out_root if os.path.isabs(out_root) or not self.project_root_FP
            else Get_project_path(self.project_root_FP, out_root))

        output_name = self._Param('output_name', '') or 'selected'

        output_name = 'selected' if output_name == 'default' else output_name

        os.makedirs(out_dir, exist_ok=True)

        Dump_json(os.path.join(out_dir, output_name + '.json'), {
            'process': 'select_correlated', 'correlation_root_fp': root, 'groups': list(group_D),
            'select_n_best': n_best, 'only_positives': only_positives, 'select_specific_array': specific,
            'selected': selected_D, 'covariate_array': union, 'covariate_array_by_target': tokens_by_target},
            verbose=self.verbose)

        print('\n    Saved %s' % os.path.join(out_dir, output_name + '.json'))

        print('\n    Copy into covariate_array of the identify_covariates sample-set job (union over targets):\n')

        print('"covariate_array": %s' % json.dumps(union, indent=2, ensure_ascii=False))

        return union
