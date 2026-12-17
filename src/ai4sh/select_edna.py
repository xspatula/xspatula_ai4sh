'''
Select process select_edna_asv (root select_data): the eDNA ASV abundances of one method pipeline
(e.g. ai4sh-16s for prokaryotes, ai4sh-its for fungi) for the samples in scope, saved as Parquet in long format.

Long (sparse) format, one row per (observation, ASV) actually recorded:

    observation_id, sample_id, sample_name, sampling_log_tag, observation_log_tag, asv_key, lineage,
    rel_abundance, read_count, raw_read_count

A wide sample x ASV table would have one column per ASV (about 100 000 for prokaryotes) and be almost all zeros;
the long table holds only the recorded abundances. Aggregation to a taxon rank, the prevalence filter, clr and the
mean over replicate observations of a sample are done by the process that reads it (correlate_features), so one
selection serves every rank and filter.

Output: {output_root_fp}/{output_sub_fp}/{output_name}.parquet + .json, defaults
output_sub_fp = edna_asv/{method pipeline}/{scope tag} and output_name = asv_{method pipeline}_{min}-{max}.
The companion JSON has role edna_asv.

Created on 17 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os

# Third-party imports
import pandas as pd

# Application package imports
from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json

from src.ai4sh.parquet_units import Save_parquet_with_units

from src.ai4sh.previous_dataframe import Register_parquet

EDNA_ASV_ROLE = 'edna_asv'

EDNA_ASV_COLUMNS = ['observation_id', 'sample_id', 'observation_log_tag', 'asv_key', 'lineage', 'rel_abundance',
                    'read_count', 'raw_read_count']


class Select_edna_mixin:
    '''select_edna_asv process; mixin of Process_select.'''

    def _Edna_output_paths(self, scope_D, pipeline_name):
        '''Return (out_dir, params_fpn, data_fpn, output_name) for select_edna_asv.'''

        p = self.process_S.process.parameters

        root_fp = self._Param('output_root_fp', 'default')

        if root_fp in ('', 'default'):
            root_fp = './data'

        if self.project_root_FP and not os.path.isabs(root_fp):
            root_fp = Get_project_path(self.project_root_FP, root_fp)

        sub_fp = self._Param('output_sub_fp', 'default')

        if sub_fp in ('', 'default'):
            sub_fp = os.path.join(EDNA_ASV_ROLE, pipeline_name, scope_D['scope_tag'])

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):
            output_name = 'asv_%s_%s-%s' % (pipeline_name, p.min_profile, p.max_profile)

        out_dir = os.path.join(root_fp, sub_fp)

        return (out_dir, os.path.join(out_dir, '%s.json' % output_name),
                os.path.join(out_dir, '%s.parquet' % output_name), output_name)

    def _Select_edna_asv(self):
        '''Select the ASV abundances of method_pipeline for the samples in scope and save as long Parquet.'''

        # Lazy import: select.py imports this module
        from src.ai4sh.select import KEY_COLUMNS

        p = self.process_S.process.parameters

        scope_D = self._Resolve_scope()

        if not scope_D:
            return

        pipeline_value = self._Param('method_pipeline')

        if not pipeline_value:

            print('    ❌ ERROR: select_edna_asv requires method_pipeline (e.g. ai4sh-16s, ai4sh-its)')

            return

        pipeline = self.pg_ai4sh_C._Retrieve_method_pipeline(pipeline_value, self.pg_session_C)

        if not pipeline:

            print('    ❌ ERROR: method_pipeline <%s> not in observation_utility.method_pipeline' % pipeline_value)

            return

        pipeline_id, pipeline_name = pipeline[0], pipeline[1]

        out_dir, params_fpn, data_fpn, output_name = self._Edna_output_paths(scope_D, pipeline_name)

        if os.path.exists(data_fpn) and not self.process_S.process.overwrite:

            print('    Subset already exists, skipping: %s' % data_fpn)

            return

        recs = self.pg_ai4sh_C._Retrieve_edna_asv_for_scope(scope_D, pipeline_id, self.pg_session_C,
                                                            self._Parse_array('observation_log_array'))

        if not recs:

            print('    ⚠️  No ASV abundances of %s found for %s' % (pipeline_name, scope_D['scope_tag']))

            return

        df = pd.DataFrame(recs, columns=EDNA_ASV_COLUMNS)

        for col in ('rel_abundance',):
            df[col] = pd.to_numeric(df[col], errors='coerce')

        for col in ('read_count', 'raw_read_count'):
            df[col] = pd.to_numeric(df[col], errors='coerce').astype('Int64')

        keys_df = pd.DataFrame(self.pg_ai4sh_C._Retrieve_sample_keys_for_scope(scope_D, self.pg_session_C),
                               columns=KEY_COLUMNS)

        df = df.merge(keys_df[['sample_id', 'sample_name', 'sampling_log_tag', 'profile_min', 'profile_max']],
                      on='sample_id', how='left')

        df = df[['observation_id', 'sample_id', 'sample_name', 'sampling_log_tag', 'observation_log_tag',
                 'profile_min', 'profile_max', 'asv_key', 'lineage', 'rel_abundance', 'read_count',
                 'raw_read_count']]

        # rel_abundance per observation should sum to about 1 (all ASVs of the sample are stored)
        sums = df.groupby('observation_id')['rel_abundance'].sum()

        n_obs, n_samples, n_asv = int(df['observation_id'].nunique()), int(df['sample_id'].nunique()), \
            int(df['asv_key'].nunique())

        n_multi = int((df.groupby('sample_id')['observation_id'].nunique() > 1).sum())

        os.makedirs(out_dir, exist_ok=True)

        Save_parquet_with_units(df, data_fpn, {'rel_abundance': 'fraction', 'read_count': 'count',
                                               'raw_read_count': 'count'})

        dataset, campaign, sampling_log = scope_D['dataset'], scope_D['campaign'], scope_D['sampling_log']

        params_D = {
            'role': EDNA_ASV_ROLE,
            'format': 'long',
            'dataset_name': dataset[1],
            'dataset_tag': dataset[2],
            'campaign_name': campaign[1] if campaign else '',
            'campaign_tag': campaign[2] if campaign else '',
            'sampling_log_name': sampling_log[1] if sampling_log else '',
            'sampling_log_tag': sampling_log[2] if sampling_log else '',
            'method_pipeline': pipeline_name,
            'method_pipeline_version': pipeline[2],
            'sample_array': scope_D['sample_names'],
            'min_profile': int(p.min_profile),
            'max_profile': int(p.max_profile),
            'sample_filter': scope_D['sample_filter'],
            'observation_log_array': self._Parse_array('observation_log_array'),
            'output_name': output_name,
            'n_rows': len(df),
            'n_observations': n_obs,
            'n_samples': n_samples,
            'n_samples_with_replicates': n_multi,
            'n_asv': n_asv,
            'rel_abundance_sum_range': [round(float(sums.min()), 4), round(float(sums.max()), 4)],
        }

        Dump_json(params_fpn, params_D, verbose=self.verbose)

        Register_parquet(data_fpn, self.process_S.process.process, 'edna_asv: %d ASVs, %d samples' % (n_asv, n_samples))

        print('    Saved %d ASV abundances: %d ASVs, %d observations, %d samples (%s) → %s' % (
            len(df), n_asv, n_obs, n_samples, pipeline_name, data_fpn))

        print('    rel_abundance sum per observation: %.3f - %.3f' % (sums.min(), sums.max()))

        if n_multi:
            print('    %d samples have more than one observation (replicates); they are averaged when read' % n_multi)
