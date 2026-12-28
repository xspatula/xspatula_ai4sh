'''
Search (read) processes: look up what the database holds and print it, optionally saved as csv (json/xlsx for
summarise_indicators).

Root process search_data. Unlike select_data, a search does not write Parquet selections or register a previous
dataframe; it is for inspecting the database (the R in CRUD).

Created on 16 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import re

# Third-party imports
import pandas as pd

# Application package imports
from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json

from src.ai4sh.select import Process_select

from src.ai4sh.summarise_indicators import Summarise_indicators_mixin


class Process_search(Summarise_indicators_mixin, Process_select):
    '''Search the database and print the result; reuses the parameter and lookup helpers of Process_select.'''

    def _Sub_process(self, json_file_key):

        process = self.process_S.process.process

        if process == 'search_sample_observations':

            self._Search_sample_observations()

        elif process == 'summarise_indicators':

            self._Summarise_indicators()

        elif process == 'search_observation_values':

            self._Search_observation_values()

        else:
            raise ValueError('Unknown search process: %s' % process)

    def _Search_sample_observations(self):
        '''List all observation measurements of one or more samples in one sampling log: sampling log, observation
        log, sample, subsample, replicate, indicator, provision, unit, value and the below_dl/uncertain flags.

        indicator_array (name or alias) and provision_array (name, alias or tag) are optional filters; empty = all.
        Printed as a table and saved as csv ({output_name}.csv) under output_root_fp/observation/sample/{sampling log
        tag}/. For checking which observations a sample has, e.g. before an import that refers to the sample.
        '''
        sampling_log = self._Find_one('observation', 'sampling_log', self._Param('sampling_log'))

        if not sampling_log:
            return

        samples = [s.lower() for s in self._Parse_array('sample_array')]

        if not samples:

            print('    ❌ ERROR: search_sample_observations requires sample_array (sample names or tags)')

            return

        indicators = [i.lower() for i in self._Parse_array('indicator_array')]

        provisions = [p.lower() for p in self._Parse_array('provision_array')]

        recs = self.pg_ai4sh_C._Retrieve_sample_measurements(sampling_log[0], samples, self.pg_session_C,
                                                             indicators, provisions)

        columns = ['sampling_log', 'observation_log', 'sample_id', 'sample', 'subsample', 'replicate', 'indicator',
                   'provision', 'unit', 'value', 'below_dl', 'uncertain', 'observed_at', 'sample_tag']

        df = pd.DataFrame(recs, columns=columns)

        # Report what the filters did not find, so a typo is not read as "no observations"
        # A sample may be given by name or tag (e.g. a LUCAS point id)
        found = {str(v).lower() for v in df['sample']} | {str(v).lower() for v in df['sample_tag'] if v is not None}

        missing = [s for s in samples if s not in found]

        if missing:

            if indicators or provisions:
                print('    ⚠️  No measurements matching the filters (or no such sample) in %s for: %s' % (
                    sampling_log[1], missing))

            else:
                print('    ⚠️  No measurements (or no such sample) in %s for: %s' % (sampling_log[1], missing))

        for label, wanted, col in (('indicator', indicators, 'indicator'), ('provision', provisions, 'provision')):

            if wanted:

                found = set(df[col])

                print('    %s filter: %s -> found %s' % (label, wanted, sorted(found)))

        if df.empty:

            print('    ⚠️  No observation measurements found')

            return

        print('    %d measurements, %d samples, %d observation logs in %s' % (
            len(df), df['sample'].nunique(), df['observation_log'].nunique(), sampling_log[1]))

        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250):
            print(df.drop(columns=['sampling_log', 'sample_id', 'observed_at', 'sample_tag']).to_string(index=False))

        # ---- Save ----
        output_root_fp = self._Param('output_root_fp', './data')

        if not os.path.isabs(output_root_fp):
            output_root_fp = Get_project_path(self.project_root_FP, output_root_fp)

        out_dir = os.path.join(output_root_fp, 'observation', 'sample', sampling_log[2])

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):

            # Filters are part of the default name, so a filtered search never overwrites the unfiltered csv
            name = '+'.join(samples)

            if indicators:
                name += '__' + '+'.join(indicators)

            if provisions:
                name += '__' + '+'.join(provisions)

            output_name = re.sub(r'[^a-z0-9._-]+', '-', name)[:120].strip('-')

        csv_fpn = os.path.join(out_dir, '%s.csv' % output_name)

        if os.path.exists(csv_fpn) and not self.process_S.process.overwrite:

            print('    File exists, not overwritten: %s' % csv_fpn)

            return

        os.makedirs(out_dir, exist_ok=True)

        df.to_csv(csv_fpn, index=False)

        print('    Saved: %s' % csv_fpn)

    def _Search_observation_values(self):
        '''List the observed values (scalar observation measurements) below a dataset, campaign, sampling_log or
        observation_log: dataset, campaign, sampling_log, observation_log, provision, indicator, value, unit, sample,
        subsample, replicate, standard_deviation, uncertain, below_dl. Arrays (spectra), classifications and eDNA are
        not listed.

        Give the lowest level wanted; the levels above it are looked up (as summarise_indicators). provision_array,
        indicator_array and sample_array are optional filters (empty = all). Prints per observation log a summary per
        indicator (unit, n, n with a missing-value code, mean, min, max without those codes, n with sd, n uncertain)
        and, for a calculated log, its provenance. Rows with a missing-value code are kept, flagged in missing_code. Saved
        as {output_name}.json and/or .xlsx (sheets values and summary) under output_root_fp/observation/values/{top
        tag}/. For checking what an insert stored, e.g. the calculated soil water capacity results.
        '''
        output_format = str(self._Param('output_format', 'both')).lower()

        if output_format not in ('json', 'xlsx', 'both'):

            print('    ❌ ERROR: output_format must be one of json, xlsx, both, got <%s>' % output_format)

            return

        top = self._Si_resolve_top()

        if not top:
            return

        top_level, top_rec, given_D = top

        indicators = [i.lower() for i in self._Parse_array('indicator_array')]

        provisions = [p.lower() for p in self._Parse_array('provision_array')]

        samples = [s.lower() for s in self._Parse_array('sample_array')]

        recs = self.pg_ai4sh_C._Retrieve_scope_values(top_level, top_rec[0], self.pg_session_C, indicators,
                                                      provisions, samples)

        columns = ['dataset', 'campaign', 'sampling_log', 'observation_log_id', 'observation_log', 'provision',
                   'indicator', 'value', 'unit', 'sample', 'subsample', 'replicate', 'standard_deviation',
                   'uncertain', 'below_dl']

        df = pd.DataFrame(recs, columns=columns)

        # A level given above the top must contain the top (e.g. campaign + sampling_log)
        if len(given_D) > 1:

            cols = ['dataset_id', 'dataset', 'dataset_tag', 'campaign_id', 'campaign', 'campaign_tag',
                    'sampling_log_id', 'sampling_log', 'sampling_log_tag', 'observation_log_id', 'observation_log',
                    'observation_log_tag', 'provision', 'provision_tag']

            logs = [dict(zip(cols, r)) for r in self.pg_ai4sh_C._Retrieve_summary_logs(
                top_level, top_rec[0], self.pg_session_C)]

            if not self._Si_check_given(logs, given_D):
                return

        for label, wanted, col in (('indicator', indicators, 'indicator'), ('provision', provisions, 'provision'),
                                   ('sample', samples, 'sample')):

            if wanted:

                print('    %s filter: %s -> found %s' % (label, wanted, sorted(set(df[col]))))

        if df.empty:

            print('    ⚠️  No observation values found below %s %s' % (top_level, top_rec[1]))

            return

        algorithms_D = self.pg_ai4sh_C._Retrieve_log_algorithms(sorted(set(df['observation_log_id'])),
                                                                self.pg_session_C)

        df['calculated'] = [('%s %s' % algorithms_D[i][:2]) if i in algorithms_D else ''
                            for i in df['observation_log_id']]

        # Missing-value codes (-9999, -999, -888) stay in the rows, flagged, but not in the statistics
        from src.ai4sh.select import MISSING_VALUE_CODES

        df['missing_code'] = df['value'].isin(MISSING_VALUE_CODES)

        df['valid_value'] = df['value'].where(~df['missing_code'])

        # ---- Summary per observation log and indicator ----
        summary = df.groupby(['observation_log', 'provision', 'indicator', 'unit'], dropna=False, sort=False).agg(
            n=('value', 'size'), n_missing_code=('missing_code', 'sum'), mean=('valid_value', 'mean'),
            min=('valid_value', 'min'), max=('valid_value', 'max'),
            n_sd=('standard_deviation', 'count'), n_uncertain=('uncertain', lambda v: int(v.fillna(False).sum())),
            n_samples=('sample', 'nunique')).reset_index()

        print('    %d values, %d samples, %d observation logs below %s %s' % (
            len(df), df['sample'].nunique(), df['observation_log'].nunique(), top_level, top_rec[1]))

        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250,
                               'display.float_format', '{:.4g}'.format):

            for log, part in summary.groupby('observation_log', sort=False):

                calc = df.loc[df['observation_log'] == log, 'calculated'].iloc[0]

                print('\n    %s%s' % (log, ('   (calculated: %s)' % calc) if calc else ''))

                print(part.drop(columns=['observation_log', 'provision']).to_string(index=False))

        # ---- Save ----
        output_root_fp = self._Param('output_root_fp', './data')

        if not os.path.isabs(output_root_fp):
            output_root_fp = Get_project_path(self.project_root_FP, output_root_fp)

        out_dir = os.path.join(output_root_fp, 'observation', 'values', top_rec[2] or top_rec[1])

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):

            name = 'values'

            for wanted in (provisions, indicators, samples):

                if wanted:
                    name += '__' + '+'.join(wanted)

            output_name = re.sub(r'[^a-z0-9._+-]+', '-', name)[:120].strip('-')

        values = df.drop(columns=['observation_log_id', 'valid_value'])

        os.makedirs(out_dir, exist_ok=True)

        targets = []

        if output_format in ('json', 'both'):
            targets.append(os.path.join(out_dir, '%s.json' % output_name))

        if output_format in ('xlsx', 'both'):
            targets.append(os.path.join(out_dir, '%s.xlsx' % output_name))

        for fpn in targets:

            if os.path.exists(fpn) and not self.process_S.process.overwrite:

                print('    File exists, not overwritten: %s' % fpn)

                continue

            if fpn.endswith('.json'):

                query_D = {'top_level': top_level, top_level: top_rec[1], 'provision_array': provisions,
                           'indicator_array': indicators, 'sample_array': samples}

                Dump_json(fpn, {'query': query_D,
                                'summary': summary.astype(object).where(summary.notna(), None).to_dict('records'),
                                'values': values.astype(object).where(values.notna(), None).to_dict('records')},
                          indent=2)

            else:

                with pd.ExcelWriter(fpn) as writer:

                    values.to_excel(writer, sheet_name='values', index=False)

                    summary.to_excel(writer, sheet_name='summary', index=False)

            print('    Saved: %s' % fpn)
