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
                   'provision', 'unit', 'value', 'below_dl', 'uncertain', 'observed_at']

        df = pd.DataFrame(recs, columns=columns)

        # Report what the filters did not find, so a typo is not read as "no observations"
        missing = [s for s in samples if s not in set(df['sample'])]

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
            print(df.drop(columns=['sampling_log', 'sample_id', 'observed_at']).to_string(index=False))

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
