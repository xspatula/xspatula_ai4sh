'''
Created on 23 April 2026

@author: thomasgumbricht

Select data from the database for machine learning and save locally as Parquet.

One function (_Select_data) serves all select processes; the process sets the role of the selection:

    select_spectra_only    → spectra      spectra only
    select_indicator_only  → indicator    target features (e.g. wetlab indicators)
    select_covariate_only  → covariate    other covariates (e.g. field pH, land cover, eDNA taxa)
    compile_dataset_from_db → compiled    indicators + spectra and/or covariates, saved as a compiled dataset
                                          ({output_root_fp}/compiled/{output_name}/), the same as compile_dataset
                                          makes from separate selections (select_spectra and
                                          select_indicators_spectra_covariates are earlier names of this process)

The kind of data behind an indicator or covariate name is looked up in the database, not set by the
process: numeric indicators (observation_measurement), nominal indicators (observation_classification)
and landscape classes joined by position (landscape.<name>_observation). The same indicator (e.g. pH)
can thus be an indicator in one selection and a covariate in another.

The process select_observations (_Select_observations) is not for machine learning: it saves the numeric
indicators unaggregated, one row per observation, with the columns that group observations - dataset, campaign,
sampling_log and observation_log tags and the provision serial nr (OBSERVATION_GROUP_COLUMNS) - and per indicator
below_dl__{indicator} and uncertain__{indicator} flags. Used by plot_group_scatter to compare instruments (serial nr) or logs/campaigns.

The process select_edna_asv (_Select_edna_asv, src/ai4sh/select_edna.py) saves the eDNA ASV abundances of one
method pipeline in long format, one row per observation and ASV (role edna_asv), read by correlate_features.

The process identify_covariates (_Identify_covariates, src/ai4sh/identify_covariates.py) lists the covariates available for
the samples of a target with their overlap, and for a chosen set the joint number of samples, with a greedy search of
the covariates to drop to reach min_samples; it saves the final sample set for use as sample_source.

The process select_correlated (src/ai4sh/select_correlated.py, no database) selects features from correlate_features
outputs (significant, n best per group, only positives or a specific list) and prints them as a covariate_array for
identify_covariates.

The process compile_model_data (src/ai4sh/compile_model_data.py, no database) builds the modelling Parquet of one
target from the identify_covariates sample set (rows, is_test), the covariate values and the eDNA taxa of the selections, ranked
by |r| and capped to max_features; regression_modeling uses its is_test column as the test set.

Separate selections are joined into one project dataset by the process compile_dataset (_Compile_dataset),
on the key column sample_id.

The samples in scope (dataset/campaign/sampling_log/sample_array) can be restricted by class filters
(texture_class_array, landuse_array, landcover_array, biogeo16_array, juxtaposition_array, composition_array,
proximity_array; see CLASS_FILTERS) and by sample_source, a saved selection whose sample ids are reused - e.g.
select the spectra for exactly the samples of a class filtered indicator selection. Every filter applies to all
roles, as all queries take their samples from PG_manage_AI4SH._Scope_sql. The process identify_indicator lists
the number of samples per indicator and spectra provision for a scope and filter, before anything is saved.

Output paths are built from tags (see _Ml_output_paths):

    {output_root_fp}/{output_sub_fp}/{output_name}.parquet (+ {output_name}.json)

Every saved Parquet file is registered as the previous dataframe of its directory (.previous_dataframe,
see src/ai4sh/previous_dataframe.py), so the next process can read it with an empty parquet_file.
'''

# Standard library imports
import os
import re
import json
import hashlib

# Third-party imports
import numpy as np
import pandas as pd

# Application package imports
from src.postgres import Get_schema_table

from src.postgres.pg_ai4sh import PG_manage_AI4SH

from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json

from src.ai4sh.feature_symbols import Load_target_units

from src.ai4sh.harmonise import Harmoniser, MissingTranslation, Texture_complete, TEXTURE_KEYS

from src.ai4sh.parquet_units import Save_parquet_with_units, Read_parquet_with_units, INDICATOR_STEPS

from src.ai4sh.previous_dataframe import Register_parquet

from src.ai4sh.select_edna import Select_edna_mixin

from src.ai4sh.identify_covariates import Identify_covariates_mixin

from src.ai4sh.select_correlated import Select_correlated_mixin
from src.ai4sh.compile_model_data import Compile_model_data_mixin

from src.ai4sh.spectral_columns import (Band_col_name, Is_band_col, Normalize_signal_type, Set_signal_type,
                                       DEFAULT_SIGNAL_TYPE)

# Process → role of the selection
SELECT_ROLE_D = {
    'select_spectra_only': 'spectra',
    'select_indicator_only': 'indicator',
    'select_covariate_only': 'covariate',
    'compile_dataset_from_db': 'compiled',
    'select_indicators_spectra_covariates': 'compiled',   # earlier names of compile_dataset_from_db
    'select_spectra': 'compiled',
}

# Key columns in every selected Parquet file; sample_id is the join key as sample names are only
# unique within a sampling_log (e.g. the same LUCAS point id in 2009 and 2015)
KEY_COLUMNS = ['sample_id', 'sample_name', 'campaign_tag', 'sampling_log_tag', 'latitude_dd', 'longitude_dd',
               'profile_min', 'profile_max']

# Class filters restricting the samples in scope: (process parameter, label, kind, abbreviation in output names).
# kind: 'classification' (nominal indicator, observation_classification), 'landscape' (landscape.<label>_observation,
# joined by position) or 'sample' (observation.sample_<label>). Every selected sample carries the filter entry it
# matched in the column CLASS_COLUMN_PREFIX + label (e.g. class_landuse)
CLASS_FILTERS = [
    ('texture_class_array', 'texture', 'classification', 'tx'),
    ('landuse_array', 'landuse', 'landscape', 'lu'),
    ('landcover_array', 'landcover', 'landscape', 'lc'),
    ('biogeo16_array', 'biogeo16', 'landscape', 'bg'),
    ('juxtaposition_array', 'juxtaposition', 'sample', 'jx'),
    ('composition_array', 'composition', 'sample', 'cp'),
    ('proximity_array', 'proximity', 'sample', 'px'),
]

CLASS_COLUMN_PREFIX = 'class_'

# Classification applied to texture_class_array when texture_classification is not given
DEFAULT_TEXTURE_CLASSIFICATION = 'soil texture usda'

# identify_indicator flags indicators with fewer samples than this (min_samples) as too few for machine learning
DEFAULT_MIN_SAMPLES = 30

# Aggregation of several observations of one sample (subsamples, replicates) within one observation log:
# process parameter value → pandas function
AGGREGATE_D = {'average': 'mean', 'median': 'median', 'min': 'min', 'max': 'max'}

# Max length of the indicator/covariate part of an output name before it is cut and given a hash
MAX_FEATURE_NAME_LENGTH = 60

# Codes that source datasets use for "not measured" (e.g. LUCAS 2009 complements: -999, -888)
MISSING_VALUE_CODES = {-9999.0, -999.0, -888.0}

# Physically valid value range per unit (None = open end); units not listed only get the missing-code check
_FRACTION_RANGE_D = {
    'weight percent': (0, 100), 'volume percent': (0, 100), 'percent': (0, 100),
    'weight permill': (0, 1000), 'volume permill': (0, 1000), 'permill': (0, 1000),
    'g*kg^-1': (0, 1000), 'mg*g^-1': (0, 1000), 'mg*hg^-1': (0, 1e5), 'mg*kg^-1': (0, 1e6), 'ug*g^-1': (0, 1e6),
    'vol*vol^-1': (0, 1), 'ph': (0, 14), 'kelvin': (0, None), 'celsius': (-273.15, None),
}


def Valid_unit_range(unit):
    '''Return (min, max) of physically valid values in unit, or None if unknown.

    Contents, concentrations, conductivities, lengths and areas cannot be negative.
    '''
    if not unit:
        return None

    if unit in _FRACTION_RANGE_D:
        return _FRACTION_RANGE_D[unit]

    if re.search(r'\*(kg|g|l|ml|cm|dm|m)\^-\d$', unit) or unit in ('cm', 'dm', 'm', 'km', 'mm', 'um', 'nm',
                                                                   'cm^2', 'dm^2', 'm^2', 'km^2', 'hectare', 'acre'):
        return (0, None)

    return None


# select_observations: one row per observation; the group columns plot_group_scatter can colour by
OBSERVATION_KEY_COLUMNS = ['observation_id', 'sample_id', 'sample_name', 'dataset_tag', 'campaign_tag',
                           'sampling_log_tag', 'observation_log_name', 'observation_log_tag', 'provision_serial_nr',
                           'subsample', 'replicate', 'observed_at', 'latitude_dd', 'longitude_dd',
                           'profile_min', 'profile_max']

# Prefix of the per indicator flag column: True where the value replaces a recording below the detection limit
BELOW_DL_PREFIX = 'below_dl__'

# Prefix of the per indicator flag column: True where a value is uncertain (imported as ?value, or a negative recording
# stored as its absolute value)
UNCERTAIN_PREFIX = 'uncertain__'


class Process_select(Select_edna_mixin, Identify_covariates_mixin, Select_correlated_mixin, Compile_model_data_mixin,
                     Get_schema_table):
    '''Select spectra, indicators and covariates from the database and save locally as Parquet.'''

    def __init__(self, process_S, pg_session_C, project_root_FP=None):

        self.verbose = process_S.process.verbose

        self.process_S = process_S

        self.pg_session_C = pg_session_C

        self.project_root_FP = project_root_FP

        self.pg_ai4sh_C = PG_manage_AI4SH(pg_session_C)

    def _Sub_process(self, json_file_key):

        process = self.process_S.process.process

        if process in SELECT_ROLE_D:

            self._Select_data(SELECT_ROLE_D[process])

        elif process == 'compile_dataset':

            self._Compile_dataset()

        elif process == 'select_observations':

            self._Select_observations()

        elif process == 'identify_indicator':

            self._Identify_indicator()

        elif process == 'select_edna_asv':

            self._Select_edna_asv()

        elif process == 'identify_covariates':

            self._Identify_covariates()

        elif process == 'select_correlated':

            self._Select_correlated()

        elif process == 'compile_model_data':

            self._Compile_model_data()

        elif process == 'select_beerkan_tests':

            self._Select_beerkan_tests()

        else:
            raise ValueError('Unknown process type: %s' % process)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _Print_available_indicators(self, dataset_name, campaign_name):
        '''Query and print indicators available for dataset/campaign. Returns the list.'''

        available = self.pg_ai4sh_C._Retrieve_available_indicators_for_dataset(
            {'dataset_name': dataset_name, 'campaign_name': campaign_name},
            self.pg_session_C
        )

        scope = '"%s"' % dataset_name
        if campaign_name:
            scope += ' / campaign "%s"' % campaign_name

        if available:
            print('    Available indicators for %s:' % scope)
            for name, alias, unit in available:
                unit_str = ' [%s]' % unit if unit else ''
                if alias:
                    print('        - %s (%s)%s' % (name, alias, unit_str))
                else:
                    print('        - %s%s' % (name, unit_str))
        else:
            print('    No indicators found in the DB for %s.' % scope)

        return available

    def _Parse_array(self, parameter):
        '''Return list of values from an array parameter (e.g. indicator_array).

        structure.py converts a csv string to "{a,b,c}" (postgres array format) or
        leaves a JSON list unchanged. Both forms are handled here.
        '''
        raw = getattr(self.process_S.process.parameters, parameter, '')

        if not raw:
            return []

        if isinstance(raw, list):
            return [str(x).strip() for x in raw if str(x).strip()]

        # Postgres array string: {a, b, c}
        s = str(raw).strip()

        if s.startswith('{') and s.endswith('}'):
            s = s[1:-1]

        return [x.strip().strip('"') for x in s.split(',') if x.strip()]

    def _Aggregate(self):
        '''The aggregate parameter (average, median, min or max) as a pandas function name; None on error.'''

        method = (self._Param('aggregate', 'average') or 'average').lower()

        if method not in AGGREGATE_D:

            print('    ❌ ERROR: aggregate <%s> - use %s' % (method, ', '.join(AGGREGATE_D)))

            return None

        return AGGREGATE_D[method]

    def _Restrict_observation_logs(self, recs, name_idx, what, label_idx=None, label_D=None):
        '''Keep the records of the observation logs in observation_log_array (names or tags) — per kind of data,
        and with label_idx per indicator/covariate.

        A log restricts only the data it holds: spectral logs the spectra, lab logs the indicators. If none of the
        listed logs holds this kind of data (e.g. only spectral logs are listed), all its logs are kept, with a note.
        With label_idx (the indicator id; label_D maps it to its label) the same per label: a label with no record in
        the listed logs (e.g. a covariate held only in a field log) keeps all its logs, with a note.
        recs: rows with the observation log name at name_idx and its tag at name_idx + 1.
        '''
        logs = set(self._Parse_array('observation_log_array'))

        if not logs or not recs:

            return recs

        def _Listed(r):
            return r[name_idx] in logs or r[name_idx + 1] in logs

        if label_idx is None:

            groups = {None: recs}

        else:

            groups = {}

            for r in recs:
                groups.setdefault(r[label_idx], []).append(r)

        kept, unlisted = [], []

        for key, group in groups.items():

            listed = [r for r in group if _Listed(r)]

            kept += listed or group

            if not listed:
                unlisted.append((key, group))

        if len(unlisted) == len(groups):   # none of the listed logs holds this kind of data: one note

            unlisted = [(None, recs)]

        for key, group in unlisted:

            label = '' if key is None else ' for %s' % (label_D or {}).get(key, key)

            print('    Note: observation_log_array names no observation log with %s data%s — all its logs used (%s)' % (
                what, label, ', '.join(sorted({str(r[name_idx]) for r in group}))))

        return kept

    def _Single_observation_log(self, log_df, keys, what):
        '''True if every group of keys (e.g. sample_id, or sample_id + label) comes from one observation log.

        log_df columns: keys + log_id, log_name, log_tag. Several observation logs of the same sample (e.g. a dried
        and sieved and an in-lab mixed scan, or rescans in different years) must not be mixed: prints the logs
        involved and returns False.
        '''
        n_logs = log_df.groupby(keys)['log_id'].nunique()

        multi = n_logs[n_logs > 1]

        if multi.empty:

            return True

        conflict_df = log_df.set_index(keys).loc[multi.index].reset_index()

        print('    ❌ ERROR: %d %s have data from more than one observation log:' % (len(multi), what))

        for (name, tag), group in conflict_df.groupby(['log_name', 'log_tag'], dropna=False):

            print('        %s (tag %s): %d samples' % (name, tag, group['sample_id'].nunique()))

        print('    Set observation_log_array to the names or tags of the observation logs to use '
              '(and spectra_preparation_name to separate sample preparations, e.g. ds2 and ilmx).')

        return False

    def _Parse_data_range(self):
        '''Return dict of {indicator: {min, max}} from the data_range text parameter.

        Empty string → empty dict (no range filter applied).
        '''
        raw = getattr(self.process_S.process.parameters, 'data_range', '')

        if not raw:
            return {}

        try:
            return json.loads(raw)

        except json.JSONDecodeError as e:

            print('    ⚠️  Could not parse data_range JSON: %s' % e)

            return {}

    def _Covariate_rank(self, label):
        '''Return the requested rank (order, family, genus or lowest) for a hierarchical class covariate.

        covariate_rank is either one rank for all covariates ("family") or JSON per covariate
        ({"landcover": "family", "landuse": "order"}); covariates not listed keep the rank recorded (lowest).
        '''
        raw = getattr(self.process_S.process.parameters, 'covariate_rank', '') or 'lowest'

        if isinstance(raw, dict):
            rank = raw.get(label, 'lowest')

        elif str(raw).strip().startswith('{'):

            try:
                rank = json.loads(raw).get(label, 'lowest')

            except json.JSONDecodeError as e:

                print('    ⚠️  Could not parse covariate_rank JSON: %s' % e)

                rank = 'lowest'
        else:
            rank = raw

        return str(rank).strip().lower() or 'lowest'

    def _Param(self, parameter, default=''):
        '''Return a process parameter as stripped text, default if missing or empty.'''

        value = getattr(self.process_S.process.parameters, parameter, default)

        value = default if value is None else value

        return str(value).strip() if not isinstance(value, (int, float)) else value

    def _Param_bool(self, parameter):
        '''Return a boolean process parameter; a missing parameter or the text false/0/no/empty is False.'''

        value = getattr(self.process_S.process.parameters, parameter, False)

        if isinstance(value, str):
            return value.strip().lower() in ('true', '1', 'yes')

        return bool(value)

    def _Find_one(self, schema, table, value, parent_D=None):
        '''Return (id, name, tag) of the single record in schema.table with name, tag or alias = value.

        Prints an error and returns None if there is no or more than one matching record.
        '''
        recs = self.pg_ai4sh_C._Retrieve_record_for_select(schema, table, value, parent_D, self.pg_session_C)

        if not recs:

            print('    ❌ ERROR: <%s> not found as name, tag or alias in %s.%s' % (value, schema, table))

            return None

        if len(recs) > 1:

            print('    ❌ ERROR: <%s> matches %d records in %s.%s - give the tag, or the parent (dataset/campaign)' % (
                value, len(recs), schema, table))

            return None

        return recs[0]

    def _Resolve_scope(self):
        '''Resolve dataset/campaign/sampling_log/sample_array to the scope of the selection.

        Returns scope_D with ids for the queries, the records (id, name, tag) for the params file and
        scope_tag: the tag of the most specific level given, or 'sample_select' for a sample list.
        Returns None on error.
        '''
        dataset = self._Find_one('observation', 'dataset', self._Param('dataset'))

        if not dataset:
            return None

        scope_D = {'dataset_id': dataset[0], 'dataset': dataset, 'campaign': None, 'sampling_log': None}

        campaign_value = self._Param('campaign')

        if campaign_value:

            scope_D['campaign'] = self._Find_one('observation', 'campaign', campaign_value, {'dataset_id': dataset[0]})

            if not scope_D['campaign']:
                return None

            scope_D['campaign_id'] = scope_D['campaign'][0]

        sampling_log_value = self._Param('sampling_log')

        if sampling_log_value:

            parent_D = {'campaign_id': scope_D['campaign_id']} if scope_D.get('campaign_id') else None

            scope_D['sampling_log'] = self._Find_one('observation', 'sampling_log', sampling_log_value, parent_D)

            if not scope_D['sampling_log']:
                return None

            scope_D['sampling_log_id'] = scope_D['sampling_log'][0]

            campaign_id = self.pg_session_C._Single_search({'id': scope_D['sampling_log_id']}, ['campaign_id'], 'observation', 'sampling_log')[0]

            dataset_id = self.pg_session_C._Single_search({'id': campaign_id}, ['dataset_id'], 'observation', 'campaign')[0]

            if dataset_id != dataset[0]:

                print('    ❌ ERROR: sampling_log <%s> does not belong to dataset <%s>' % (sampling_log_value, dataset[1]))

                return None

        scope_D['sample_names'] = self._Parse_array('sample_array')

        if scope_D['sample_names']:

            scope_D['scope_tag'] = 'sample_select'

        else:

            scope_D['scope_tag'] = (scope_D['sampling_log'] or scope_D['campaign'] or dataset)[2]

        min_profile, max_profile = self._Param('min_profile'), self._Param('max_profile')

        if min_profile != '' and max_profile != '':
            scope_D['profile'] = [int(min_profile), int(max_profile)]

        scope_D['source'] = self._Read_sample_source()

        if scope_D['source'] is None:
            return None

        if scope_D['source']:
            scope_D['sample_ids'] = scope_D['source']['df']['sample_id'].tolist()

        scope_D['filters'] = self._Resolve_filters()

        if scope_D['filters'] is None:
            return None

        # The class filter of the selection: inherited from the sample source, then this process's own filters
        scope_D['sample_filter'] = dict(scope_D['source'].get('params', {}).get('sample_filter', {}) if scope_D['source'] else {})

        for f in scope_D['filters']:

            scope_D['sample_filter'][f['label']] = f['values']

            if f['kind'] == 'classification':
                scope_D['sample_filter']['texture_classification'] = f['classification']

        return scope_D

    def _Read_sample_source(self):
        '''Read the saved selection given by sample_source (a Parquet file relative to the project root).

        Returns {} if no sample_source is given, None on error, else {file, df [sample_id + class columns],
        params (the selection's params JSON, {} if missing)}.
        '''
        source = self._Param('sample_source')

        if source in ('', 'none', 'default'):
            return {}

        fpn = source if os.path.isabs(source) or not self.project_root_FP else Get_project_path(self.project_root_FP, source)

        if not fpn.endswith('.parquet'):
            fpn += '.parquet'

        if not os.path.exists(fpn):

            print('    ❌ ERROR: sample_source not found: %s' % fpn)

            return None

        df, _ = Read_parquet_with_units(fpn)

        if 'sample_id' not in df.columns:

            print('    ❌ ERROR: sample_source %s has no sample_id column - re-run the select process that made it' % fpn)

            return None

        params_fpn = '%s.json' % fpn[:-len('.parquet')]

        params_D = {}

        if os.path.exists(params_fpn):

            with open(params_fpn) as fh:
                params_D = json.load(fh)

        class_cols = [c for c in df.columns if c.startswith(CLASS_COLUMN_PREFIX)]

        if self.verbose:
            print('    Sample source: %d samples from %s' % (df['sample_id'].nunique(), fpn))

        return {'file': source, 'df': df[['sample_id'] + class_cols].drop_duplicates('sample_id'), 'params': params_D}

    def _Resolve_filters(self):
        '''Resolve the class filter parameters (CLASS_FILTERS) to class ids.

        A filter entry is the name, tag, alias or display name of a class. For a hierarchical landscape
        classification (land use, land cover) an entry can be at any rank and includes all classes below it:
        "cropland" selects every cropland family and genus. Entries of one filter must not overlap.

        Returns a list of filter dicts {label, name, kind, abbrev, values, indicator_id, class_value_D, class_ids}
        where class_value_D maps every class id passing the filter to the entry it falls under; None on error.
        '''
        filters = []

        for parameter, label, kind, abbrev in CLASS_FILTERS:

            values = self._Parse_array(parameter)

            if not values:
                continue

            filter_D = {'label': label, 'name': label, 'kind': kind, 'abbrev': abbrev, 'values': values,
                        'indicator_id': None}

            if kind == 'classification':

                classification = self._Param('texture_classification') or DEFAULT_TEXTURE_CLASSIFICATION

                rec = self.pg_ai4sh_C._Retrieve_indicator_for_select(classification, self.pg_session_C)

                if not rec or rec[3] != 'class':

                    print('    ❌ ERROR: texture_classification <%s> is not a nominal (class) indicator' % classification)

                    return None

                filter_D.update({'indicator_id': rec[0], 'classification': rec[1]})

                schema, table = 'observation_utility', 'nominal_classification'

            elif kind == 'sample':

                schema, table = 'observation_utility', label

            else:

                filter_D['landscape'] = self.pg_ai4sh_C._Retrieve_landscape_table(label, self.pg_session_C)

                if not filter_D['landscape']:

                    print('    ❌ ERROR: no landscape table for the %s filter' % label)

                    return None

                schema, table = 'landscape_utility', filter_D['landscape']['lookup_table']

            lookup = self.pg_ai4sh_C._Retrieve_class_lookup(schema, table, filter_D['indicator_id'], self.pg_session_C)

            value_ids_D = {}

            for value in values:

                matches = [(id_, names[0]) for id_, names in lookup if value.lower() in (n.lower() for n in names)]

                # Records sharing one name are the same class under different parents (e.g. a juxtaposition
                # per setting system) and are all included; matches with different names are ambiguous
                if not matches or len({name for _, name in matches}) > 1:

                    print('    ❌ ERROR: %s <%s> %s in %s.%s; valid classes: %s' % (
                        parameter, value, 'not found' if not matches else 'is ambiguous', schema, table,
                        ', '.join(sorted({names[0] for _, names in lookup}))))

                    return None

                value_ids_D[value] = [id_ for id_, _ in matches]

            # Every class id passing the filter → the entry it falls under; a hierarchical classification
            # includes all classes below each entry
            value_of_D = {}

            for value, ids in value_ids_D.items():

                for id_ in ids:

                    if value_of_D.setdefault(id_, value) != value:

                        print('    ❌ ERROR: %s entries name the same class: %s and %s' % (parameter, value_of_D[id_], value))

                        return None

            if kind == 'landscape' and filter_D['landscape']['hierarchical']:

                pairs = self.pg_ai4sh_C._Retrieve_class_descendants(table, list(value_of_D), self.pg_session_C)

            else:

                pairs = [(id_, id_) for ids in value_ids_D.values() for id_ in ids]

            class_value_D = {}

            for class_id, root_id in pairs:

                value = value_of_D[root_id]

                if class_value_D.get(class_id, value) != value:

                    print('    ❌ ERROR: %s entries overlap (one lies within the other): %s and %s' % (
                        parameter, class_value_D[class_id], value))

                    return None

                class_value_D[class_id] = value

            filter_D.update({'class_value_D': class_value_D, 'class_ids': list(class_value_D)})

            filters.append(filter_D)

        return filters

    def _Class_columns_df(self, scope_D):
        '''Return a DataFrame [sample_id + one class column per filter] for the samples in scope: the filter
        entry each sample matched (own filters) or the class columns of the sample source. None if no filter.'''

        frame_L = []

        for f in scope_D['filters']:

            col = CLASS_COLUMN_PREFIX + f['label']

            recs = self.pg_ai4sh_C._Retrieve_filter_classes_for_scope(scope_D, f, self.pg_session_C)

            frame = pd.DataFrame([(sample_id, f['class_value_D'][class_id]) for sample_id, class_id in recs
                                  if class_id in f['class_value_D']], columns=['sample_id', col])

            conflicting = frame.groupby('sample_id')[col].nunique()

            if (conflicting > 1).any():

                print('    ⚠️  %s: %d sample(s) recorded under more than one filter entry, first kept'
                      % (col, int((conflicting > 1).sum())))

            frame_L.append(frame.drop_duplicates('sample_id').set_index('sample_id'))

        if scope_D['source']:

            source_df = scope_D['source']['df'].set_index('sample_id')

            own = [CLASS_COLUMN_PREFIX + f['label'] for f in scope_D['filters']]

            source_df = source_df[[c for c in source_df.columns if c not in own]]

            if len(source_df.columns):
                frame_L.append(source_df)

        if not frame_L:
            return None

        return pd.concat(frame_L, axis=1).reset_index()

    def _Resolve_features(self, labels):
        '''Resolve indicator/covariate names or aliases to what they are in the database.

        Returns list of dicts {label, kind, id, alias, value_column, lookup_table}, where kind is
        'measurement' (numeric), 'classification' (nominal indicator) or 'landscape' (class joined by
        position), plus the list of labels not found.
        '''
        features, not_found = [], []

        for label in labels:

            rec = self.pg_ai4sh_C._Retrieve_indicator_for_select(label, self.pg_session_C)

            if rec:

                kind = 'classification' if rec[3] == 'class' else 'measurement'

                features.append({'label': label, 'kind': kind, 'id': rec[0], 'alias': rec[2] or rec[1]})

                continue

            landscape = self.pg_ai4sh_C._Retrieve_landscape_table(label, self.pg_session_C)

            if landscape:

                rank = self._Covariate_rank(label) if landscape['hierarchical'] else 'lowest'

                rank_id = None

                if rank != 'lowest':

                    rank_id = self.pg_ai4sh_C._Retrieve_class_rank_id(rank, self.pg_session_C)

                    if rank_id is None:

                        print('    ⚠️  Unknown covariate_rank "%s" for %s; using the rank recorded' % (rank, label))

                        rank = 'lowest'

                # The rank is part of the output name (landcover.family), not of the column name
                features.append({'label': label, 'kind': 'landscape', 'id': None,
                                 'alias': label if rank == 'lowest' else '%s.%s' % (label, rank),
                                 'landscape': landscape, 'rank': rank, 'rank_id': rank_id})

                continue

            not_found.append(label)

        return features, not_found

    def _Confirm_missing(self, missing, role):
        '''Ask whether to continue without the missing indicators/covariates. Returns True to continue.'''

        print('    ⚠️  The following requested %ss have no data in the DB: %s' % (role, missing))

        self._Print_available_indicators(self._Param('dataset'), self._Param('campaign'))

        print("\n⚠️    ✅  Continue without missing %ss?: y\n      ❌ To skip/quit: n\n" % role)

        confirm = input("⚠️ Continue without %s (y); stop(n): " % missing)

        if confirm.lower() != 'y':

            print('    Skipping — output not saved.')

            return False

        return True

    # ------------------------------------------------------------------
    # Naming
    # ------------------------------------------------------------------

    def _Feature_name_part(self, features):
        '''Return the name part for a list of indicators/covariates: the aliases joined by '-', cut and
        given a hash of the full list if longer than MAX_FEATURE_NAME_LENGTH.'''

        aliases = [re.sub(r'[^a-z0-9.-]+', '-', f['alias'].lower()).strip('-') for f in features]

        joined = '-'.join(aliases)

        if len(joined) > MAX_FEATURE_NAME_LENGTH:

            digest = hashlib.sha1(joined.encode('utf-8')).hexdigest()[:8]

            joined = '%s-%s' % (joined[:MAX_FEATURE_NAME_LENGTH - 9].rstrip('-'), digest)

        return joined

    def _Filter_name_part(self, sample_filter):
        '''Return the name part for a class filter, e.g. lu-cropland_tx-loam-silt-loam: per filter its abbreviation
        (CLASS_FILTERS) and entries, cut and given a hash of the full part if longer than MAX_FEATURE_NAME_LENGTH.'''

        parts = []

        for _, label, _, abbrev in CLASS_FILTERS:

            if sample_filter.get(label):

                parts.append('-'.join([abbrev] + [re.sub(r'[^a-z0-9.]+', '-', str(v).lower()).strip('-')
                                                  for v in sample_filter[label]]))

        joined = '_'.join(parts)

        if len(joined) > MAX_FEATURE_NAME_LENGTH:

            digest = hashlib.sha1(joined.encode('utf-8')).hexdigest()[:8]

            joined = '%s-%s' % (joined[:MAX_FEATURE_NAME_LENGTH - 9].rstrip('-_'), digest)

        return joined

    def _Ml_output_paths(self, role, scope_D, spectra_D, indicators, covariates, provision=None):
        '''Build the output paths from tags.

        Defaults (when the parameter is empty or "default"):
            output_root_fp  ./data (relative to the project root)
            output_sub_fp   {role}/{spectra provision tag}/{preparation alias}/{scope tag}   (spectra, all)
                            {role}/{scope tag}                                               (indicator, covariate)
                            {role}/{provision tag}/{scope tag}                               (observation, provision given)
            output_name     {begin}-{end}_{bandwidth}                                        (spectra)
                            {aliases}_{min_profile}-{max_profile}                            (indicator, covariate)
                            {begin}-{end}_{bandwidth}+{indicator aliases}[+{covariate aliases}]_{min}-{max}  (all)

        A class filtered selection gets __{filter part} appended to the default output_name (see _Filter_name_part);
        output_suffix replaces the filter part (and is appended also to a given output_name), "none" leaves it out.

        Returns (out_dir, params_fpn, data_fpn, output_name).
        '''
        p = self.process_S.process.parameters

        root_fp = self._Param('output_root_fp', 'default')

        if root_fp in ('', 'default'):
            root_fp = './data'

        if self.project_root_FP and not os.path.isabs(root_fp):
            root_fp = Get_project_path(self.project_root_FP, root_fp)

        sub_fp = self._Param('output_sub_fp', 'default')

        if sub_fp in ('', 'default') and role == 'compiled':

            sub_fp = 'compiled'

        elif sub_fp in ('', 'default'):

            sub_L = [role]

            if spectra_D:
                sub_L.extend([spectra_D['provision'][2], spectra_D['preparation'][2] if spectra_D['preparation'] else 'all-prep'])

            elif provision:
                sub_L.append(provision[2])

            sub_L.append(scope_D['scope_tag'])

            sub_fp = os.path.join(*sub_L)

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):

            parts = []

            if spectra_D:
                parts.append('%s-%s_%s' % (p.begin_wavelength, p.end_wavelength, p.output_bandwidth))

            parts.extend(self._Feature_name_part(f) for f in (indicators, covariates) if f)

            output_name = '+'.join(parts)

            if indicators or covariates:
                output_name += '_%s-%s' % (p.min_profile, p.max_profile)

            suffix = self._Param('output_suffix', 'default')

            if suffix in ('', 'default'):
                suffix = self._Filter_name_part(scope_D['sample_filter'])

        else:

            suffix = self._Param('output_suffix', 'default')

            if suffix in ('', 'default'):
                suffix = ''

        if suffix and suffix != 'none':
            output_name += '__%s' % suffix

        # A compiled dataset gets a folder of its own, ready to use as project_root_fp (as from compile_dataset)
        out_dir = os.path.join(root_fp, sub_fp, output_name) if role == 'compiled' else os.path.join(root_fp, sub_fp)

        return (out_dir, os.path.join(out_dir, '%s.json' % output_name),
                os.path.join(out_dir, '%s.parquet' % output_name), output_name)

    # ------------------------------------------------------------------
    # Data retrieval
    # ------------------------------------------------------------------

    def _Resolve_spectra(self):
        '''Resolve the spectra provision and preparation. Returns spectra_D or None on error.'''

        provision = self._Find_one('observation_utility', 'provision', self._Param('spectra_provision'))

        if not provision:
            return None

        preparation = None

        preparation_value = self._Param('spectra_preparation_name')

        if preparation_value:

            preparation = self._Find_one('observation_utility', 'preparation', preparation_value)

            if not preparation:
                return None

        return {'provision': provision, 'preparation': preparation}

    def _Spectra_df(self, scope_D, spectra_D, output_signal_type):
        '''Retrieve, clip and resample the spectra of the samples in scope.

        Returns (DataFrame [sample_id + band columns], band column names, output wavelengths), or None.
        Spectra from more than one observation log of a sample are an error (_Single_observation_log); several
        spectra of a sample in one log (subsamples, replicates) are aggregated by the aggregate parameter.
        '''
        p = self.process_S.process.parameters

        provision = spectra_D['provision']

        input_wl = self.pg_ai4sh_C._Retrieve_spectrometer_wavelengths({'provision_name': provision[1]}, self.pg_session_C)

        if input_wl is None:

            print('    ⚠️  No spectrometer found for provision: %s' % provision[1])

            return None

        input_wl = np.array(input_wl, dtype=float)

        if p.begin_wavelength+1 < input_wl[0] or p.end_wavelength-1 > input_wl[-1]:

            print('    ⚠️  Wavelength range [%d–%d nm] exceeds spectrometer range [%.0f–%.0f nm]; skipping.' % (
                p.begin_wavelength, p.end_wavelength, input_wl[0], input_wl[-1]))

            return None

        # Build output wavelength grid based on the native array (no assumed input_bandwidth)
        output_wl = np.arange(p.begin_wavelength, p.end_wavelength + 1, p.output_bandwidth, dtype=int)

        if self.verbose:

            print('    Spectrometer wavelengths: %d bands (%.0f–%.0f nm)' % (len(input_wl), input_wl[0], input_wl[-1]))

            print('    Output grid: %d bands (%d–%d nm, step %d nm)' % (
                len(output_wl), output_wl[0], output_wl[-1], p.output_bandwidth))

        preparation_id = spectra_D['preparation'][0] if spectra_D['preparation'] else None

        aggregate = self._Aggregate()

        if aggregate is None:
            return None

        spectra_recs = self._Restrict_observation_logs(self.pg_ai4sh_C._Retrieve_spectra_for_scope(
            scope_D, provision[0], preparation_id, self.pg_session_C), 3, 'spectral')

        if not spectra_recs:

            print('    ⚠️  No spectral data found for %s / provision %s' % (scope_D['scope_tag'], provision[1]))

            return None

        if self.verbose:

            print('    Spectral records from DB: %d' % len(spectra_recs))

        log_df = pd.DataFrame([(r[0], r[2], r[3], r[4]) for r in spectra_recs],
                              columns=['sample_id', 'log_id', 'log_name', 'log_tag'])

        if not self._Single_observation_log(log_df, ['sample_id'], 'samples'):
            return None

        as_absorbance = DEFAULT_SIGNAL_TYPE == 'refl' and output_signal_type == 'absorb'

        # Clip native wavelengths to requested range
        mask = (input_wl >= p.begin_wavelength) & (input_wl <= p.end_wavelength)

        clipped_wl = input_wl[mask]

        if len(clipped_wl) < 2:

            print('    ⚠️  Less than 2 native bands in the requested range; skipping.')

            return None

        wl_col_names = [Band_col_name(wl) for wl in output_wl]

        rows = []

        for sample_id, signal_array, *_ in spectra_recs:

            # Resample to output grid using native spacing (no assumed input_bandwidth)
            resampled = np.interp(output_wl, clipped_wl, np.array(signal_array, dtype=float)[mask])

            if as_absorbance:
                # log10(1/R) — standard apparent absorbance used in soil/NIR spectroscopy
                resampled = -np.log10(np.maximum(resampled, 1e-6))

            rows.append([sample_id] + list(resampled))

        spectra_df = pd.DataFrame(rows, columns=['sample_id'] + wl_col_names)

        n_replicates = len(spectra_df) - spectra_df['sample_id'].nunique()

        if n_replicates:

            print('    Aggregating (%s) %d subsample/replicate spectra of %d samples' % (
                self._Param('aggregate', 'average') or 'average', len(spectra_df),
                int((spectra_df['sample_id'].value_counts() > 1).sum())))

            spectra_df = spectra_df.groupby('sample_id', as_index=False).agg(aggregate)

        spectra_df[wl_col_names] = spectra_df[wl_col_names].round(6)

        return spectra_df, wl_col_names, output_wl

    def _Ask_skip(self, label, what):
        '''Ask whether to continue without indicator label (a translation is missing). True = skip it, False = stop.'''

        confirm = input("⚠️ Continue without indicator '%s' (%s translation missing)? (y); stop(n): " % (label, what))

        if confirm.lower() != 'y':
            print('    Skipping — output not saved.')
            return False

        return True

    def _Harmoniser(self):
        '''The Harmoniser of this selection (harmonise, harmonise_species), created once per selection; None on error.'''

        if getattr(self, 'harmoniser_C', None) is None:

            self.harmoniser_C = Harmoniser(self._Param('harmonise', 'none'), self._Param('harmonise_species', 'soil'),
                                           self.pg_ai4sh_C, self.pg_session_C, self.verbose)

        return self.harmoniser_C if self.harmoniser_C.ok else None

    def _Translate_units(self, lab_df):
        '''Translate recorded values to one unit and, with the harmonise parameter, one analysis method per indicator,
        so values from different provisions can be saved and merged together (src/ai4sh/harmonise.py).

        Target unit: the harmonise target unit if set (not native), else targetfeaturesymbols.json. Target method: the
        harmonise target method; none = native. The applied translations are reported per indicator in the params
        JSON (harmonisation).

        lab_df columns: sample_id, label, value, unit_name (+ method_name, provision_name, source_indicator). Returns
        (lab_df without unit_name, method_name, provision_name and source_indicator, units_D, skipped labels) or None
        if the user stops.

        source_indicator: the indicator of rows retrieved under a target label (harmonise source_indicators, e.g. ec-e
        under ec). A source group without a translation is dropped with a warning; the rest of the label is kept.
        Function translations get the sample ids of their rows (e.g. the texture of each sample).
        '''
        target_units_D = Load_target_units(self._Param('targetfeaturesymbols', 'default') or 'default', self.verbose)

        harmoniser = self._Harmoniser()

        if harmoniser is None:
            return None

        for col in ('method_name', 'provision_name', 'source_indicator'):
            if col not in lab_df.columns:
                lab_df = lab_df.assign(**{col: None})

        skip_labels, units_D, drop_index = [], {}, []

        for label in list(lab_df['label'].unique()):

            ind_mask = lab_df['label'] == label

            dst_method, dst_unit = harmoniser.Target(label, fallback_unit=target_units_D.get(label))

            src_units = [u for u in lab_df.loc[ind_mask, 'unit_name'].unique() if u]

            # No target unit or target 'native': keep whatever unit the DB recorded
            if not dst_unit:

                if len(src_units) > 1:
                    print('    ⚠️  Indicator %s has mixed native units in the DB: %s — '
                          'using "%s" for the saved unit label' % (label, src_units, src_units[0]))

                if src_units:
                    units_D[label] = src_units[0]

            else:
                units_D[label] = dst_unit

            groups = lab_df.loc[ind_mask].groupby(['unit_name', 'method_name', 'provision_name', 'source_indicator'],
                                                  dropna=False).groups

            for (src_unit, src_method, provision, source), index in groups.items():

                src_unit, src_method, provision, source = [None if pd.isna(x) else x
                                                           for x in (src_unit, src_method, provision, source)]

                rows = lab_df.index.isin(index)

                try:

                    lab_df.loc[rows, 'value'], source_D = harmoniser.Translate(
                        lab_df.loc[rows, 'value'], label, src_unit, src_method, dst_unit, dst_method, provision,
                        report=False, sample_ids=lab_df.loc[rows, 'sample_id'].tolist(),
                        method_unit=(getattr(self, '_source_options_D', {}).get(source) or {}).get('method_unit')
                        if source else None)

                    if source:
                        source_D['source_indicator'] = source

                    harmoniser.Report(label, source_D)

                except MissingTranslation as e:

                    if source:

                        print('    ⚠️  %s\n    Source indicator %s (%s, %d values) left out of %s.'
                              % (e, source, provision, int(rows.sum()), label))

                        drop_index.extend(index)

                        continue

                    print('    ⚠️  %s' % e)

                    if not self._Ask_skip(label, e.kind):
                        return None

                    skip_labels.append(label)

                    units_D.pop(label, None)

                    harmoniser.report_D.pop(label, None)

                    break

        self.harmonisation_D = harmoniser.report_D

        self.harmonise_param = harmoniser.raw

        lab_df = lab_df[~lab_df['label'].isin(skip_labels) & ~lab_df.index.isin(drop_index)]

        return lab_df.drop(columns=['unit_name', 'method_name', 'provision_name', 'source_indicator']), units_D, skip_labels

    def _Source_indicator_ids(self, label_D):
        '''With harmonise: {indicator id: (target label, source indicator)} of the source indicators of the requested
        labels (harmonise target "source_indicators", e.g. ec-e under ec), retrieved under the target label. A source
        indicator that is also requested itself stays its own column (an explicit request wins).'''

        harmoniser = self._Harmoniser()

        if harmoniser is None or not harmoniser.active:
            return {}

        source_D = {}

        for label in list(label_D.values()):

            rec = self._Indicator_record(label)

            for source, options in harmoniser.Source_indicators(label, (rec[1], rec[2]) if rec else ()).items():

                src_rec = self._Indicator_record(source)

                if not src_rec:

                    print('    ⚠️  Source indicator %s of %s (harmonise) not found' % (source, label))

                    continue

                if src_rec[0] in label_D:

                    print('    Source indicator %s of %s is selected itself: kept as its own column, not harmonised '
                          'to %s' % (source, label, label))

                    continue

                source_D[src_rec[0]] = (label, src_rec[2] or source)

                self.__dict__.setdefault('_source_options_D', {})[src_rec[2] or source] = options

                if self.verbose:
                    print('    Harmonise: %s also includes %s (source indicator)' % (label, src_rec[2] or source))

        return source_D

    def _Indicator_record(self, label):
        '''(id, name, alias, quantity) of the indicator with name or alias label (cached), or None.'''

        cache_D = self.__dict__.setdefault('_indicator_record_D', {})

        if label not in cache_D:
            cache_D[label] = self.pg_ai4sh_C._Retrieve_indicator_for_select(label, self.pg_session_C)

        return cache_D[label]

    def _Provision_priority(self, recs, label_D):
        '''provision_array (priority list, highest first; name, alias or tag): measurements of unlisted provisions are
        dropped; empty = all records. A provision that is not found is reported by _Find_one and left out.

        provision_scope:
            indicator (default)  per sample and indicator the first listed provision that has it. A sample can then
                                 combine indicators of competing provisions (e.g. clay from one lab, sand from another):
                                 such samples are counted and a warning is printed.
            sample               per sample one provision of a competing set: provisions that report a common indicator
                                 of that sample compete, and the highest-priority one is kept for all its indicators.
                                 A provision that shares no indicator with a kept one (e.g. the soil cylinder for bulk
                                 density) is kept too. A higher-priority provision is passed over when a competitor is
                                 more complete: its indicators are a strict subset of the competitor's, or the
                                 competitor has a complete texture and it has not (harmonise.Texture_complete).
        Counts (params JSON): provision_competing_samples (both scopes), provision_mixed_samples (indicator),
        provision_incomplete_passed_over (sample).

        recs: _Retrieve_measurements_for_scope rows (provision name last). Returns (recs, {label: {provision: n}}).
        '''
        priority_L = []

        for name in self._Parse_array('provision_array'):

            # name, alias or tag in the job; the records carry the provision name
            provision = self._Find_one('observation_utility', 'provision', name)

            if provision:
                priority_L.append(provision[1].lower())

        if not priority_L:
            return recs, {}

        scope = (self._Param('provision_scope', 'indicator') or 'indicator').lower()

        if scope not in ('indicator', 'sample'):

            print('    ⚠️  provision_scope must be indicator or sample, not %s - indicator used' % scope)

            scope = 'indicator'

        def Prov(r):
            return (r[10] or '').lower()

        listed = [r for r in recs if Prov(r) in priority_L]

        # Per sample: the indicators of each listed provision
        sample_D = {}

        for r in listed:
            sample_D.setdefault(r[0], {}).setdefault(Prov(r), set()).add(r[1])

        # Texture keys of the indicators (alias if a texture class), for the completeness check of the sample rule
        def Texture_keys(ind_ids):

            keys = set()

            for ind_id in ind_ids:

                rec = self._Indicator_record(label_D[ind_id])

                for name in (rec[2], rec[1]) if rec else (label_D[ind_id],):
                    if name in TEXTURE_KEYS:
                        keys.add(name)
                        break

            return keys

        def More_complete(a, b):
            # b is more complete than a: a strict subset of b, or b has a complete texture and a has not
            return a < b or (Texture_complete(Texture_keys(b)) and not Texture_complete(Texture_keys(a)))

        # Per sample the provisions kept by the sample rule (in priority order: keep a provision unless it shares an
        # indicator with one already kept, or a lower-priority competitor is more complete), the samples with competing
        # provisions, the samples where a higher-priority provision was passed over as less complete, and the samples
        # where the indicator rule mixes competing provisions
        keep_D, mixed, competing, incomplete = {}, [], [], []

        for sample_id, prov_D in sample_D.items():

            ordered = sorted(prov_D, key=priority_L.index)

            kept_provs, kept_inds = [], set()

            for i, prov in enumerate(ordered):

                if prov_D[prov] & kept_inds:
                    continue

                rivals = [c for c in ordered[i + 1:] if prov_D[c] & prov_D[prov] and not (prov_D[c] & kept_inds)]

                if any(More_complete(prov_D[prov], prov_D[c]) for c in rivals):

                    incomplete.append(sample_id)

                    continue

                kept_provs.append(prov)

                kept_inds |= prov_D[prov]

            keep_D[sample_id] = set(kept_provs)

            if any(prov_D[a] & prov_D[b] for i, a in enumerate(ordered) for b in ordered[i + 1:]):
                competing.append(sample_id)

        if scope == 'sample':

            kept = [r for r in listed if Prov(r) in keep_D[r[0]]]

        else:

            rank_D = {}

            for r in listed:

                key = (r[0], r[1])

                rank_D[key] = min(rank_D.get(key, len(priority_L)), priority_L.index(Prov(r)))

            kept = [r for r in listed if priority_L.index(Prov(r)) == rank_D[(r[0], r[1])]]

            # Mixed: a sample whose kept values come from two provisions that compete (report a common indicator)
            used_provs_D = {}

            for r in kept:
                used_provs_D.setdefault(r[0], set()).add(Prov(r))

            for sample_id, provs in used_provs_D.items():

                provs, prov_D = sorted(provs), sample_D[sample_id]

                if any(prov_D[a] & prov_D[b] for i, a in enumerate(provs) for b in provs[i + 1:]):
                    mixed.append(sample_id)

            if mixed:

                print('    ⚠️  provision_scope indicator: %d samples combine indicators of competing provisions (e.g. '
                      'clay from one lab, sand from another); set provision_scope: sample to keep one per sample'
                      % len(mixed))

        self.provision_mixed_n = len(mixed)

        self.provision_competing_n = len(competing)

        self.provision_incomplete_n = len(set(incomplete)) if scope == 'sample' else 0

        if self.verbose:

            print('    provision_scope %s: %d samples with competing provisions%s' % (
                scope, len(competing), ', %d with a less complete higher-priority provision passed over'
                % self.provision_incomplete_n if scope == 'sample' else ''))

        used_D = {}

        for r in {(r[0], r[1], r[10]) for r in kept}:
            used_D.setdefault(label_D[r[1]], {}).setdefault(r[2], 0)
            used_D[label_D[r[1]]][r[2]] += 1

        if self.verbose:

            for label, prov_D in used_D.items():
                print('    %s: samples per provision %s' % (label, prov_D))

        return kept, used_D

    def _Screen_values(self, lab_df, units_D):
        '''Drop numeric values that are missing-value codes or outside the valid range of their unit,
        and report them per label, so that e.g. -999 or a negative clay content never reach the models.

        lab_df columns: sample_id, label, value (already in the unit units_D[label]).
        '''
        values = pd.to_numeric(lab_df['value'], errors='coerce')

        bad = values.isna() | values.isin(MISSING_VALUE_CODES)

        for label, unit in units_D.items():

            valid_range = Valid_unit_range(unit)

            if valid_range is None:
                continue

            vmin, vmax = valid_range

            mask = lab_df['label'] == label

            if vmin is not None:
                bad |= mask & (values < vmin)

            if vmax is not None:
                bad |= mask & (values > vmax)

        if bad.any():

            for label, group in lab_df[bad].groupby('label'):

                print('    ⚠️  %s: %s value(s) are missing codes or outside the valid range for %s, set to missing: %s'
                      % (label, len(group), units_D.get(label, 'unknown unit'),
                         sorted(group['value'].unique().tolist())[:5]))

        return lab_df[~bad]

    def _Feature_df(self, scope_D, features, role):
        '''Retrieve indicators/covariates of the samples in scope as one wide DataFrame.

        Returns (DataFrame [sample_id + one column per label], units_D, labels with data), or None.
        Nominal values (classifications, landscape classes) are saved as text with unit "class".
        '''
        frames, units_D = [], {}

        numeric = [f for f in features if f['kind'] == 'measurement']

        if numeric:

            label_D = {f['id']: f['label'] for f in numeric}

            source_D = self._Source_indicator_ids(label_D)

            label_D.update({ind_id: target for ind_id, (target, _src) in source_D.items()})

            aggregate = self._Aggregate()

            if aggregate is None:
                return None

            recs = self._Restrict_observation_logs(self.pg_ai4sh_C._Retrieve_measurements_for_scope(
                scope_D, list(label_D), self.pg_session_C), 5, 'indicator/covariate', 1, label_D)

            recs, used_D = self._Provision_priority(recs, label_D)

            self.provision_used_D.update(used_D)

            if recs:

                log_df = pd.DataFrame([(r[0], label_D[r[1]], r[4], r[5], r[6]) for r in recs],
                                      columns=['sample_id', 'label', 'log_id', 'log_name', 'log_tag'])

                if not self._Single_observation_log(log_df, ['sample_id', 'label'], 'sample/indicator pairs'):
                    return None

                lab_df = pd.DataFrame([(r[0], label_D[r[1]], r[2], r[3], r[9], r[10],
                                        source_D[r[1]][1] if r[1] in source_D else None) for r in recs],
                                      columns=['sample_id', 'label', 'value', 'unit_name', 'method_name', 'provision_name',
                                               'source_indicator'])

                translated = self._Translate_units(lab_df)

                if translated is None:
                    return None

                lab_df, numeric_units_D, _ = translated

                units_D.update(numeric_units_D)

                lab_df = self._Screen_values(lab_df, numeric_units_D)

                n_multi = int((lab_df.groupby(['sample_id', 'label']).size() > 1).sum())

                if n_multi and self.verbose:

                    print('    Aggregating (%s) subsample/replicate values of %d sample/indicator pairs' % (
                        self._Param('aggregate', 'average') or 'average', n_multi))

                frames.append(lab_df.pivot_table(index='sample_id', columns='label', values='value', aggfunc=aggregate, dropna=False))

        classes = [f for f in features if f['kind'] == 'classification']

        if classes:

            label_D = {f['id']: f['label'] for f in classes}

            recs = self._Restrict_observation_logs(self.pg_ai4sh_C._Retrieve_classifications_for_scope(
                scope_D, list(label_D), self.pg_session_C), 4, 'class', 1, label_D)

            if recs:

                log_df = pd.DataFrame([(r[0], label_D[r[1]], r[3], r[4], r[5]) for r in recs],
                                      columns=['sample_id', 'label', 'log_id', 'log_name', 'log_tag'])

                if not self._Single_observation_log(log_df, ['sample_id', 'label'], 'sample/class pairs'):
                    return None

                class_df = pd.DataFrame([(r[0], label_D[r[1]], r[2]) for r in recs], columns=['sample_id', 'label', 'value'])

                frames.append(class_df.pivot_table(index='sample_id', columns='label', values='value', aggfunc='first', dropna=False))

                units_D.update({label: 'class' for label in class_df['label'].unique()})

        for f in [f for f in features if f['kind'] == 'landscape']:

            recs = self.pg_ai4sh_C._Retrieve_landscape_for_scope(
                scope_D, f['label'], f['landscape'], f['rank_id'], self.pg_session_C)

            if recs:

                frames.append(pd.DataFrame([r[:2] for r in recs], columns=['sample_id', f['label']]).set_index('sample_id'))

                units_D[f['label']] = 'class'

                # Lookup from the class value (tag) to its name, display_name, alias and rank, for plotting
                self.class_labels_D[f['label']] = {r[1]: {'name': r[2], 'display_name': r[3], 'alias': r[4], 'rank': r[5]}
                                                   for r in recs}

                if f['rank'] != 'lowest':

                    order = ('order', 'family', 'genus')

                    coarser = sum(1 for r in recs if r[5] in order and order.index(r[5]) < order.index(f['rank']))

                    if coarser:

                        print('    ⚠️  %s: %d of %d samples recorded at a coarser rank than %s, kept as recorded'
                              % (f['label'], coarser, len(recs), f['rank']))

        if not frames:

            print('    ⚠️  No %s data found for %s: %s' % (role, scope_D['scope_tag'], [f['label'] for f in features]))

            return None

        # Samples with at least one value are kept; missing values are NaN (the machine learning steps mask
        # them per indicator), so a sparse indicator (e.g. cec) does not remove samples from the others
        feature_df = pd.concat(frames, axis=1)

        feature_df.columns.name = None

        # Keep the requested order
        labels = [f['label'] for f in features if f['label'] in feature_df.columns]

        missing = [f['label'] for f in features if f['label'] not in feature_df.columns]

        if missing and not self._Confirm_missing(missing, role):
            return None

        return feature_df[labels].reset_index(), units_D, labels

    # ------------------------------------------------------------------
    # Main select logic
    # ------------------------------------------------------------------

    def _Identify_indicator(self):
        '''Print the number of samples in scope (dataset/campaign/sampling_log, class filters, sample_source)
        per class filter entry, spectra provision and indicator, flagging counts below min_samples. No data saved.'''

        scope_D = self._Resolve_scope()

        if not scope_D:
            return

        min_samples = self._Param('min_samples', DEFAULT_MIN_SAMPLES)

        min_samples = int(min_samples) if str(min_samples).strip() not in ('', 'default') else DEFAULT_MIN_SAMPLES

        def flag(n):
            return '  ⚠️  < %d' % min_samples if n < min_samples else ''

        scope = ' / '.join('%s "%s"' % (level, scope_D[level][1]) for level in ('dataset', 'campaign', 'sampling_log')
                           if scope_D[level])

        print('\n    Querying available data for %s' % scope)

        if scope_D['source']:
            print('    Sample source: %s' % scope_D['source']['file'])

        for label, values in scope_D['sample_filter'].items():
            print('    Filter %s: %s' % (label, values))

        n_samples = self.pg_ai4sh_C._Retrieve_n_samples_for_scope(scope_D, self.pg_session_C)

        print('\n    Samples in scope: %d%s' % (n_samples, flag(n_samples)))

        if not n_samples:
            return

        # ---- Samples per class filter entry ----
        class_df = self._Class_columns_df(scope_D)

        if class_df is not None:

            for col in [c for c in class_df.columns if c != 'sample_id']:

                print('\n    Samples per %s:' % col)

                for value, n in class_df[col].value_counts().items():
                    print('        - %s: %d%s' % (value, n, flag(n)))

        # ---- Spectral sensors (provisions) ----
        provisions = self.pg_ai4sh_C._Retrieve_provision_counts_for_scope(scope_D, self.pg_session_C)

        print('\n    Spectral sensors (provisions):' if provisions else '\n    No spectra found.')

        for name, n in provisions:
            print('        - %s: %d samples%s' % (name, n, flag(n)))

        # ---- Indicators ----
        indicators = self.pg_ai4sh_C._Retrieve_indicator_counts_for_scope(
            scope_D, sorted(MISSING_VALUE_CODES), self.pg_session_C)

        print('\n    Indicators (samples with a value):' if indicators else '\n    No indicators found.')

        for name, alias, unit, n in indicators:

            alias_str = ' (%s)' % alias if alias and alias != name else ''

            unit_str = ' [%s]' % unit if unit else ''

            print('        - %s%s%s: %d%s' % (name, alias_str, unit_str, n, flag(n)))

    def _Select_data(self, role):
        '''Select spectra, indicators and/or covariates for the samples in scope, apply the depth and data
        range filters and save as Parquet + params JSON. role: spectra, indicator, covariate or all.'''

        p = self.process_S.process.parameters

        self.class_labels_D = {}

        self.harmonisation_D, self.harmonise_param, self.harmoniser_C, self.provision_used_D = {}, 'none', None, {}

        # ---- 1. Resolve what to select ----
        scope_D = self._Resolve_scope()

        if not scope_D:
            return

        spectra_D = None

        output_signal_type = None

        if role == 'spectra' or (role == 'compiled' and self._Param('spectra_provision')):

            spectra_D = self._Resolve_spectra()

            if not spectra_D:
                return

            # Stored spectra are reflectance (hard-coded until the sensor signal type is in the DB)
            try:

                output_signal_type = Normalize_signal_type(
                    self._Param('output_spectra_signal') or self._Param('output_unit') or DEFAULT_SIGNAL_TYPE)

            except ValueError as e:

                print('    ❌ ERROR: output_spectra_signal: %s' % e)

                return

            if output_signal_type not in (DEFAULT_SIGNAL_TYPE, 'absorb'):

                print('    ❌ ERROR: conversion from %s to %s is not supported' % (DEFAULT_SIGNAL_TYPE, output_signal_type))

                return

        indicators, covariates, not_found = [], [], []

        if role in ('indicator', 'compiled'):

            indicators, missing = self._Resolve_features(self._Parse_array('indicator_array'))

            not_found += missing

        if role in ('covariate', 'compiled'):

            covariates, missing = self._Resolve_features(self._Parse_array('covariate_array'))

            not_found += missing

        if role == 'indicator' and not indicators and not not_found:

            print('    ❌ ERROR: select_indicator_only requires indicator_array')

            return

        if role == 'covariate' and not covariates and not not_found:

            print('    ❌ ERROR: select_covariate_only requires covariate_array')

            return

        if not_found:

            print('    ❌ ERROR: not found as indicator or landscape covariate: %s' % not_found)

            if not indicators and not covariates and role != 'compiled':
                return

            if not self._Confirm_missing(not_found, 'indicator/covariate'):
                return

        # A compiled dataset is spectra and/or covariates, with indicators for modeling, without for prediction
        if role == 'compiled' and not (spectra_D or covariates):

            print('    ❌ ERROR: %s requires spectra (spectra_provision) and/or covariates (covariate_array), and '
                  'indicators (indicator_array) for a dataset to model on' % self.process_S.process.process)

            return

        out_dir, params_fpn, data_fpn, output_name = self._Ml_output_paths(role, scope_D, spectra_D, indicators, covariates)

        if os.path.exists(data_fpn) and not self.process_S.process.overwrite:

            print('    Subset already exists, skipping: %s' % data_fpn)

            return

        # ---- 2. Retrieve ----
        df = pd.DataFrame(self.pg_ai4sh_C._Retrieve_sample_keys_for_scope(scope_D, self.pg_session_C), columns=KEY_COLUMNS)

        if df.empty:

            print('    ⚠️  No samples found for %s' % scope_D['scope_tag'])

            return

        units_D, wl_col_names, output_wl = {}, [], []

        # Class columns (the filter entry each sample matched) follow the key columns
        class_df = self._Class_columns_df(scope_D)

        class_cols = []

        if class_df is not None:

            class_cols = [c for c in class_df.columns if c != 'sample_id']

            df = df.merge(class_df, on='sample_id', how='left')

            units_D.update({c: 'class' for c in class_cols})

        if spectra_D:

            spectra = self._Spectra_df(scope_D, spectra_D, output_signal_type)

            if spectra is None:
                return

            spectra_df, wl_col_names, output_wl = spectra

            df = df.merge(spectra_df, on='sample_id', how='inner')

            units_D = Set_signal_type(units_D, wl_col_names, output_signal_type)

        feature_labels_D = {}

        # Indicators are required (inner join); covariates added to an all-in-one selection are optional (left join)
        for kind, features, how in (('indicator', indicators, 'inner'),
                                    ('covariate', covariates, 'inner' if role == 'covariate' else 'left')):

            if not features:
                continue

            result = self._Feature_df(scope_D, features, kind)

            if result is None:
                return

            feature_df, feature_units_D, feature_labels_D[kind] = result

            duplicates = [c for c in feature_df.columns if c != 'sample_id' and c in df.columns]

            if duplicates:

                print('    ❌ ERROR: %s columns already selected: %s' % (kind, duplicates))

                return

            df = df.merge(feature_df, on='sample_id', how=how)

            units_D.update(feature_units_D)

        # ---- 3. Depth filter (only when profile data exists) ----
        before = len(df)

        df = df[~(df['profile_min'].notna() & (df['profile_min'] < p.min_profile))]

        df = df[~(df['profile_max'].notna() & (df['profile_max'] > p.max_profile))]

        if self.verbose and before - len(df):

            print('    Excluded by depth filter: %d' % (before - len(df)))

        # ---- 4. Data range filter ----
        # A value outside its range is set to missing; the other values of the sample are kept (as indicator_range)
        data_range = self._Parse_data_range()

        indicator_cols = [c for c in feature_labels_D.get('indicator', []) if c in df.columns]

        empty_before = df[indicator_cols].isna().all(axis=1) if indicator_cols else None

        range_blanked = {}

        for label, rng in data_range.items():

            if label not in df.columns:

                print('    ⚠️  data_range indicator not in results: %s' % label)

                continue

            values = pd.to_numeric(df[label], errors='coerce')

            outside = pd.Series(False, index=df.index)

            if 'min' in rng:
                outside |= values < rng['min']

            if 'max' in rng:
                outside |= values > rng['max']

            if outside.any():

                df.loc[outside, label] = np.nan

                range_blanked[label] = int(outside.sum())

        if range_blanked and self.verbose:

            print('    Set to missing by data_range: %s' % ', '.join('%s %d' % kv for kv in range_blanked.items()))

        # A sample without any indicator value is of no use for modeling (removed whenever indicators are selected)
        if indicator_cols:

            empty = df[indicator_cols].isna().all(axis=1)

            if empty.any():

                n_range = int((empty & ~empty_before).sum())

                df = df[~empty]

                if self.verbose:

                    print('    Excluded, no indicator value: %d%s' % (
                        int(empty.sum()), ' (%d emptied by data_range)' % n_range if n_range else ''))

        if df.empty:

            print('    ⚠️  No samples remain after all filters — nothing to save')

            return

        if role == 'compiled':

            indicator_cols = [c for c in feature_labels_D.get('indicator', []) if df[c].notna().any()]

            covariate_cols = [c for c in feature_labels_D.get('covariate', []) if df[c].notna().any()]

            if not (wl_col_names or covariate_cols):

                print('    ❌ ERROR: no spectra or covariates with data for the samples in scope — nothing saved')

                return

            if not indicator_cols:

                print('    ⚠️  no indicators — saved as a dataset for prediction (purpose: prediction), not for modeling')

        # ---- 5. Save ----
        os.makedirs(out_dir, exist_ok=True)

        Save_parquet_with_units(df.reset_index(drop=True), data_fpn, units_D)

        dataset, campaign, sampling_log = scope_D['dataset'], scope_D['campaign'], scope_D['sampling_log']

        params_D = {
            'role': role,
            'dataset_name': dataset[1],
            'dataset_tag': dataset[2],
            'campaign_name': campaign[1] if campaign else '',
            'campaign_tag': campaign[2] if campaign else '',
            'sampling_log_name': sampling_log[1] if sampling_log else '',
            'sampling_log_tag': sampling_log[2] if sampling_log else '',
            'sample_array': scope_D['sample_names'],
            'min_profile': int(p.min_profile),
            'max_profile': int(p.max_profile),
            'indicator_array': feature_labels_D.get('indicator', []),
            'covariate_array': feature_labels_D.get('covariate', []),
            'covariate_rank': {f['label']: f['rank'] for f in covariates if f['kind'] == 'landscape'},
            'class_labels': {k: v for k, v in self.class_labels_D.items() if k in df.columns},
            'indicator_units': {k: v for k, v in units_D.items() if k not in wl_col_names and k not in class_cols},
            'harmonise': self.harmonise_param,
            'harmonisation': self.harmonisation_D,
            'provision_array': self._Parse_array('provision_array'),
            'provision_scope': (self._Param('provision_scope', 'indicator') or 'indicator').lower(),
            'provision_used': self.provision_used_D,
            'provision_competing_samples': getattr(self, 'provision_competing_n', 0),
            'provision_mixed_samples': getattr(self, 'provision_mixed_n', 0),
            'provision_incomplete_passed_over': getattr(self, 'provision_incomplete_n', 0),
            'data_range': data_range,
            'sample_filter': scope_D['sample_filter'],
            'sample_source': scope_D['source']['file'] if scope_D['source'] else '',
            'class_columns': class_cols,
            'observation_log_array': self._Parse_array('observation_log_array'),
            'aggregate': self._Param('aggregate', 'average') or 'average',
            'output_name': output_name,
            'n_samples': len(df),
        }

        if spectra_D:

            params_D.update({
                'provision_name': spectra_D['provision'][1],
                'provision_tag': spectra_D['provision'][2],
                'preparation_name': spectra_D['preparation'][1] if spectra_D['preparation'] else '',
                'preparation_tag': spectra_D['preparation'][2] if spectra_D['preparation'] else '',
                'begin_wavelength': int(p.begin_wavelength),
                'end_wavelength': int(p.end_wavelength),
                'output_bandwidth': int(p.output_bandwidth),
                'output_unit': output_signal_type,
                'output_wavelengths': [int(w) for w in output_wl],
            })

        if role == 'compiled':

            # The same blocks as from compile_dataset; the model processes read the covariates from here
            params_D['column_blocks'] = {'indicator': indicator_cols, 'covariate': covariate_cols,
                                         'spectra': list(wl_col_names)}

            params_D['inputs'] = [{'file': '', 'source': 'database', 'role': 'compiled', 'n_samples': len(df)}]

            params_D['purpose'] = 'modeling' if indicator_cols else 'prediction'

        Dump_json(params_fpn, params_D, verbose=self.verbose)

        # The selection becomes the previous dataframe of its directory (read when parquet_file is empty)
        note = '%s: %d samples' % (role, len(df))

        if scope_D['sample_filter']:
            note += ', filter %s' % scope_D['sample_filter']

        Register_parquet(data_fpn, self.process_S.process.process, note)

        print('    Saved %d samples → %s' % (len(df), data_fpn))

    def _Select_observations(self):
        '''Select numeric indicators unaggregated - one row per observation - with the group columns
        (OBSERVATION_KEY_COLUMNS: dataset/campaign/sampling_log/observation_log tags, provision serial nr) and per
        indicator a flag column below_dl__{indicator}, and save as Parquet + params JSON (role observation).

        Same scope, depth, data_range, observation_log_array and unit translation as select_indicator_only;
        provision (optional) restricts to the observation logs of one provision (instrument or service).
        '''
        p = self.process_S.process.parameters

        self.harmonisation_D, self.harmonise_param, self.harmoniser_C, self.provision_used_D = {}, 'none', None, {}

        scope_D = self._Resolve_scope()

        if not scope_D:
            return

        provision = None

        if self._Param('provision'):

            provision = self._Find_one('observation_utility', 'provision', self._Param('provision'))

            if not provision:
                return

        features, not_found = self._Resolve_features(self._Parse_array('indicator_array'))

        nominal = [f['label'] for f in features if f['kind'] != 'measurement']

        if nominal:
            print('    ⚠️  select_observations takes numeric indicators only, skipped: %s' % nominal)

        indicators = [f for f in features if f['kind'] == 'measurement']

        if not_found:

            print('    ❌ ERROR: not found as indicator: %s' % not_found)

            if not indicators or not self._Confirm_missing(not_found, 'indicator'):
                return

        if not indicators:

            print('    ❌ ERROR: select_observations requires numeric indicators in indicator_array')

            return

        out_dir, params_fpn, data_fpn, output_name = self._Ml_output_paths('observation', scope_D, None, indicators, [],
                                                                           provision)

        if os.path.exists(data_fpn) and not self.process_S.process.overwrite:

            print('    Subset already exists, skipping: %s' % data_fpn)

            return

        # ---- Retrieve: one row per measurement ----
        label_D = {f['id']: f['label'] for f in indicators}

        source_D = self._Source_indicator_ids(label_D)

        label_D.update({ind_id: target for ind_id, (target, _src) in source_D.items()})

        recs = self.pg_ai4sh_C._Retrieve_observations_for_scope(
            scope_D, list(label_D), self.pg_session_C, self._Parse_array('observation_log_array'),
            provision[0] if provision else None)

        if not recs:

            print('    ⚠️  No observations found for %s' % scope_D['scope_tag'])

            return

        obs_cols = ['observation_id', 'sample_id', 'observation_log_name', 'observation_log_tag', 'provision_serial_nr',
                    'subsample', 'replicate', 'observed_at']

        lab_df = pd.DataFrame([r[:8] + (label_D[r[8]], r[9], bool(r[10]), bool(r[11]), r[12], r[13], r[14],
                                        source_D[r[8]][1] if r[8] in source_D else None) for r in recs],
                              columns=obs_cols + ['label', 'value', 'below_dl', 'uncertain', 'unit_name', 'method_name',
                                                  'provision_name', 'source_indicator'])

        translated = self._Translate_units(lab_df)

        if translated is None:
            return

        lab_df, units_D, _ = translated

        lab_df = self._Screen_values(lab_df, units_D)

        # ---- Wide: one row per observation, a value and a below_dl column per indicator ----
        values_df = lab_df.pivot(index='observation_id', columns='label', values='value')

        obs_df = lab_df[obs_cols].drop_duplicates('observation_id').set_index('observation_id')

        df = obs_df.join(values_df)

        for flag, prefix in (('below_dl', BELOW_DL_PREFIX), ('uncertain', UNCERTAIN_PREFIX)):

            flags_df = lab_df.pivot(index='observation_id', columns='label', values=flag)

            flags_df = flags_df.astype('boolean').fillna(False).astype(bool)

            flags_df.columns = [prefix + c for c in flags_df.columns]

            df = df.join(flags_df)

        df = df.reset_index()

        keys_df = pd.DataFrame(self.pg_ai4sh_C._Retrieve_sample_keys_for_scope(scope_D, self.pg_session_C),
                               columns=KEY_COLUMNS)

        df = df.merge(keys_df, on='sample_id', how='left')

        df['dataset_tag'] = scope_D['dataset'][2]

        indicator_cols = [f['label'] for f in indicators if f['label'] in df.columns]

        flag_cols = [prefix + c for prefix in (BELOW_DL_PREFIX, UNCERTAIN_PREFIX) for c in indicator_cols]

        df = df[OBSERVATION_KEY_COLUMNS + indicator_cols + flag_cols]

        # ---- Exclude flagged values: set to missing (flag cleared), the other values of the observation are kept ----
        excluded_D = {}

        for flag_param, prefix in (('exclude_below_dl', BELOW_DL_PREFIX), ('exclude_uncertain', UNCERTAIN_PREFIX)):

            if not self._Param_bool(flag_param):
                continue

            n = 0

            for label in indicator_cols:

                flagged = df[prefix + label] & df[label].notna()

                n += int(flagged.sum())

                df.loc[flagged, label] = np.nan

                df.loc[flagged, prefix + label] = False

            excluded_D[flag_param] = n

            print('    Excluded by %s: %d values' % (flag_param, n))

        # ---- Depth filter (only when profile data exists) ----
        before = len(df)

        df = df[~(df['profile_min'].notna() & (df['profile_min'] < p.min_profile))]

        df = df[~(df['profile_max'].notna() & (df['profile_max'] > p.max_profile))]

        if self.verbose and before - len(df):
            print('    Excluded by depth filter: %d' % (before - len(df)))

        # ---- Data range filter: a value outside its range is set to missing ----
        data_range = self._Parse_data_range()

        for label, rng in data_range.items():

            if label not in indicator_cols:

                print('    ⚠️  data_range indicator not in results: %s' % label)

                continue

            values = pd.to_numeric(df[label], errors='coerce')

            outside = pd.Series(False, index=df.index)

            if 'min' in rng:
                outside |= values < rng['min']

            if 'max' in rng:
                outside |= values > rng['max']

            if outside.any():

                df.loc[outside, label] = np.nan

                if self.verbose:
                    print('    Set to missing by data_range: %s %d' % (label, int(outside.sum())))

        df = df[df[indicator_cols].notna().any(axis=1)]

        if df.empty:

            print('    ⚠️  No observations remain after all filters — nothing to save')

            return

        # ---- Save ----
        os.makedirs(out_dir, exist_ok=True)

        Save_parquet_with_units(df.reset_index(drop=True), data_fpn, units_D)

        dataset, campaign, sampling_log = scope_D['dataset'], scope_D['campaign'], scope_D['sampling_log']

        group_counts_D = {col: int(df[col].nunique()) for col in
                          ('provision_serial_nr', 'observation_log_tag', 'sampling_log_tag', 'campaign_tag')}

        params_D = {
            'role': 'observation',
            'dataset_name': dataset[1],
            'dataset_tag': dataset[2],
            'campaign_name': campaign[1] if campaign else '',
            'campaign_tag': campaign[2] if campaign else '',
            'sampling_log_name': sampling_log[1] if sampling_log else '',
            'sampling_log_tag': sampling_log[2] if sampling_log else '',
            'provision_name': provision[1] if provision else '',
            'provision_tag': provision[2] if provision else '',
            'sample_array': scope_D['sample_names'],
            'min_profile': int(p.min_profile),
            'max_profile': int(p.max_profile),
            'indicator_array': indicator_cols,
            'indicator_units': {k: v for k, v in units_D.items() if k in indicator_cols},
            'harmonise': self.harmonise_param,
            'harmonisation': {k: v for k, v in self.harmonisation_D.items() if k in indicator_cols},
            'below_dl_columns': [BELOW_DL_PREFIX + c for c in indicator_cols],
            'uncertain_columns': [UNCERTAIN_PREFIX + c for c in indicator_cols],
            'data_range': data_range,
            'sample_filter': scope_D['sample_filter'],
            'observation_log_array': self._Parse_array('observation_log_array'),
            'exclude_below_dl': self._Param_bool('exclude_below_dl'),
            'exclude_uncertain': self._Param_bool('exclude_uncertain'),
            'n_values_excluded': excluded_D,
            'group_counts': group_counts_D,
            'output_name': output_name,
            'n_observations': len(df),
            'n_samples': int(df['sample_id'].nunique()),
        }

        Dump_json(params_fpn, params_D, verbose=self.verbose)

        Register_parquet(data_fpn, self.process_S.process.process, 'observation: %d observations' % len(df))

        n_censored = {c: int(df[BELOW_DL_PREFIX + c].sum()) for c in indicator_cols}

        print('    Saved %d observations (%d samples) → %s' % (len(df), df['sample_id'].nunique(), data_fpn))

        print('    Groups: %s' % ', '.join('%s %d' % kv for kv in group_counts_D.items()))

        print('    Below detection limit: %s' % ', '.join('%s %d' % kv for kv in n_censored.items()))

        n_uncertain = {c: int(df[UNCERTAIN_PREFIX + c].sum()) for c in indicator_cols}

        if any(n_uncertain.values()):
            print('    Uncertain (?value, or negative recording stored as absolute): %s' % ', '.join(
                '%s %d' % kv for kv in n_uncertain.items() if kv[1]))

    def _Select_beerkan_tests(self):
        '''Select the inputs of the raw Beerkan infiltration tests (observation.infiltration_beerkan) of the samples
        in scope: one row per test with the sample key columns, observation log, subsample, replicate and

            initial soil moisture, final soil moisture, soil moisture change (final - initial; volume fractions),
            beerkan bulk density (the initial bulk density of the test, else the final), n pours, test seconds
            (sum of the pour times), ring diameter, water volume.

        These are measured conditions of the test, not indicators, so select_indicator_only does not reach them. Used
        as features for correlate_features (e.g. initial soil moisture against the infiltration depths). Saved as
        {output_root_fp}/beerkan/{scope tag}/{output_name}.parquet (+ .json), default output_name beerkan_tests.
        '''
        scope_D = self._Resolve_scope()

        if not scope_D:
            return

        recs = self.pg_ai4sh_C._Retrieve_beerkan_tests_for_scope(scope_D, self.pg_session_C)

        if not recs:

            print('    ⚠️  No Beerkan tests found for %s' % scope_D['scope_tag'])

            return

        def _f(v):
            return float(v) if v is not None else np.nan

        rows = []

        for (log, sample_id, _name, subsample, replicate, theta_0, theta_final, bd_unit, bd_initial, bd_final,
             ring_unit, ring, water_unit, water, pours, observed_at) in recs:

            pours = [float(x) for x in (pours or []) if x is not None]

            rows.append({'sample_id': sample_id, 'observation_log_name': log, 'subsample': subsample,
                         'replicate': replicate, 'observed_at': observed_at,
                         'initial soil moisture': _f(theta_0), 'final soil moisture': _f(theta_final),
                         'soil moisture change': _f(theta_final) - _f(theta_0),
                         'beerkan bulk density': _f(bd_initial) if bd_initial is not None else _f(bd_final),
                         'n pours': float(len(pours)), 'test seconds': float(sum(pours)) if pours else np.nan,
                         'ring diameter': _f(ring), 'water volume': _f(water),
                         '_units': (bd_unit, ring_unit, water_unit)})

        df = pd.DataFrame(rows)

        bd_unit, ring_unit, water_unit = df['_units'].iloc[0]

        df = df.drop(columns='_units')

        keys_df = pd.DataFrame(self.pg_ai4sh_C._Retrieve_sample_keys_for_scope(scope_D, self.pg_session_C),
                               columns=KEY_COLUMNS)

        df = keys_df.merge(df, on='sample_id', how='inner')

        df['dataset_tag'] = scope_D['dataset'][2]

        units_D = {'initial soil moisture': 'vol*vol^-1', 'final soil moisture': 'vol*vol^-1',
                   'soil moisture change': 'vol*vol^-1', 'beerkan bulk density': bd_unit or '', 'n pours': 'count',
                   'test seconds': 's', 'ring diameter': ring_unit or '', 'water volume': water_unit or ''}

        root_fp = self._Param('output_root_fp', 'default')

        root_fp = './data' if root_fp in ('', 'default') else root_fp

        if self.project_root_FP and not os.path.isabs(root_fp):
            root_fp = Get_project_path(self.project_root_FP, root_fp)

        output_name = self._Param('output_name', 'default')

        output_name = 'beerkan_tests' if output_name in ('', 'default') else output_name

        out_dir = os.path.join(root_fp, 'beerkan', scope_D['scope_tag'])

        data_fpn = os.path.join(out_dir, '%s.parquet' % output_name)

        if os.path.exists(data_fpn) and not self.process_S.process.overwrite:

            print('    Selection already exists, skipping: %s' % data_fpn)

            return

        os.makedirs(out_dir, exist_ok=True)

        Save_parquet_with_units(df.reset_index(drop=True), data_fpn, units_D)

        Dump_json(os.path.join(out_dir, '%s.json' % output_name), {
            'role': 'beerkan', 'process': 'select_beerkan_tests', 'scope_tag': scope_D['scope_tag'],
            'output_name': output_name, 'units': units_D, 'n_tests': len(df),
            'n_samples': int(df['sample_id'].nunique()),
            'sampling_logs': sorted(df['sampling_log_tag'].dropna().unique().tolist())}, verbose=self.verbose)

        Register_parquet(data_fpn, self.process_S.process.process, 'beerkan: %d tests' % len(df))

        print('    Saved %d Beerkan tests (%d samples, %d sampling logs) → %s' % (
            len(df), df['sample_id'].nunique(), df['sampling_log_tag'].nunique(), data_fpn))

    # ------------------------------------------------------------------
    # Compile
    # ------------------------------------------------------------------

    def _Compile_dataset(self):
        '''Join saved selections (e.g. spectra + indicators + covariates) into one project dataset.

        The inputs are inner joined on sample_id, so only samples present in all inputs are kept. Key
        columns are kept once (from the first input); a feature column found in two inputs is an error.

        Inputs must be selections, not pre-processed dataframes: a preprocessing chain is fitted on all samples of
        its dataframe, and the model can only refit it on the training samples from the unprocessed source in the
        same folder. Pre-process the compiled dataset instead (chemometric_chain with chain_from reruns a chain
        explored in the spectra folder). Outlier removal and indicator range are the exception: they only set indicator
        values to missing, and are recorded per input under "inputs".
        Saves {output_name}.parquet + {output_name}.json under
        {output_root_fp}/{output_sub_fp}/{output_name}/, a folder ready to use as project_root_fp in the
        machine learning processes.
        '''
        inputs = self._Parse_array('input_array')

        if len(inputs) < 2:

            print('    ❌ ERROR: compile_dataset requires at least 2 files in input_array')

            return

        output_name = self._Param('output_name')

        if output_name in ('', 'default'):

            print('    ❌ ERROR: compile_dataset requires an output_name (the name of the compiled dataset)')

            return

        def resolve(path):

            return Get_project_path(self.project_root_FP, path) if self.project_root_FP and not os.path.isabs(path) else path

        root_fp = self._Param('output_root_fp', 'default')

        root_fp = resolve('./data' if root_fp in ('', 'default') else root_fp)

        sub_fp = self._Param('output_sub_fp', 'default')

        out_dir = os.path.join(root_fp, 'compiled' if sub_fp in ('', 'default') else sub_fp, output_name)

        data_fpn = os.path.join(out_dir, '%s.parquet' % output_name)

        params_fpn = os.path.join(out_dir, '%s.json' % output_name)

        if os.path.exists(data_fpn) and not self.process_S.process.overwrite:

            print('    Compiled dataset already exists, skipping: %s' % data_fpn)

            return

        df, units_D, params_D, inputs_L = None, {}, {}, []

        for path in inputs:

            fpn = resolve(path)

            if not fpn.endswith('.parquet'):
                fpn += '.parquet'

            if not os.path.exists(fpn):

                print('    ❌ ERROR: input not found: %s' % fpn)

                return

            in_df, in_units_D = Read_parquet_with_units(fpn)

            if 'sample_id' not in in_df.columns:

                print('    ❌ ERROR: %s has no sample_id column - re-run the select process that made it' % fpn)

                return

            stem = os.path.basename(fpn)[:-len('.parquet')]

            in_params_fpn = os.path.join(os.path.dirname(fpn), '%s.json' % (stem))

            in_params_D = {}

            if os.path.exists(in_params_fpn):

                with open(in_params_fpn) as fh:
                    in_params_D = json.load(fh)

            chain = in_params_D.get('preprocessing_chain') or []

            fitted = [st.get('process') for st in chain if st.get('process') not in INDICATOR_STEPS]

            if fitted:

                print('    ❌ ERROR: %s is pre-processed (%s). Compile the unprocessed selection and pre-process the '
                      'compiled dataset, e.g. chemometric_chain with chain_from = "%s.json"'
                      % (path, ' → '.join(fitted), path[:-len('.parquet')] if path.endswith('.parquet') else path))

                return

            input_D = {'file': path, 'role': in_params_D.get('role', ''), 'n_samples': len(in_df)}

            if chain:

                input_D['preprocessing_chain'] = chain

            inputs_L.append(input_D)

            if df is None:

                df = in_df

            else:

                # Key columns and class columns already taken from an earlier input describe the same sample
                in_df = in_df.drop(columns=[c for c in in_df.columns if c != 'sample_id' and (
                    c in KEY_COLUMNS or (c.startswith(CLASS_COLUMN_PREFIX) and c in df.columns))])

                duplicates = [c for c in in_df.columns if c != 'sample_id' and c in df.columns]

                if duplicates:

                    print('    ❌ ERROR: columns in %s already in an earlier input: %s' % (path, duplicates))

                    return

                df = df.merge(in_df, on='sample_id', how='inner')

            units_D.update(in_units_D)

            # Spectra parameters (wavelengths, provision) are read downstream, so they are taken over as they are;
            # indicator/covariate lists and units are merged
            for key, value in in_params_D.items():

                if key in ('preprocessing_chain', 'source_parquet', 'source_sha256', 'output_data'):

                    continue

                elif key in ('indicator_array', 'covariate_array'):

                    params_D[key] = params_D.get(key, []) + [v for v in value if v not in params_D.get(key, [])]

                elif key == 'class_columns':

                    params_D[key] = params_D.get(key, []) + [v for v in value if v not in params_D.get(key, [])]

                elif key in ('indicator_units', 'covariate_rank', 'class_labels'):

                    params_D.setdefault(key, {}).update(value)

                elif key not in params_D or key in ('provision_name', 'provision_tag', 'preparation_name',
                                                     'preparation_tag', 'begin_wavelength', 'end_wavelength',
                                                     'output_bandwidth', 'output_unit', 'output_wavelengths'):

                    params_D[key] = value

        if df.empty:

            print('    ⚠️  No samples in common between the inputs — nothing to save')

            return

        # Which columns hold what (indicator, covariate, spectra); the model processes read the covariates from here
        params_D['column_blocks'] = {
            'indicator': [c for c in params_D.get('indicator_array', []) if c in df.columns],
            'covariate': [c for c in params_D.get('covariate_array', []) if c in df.columns],
            'spectra': [c for c in df.columns if Is_band_col(c)],
        }

        blocks = params_D['column_blocks']

        if not (blocks['spectra'] or blocks['covariate']):

            print('    ❌ ERROR: a compiled dataset needs spectra and/or covariates (and indicators to model on); the '
                  'inputs give %d indicator(s), %d band(s), %d covariate(s) — nothing saved' % (
                      len(blocks['indicator']), len(blocks['spectra']), len(blocks['covariate'])))

            return

        if not blocks['indicator']:

            print('    ⚠️  no indicators — saved as a dataset for prediction (purpose: prediction), not for modeling')

        params_D.update({'role': 'compiled', 'output_name': output_name, 'inputs': inputs_L, 'n_samples': len(df),
                         'purpose': 'modeling' if blocks['indicator'] else 'prediction'})

        os.makedirs(out_dir, exist_ok=True)

        Save_parquet_with_units(df.reset_index(drop=True), data_fpn, units_D)

        Dump_json(params_fpn, params_D, verbose=self.verbose)

        Register_parquet(data_fpn, 'compile_dataset', 'compiled: %d samples from %s' % (
            len(df), ', '.join(i['file'] for i in inputs_L)))

        print('    Compiled %d samples (inputs: %s) → %s' % (
            len(df), ', '.join(str(i['n_samples']) for i in inputs_L), data_fpn))
