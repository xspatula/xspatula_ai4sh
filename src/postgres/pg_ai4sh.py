# Standard library imports
import re

# Application package imports
from src.ai4sh.project_paths import PROJECT_FOLDER



#from src.postgres.pg_session import PG_session


# Sample latitude/longitude: geolocations imported with only x/y coordinates in the geographic
# spatial reference have latitude/longitude left at the default 0 - fall back to y/x for those
GEOLOCATION_LAT_LON_SQL = (
    "CASE WHEN COALESCE(OGE.latitude, 0) = 0 AND COALESCE(OGE.longitude, 0) = 0 "
    "AND OGE.spatial_reference_id = (SELECT id FROM observation_utility.spatial_reference WHERE name = 'geographic') "
    "THEN OGE.y_coordinate ELSE OGE.latitude END, "
    "CASE WHEN COALESCE(OGE.latitude, 0) = 0 AND COALESCE(OGE.longitude, 0) = 0 "
    "AND OGE.spatial_reference_id = (SELECT id FROM observation_utility.spatial_reference WHERE name = 'geographic') "
    "THEN OGE.x_coordinate ELSE OGE.longitude END")


def pgsql_quote_col(identifier):
    '''Quote an SQL identifier (schema, table or column name).'''

    return '"%s"' % str(identifier).replace('"', '""')


# Detection limit solve function: "dl", optionally multiplied or divided by a number (e.g. "dl/2", "dl*0.5")
DL_FUNCTION_RE = re.compile(r'^dl\s*(?:([*/])\s*(\d+(?:\.\d*)?|\.\d+))?$')


def Apply_dl_function(dl, function):
    '''Apply a detection_limit_solve function to the detection limit dl. An empty function defaults to dl/2.
    Only "dl", "dl/<number>" and "dl*<number>" are accepted (parsed, never evaluated); else ValueError.'''

    function = (function or 'dl/2').strip().lower()

    match = DL_FUNCTION_RE.match(function)

    if not match:

        raise ValueError('Detection limit solve function not recognised: %s (use dl, dl/<number> or dl*<number>)' % function)

    op, number = match.groups()

    if op is None:

        return dl

    number = float(number)

    if op == '/':

        if number == 0:

            raise ValueError('Detection limit solve function divides by zero: %s' % function)

        return dl / number

    return dl * number


# Data kinds counted by the indicator summary (summarise_indicators), one per observation table. Each table is
# aliased X; OOL (its observation_log) is joined by the caller. indicator/unit are SQL expressions; tables without
# an indicator report a pseudo-indicator. missing: SQL condition (one %s = the missing-value codes) for values
# that are a missing-value code, or None. Tables that do not exist in the database are skipped.
_MEASUREMENT_UNIT_JOIN = ' LEFT JOIN observation_utility.provision_indicator AS OUPI \
    ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = X.indicator_id \
    LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id'

_VIA_OBSERVATION = ' INNER JOIN observation.observation AS OO ON OO.id = X.observation_id'

SUMMARY_KINDS = [
    {'kind': 'measurement', 'table': 'observation_measurement', 'join_obs': _VIA_OBSERVATION,
     'log': 'OO.observation_log_id', 'sample': 'OO.sample_id', 'obs': 'OO.id',
     'indicator': 'OUI.name', 'unit': 'OUU.name', 'missing': 'X.value = ANY(%s)',
     'join': ' INNER JOIN observation_utility.indicator AS OUI ON OUI.id = X.indicator_id' + _MEASUREMENT_UNIT_JOIN},
    {'kind': 'array', 'table': 'observation_measurement_array', 'join_obs': _VIA_OBSERVATION,
     'log': 'OO.observation_log_id', 'sample': 'OO.sample_id', 'obs': 'OO.id',
     'indicator': 'OUI.name', 'unit': 'OUU.name', 'missing': None,
     'join': ' INNER JOIN observation_utility.indicator AS OUI ON OUI.id = X.indicator_id' + _MEASUREMENT_UNIT_JOIN},
    {'kind': 'classification', 'table': 'observation_classification', 'join_obs': _VIA_OBSERVATION,
     'log': 'OO.observation_log_id', 'sample': 'OO.sample_id', 'obs': 'OO.id',
     'indicator': 'OUI.name', 'unit': "'class'::text", 'missing': None,
     'join': ' INNER JOIN observation_utility.indicator AS OUI ON OUI.id = X.indicator_id'},
    {'kind': 'edna', 'table': 'edna_asv_abundance', 'join_obs': _VIA_OBSERVATION,
     'log': 'OO.observation_log_id', 'sample': 'OO.sample_id', 'obs': 'OO.id',
     'indicator': "'edna'::text", 'unit': "'asv'::text", 'missing': None, 'join': ''},
    {'kind': 'spectra', 'table': 'spectra_scan', 'join_obs': _VIA_OBSERVATION,
     'log': 'OO.observation_log_id', 'sample': 'OO.sample_id', 'obs': 'OO.id',
     'indicator': "'spectra'::text", 'unit': 'NULL::text', 'missing': None, 'join': ''},
    {'kind': 'macrofauna', 'table': 'macrofauna', 'join_obs': _VIA_OBSERVATION,
     'log': 'OO.observation_log_id', 'sample': 'OO.sample_id', 'obs': 'OO.id',
     'indicator': "'macrofauna'::text", 'unit': 'NULL::text', 'missing': None, 'join': ''},
    # Beerkan tests refer to the observation log and sample directly, not through observation.observation
    {'kind': 'beerkan', 'table': 'infiltration_beerkan', 'join_obs': '', 'requires': {'observation_log_id', 'sample_id'},
     'via_observation_fallback': True, 'log': 'X.observation_log_id', 'sample': 'X.sample_id', 'obs': 'X.id',
     'indicator': "'beerkan infiltration'::text", 'unit': 'NULL::text', 'missing': None, 'join': ''},
]

# Landscape observations (landscape.<name>_observation, e.g. landuse, landcover in LUCAS) refer to the observation
# log and a geolocation, not a sample: the samples are those of the log's own sampling log at that geolocation
# (observation.sample_geotag). Found at run time by _Summary_kinds; the pseudo-indicator is <name>. A layer stored
# under another dataset's sampling log without samples (e.g. biogeo16) is therefore not counted.
_LANDSCAPE_SAMPLE_JOIN = ' INNER JOIN observation.sample_geotag AS OSGT ON OSGT.geolocation_id = X.geolocation_id \
    INNER JOIN observation.sample AS OS ON OS.id = OSGT.sample_id AND OS.sampling_log_id = OOL.sampling_log_id'


class PG_manage_AI4SH:
    '''
    DB support for setting up process
    '''

    def __init__(self, process_S, pg_session_C = None):
        """ The constructor connects to the database"""

        #Connect to the Postgres Server
        #PG_session.__init__(self, process_S.postgresdb.db, process_S.process.verbose, 'manage_xspatula')

        # Cache of (src_unit_name, dst_unit_name) -> unit_translate row, resolved lazily
        self._unit_translation_cache = {}

        # Cache of provision_name -> {indicator_name_or_alias: (indicator_id, analysis_method_id)},
        # for quantity 'class' (nominal classification) indicators, resolved lazily
        self._classification_indicator_cache = {}

        # Cache of (indicator_id, analysis_method_id) -> {class_name: nominal_classification_id}, resolved lazily
        self._nominal_classification_cache = {}

        # Cache of (observation provision_id, serial_nr_id, indicator_id) -> (detection_limit, function) or None
        self._detection_limit_cache = {}

        # Keys already warned about a missing detection limit (warn once per run)
        self._detection_limit_warned = set()

    #===== Custom project specific postgres functions =====
    def _Custom_function_SKIPPA(self, query_D):
        '''
        '''

        def _Get_id(key):
            ''' See _Convert_id_code
            '''
            pass

        # Step 1: copy the query dictionary
        updated_query_D = query_D.copy()

        for key in query_D:
                
            if key.endswith('_code'):

                rec = _Get_code(key)

                updated_query_D[key] = rec[1]
        
        return updated_query_D
    
    def _Retrieve_dataset_alias(self,query_D, pg_session_C):

        sql = "SELECT alias FROM observation.dataset WHERE name = '%(dataset_id__dataset_name)s';" %query_D

        rec = pg_session_C._Execute_search_single_sql(sql)

        if not rec:

            sql = "SELECT alias FROM observation.dataset WHERE alias = '%(dataset_id__dataset_name)s';" %query_D

            rec = pg_session_C._Execute_search_single_sql(sql)

        if not rec:

            return None
        
        else:

            return ('dataset_id__dataset_name','dataset_id__dataset_name', rec[0])
    
    def _Retrieve_sample_id_from_observation_log(self, query_D, pg_session_C):
        '''
        '''

        # Resolve the observation log as any foreign key: by name, tag, or a composed name given with
        # the alias or tag of its parts (e.g. sampling_log_name@provision_alias, see _Resolve_composed_name)
        log_rec = pg_session_C._Check_get_foreign_key('observation_log_id__observation_log_name', query_D['observation_log_id__observation_log_name'])

        rec = None

        if log_rec:

            sql = "SELECT OS.id from observation.sample as OS\
                    INNER JOIN observation.observation_log AS OOL\
                    ON OOL.sampling_log_id = OS.sampling_log_id\
                    WHERE OS.name = %s AND OOL.id = %s;"

            rec = pg_session_C._Execute_search_single_sql(sql, (query_D['sample_id__sample_name'], log_rec[0]))

        if not rec:

            # Check if the sample name exists at all, if not, print a warning message and return None
            sql = "SELECT OS.name from observation.sample AS OS\
            WHERE OS.name = '%s';" %query_D['sample_id__sample_name']

            recs_sample_name = pg_session_C._Execute_search_all_sql(sql)

            if not recs_sample_name:

                msg = '⚠️ Sample name %s not found via observation_log %s' %(query_D['sample_id__sample_name'], query_D['observation_log_id__observation_log_name'])
                print(msg)

                return None
            
            # Check the sampling log associated with the sample name, if not, print a warning message and return None
            sql = "SELECT OSL.name from observation.sampling_log AS OSL\
            INNER JOIN observation.sample as OS\
            ON OS.sampling_log_id = OSL.id\
            WHERE OS.name = '%s';" %query_D['sample_id__sample_name']

            recs_sampling_log = pg_session_C._Execute_search_all_sql(sql)

            if not recs_sampling_log:

                msg = '⚠️ No sampling log found for sample name: %s' %(query_D['sample_id__sample_name'])
                print(msg)

            else: # sample and sampling log are found, but the observation log is wrong
                sql = "SELECT OSL.name, OOL.name from observation.observation_log AS OOL\
                INNER JOIN observation.sampling_log AS OSL\
                ON OSL.id = OOL.sampling_log_id\
                INNER JOIN observation.sample as OS\
                ON OS.sampling_log_id = OSL.id\
                WHERE OS.name = '%s';" %query_D['sample_id__sample_name']

                recs_logs_sample = pg_session_C._Execute_search_all_sql(sql)

                if recs_logs_sample:

                    msg = '⚠️ Sample %s exists for following observation log(s): %s' %(query_D['sample_id__sample_name'], [rec[1] for rec in recs_logs_sample])
                    msg += '\n   but the json command states observation log %s' %(query_D['observation_log_id__observation_log_name'])
                    print(msg)   

            return None

            # Check which observation log names are associated with the sample name, if not, print a warning message and return None
            sql = "SELECT OOL.name from observation.observation_log AS OOL\
            INNER JOIN observation.sample as OS\
            ON OS.observation_log_id = OOL.id\
            WHERE OS.name = '%s';" %query_D['sample_id__sample_name']

            recs_observation_log = pg_session_C._Execute_search_all_sql(sql)

            if not recs_observation_log:

                msg = '⚠️ No observation log found for sample name: %s ' %(query_D['sample_id__sample_name'])
                print(msg)
        
            elif len(recs_observation_log) == 1:

                msg = '⚠️ The sample name: %s is associated with the observation log: %s\n   but the json command states that it should be %s' %(query_D['sample_id__sample_name'], recs_observation_log[0][0], query_D['observation_log_id__observation_log_name'])

            else:

                msg = '⚠️ The sample name: %s is associated with multiple observation logs: %s\n   but the json command states that it should be %s' %(query_D['sample_id__sample_name'], [rec[0] for rec in recs_observation_log], query_D['observation_log_id__observation_log_name'])
                print(msg)

            return None
            
        #sql = "SELECT OOL.name from observation.observation_log AS OOL\
        #    INNER JOIN observation.sample as OS\
        #    ON OS.sampling_log_id = OOL.id\
        #    WHERE OS.name = '%s' AND OOL.name = '%s';" %(query_D['sample_id__sample_name'], query_D['observation_log_id__observation_log_name'])
        
        return ('sample_id__sample_name','sample_id', rec[0])
    
    def _Retrieve_quantity_indicator_id_from_provision(self, query_D, at_columns_D, pg_session_C):
        '''
        '''

        # SQL that retrieves the indicator id, name and alias for the indicators that are provisioned for the observation log of the observation with the given id (observation_id) in the query_D
        # The query also checks that quantity and unit are OK
        sql = "select OUI.id, OUI.name, OUI.alias, OUAM.name, OUU.name from observation.observation as OO \
            inner join observation_utility.provision_indicator as OUPI \
            on OUPI.provision_id = OO.provision_id \
            inner join observation_utility.indicator as OUI \
            on OUI.id = OUPI.indicator_id \
            inner join observation_utility.analysis_method  as OUAM \
            on OUAM.id = OUPI.analysis_method_id \
            inner join observation_utility.unit  as OUU \
            on OUU.id = OUPI.unit_id \
            WHERE OO.id = %(observation_id)d;" %query_D
        
        recs = pg_session_C._Execute_search_all_sql(sql)

        if not recs:

            raise Exception('No record found for query: %s' %sql)
        
            return None
        
        # Convert the recs tuples to dicts with rec[0] as key and rec[1] and rec[2] as value array
        indicator_D = {rec[1]: rec[0] for rec in recs}
        
        # extend indicator_D with aliases
        indicator_D.update({rec[2]: rec[0] for rec in recs})
        # Dict comprehension to create a new dict with only the keys that start with '@' and strip the '@' from the key
        at_columns_D = {key.strip('@'): value for key, value in at_columns_D.items() if key.startswith('@')}
        # Create a return dict with the indicator id as key and the value from at_columns_D as value, but only for the keys that are in indicator_D
        return_D = {}
        # Just index the return_D with an index number
        index_nr = 0
        # Loop over the at_columns_D and check if the key is in indicator_D, if so add it to the return_D with the indicator id as key and the value from at_columns_D as value
        for col in at_columns_D:

            if not col in indicator_D:

                raise Exception('No indicator found for name/alias: %s' %col)
            
            else:

                below_dl = False

                uncertain = False

                standard_deviation = None

                # check if the values is a string, if so, strip it
                if isinstance(at_columns_D[col], str):

                    at_columns_D[col] = at_columns_D[col].strip()

                    # '?value': an uncertain value (e.g. a calculation outside its normal validity), stored as the
                    # value with observation_measurement.uncertain = True; may be combined with '<' as '?<value'
                    if at_columns_D[col].startswith('?'):

                        uncertain = True

                        # the rest ('4.61', '<DL', '<0.5') is parsed below as any other text value
                        at_columns_D[col] = at_columns_D[col][1:].strip()

                    # 'value±sd' (or 'value+-sd'): the standard deviation goes to
                    # observation_measurement.standard_deviation, e.g. '0.43±0.05' or '?0.43±0.05'
                    for sep in ('±', '+-'):

                        if sep in at_columns_D[col]:

                            at_columns_D[col], sd_text = [x.strip() for x in at_columns_D[col].split(sep, 1)]

                            try:
                                standard_deviation = float(sd_text)

                            except ValueError:
                                print('⚠️ Standard deviation for indicator %s is not a number: %s - sd skipped' % (
                                    col, sd_text))

                            break

                    # '<DL' (any case): below the detection limit registered in
                    # observation_utility.detection_limit, replaced by its solve function (e.g. dl/2)
                    # inner spaces ignored, so '< DL' is also below the detection limit
                    if ''.join(at_columns_D[col].split()).lower() == '<dl':

                        below_dl = True

                        at_columns_D[col] = self._Solve_detection_limit(query_D['observation_id'], indicator_D[col], col, pg_session_C)

                    else:

                        raw_value = at_columns_D[col]

                        try:

                            # '<number': below a stated limit, set to half the limit
                            if raw_value.startswith('<'):

                                at_columns_D[col] = float(raw_value[1:].strip())/2.0

                                below_dl = True

                            else:

                                at_columns_D[col] = float(raw_value)

                        except ValueError:

                            # e.g. '<', '<LOD' or text: skipped with a warning, the import continues
                            print('⚠️ Value for indicator %s is not a number: %s - value skipped' %(col, raw_value))

                            at_columns_D[col] = None

                # check if the value is not None, if it is None, skip it
                if at_columns_D[col] is None:

                    continue

                return_D[index_nr] = {'indicator_id':indicator_D[col], 'value': at_columns_D[col]}

                # Only written when censored, so tables without the below_dl column still accept uncensored values
                if below_dl:

                    return_D[index_nr]['below_dl'] = True

                if uncertain:

                    return_D[index_nr]['uncertain'] = True

                if standard_deviation is not None:

                    return_D[index_nr]['standard_deviation'] = standard_deviation
                
                index_nr += 1

        # Check if all expected indicators are found
        if len(return_D) != len(recs):

            msg = '⚠️ Not all expected measured indicators are found. Expected: %s, found: %s' %(len(recs), len(return_D))
        
        return return_D

    def _Retrieve_detection_limit(self, observation_id, indicator_id, pg_session_C):
        '''Return (provision_id, serial_nr_id, detection_limit, function) for the indicator of an observation,
        or (provision_id, serial_nr_id, None, None) if no detection limit is registered.

        The detection limit must match the provision of the observation, the indicator and the unit the provision
        records the indicator in (provision_indicator.unit_id). A limit registered for the serial nr of the
        observation (observation.observation_provision_serial_nr) wins over the generic limit (serial nr id 0).
        '''

        sql = 'SELECT OO.provision_id, COALESCE(OOPS.provision_serial_nr_id, 0) \
            FROM observation.observation AS OO \
            LEFT JOIN observation.observation_provision_serial_nr AS OOPS ON OOPS.observation_id = OO.id \
            WHERE OO.id = %s ORDER BY 2 DESC LIMIT 1;'

        rec = pg_session_C._Execute_search_single_sql(sql, (observation_id,))

        if not rec:

            return (None, None, None, None)

        provision_id, serial_nr_id = rec

        key = (provision_id, serial_nr_id, indicator_id)

        if key not in self._detection_limit_cache:

            sql = 'SELECT OUDL.detection_limit, OUDLS.function \
                FROM observation_utility.detection_limit AS OUDL \
                INNER JOIN observation_utility.provision_indicator AS OUPI \
                    ON OUPI.provision_id = OUDL.provision_id AND OUPI.indicator_id = OUDL.indicator_id AND OUPI.unit_id = OUDL.unit_id \
                LEFT JOIN observation_utility.detection_limit_solve AS OUDLS ON OUDLS.id = OUDL.detection_limit_solve_id \
                WHERE OUDL.provision_id = %s AND OUDL.indicator_id = %s AND OUDL.provision_serial_nr_id IN (0, %s) \
                ORDER BY OUDL.provision_serial_nr_id DESC LIMIT 1;'

            self._detection_limit_cache[key] = pg_session_C._Execute_search_single_sql(sql, (provision_id, indicator_id, serial_nr_id))

        dl_rec = self._detection_limit_cache[key]

        if not dl_rec:

            return (provision_id, serial_nr_id, None, None)

        return (provision_id, serial_nr_id, dl_rec[0], dl_rec[1])

    def _Solve_detection_limit(self, observation_id, indicator_id, indicator_name, pg_session_C):
        '''Return the value replacing an observation recorded as below the detection limit (<DL), or None
        (value skipped) if no detection limit is registered or its solve function can not be applied.
        Warnings are printed once per provision/serial nr/indicator.'''

        provision_id, serial_nr_id, dl, function = self._Retrieve_detection_limit(observation_id, indicator_id, pg_session_C)

        warn_key = (provision_id, serial_nr_id, indicator_id)

        if dl is None:

            if warn_key not in self._detection_limit_warned:

                self._detection_limit_warned.add(warn_key)

                print('⚠️ <DL recorded for indicator %s but no detection limit is registered for provision id %s (serial nr id %s) '
                      'with the unit of its provision_indicator - value skipped. Add it to detection_limit.xlsx and rerun.'
                      % (indicator_name, provision_id, serial_nr_id))

            return None

        try:

            return Apply_dl_function(float(dl), function)

        except ValueError as e:

            if warn_key not in self._detection_limit_warned:

                self._detection_limit_warned.add(warn_key)

                print('⚠️ %s (indicator %s) - value skipped' % (e, indicator_name))

            return None

    def _Retrieve_classification_indicators_for_provision(self, provision_name, pg_session_C):
        '''Which quantity='class' (nominal classification) indicators are registered,
        via provision_indicator, for the given provision. Returns
        {indicator_name: (indicator_id, analysis_method_id)}, cached per provision_name.
        Used to gate derived nominal classifications (see nominal_classification.py):
        a classifier's result is only stored if its indicator name shows up here.
        '''

        if provision_name in self._classification_indicator_cache:

            return self._classification_indicator_cache[provision_name]

        resolved = self._Retrieve_name_from_name_alias(
            {'schema_table': 'observation_utility.provision', 'name': provision_name},
            pg_session_C
        )

        if not resolved:

            self._classification_indicator_cache[provision_name] = {}

            return {}

        sql = "SELECT OUI.name, OUI.alias, OUI.id, OUPI.analysis_method_id \
            FROM observation_utility.provision AS OUP \
            INNER JOIN observation_utility.provision_indicator AS OUPI ON OUPI.provision_id = OUP.id \
            INNER JOIN observation_utility.indicator AS OUI ON OUI.id = OUPI.indicator_id \
            INNER JOIN observation_utility.quantity AS OUQ ON OUQ.id = OUI.quantity_id \
            WHERE OUP.name = '%s' AND OUQ.name = 'class';" % resolved

        recs = pg_session_C._Execute_search_all_sql(sql)

        indicator_D = {}

        for name, alias, indicator_id, analysis_method_id in (recs or []):

            indicator_D[name] = (indicator_id, analysis_method_id)
            indicator_D[alias] = (indicator_id, analysis_method_id)

        self._classification_indicator_cache[provision_name] = indicator_D

        return indicator_D

    def _Diagnose_classification_indicators(self, provision_name, indicator_names, pg_session_C):
        '''Explain why derived classification indicators are not registered for a
        provision - walks the dependency chain quantity 'class' -> indicator ->
        provision_indicator and returns a list of human-readable causes (empty if
        nothing obvious is missing). Only called on failure, never on the hot path.
        '''

        causes = []

        resolved = self._Retrieve_name_from_name_alias(
            {'schema_table': 'observation_utility.provision', 'name': provision_name},
            pg_session_C
        )

        if not resolved:

            return ['provision "%s" not found in observation_utility.provision' % provision_name]

        if not pg_session_C._Execute_search_single_sql(
                "SELECT id FROM observation_utility.quantity WHERE name = 'class';"):

            causes.append('quantity "class" missing in observation_utility.quantity (quantity.xlsx) - '
                          'every derived class indicator depends on it')

        for indicator_name in sorted(indicator_names):

            sql = "SELECT OUI.id, OUQ.name FROM observation_utility.indicator AS OUI \
                LEFT JOIN observation_utility.quantity AS OUQ ON OUQ.id = OUI.quantity_id \
                WHERE OUI.name = '%(n)s' OR OUI.alias = '%(n)s';" % {'n': indicator_name}

            rec = pg_session_C._Execute_search_single_sql(sql)

            if not rec:

                causes.append('indicator "%s" missing in observation_utility.indicator (indicator.xlsx)' % indicator_name)

                continue

            if rec[1] != 'class':

                causes.append('indicator "%s" has quantity "%s", expected "class"' % (indicator_name, rec[1]))

            sql = "SELECT OUPI.id FROM observation_utility.provision_indicator AS OUPI \
                INNER JOIN observation_utility.provision AS OUP ON OUP.id = OUPI.provision_id \
                WHERE OUP.name = '%s' AND OUPI.indicator_id = %d;" % (resolved, rec[0])

            if not pg_session_C._Execute_search_single_sql(sql):

                causes.append('indicator "%s" not registered for provision "%s" in '
                              'observation_utility.provision_indicator (provision_indicator.xlsx)' % (indicator_name, resolved))

        return causes

    def _Retrieve_nominal_classification_id(self, indicator_id, analysis_method_id, class_name, pg_session_C):
        '''observation_utility.nominal_classification.id for (indicator_id,
        analysis_method_id, name=class_name) - the value_id to store in
        observation.observation_classification. Caches the full class-name map per
        (indicator_id, analysis_method_id) pair on first use. Returns None if the
        class name isn't a registered nominal_classification row (i.e. the Python
        classifier and the database's registered class list have drifted apart).
        '''

        cache_key = (indicator_id, analysis_method_id)

        if cache_key not in self._nominal_classification_cache:

            sql = "SELECT name, id FROM observation_utility.nominal_classification \
                WHERE indicator_id = %d AND analysis_method_id = %d;" % cache_key

            recs = pg_session_C._Execute_search_all_sql(sql)

            self._nominal_classification_cache[cache_key] = {name: id_ for name, id_ in (recs or [])}

        return self._nominal_classification_cache[cache_key].get(class_name)

    def _Retrieve_wavelength_cardinality_from_provision(self, provision_name, pg_session_C):

        resolved = self._Retrieve_name_from_name_alias(
            {'schema_table': 'observation_utility.provision', 'name': provision_name},
            pg_session_C
        )
        if not resolved:
            print('⚠️ Provision not found: %s' % provision_name)
            return None

        sql = "SELECT cardinality(wavelength_array) FROM observation_utility.spectrometer AS OUS \
                INNER JOIN observation_utility.provision AS OUP ON OUS.provision_id = OUP.id \
                WHERE OUP.name = '%s';" % resolved

        rec = pg_session_C._Execute_search_single_sql(sql)

        if not rec:
            raise Exception('No record found for query: %s' % sql)

        return rec[0]
    
    def _Retrieve_name_from_name_alias(self, query_D, pg_session_C):

        sql = "SELECT name FROM %(schema_table)s WHERE name = '%(name)s';" %query_D

        rec = pg_session_C._Execute_search_single_sql(sql)

        if not rec:

            sql = "SELECT name FROM %(schema_table)s WHERE alias = '%(name)s';" %query_D

            rec = pg_session_C._Execute_search_single_sql(sql)

        if not rec:

            return None
        
        else:

            return rec[0]
    
    def _Retrieve_unit_translation(self, query_D, pg_session_C):
        '''query_D: {src_unit_name, dst_unit_name}. Returns (factor, addon, exponent, process) or None.'''

        sql = "SELECT UT.factor, UT.addon, UT.exponent, UT.process \
            FROM observation_utility.unit_translate AS UT \
            INNER JOIN observation_utility.unit AS SRC ON UT.src_unit_id = SRC.id \
            INNER JOIN observation_utility.unit AS DST ON UT.dst_unit_id = DST.id \
            WHERE SRC.name = '%(src_unit_name)s' AND DST.name = '%(dst_unit_name)s';" % query_D

        return pg_session_C._Execute_search_single_sql(sql)

    def _Translate_unit_value(self, value, src_unit_name, dst_unit_name, pg_session_C):
        '''Translate value(s) recorded in src_unit_name into dst_unit_name, using
        observation_utility.unit_translate. value may be a scalar or a pandas Series.

        Formula: dst_value = (src_value * factor + addon) ** exponent.

        Raises Exception with actionable fix instructions if no translation row exists for the
        (src_unit_name, dst_unit_name) pair, or NotImplementedError if the row specifies a
        non-formulaic "process" (not yet supported).
        '''

        if not src_unit_name or src_unit_name == dst_unit_name:

            return value

        cache_key = (src_unit_name, dst_unit_name)

        if cache_key not in self._unit_translation_cache:

            self._unit_translation_cache[cache_key] = self._Retrieve_unit_translation(
                {'src_unit_name': src_unit_name, 'dst_unit_name': dst_unit_name}, pg_session_C)

        trans = self._unit_translation_cache[cache_key]

        if trans is None:

            raise Exception(
                'Missing unit translation: "%s" -> "%s".\n'
                '    Add a row to %s/import_data/utility/observation/excel/unit_translate.xlsx:\n'
                '      src_unit_id__unit_name = %s\n'
                '      dst_unit_id__unit_name = %s\n'
                '    You must determine factor, addon, exponent, process yourself.\n'
                '    Then re-run the utility data import (notebook in %s/import_data/) to load it into the database.'
                % (src_unit_name, dst_unit_name, PROJECT_FOLDER, src_unit_name, dst_unit_name, PROJECT_FOLDER))

        factor, addon, exponent, process = trans

        if process and str(process).strip().lower() not in ('none', 'null', 'nan'):

            raise NotImplementedError(
                'Unit translation "%s" -> "%s" uses process "%s", which is not yet implemented.'
                % (src_unit_name, dst_unit_name, process))

        return (value * factor + addon) ** exponent

    def _Retrieve_method_translation(self, query_D, pg_session_C):
        '''query_D: {species_name, src_method_name, dst_method_name}. Returns (factor, addon, exponent,
        translate_function) of observation_utility.analysis_method_translate, or None if there is no translation.

        translate_function (2026-12-31): 'none' = the formula (v * factor + addon) ** exponent, else the name of a
        function in src/ai4sh/translate_functions.py. A database without the column (before
        add_translate_function_20261231.sql) gives 'none'.'''

        if not hasattr(self, '_translate_function_col'):

            self._translate_function_col = bool(pg_session_C._Execute_search_all_sql(
                "SELECT column_name FROM information_schema.columns WHERE table_schema = 'observation_utility' \
                AND table_name = 'analysis_method_translate' AND column_name = 'translate_function';", []))

        function_col = 'AMT.translate_function' if self._translate_function_col else "'none'"

        sql = "SELECT AMT.factor, AMT.addon, AMT.exponent, " + function_col + " \
            FROM observation_utility.analysis_method_translate AS AMT \
            INNER JOIN observation_utility.species AS SP ON AMT.species_id = SP.id \
            INNER JOIN observation_utility.analysis_method AS SRC ON AMT.src_analysis_method_id = SRC.id \
            INNER JOIN observation_utility.analysis_method AS DST ON AMT.dst_analysis_method_id = DST.id \
            WHERE (SP.name = %s OR SP.alias = %s) AND SRC.name = %s AND DST.name = %s;"

        return pg_session_C._Execute_search_single_sql(sql, [query_D['species_name'], query_D['species_name'],
                                                             query_D['src_method_name'], query_D['dst_method_name']])

    def _Retrieve_provision_targets(self, provision_name, pg_session_C):
        '''Return [(indicator_name, indicator_alias, analysis_method_name, unit_name)] of a provision (name, alias
        or tag), used as the harmonisation template.'''

        sql = "SELECT OUI.name, OUI.alias, OUAM.name, OUU.name \
            FROM observation_utility.provision_indicator AS OUPI \
            INNER JOIN observation_utility.provision AS OUP ON OUP.id = OUPI.provision_id \
            INNER JOIN observation_utility.indicator AS OUI ON OUI.id = OUPI.indicator_id \
            LEFT JOIN observation_utility.analysis_method AS OUAM ON OUAM.id = OUPI.analysis_method_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            WHERE OUP.name = %s OR OUP.alias = %s OR OUP.tag = %s;"

        return pg_session_C._Execute_search_all_sql(sql, [provision_name] * 3) or []

    def _Retrieve_dataset_data_points(self, query_D, pg_session_C):
        '''
        '''

        if 'dataset_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation.dataset', 'name': query_D['dataset_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['dataset_name'] = resolved
            else:
                print('⚠️ Dataset not found: %s' % query_D['dataset_name'])
                return []

        if 'indicator_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation_utility.indicator', 'name': query_D['indicator_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['indicator_name'] = resolved
            else:
                print('⚠️ Indicator not found: %s' % query_D['indicator_name'])
                return []

        #sql = "SELECT OUI.name, OUI.alias, OOD.value FROM observation.dataset_data_point as OOD \
        #        inner join observation_utility.indicator as OUI \
        #        on OOD.indicator_id = OUI.id \
        #        inner join observation.dataset as OD \
        #        on OOD.dataset_id = OD.id \
        #        where OD.name = '%(dataset_name)s' and OUI.name = '%(indicator_name)s';" %query_D

        sql = "select OD.name, OC.name, OS.name, OUI.display_name, OOM.value, OUU.display_name from observation.observation_measurement as OOM \
        inner join observation.observation as OO on OOM.observation_id = OO.id \
        inner join observation.sample as OS on OO.sample_id = OS.id \
        inner join observation.observation_log as OOL on OO.observation_log_id = OOL.id \
        inner join observation.sampling_log as OSL on OOL.sampling_log_id = OSL.id \
        inner join observation.campaign as OC on OSL.campaign_id = OC.id \
        inner join observation.dataset as OD on OC.dataset_id = OD.id \
        inner join observation_utility.provision_indicator as OUPI on OOL.provision_id = OUPI.provision_id AND OUPI.indicator_id = OOM.indicator_id \
        inner join observation_utility.indicator as OUI on OUPI.indicator_id = OUI.id \
        inner join observation_utility.unit as OUU on OUPI.unit_id = OUU.id \
        where OD.name = '%(dataset_name)s' and OUI.name = '%(indicator_name)s';" %query_D

        recs = pg_session_C._Execute_search_all_sql(sql)

        if not recs:

            raise Exception('No record found for query: %s' %sql)
        
            return None
        
        return recs

    def _Retrieve_spectrometer_wavelengths(self, query_D, pg_session_C):
        '''Return the wavelength_array for the spectrometer identified by provision_name.'''

        if 'provision_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation_utility.provision', 'name': query_D['provision_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['provision_name'] = resolved
            else:
                print('⚠️ Provision not found: %s' % query_D['provision_name'])
                return None

        sql = "SELECT OUS.wavelength_array \
            FROM observation_utility.spectrometer AS OUS \
            INNER JOIN observation_utility.provision AS OUP ON OUS.provision_id = OUP.id \
            WHERE OUP.name = '%s';" % query_D['provision_name']

        rec = pg_session_C._Execute_search_single_sql(sql)

        return list(rec[0]) if rec else None

    def _Retrieve_spectra_for_dataset(self, query_D, pg_session_C):
        '''Return spectral arrays with sample metadata for a dataset.

        query_D keys:
          dataset_name     - name or alias
          provision_name   - provision name or alias (identifies the spectrometer)
          campaign_name    - optional campaign filter (empty string = no filter)
          preparation_name - optional preparation filter (empty string = no filter)

        Returns list of tuples:
        (sample_name, campaign_name, latitude, longitude, profile_min, profile_max, signal_array)

        Spectral values are stored in observation.observation_measurement_array.value (REAL[]).
        '''
        if 'dataset_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation.dataset', 'name': query_D['dataset_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['dataset_name'] = resolved
            else:
                print('⚠️ Dataset not found: %s' % query_D['dataset_name'])
                return []

        if 'provision_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation_utility.provision', 'name': query_D['provision_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['provision_name'] = resolved
            else:
                print('⚠️ Provision not found: %s' % query_D['provision_name'])
                return []

        campaign_name = query_D.get('campaign_name', '').strip()
        preparation_name = query_D.get('preparation_name', '').strip()

        def _Build_sql():

            where = "OD.name = '%s' AND OUP.name = '%s'" % (
                query_D['dataset_name'],
                query_D['provision_name'],
            )

            if campaign_name:
                where += " AND OC.name = '%s'" % campaign_name

            prep_joins = ""
            if preparation_name:
                prep_joins = (
                    "LEFT JOIN observation.observation_log_meta AS OOLM "
                    "ON OOLM.observation_log_id = OOL.id "
                    "LEFT JOIN observation_utility.preparation AS OUPRE "
                    "ON OUPRE.id = OOLM.preparation_id "
                )
                where += " AND (OUPRE.name = '%s' OR OUPRE.alias = '%s')" % (
                    preparation_name, preparation_name)

            return (
                "SELECT OS.name, OC.name, " + GEOLOCATION_LAT_LON_SQL + ", "
                "OSP.profile_min, OSP.profile_max, OOMA.value "
                "FROM observation.observation_measurement_array AS OOMA "
                "INNER JOIN observation.observation AS OO ON OOMA.observation_id = OO.id "
                "INNER JOIN observation.sample AS OS ON OO.sample_id = OS.id "
                "INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id "
                "INNER JOIN observation_utility.provision AS OUP ON OOL.provision_id = OUP.id "
                "INNER JOIN observation.sampling_log AS OSL ON OOL.sampling_log_id = OSL.id "
                "INNER JOIN observation.campaign AS OC ON OSL.campaign_id = OC.id "
                "INNER JOIN observation.dataset AS OD ON OC.dataset_id = OD.id "
                "LEFT JOIN observation.sample_profile AS OSP ON OSP.sample_id = OS.id "
                "LEFT JOIN observation.sample_geotag AS OSGT ON OSGT.sample_id = OS.id "
                "LEFT JOIN observation.geolocation AS OGE ON OGE.id = OSGT.geolocation_id "
                "%sWHERE %s;" % (prep_joins, where)
            )

        sql = _Build_sql()

        recs = pg_session_C._Execute_search_all_sql(sql)

        return recs if recs else []

    def _Retrieve_available_provisions_for_dataset(self, query_D, pg_session_C):
        '''Return distinct provision names that have spectral data for a dataset/campaign.

        query_D must contain:
          dataset_name  - dataset name or alias
          campaign_name - optional; pass empty string to skip filter
        '''
        if 'dataset_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation.dataset', 'name': query_D['dataset_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['dataset_name'] = resolved
            else:
                print('⚠️ Dataset not found: %s' % query_D['dataset_name'])
                return []

        campaign_filter = ""
        if query_D.get('campaign_name'):
            campaign_filter = " AND OC.name = '%s'" % query_D['campaign_name']

        sql = (
            "SELECT DISTINCT OUP.name "
            "FROM observation.observation_measurement_array AS OOMA "
            "INNER JOIN observation.observation AS OO ON OOMA.observation_id = OO.id "
            "INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id "
            "INNER JOIN observation_utility.provision AS OUP ON OOL.provision_id = OUP.id "
            "INNER JOIN observation.sampling_log AS OSL ON OOL.sampling_log_id = OSL.id "
            "INNER JOIN observation.campaign AS OC ON OSL.campaign_id = OC.id "
            "INNER JOIN observation.dataset AS OD ON OC.dataset_id = OD.id "
            "WHERE OD.name = '%s'%s ORDER BY OUP.name;" % (
                query_D['dataset_name'], campaign_filter)
        )

        recs = pg_session_C._Execute_search_all_sql(sql)

        return [r[0] for r in recs] if recs else []

    def _Retrieve_available_indicators_for_dataset(self, query_D, pg_session_C):
        '''Return distinct indicator names that have lab measurements for a dataset/campaign.

        query_D must contain:
          dataset_name  - dataset name or alias
          campaign_name - optional; pass empty string to skip filter

        Returns list of tuples: (name, alias, unit_name). unit_name is the unit the
        provision behind the measurement records that indicator in
        (observation_utility.provision_indicator.unit_id), or None if no
        provision/unit link exists for that observation_log/indicator.
        '''
        if 'dataset_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation.dataset', 'name': query_D['dataset_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['dataset_name'] = resolved
            else:
                print('⚠️ Dataset not found: %s' % query_D['dataset_name'])
                return []

        campaign_filter = ""
        if query_D.get('campaign_name'):
            campaign_filter = " AND OC.name = '%s'" % query_D['campaign_name']

        sql = (
            "SELECT DISTINCT OUI.name, OUI.alias, OUU.name "
            "FROM observation.observation_measurement AS OOM "
            "INNER JOIN observation.observation AS OO ON OOM.observation_id = OO.id "
            "INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id "
            "INNER JOIN observation.sampling_log AS OSL ON OOL.sampling_log_id = OSL.id "
            "INNER JOIN observation.campaign AS OC ON OSL.campaign_id = OC.id "
            "INNER JOIN observation.dataset AS OD ON OC.dataset_id = OD.id "
            "INNER JOIN observation_utility.indicator AS OUI ON OOM.indicator_id = OUI.id "
            "LEFT JOIN observation_utility.provision_indicator AS OUPI "
            "ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id "
            "LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id "
            "WHERE OD.name = '%s'%s ORDER BY OUI.name;" % (
                query_D['dataset_name'], campaign_filter)
        )

        recs = pg_session_C._Execute_search_all_sql(sql)

        return [(r[0], r[1], r[2]) for r in recs] if recs else []

    def _Retrieve_lab_measurements_for_dataset(self, query_D, pg_session_C):
        '''Return lab measurements for a dataset and list of indicator names.

        query_D must contain:
          dataset_name  - dataset name or alias
          lab_indicators - list of indicator names

        Returns list of tuples: (sample_name, indicator_name, value, unit_name)
        unit_name is the unit the provision behind the measurement records that indicator in
        (observation_utility.provision_indicator.unit_id), or None if no provision/unit link
        exists for that observation_log/indicator (e.g. legacy data with no provision_id set).
        '''
        if 'dataset_name' in query_D:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation.dataset', 'name': query_D['dataset_name']},
                pg_session_C
            )
            if resolved:
                query_D = dict(query_D)
                query_D['dataset_name'] = resolved
            else:
                print('⚠️ Dataset not found: %s' % query_D['dataset_name'])
                return []

        indicator_list = query_D.get('lab_indicators', [])

        if not indicator_list:
            return []

        # Map resolved canonical name → original user-specified name/alias
        name_map = {}
        for ind in indicator_list:
            resolved = self._Retrieve_name_from_name_alias(
                {'schema_table': 'observation_utility.indicator', 'name': ind},
                pg_session_C
            )
            if resolved:
                name_map[resolved] = ind
            else:
                print('⚠️ Indicator not found: %s' % ind)

        if not name_map:
            return []

        indicators_sql = ', '.join("'%s'" % name for name in name_map)

        sql = "SELECT OS.name, OUI.name, OOM.value, OUU.name \
            FROM observation.observation_measurement AS OOM \
            INNER JOIN observation.observation AS OO ON OOM.observation_id = OO.id \
            INNER JOIN observation.sample AS OS ON OO.sample_id = OS.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            INNER JOIN observation.sampling_log AS OSL ON OOL.sampling_log_id = OSL.id \
            INNER JOIN observation.campaign AS OC ON OSL.campaign_id = OC.id \
            INNER JOIN observation.dataset AS OD ON OC.dataset_id = OD.id \
            INNER JOIN observation_utility.indicator AS OUI ON OOM.indicator_id = OUI.id \
            LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            WHERE OD.name = '%(dataset_name)s' \
            AND OUI.name IN (%(indicators)s);" % {
                'dataset_name': query_D['dataset_name'],
                'indicators': indicators_sql
            }

        recs = pg_session_C._Execute_search_all_sql(sql)

        if not recs:
            return []

        # Return tuples with the original user-specified name/alias so callers
        # can match results back to the indicator labels from the process file
        return [(r[0], name_map.get(r[1], r[1]), r[2], r[3]) for r in recs]

    # ===== Scope based retrieval for the select_data processes (see src/ai4sh/select.py) =====
    #
    # A scope is a dict {'dataset_id': int, 'campaign_id': int|None, 'sampling_log_id': int|None,
    # 'sample_names': list} defining the samples to select. All queries return the sample id as
    # key, as sample names are only unique within a sampling_log (e.g. LUCAS point ids in 2009 and 2015).

    def _Retrieve_record_for_select(self, schema, table, value, parent_D, pg_session_C):
        '''Find records in schema.table whose name, tag or alias equals value.

        parent_D: optional {column: id} restricting the search (e.g. {'dataset_id': 1}).

        Returns list of (id, name, tag) tuples. Tables without a tag column (e.g.
        observation_utility.preparation) return the alias as tag.
        '''
        cols = [r[0] for r in pg_session_C._Execute_search_all_sql(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s;",
            (schema, table))]

        search_L = [c for c in ('name', 'tag', 'alias') if c in cols]

        tag_col = 'tag' if 'tag' in cols else ('alias' if 'alias' in cols else 'name')

        where = '(%s)' % ' OR '.join(pgsql_quote_col(c) + ' = %s' for c in search_L)

        params = [value] * len(search_L)

        for col, id_ in (parent_D or {}).items():

            where += ' AND %s = %%s' % pgsql_quote_col(col)

            params.append(id_)

        sql = 'SELECT id, name, %s FROM %s.%s WHERE %s ORDER BY id;' % (
            pgsql_quote_col(tag_col), pgsql_quote_col(schema), pgsql_quote_col(table), where)

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Scope_sql(self, scope_D):
        '''Return (sql, params) for a subquery selecting the sample ids in scope.'''

        sql = 'SELECT OS.id FROM observation.sample AS OS \
            INNER JOIN observation.sampling_log AS OSL ON OS.sampling_log_id = OSL.id \
            INNER JOIN observation.campaign AS OC ON OSL.campaign_id = OC.id \
            WHERE OC.dataset_id = %s'

        params = [scope_D['dataset_id']]

        if scope_D.get('campaign_id'):

            sql += ' AND OC.id = %s'

            params.append(scope_D['campaign_id'])

        if scope_D.get('sampling_log_id'):

            sql += ' AND OSL.id = %s'

            params.append(scope_D['sampling_log_id'])

        if scope_D.get('sample_names'):

            sql += ' AND OS.name = ANY(%s)'

            params.append(list(scope_D['sample_names']))

        # Depth filter, only applied to samples with profile data
        if scope_D.get('profile'):

            sql += ' AND NOT EXISTS (SELECT 1 FROM observation.sample_profile AS OSP \
                WHERE OSP.sample_id = OS.id AND (OSP.profile_min < %s OR OSP.profile_max > %s))'

            params.extend(scope_D['profile'])

        if scope_D.get('sample_ids'):

            sql += ' AND OS.id = ANY(%s)'

            params.append([int(i) for i in scope_D['sample_ids']])

        # Class filters: the sample must have a recorded class among the filter's class ids
        for filter_D in scope_D.get('filters', []):

            class_sql, class_params = self._Filter_class_sql(filter_D)

            sql += ' AND EXISTS (SELECT 1 FROM (%s) AS F (class_id) WHERE F.class_id = ANY(%%s))' % class_sql

            params.extend(class_params + [list(filter_D['class_ids'])])

        return sql, params

    def _Filter_class_sql(self, filter_D):
        '''Return (sql, params) for a subquery selecting the class id(s) recorded for sample OS under a class
        filter (see Process_select._Resolve_filters). The subquery is correlated on OS.id.

        kind 'classification': nominal indicator (e.g. soil texture class usda) in observation_classification
        kind 'sample':         observation.sample_<name> (juxtaposition, composition, proximity)
        kind 'landscape':      landscape.<name>_observation joined by position; as in _Retrieve_landscape_for_scope
                               the observation from the sample's own sampling_log is preferred, then the most recent
        '''
        if filter_D['kind'] == 'classification':

            return ('SELECT OOC.value_id FROM observation.observation_classification AS OOC \
                INNER JOIN observation.observation AS OO ON OO.id = OOC.observation_id \
                WHERE OO.sample_id = OS.id AND OOC.indicator_id = %s', [filter_D['indicator_id']])

        if filter_D['kind'] == 'sample':

            return ('SELECT T.%s FROM observation.%s AS T WHERE T.sample_id = OS.id' % (
                pgsql_quote_col('%s_id' % filter_D['name']), pgsql_quote_col('sample_%s' % filter_D['name'])), [])

        return ('SELECT LO.%s FROM observation.sample_geotag AS OSGT \
            INNER JOIN landscape.%s AS LO ON LO.geolocation_id = OSGT.geolocation_id \
            INNER JOIN observation.observation_log AS OOL ON OOL.id = LO.observation_log_id \
            WHERE OSGT.sample_id = OS.id \
            ORDER BY (OOL.sampling_log_id = OS.sampling_log_id) DESC, LO.observed_at DESC LIMIT 1' % (
                pgsql_quote_col(filter_D['landscape']['value_column']),
                pgsql_quote_col('%s_observation' % filter_D['name'])), [])

    def _Retrieve_class_lookup(self, schema, table, indicator_id, pg_session_C):
        '''Return (id, [name, tag, alias, display_name]) for all classes of a class lookup table, restricted to
        indicator_id for observation_utility.nominal_classification. Columns the table lacks are left out.'''

        cols = [r[0] for r in pg_session_C._Execute_search_all_sql(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s;",
            (schema, table))]

        label_cols = [c for c in ('name', 'tag', 'alias', 'display_name') if c in cols]

        sql = 'SELECT id, %s FROM %s.%s' % (', '.join(pgsql_quote_col(c) for c in label_cols),
                                            pgsql_quote_col(schema), pgsql_quote_col(table))

        params = []

        if indicator_id is not None:

            sql += ' WHERE indicator_id = %s'

            params.append(indicator_id)

        recs = pg_session_C._Execute_search_all_sql(sql + ' ORDER BY id;', params) or []

        return [(r[0], [v for v in r[1:] if v]) for r in recs]

    def _Retrieve_class_descendants(self, lookup, class_ids, pg_session_C):
        '''Return (descendant id, ancestor id) for the classes class_ids (themselves included) of a hierarchical
        landscape_utility lookup table (parent_<lookup>_id), e.g. cropland → all cropland families and genera.
        A class below more than one of class_ids is returned once per ancestor.'''

        sql = 'WITH RECURSIVE tree AS ( \
                SELECT id, id AS root_id FROM landscape_utility.%(lookup)s WHERE id = ANY(%%s) \
                UNION \
                SELECT LU.id, T.root_id FROM landscape_utility.%(lookup)s AS LU \
                INNER JOIN tree AS T ON LU.%(parent)s = T.id) \
            SELECT id, root_id FROM tree;' % {'lookup': pgsql_quote_col(lookup),
                                             'parent': pgsql_quote_col('parent_%s_id' % lookup)}

        return pg_session_C._Execute_search_all_sql(sql, [list(class_ids)]) or []

    def _Retrieve_filter_classes_for_scope(self, scope_D, filter_D, pg_session_C):
        '''Return (sample_id, class_id) for every class recorded for the samples in scope under a class filter.'''

        scope_sql, params = self._Scope_sql(scope_D)

        class_sql, class_params = self._Filter_class_sql(filter_D)

        sql = 'SELECT OS.id, F.class_id FROM observation.sample AS OS \
            CROSS JOIN LATERAL (%s) AS F (class_id) \
            WHERE OS.id IN (%s) ORDER BY OS.id;' % (class_sql, scope_sql)

        return pg_session_C._Execute_search_all_sql(sql, class_params + params) or []

    def _Retrieve_indicator_counts_for_scope(self, scope_D, missing_codes, pg_session_C):
        '''Return (name, alias, unit_name, n_samples) for every indicator recorded for the samples in scope.

        Numeric values equal to a missing-value code are not counted; nominal indicators get unit 'class'.
        An indicator recorded in more than one unit is returned once per unit.
        '''
        scope_sql, params = self._Scope_sql(scope_D)

        sql = 'SELECT OUI.name, OUI.alias, OUU.name, COUNT(DISTINCT OO.sample_id) \
            FROM observation.observation_measurement AS OOM \
            INNER JOIN observation.observation AS OO ON OOM.observation_id = OO.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            INNER JOIN observation_utility.indicator AS OUI ON OOM.indicator_id = OUI.id \
            LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            WHERE OO.sample_id IN (%(scope)s) AND NOT OOM.value = ANY(%%s) \
            GROUP BY 1, 2, 3 \
            UNION ALL \
            SELECT OUI.name, OUI.alias, \'class\', COUNT(DISTINCT OO.sample_id) \
            FROM observation.observation_classification AS OOC \
            INNER JOIN observation.observation AS OO ON OOC.observation_id = OO.id \
            INNER JOIN observation_utility.indicator AS OUI ON OOC.indicator_id = OUI.id \
            WHERE OO.sample_id IN (%(scope)s) \
            GROUP BY 1, 2 \
            ORDER BY 1;' % {'scope': scope_sql}

        return pg_session_C._Execute_search_all_sql(sql, params + [list(missing_codes)] + params) or []

    def _Retrieve_provision_counts_for_scope(self, scope_D, pg_session_C):
        '''Return (provision name, n_samples) for the spectra recorded for the samples in scope.'''

        scope_sql, params = self._Scope_sql(scope_D)

        sql = 'SELECT OUP.name, COUNT(DISTINCT OO.sample_id) \
            FROM observation.observation_measurement_array AS OOMA \
            INNER JOIN observation.observation AS OO ON OOMA.observation_id = OO.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            INNER JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            WHERE OO.sample_id IN (%s) GROUP BY 1 ORDER BY 1;' % scope_sql

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Retrieve_n_samples_for_scope(self, scope_D, pg_session_C):
        '''Return the number of samples in scope.'''

        scope_sql, params = self._Scope_sql(scope_D)

        rec = pg_session_C._Execute_search_single_sql('SELECT COUNT(*) FROM (%s) AS S;' % scope_sql, params)

        return rec[0] if rec else 0

    def _Retrieve_sample_keys_for_scope(self, scope_D, pg_session_C):
        '''Return the key columns of all samples in scope:
        (sample_id, sample_name, campaign_tag, sampling_log_tag, latitude, longitude, profile_min, profile_max).'''

        scope_sql, params = self._Scope_sql(scope_D)

        sql = 'SELECT OS.id, OS.name, OC.tag, OSL.tag, ' + GEOLOCATION_LAT_LON_SQL + ', OSP.profile_min, OSP.profile_max \
            FROM observation.sample AS OS \
            INNER JOIN observation.sampling_log AS OSL ON OS.sampling_log_id = OSL.id \
            INNER JOIN observation.campaign AS OC ON OSL.campaign_id = OC.id \
            LEFT JOIN observation.sample_profile AS OSP ON OSP.sample_id = OS.id \
            LEFT JOIN observation.sample_geotag AS OSGT ON OSGT.sample_id = OS.id \
            LEFT JOIN observation.geolocation AS OGE ON OGE.id = OSGT.geolocation_id \
            WHERE OS.id IN (%s) ORDER BY OS.id;' % scope_sql

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Observation_log_sql(self, observation_logs):
        '''(sql, params) restricting OOL (observation.observation_log) to the given names or tags; ('', []) if none.'''

        if not observation_logs:
            return '', []

        return ' AND (OOL.name = ANY(%s) OR OOL.tag = ANY(%s))', [list(observation_logs), list(observation_logs)]

    def _Retrieve_spectra_for_scope(self, scope_D, provision_id, preparation_id, pg_session_C, observation_logs=None):
        '''Return (sample_id, signal_array, observation_log_id, observation_log_name, observation_log_tag,
        subsample, replicate) for all spectra of the provision for samples in scope, optionally restricted to a
        sample preparation and to observation logs (names or tags).'''

        scope_sql, params = self._Scope_sql(scope_D)

        log_sql, log_params = self._Observation_log_sql(observation_logs)

        prep_sql = ''

        if preparation_id:

            prep_sql = 'INNER JOIN observation.observation_log_meta AS OOLM \
                ON OOLM.observation_log_id = OOL.id AND OOLM.preparation_id = %s ' % int(preparation_id)

        sql = 'SELECT OO.sample_id, OOMA.value, OOL.id, OOL.name, OOL.tag, OO.subsample, OO.replicate \
            FROM observation.observation_measurement_array AS OOMA \
            INNER JOIN observation.observation AS OO ON OOMA.observation_id = OO.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            %s\
            WHERE OOL.provision_id = %%s AND OO.sample_id IN (%s)%s ORDER BY OO.sample_id;' % (prep_sql, scope_sql, log_sql)

        return pg_session_C._Execute_search_all_sql(sql, [provision_id] + params + log_params) or []

    def _Retrieve_indicator_for_select(self, value, pg_session_C):
        '''Return (id, name, alias, quantity_name) of the indicator with name or alias value, or None.'''

        sql = 'SELECT OUI.id, OUI.name, OUI.alias, OUQ.name FROM observation_utility.indicator AS OUI \
            LEFT JOIN observation_utility.quantity AS OUQ ON OUQ.id = OUI.quantity_id \
            WHERE OUI.name = %s OR OUI.alias = %s;'

        return pg_session_C._Execute_search_single_sql(sql, (value, value))

    def _Retrieve_measurements_for_scope(self, scope_D, indicator_ids, pg_session_C, observation_logs=None):
        '''Return (sample_id, indicator_id, value, unit_name, observation_log_id, observation_log_name,
        observation_log_tag, subsample, replicate, analysis_method_name, provision_name) for numeric indicators of samples in scope,
        optionally restricted to observation logs (names or tags).

        unit_name is the unit the provision behind the measurement records the indicator in
        (observation_utility.provision_indicator.unit_id), or None if no provision/unit link exists.
        '''
        scope_sql, params = self._Scope_sql(scope_D)

        log_sql, log_params = self._Observation_log_sql(observation_logs)

        sql = 'SELECT OO.sample_id, OOM.indicator_id, OOM.value, OUU.name, OOL.id, OOL.name, OOL.tag, OO.subsample, OO.replicate, \
                OUAM.name, OUP.name \
            FROM observation.observation_measurement AS OOM \
            INNER JOIN observation.observation AS OO ON OOM.observation_id = OO.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            LEFT JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            LEFT JOIN observation_utility.analysis_method AS OUAM ON OUAM.id = OUPI.analysis_method_id \
            WHERE OOM.indicator_id = ANY(%%s) AND OO.sample_id IN (%s)%s;' % (scope_sql, log_sql)

        return pg_session_C._Execute_search_all_sql(sql, [list(indicator_ids)] + params + log_params) or []

    def _Retrieve_presence_for_scope(self, scope_D, kind, pg_session_C, missing_codes=(), exclude_below_dl=False,
                                     exclude_uncertain=False):
        '''Return which data each sample in scope has, one row per distinct (sample, indicator, provision):
        (sample_id, indicator_name, indicator_alias, provision_tag, provision_name, provision_alias, provider_name,
        provider_alias, analysis_method_name). Used by identify_covariates; filtering is done by the caller.

        kind:
            measurement     numeric indicators (observation_measurement); values equal to a missing code not counted,
                            nor below-DL / uncertain values when exclude_below_dl / exclude_uncertain
            classification  nominal indicators (observation_classification)
            spectra         spectra (observation_measurement_array); indicator = 'spectra'
            edna            eDNA ASV abundances (edna_asv_abundance); indicator = 'edna', provision = method pipeline
        '''
        scope_sql, params = self._Scope_sql(scope_D)

        provision_sql = 'LEFT JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            LEFT JOIN observation_utility.provider AS OUPR ON OUPR.id = OUP.provider_id'

        method_sql = 'LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OUI.id \
            LEFT JOIN observation_utility.analysis_method AS OUAM ON OUAM.id = OUPI.analysis_method_id'

        if kind in ('measurement', 'classification'):

            table = 'observation_measurement' if kind == 'measurement' else 'observation_classification'

            sql = 'SELECT DISTINCT OO.sample_id, OUI.name, OUI.alias, OUP.tag, OUP.name, OUP.alias, OUPR.name, \
                    OUPR.alias, OUAM.name \
                FROM observation.%s AS OOM \
                INNER JOIN observation.observation AS OO ON OOM.observation_id = OO.id \
                INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
                INNER JOIN observation_utility.indicator AS OUI ON OOM.indicator_id = OUI.id \
                %s %s \
                WHERE OO.sample_id IN (%s)' % (table, provision_sql, method_sql, scope_sql)

            if kind == 'measurement':

                sql += ' AND OOM.value IS NOT NULL AND NOT OOM.value = ANY(%s)' + self._Flag_sql(
                    exclude_below_dl, exclude_uncertain)

                params = params + [list(missing_codes) or [-9999.0]]

        elif kind == 'spectra':

            sql = 'SELECT DISTINCT OO.sample_id, \'spectra\', \'spectra\', OUP.tag, OUP.name, OUP.alias, OUPR.name, \
                    OUPR.alias, NULL \
                FROM observation.observation_measurement_array AS OOMA \
                INNER JOIN observation.observation AS OO ON OOMA.observation_id = OO.id \
                INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
                %s \
                WHERE OO.sample_id IN (%s)' % (provision_sql, scope_sql)

        elif kind == 'edna':

            sql = 'SELECT DISTINCT OO.sample_id, \'edna\', \'edna\', OUMP.name, OUMP.name, OUMP.name, OUPR.name, \
                    OUPR.alias, NULL \
                FROM observation.edna_asv_abundance AS OEAA \
                INNER JOIN observation.edna_asv AS OEA ON OEA.id = OEAA.edna_asv_id \
                INNER JOIN observation_utility.method_pipeline AS OUMP ON OUMP.id = OEA.method_pipeline_id \
                INNER JOIN observation.observation AS OO ON OO.id = OEAA.observation_id \
                INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
                %s \
                WHERE OO.sample_id IN (%s)' % (provision_sql, scope_sql)

        else:
            raise ValueError('Unknown presence kind: %s' % kind)

        return pg_session_C._Execute_search_all_sql(sql + ';', params) or []

    def _Flag_sql(self, exclude_below_dl, exclude_uncertain):
        '''SQL (no parameters) leaving out below-DL and/or uncertain measurements of OOM.'''

        sql = ''

        if exclude_below_dl:
            sql += ' AND NOT COALESCE(OOM.below_dl, FALSE)'

        if exclude_uncertain:
            sql += ' AND NOT COALESCE(OOM.uncertain, FALSE)'

        return sql

    def _Retrieve_values_for_scope(self, scope_D, pg_session_C, missing_codes=(), exclude_below_dl=False,
                                   exclude_uncertain=False):
        '''Return (sample_id, indicator_name, indicator_alias, provision_tag, value) of every numeric measurement of
        the samples in scope; values equal to a missing code are left out, and below-DL / uncertain values when
        exclude_below_dl / exclude_uncertain. Used by identify_covariates (save_values).'''

        scope_sql, params = self._Scope_sql(scope_D)

        sql = 'SELECT OO.sample_id, OUI.name, OUI.alias, OUP.tag, OOM.value \
            FROM observation.observation_measurement AS OOM \
            INNER JOIN observation.observation AS OO ON OOM.observation_id = OO.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            INNER JOIN observation_utility.indicator AS OUI ON OOM.indicator_id = OUI.id \
            LEFT JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            WHERE OO.sample_id IN (%s) AND OOM.value IS NOT NULL AND NOT OOM.value = ANY(%%s)%s;' % (
                scope_sql, self._Flag_sql(exclude_below_dl, exclude_uncertain))

        return pg_session_C._Execute_search_all_sql(sql, params + [list(missing_codes) or [-9999.0]]) or []

    def _Retrieve_method_pipeline(self, value, pg_session_C):
        '''Return (id, name, version) of the method pipeline (observation_utility.method_pipeline) named value
        (case insensitive), or None.'''

        sql = 'SELECT id, name, version FROM observation_utility.method_pipeline WHERE LOWER(name) = LOWER(%s);'

        return pg_session_C._Execute_search_single_sql(sql, (value,))

    def _Retrieve_edna_asv_for_scope(self, scope_D, method_pipeline_id, pg_session_C, observation_logs=None):
        '''Return the eDNA ASV abundances of one method pipeline (e.g. ai4sh-16s, ai4sh-its) for the samples in
        scope, optionally restricted to observation logs (names or tags). Only ASVs present in a sample are stored,
        so the result is sparse.

        One row per (observation, ASV): (observation_id, sample_id, observation_log_tag, asv_key, lineage,
        rel_abundance, read_count, raw_read_count).
        '''
        scope_sql, params = self._Scope_sql(scope_D)

        log_sql, log_params = self._Observation_log_sql(observation_logs)

        sql = 'SELECT OO.id, OO.sample_id, OOL.tag, OEA.asv_key, OEA.lineage, OEAA.rel_abundance, OEAA.read_count, \
                OEAA.raw_read_count \
            FROM observation.edna_asv_abundance AS OEAA \
            INNER JOIN observation.edna_asv AS OEA ON OEA.id = OEAA.edna_asv_id \
            INNER JOIN observation.observation AS OO ON OO.id = OEAA.observation_id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            WHERE OEA.method_pipeline_id = %%s AND OO.sample_id IN (%s)%s;' % (scope_sql, log_sql)

        return pg_session_C._Execute_search_all_sql(sql, [int(method_pipeline_id)] + params + log_params) or []

    def _Retrieve_sample_measurements(self, sampling_log_id, samples, pg_session_C, indicators=None, provisions=None):
        '''Return all observation measurements of the samples (names or tags) in one sampling log, optionally only
        for the indicators (name or alias) and/or provisions (name, alias or tag) given; empty lists = all.

        One row per measurement: (sampling_log name, observation_log name, sample id, sample name, subsample,
        replicate, indicator name, provision name, unit name, value, below_dl, uncertain, observed_at, sample tag). The unit is
        the one the provision records the indicator in (provision_indicator), as used by the import.
        '''
        sql = 'SELECT OSL.name, OOL.name, OS.id, OS.name, OO.subsample, OO.replicate, OUI.name, OUP.name, OUU.name, \
                OOM.value, OOM.below_dl, OOM.uncertain, OO.observed_at, OS.tag \
            FROM observation.sample AS OS \
            INNER JOIN observation.sampling_log AS OSL ON OSL.id = OS.sampling_log_id \
            INNER JOIN observation.observation AS OO ON OO.sample_id = OS.id \
            INNER JOIN observation.observation_log AS OOL ON OOL.id = OO.observation_log_id \
            INNER JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            INNER JOIN observation.observation_measurement AS OOM ON OOM.observation_id = OO.id \
            INNER JOIN observation_utility.indicator AS OUI ON OUI.id = OOM.indicator_id \
            LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            WHERE OS.sampling_log_id = %s AND (OS.name = ANY(%s) OR OS.tag = ANY(%s))'

        params = [int(sampling_log_id), list(samples), list(samples)]

        if indicators:
            sql += ' AND (OUI.name = ANY(%s) OR OUI.alias = ANY(%s))'
            params += [list(indicators), list(indicators)]

        if provisions:
            sql += ' AND (OUP.name = ANY(%s) OR OUP.alias = ANY(%s) OR OUP.tag = ANY(%s))'
            params += [list(provisions)] * 3

        sql += ' ORDER BY OS.name, OUP.name, OUI.name, OO.subsample, OO.replicate;'

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Retrieve_scope_values(self, level, record_id, pg_session_C, indicators=None, provisions=None, samples=None):
        '''Return the scalar observation measurements below one dataset, campaign, sampling_log or observation_log
        (level, record_id), optionally only for the indicators (name or alias), provisions (name, alias or tag) and
        samples (name or tag) given; empty lists = all.

        One row per measurement: (dataset, campaign, sampling_log, observation_log id, observation_log, provision,
        indicator, value, unit, sample, subsample, replicate, standard_deviation, uncertain, below_dl). The unit is
        the one the provision records the indicator in (provision_indicator).
        '''
        level_col = {'dataset': 'OD.id', 'campaign': 'OC.id', 'sampling_log': 'OSL.id',
                     'observation_log': 'OOL.id'}[level]

        sql = 'SELECT OD.name, OC.name, OSL.name, OOL.id, OOL.name, OUP.name, OUI.name, OOM.value, OUU.name, \
                OS.name, OO.subsample, OO.replicate, OOM.standard_deviation, OOM.uncertain, OOM.below_dl \
            FROM observation.dataset AS OD \
            INNER JOIN observation.campaign AS OC ON OC.dataset_id = OD.id \
            INNER JOIN observation.sampling_log AS OSL ON OSL.campaign_id = OC.id \
            INNER JOIN observation.observation_log AS OOL ON OOL.sampling_log_id = OSL.id \
            INNER JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            INNER JOIN observation.observation AS OO ON OO.observation_log_id = OOL.id \
            INNER JOIN observation.sample AS OS ON OS.id = OO.sample_id \
            INNER JOIN observation.observation_measurement AS OOM ON OOM.observation_id = OO.id \
            INNER JOIN observation_utility.indicator AS OUI ON OUI.id = OOM.indicator_id \
            LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            WHERE %s = %%s' % level_col

        params = [int(record_id)]

        if indicators:
            sql += ' AND (OUI.name = ANY(%s) OR OUI.alias = ANY(%s))'
            params += [list(indicators)] * 2

        if provisions:
            sql += ' AND (OUP.name = ANY(%s) OR OUP.alias = ANY(%s) OR OUP.tag = ANY(%s))'
            params += [list(provisions)] * 3

        if samples:
            sql += ' AND (OS.name = ANY(%s) OR OS.tag = ANY(%s))'
            params += [list(samples)] * 2

        sql += ' ORDER BY OC.name, OSL.name, OOL.name, OS.name, OO.subsample, OO.replicate, OUI.name;'

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Retrieve_log_algorithms(self, log_ids, pg_session_C):
        '''Return {observation_log_id: (algorithm_software, algorithm_version, calculated_at)} for the calculated logs
        among log_ids (empty if the provenance table does not exist).'''

        if not log_ids or not pg_session_C._Execute_search_single_sql(
                "SELECT to_regclass('observation.observation_log_algorithm') IS NOT NULL;")[0]:
            return {}

        recs = pg_session_C._Execute_search_all_sql(
            'SELECT observation_log_id, algorithm_software, algorithm_version, calculated_at \
            FROM observation.observation_log_algorithm WHERE observation_log_id = ANY(%s);',
            [[int(i) for i in log_ids]]) or []

        return {r[0]: r[1:] for r in recs}

    # ---- Indicator summary and campaign provision housekeeping ----

    def _Retrieve_summary_logs(self, level, record_id, pg_session_C):
        '''Return the hierarchy below one dataset, campaign, sampling_log or observation_log (level, record_id):
        one row per observation_log, or per campaign/sampling_log that has none (missing parts are None):
        (dataset id, name, tag, campaign id, name, tag, sampling_log id, name, tag, observation_log id, name, tag,
        provision name, provision tag).'''

        level_col = {'dataset': 'OD.id', 'campaign': 'OC.id', 'sampling_log': 'OSL.id',
                     'observation_log': 'OOL.id'}[level]

        sql = 'SELECT OD.id, OD.name, OD.tag, OC.id, OC.name, OC.tag, OSL.id, OSL.name, OSL.tag, \
                OOL.id, OOL.name, OOL.tag, OUP.name, OUP.tag \
            FROM observation.dataset AS OD \
            LEFT JOIN observation.campaign AS OC ON OC.dataset_id = OD.id \
            LEFT JOIN observation.sampling_log AS OSL ON OSL.campaign_id = OC.id \
            LEFT JOIN observation.observation_log AS OOL ON OOL.sampling_log_id = OSL.id \
            LEFT JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            WHERE %s = %%s ORDER BY OD.name, OC.name, OSL.name, OOL.name;' % level_col

        return pg_session_C._Execute_search_all_sql(sql, [int(record_id)]) or []

    def _Summary_kinds(self, pg_session_C):
        '''The SUMMARY_KINDS whose table exists in the observation schema, adapted to the table's columns: a table
        that refers to the observation (observation_id) instead of the observation log and sample directly (e.g. an
        older infiltration_beerkan) is joined through observation.observation; a table lacking a column the kind
        needs (indicator_id, value) is skipped.'''

        cols_D = {}

        for schema, table, column in pg_session_C._Execute_search_all_sql(
                "SELECT table_schema, table_name, column_name FROM information_schema.columns \
                WHERE table_schema IN ('observation', 'landscape');") or []:

            cols_D.setdefault((schema, table), set()).add(column)

        kinds = []

        for k in SUMMARY_KINDS:

            cols = cols_D.get(('observation', k['table']))

            if not cols:
                continue

            if k.get('requires') and not k['requires'] <= cols:

                if not (k.get('via_observation_fallback') and 'observation_id' in cols):
                    continue

                k = dict(k, join_obs=_VIA_OBSERVATION, log='OO.observation_log_id', sample='OO.sample_id', obs='OO.id')

            needed = {'observation_id'} if k['join_obs'] else set()

            needed |= {'indicator_id'} if 'OUI.' in k['indicator'] else set()

            needed |= {'value'} if k['missing'] else set()

            if needed <= cols:
                kinds.append(k)

        for (schema, table), cols in sorted(cols_D.items()):

            if schema == 'landscape' and table.endswith('_observation') and {
                    'id', 'observation_log_id', 'geolocation_id'} <= cols:

                name = table[:-len('_observation')]

                kinds.append({'kind': 'landscape', 'schema': 'landscape', 'table': table, 'join_obs': '',
                              'log': 'X.observation_log_id', 'sample': 'OS.id', 'obs': 'X.id',
                              'values': 'COUNT(DISTINCT X.id)', 'indicator': "'%s'::text" % name, 'unit': "'class'::text",
                              'missing': None, 'join': _LANDSCAPE_SAMPLE_JOIN})

        return kinds

    def _Retrieve_summary_counts(self, log_ids, missing_codes, pg_session_C):
        '''Return (observation_log_id, kind, indicator, unit, n_observations, n_values, n_missing_code) for every
        indicator recorded in the observation logs log_ids. n_observations counts distinct observations (Beerkan:
        tests), n_values the data rows (eDNA: ASV abundances), n_missing_code the values equal to a missing-value
        code.'''

        parts, params = [], []

        for k in self._Summary_kinds(pg_session_C):

            missing = '0'

            if k['missing']:

                missing = 'COUNT(*) FILTER (WHERE %s)' % k['missing']

                params.append(list(missing_codes))

            parts.append("SELECT %(log)s, '%(kind)s'::text, %(indicator)s, %(unit)s, COUNT(DISTINCT %(obs)s), \
                %(values)s, %(missing)s \
                FROM %(schema)s.%(table)s AS X%(join_obs)s \
                INNER JOIN observation.observation_log AS OOL ON OOL.id = %(log)s%(join)s \
                WHERE %(log)s = ANY(%%s) GROUP BY 1, 2, 3, 4" % dict(
                    k, missing=missing, schema=k.get('schema', 'observation'), values=k.get('values', 'COUNT(*)')))

            params.append([int(i) for i in log_ids])

        if not parts:
            return []

        return pg_session_C._Execute_search_all_sql(' UNION ALL '.join(parts) + ' ORDER BY 1, 3;', params) or []

    def _Retrieve_summary_presence(self, log_ids, missing_codes, pg_session_C):
        '''Return the distinct (observation_log_id, sample_id, indicator) with at least one value that is not a
        missing-value code, for the observation logs log_ids.'''

        parts, params = [], []

        for k in self._Summary_kinds(pg_session_C):

            sql = 'SELECT DISTINCT %(log)s, %(sample)s, %(indicator)s \
                FROM %(schema)s.%(table)s AS X%(join_obs)s \
                INNER JOIN observation.observation_log AS OOL ON OOL.id = %(log)s%(join)s \
                WHERE %(log)s = ANY(%%s)' % dict(k, schema=k.get('schema', 'observation'))

            params.append([int(i) for i in log_ids])

            if k['missing']:

                sql += ' AND NOT %s' % k['missing']

                params.append(list(missing_codes))

            parts.append(sql)

        if not parts:
            return []

        return pg_session_C._Execute_search_all_sql(' UNION '.join(parts) + ';', params) or []

    def _Retrieve_samples_of_sampling_logs(self, sampling_log_ids, pg_session_C):
        '''Return (sampling_log_id, sample_id, sample_name, profile_min, profile_max) for all samples of the sampling
        logs; the profile is None for a sample without observation.sample_profile.'''

        sql = 'SELECT OS.sampling_log_id, OS.id, OS.name, OSP.profile_min, OSP.profile_max FROM observation.sample AS OS \
            LEFT JOIN observation.sample_profile AS OSP ON OSP.sample_id = OS.id \
            WHERE OS.sampling_log_id = ANY(%s) ORDER BY OS.sampling_log_id, OS.name;'

        return pg_session_C._Execute_search_all_sql(sql, [[int(i) for i in sampling_log_ids]]) or []

    def _Retrieve_campaign_provisions(self, campaign_ids, pg_session_C):
        '''Return (campaign_id, provision_id, provision name, provision tag, provision alias) for the provisions listed
        as applied in the campaigns (observation.campaign_provision).'''

        sql = 'SELECT OCP.campaign_id, OUP.id, OUP.name, OUP.tag, OUP.alias FROM observation.campaign_provision AS OCP \
            INNER JOIN observation_utility.provision AS OUP ON OUP.id = OCP.provision_id \
            WHERE OCP.campaign_id = ANY(%s) ORDER BY OCP.campaign_id, OUP.name;'

        return pg_session_C._Execute_search_all_sql(sql, [[int(i) for i in campaign_ids]]) or []

    def _Retrieve_campaign_depth_limits(self, campaign_ids, pg_session_C):
        '''Return (campaign_id, provision_id, provision name, provision alias, depth_limit) for the provisions applied to
        the top layer only (observation.campaign_provision_depth_limit); [] if that table does not exist.'''

        if not pg_session_C._Execute_search_single_sql(
                "SELECT to_regclass('observation.campaign_provision_depth_limit') IS NOT NULL;")[0]:
            return []

        sql = 'SELECT OCPDL.campaign_id, OUP.id, OUP.name, OUP.alias, OCPDL.depth_limit \
            FROM observation.campaign_provision_depth_limit AS OCPDL \
            INNER JOIN observation_utility.provision AS OUP ON OUP.id = OCPDL.provision_id \
            WHERE OCPDL.campaign_id = ANY(%s) ORDER BY OCPDL.campaign_id, OUP.name;'

        return pg_session_C._Execute_search_all_sql(sql, [[int(i) for i in campaign_ids]]) or []

    def _Retrieve_provision_aliases(self, names, pg_session_C):
        '''Return {provision name: alias (or the name if it has no alias)} for the provision names.'''

        recs = pg_session_C._Execute_search_all_sql(
            'SELECT name, alias FROM observation_utility.provision WHERE name = ANY(%s);', [list(names)]) or []

        return {name: alias or name for name, alias in recs}

    def _Retrieve_provision_ids(self, names, pg_session_C):
        '''Return {provision name: id} for the provision names.'''

        recs = pg_session_C._Execute_search_all_sql(
            'SELECT name, id FROM observation_utility.provision WHERE name = ANY(%s);', [list(names)]) or []

        return dict(recs)

    def _Insert_campaign_provision(self, campaign_id, provision_id, pg_session_C):
        '''List a provision as applied in a campaign (observation.campaign_provision); an existing row is left as is.'''

        pg_session_C._Execute_commit_sql(
            'INSERT INTO observation.campaign_provision (campaign_id, provision_id) VALUES (%s, %s) \
            ON CONFLICT DO NOTHING;', (int(campaign_id), int(provision_id)))

    def _Delete_campaign_provision(self, campaign_id, provision_id, pg_session_C):
        '''Remove a provision from a campaign (observation.campaign_provision), and its depth limit if it has one.
        Both deletes are in one transaction and recorded by the audit triggers.'''

        if pg_session_C._Execute_search_single_sql(
                "SELECT to_regclass('observation.campaign_provision_depth_limit') IS NOT NULL;")[0]:

            pg_session_C.cursor.execute(
                'DELETE FROM observation.campaign_provision_depth_limit WHERE campaign_id = %s AND provision_id = %s;',
                (int(campaign_id), int(provision_id)))

        pg_session_C._Execute_commit_sql(
            'DELETE FROM observation.campaign_provision WHERE campaign_id = %s AND provision_id = %s;',
            (int(campaign_id), int(provision_id)))

    def _Is_calculated_observation(self, observation_id, pg_session_C):
        '''True if the observation belongs to a calculated observation log (a row in observation_log_algorithm).'''

        if not pg_session_C._Execute_search_single_sql(
                "SELECT to_regclass('observation.observation_log_algorithm') IS NOT NULL;")[0]:
            return False

        rec = pg_session_C._Execute_search_single_sql(
            'SELECT 1 FROM observation.observation AS OO INNER JOIN observation.observation_log_algorithm AS OOLA \
            ON OOLA.observation_log_id = OO.observation_log_id WHERE OO.id = %s;', (int(observation_id),))

        return bool(rec)

    def _Delete_observation_measurements(self, observation_id, pg_session_C):
        '''Delete the scalar measurements of one observation (before writing the replacement); returns the count.'''

        n = pg_session_C._Execute_search_single_sql(
            'SELECT COUNT(*) FROM observation.observation_measurement WHERE observation_id = %s;', (int(observation_id),))[0]

        pg_session_C._Execute_commit_sql('DELETE FROM observation.observation_measurement WHERE observation_id = %s;',
                                         (int(observation_id),))

        return n

    def _Retrieve_beerkan_tests(self, sampling_log_id, pg_session_C, samples=None, observation_log_id=None):
        '''Return the raw Beerkan infiltration tests (observation.infiltration_beerkan) of the samples in one sampling
        log; samples (names or tags) and observation_log_id are optional filters.

        One row per test: (observation log name, sample id, sample name, subsample, replicate, initial and final soil
        moisture, bulk density unit name, initial and final bulk density, ring diameter unit name, ring diameter,
        water volume unit name, water volume, pour times array (s), observed_at).
        '''
        sql = 'SELECT OOL.name, OS.id, OS.name, OIB.subsample, OIB.replicate, \
                OIB.initial_soil_moisture_volume_fraction, OIB.final_soil_moisture_volume_fraction, \
                BDU.name, OIB.initial_bulk_density, OIB.final_bulk_density, \
                RDU.name, OIB.ring_diameter, WVU.name, OIB.water_volume, \
                OIB.water_unit_infiltration_time_seconds_array, OIB.observed_at \
            FROM observation.infiltration_beerkan AS OIB \
            INNER JOIN observation.sample AS OS ON OS.id = OIB.sample_id \
            INNER JOIN observation.observation_log AS OOL ON OOL.id = OIB.observation_log_id \
            LEFT JOIN observation_utility.unit AS BDU ON BDU.id = OIB.bulk_density_unit_id \
            LEFT JOIN observation_utility.unit AS RDU ON RDU.id = OIB.ring_diameter_unit_id \
            LEFT JOIN observation_utility.unit AS WVU ON WVU.id = OIB.water_volume_unit_id \
            WHERE OS.sampling_log_id = %s'

        params = [int(sampling_log_id)]

        if samples:
            sql += ' AND (OS.name = ANY(%s) OR OS.tag = ANY(%s))'
            params += [list(samples), list(samples)]

        if observation_log_id is not None:
            sql += ' AND OIB.observation_log_id = %s'
            params.append(int(observation_log_id))

        sql += ' ORDER BY OS.name, OIB.subsample, OIB.replicate;'

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Retrieve_beerkan_tests_for_scope(self, scope_D, pg_session_C):
        '''The raw Beerkan tests of all samples in scope (select_beerkan_tests), in the row layout of
        _Retrieve_beerkan_tests: (observation log name, sample id, sample name, subsample, replicate, initial and final
        soil moisture, bulk density unit name, initial and final bulk density, ring diameter unit name, ring diameter,
        water volume unit name, water volume, pour times array (s), observed_at). Empty if the table is missing.'''

        if not pg_session_C._Execute_search_single_sql(
                "SELECT to_regclass('observation.infiltration_beerkan') IS NOT NULL;")[0]:
            return []

        scope_sql, params = self._Scope_sql(scope_D)

        sql = 'SELECT OOL.name, OS.id, OS.name, OIB.subsample, OIB.replicate, \
                OIB.initial_soil_moisture_volume_fraction, OIB.final_soil_moisture_volume_fraction, \
                BDU.name, OIB.initial_bulk_density, OIB.final_bulk_density, \
                RDU.name, OIB.ring_diameter, WVU.name, OIB.water_volume, \
                OIB.water_unit_infiltration_time_seconds_array, OIB.observed_at \
            FROM observation.infiltration_beerkan AS OIB \
            INNER JOIN observation.sample AS OS ON OS.id = OIB.sample_id \
            INNER JOIN observation.observation_log AS OOL ON OOL.id = OIB.observation_log_id \
            LEFT JOIN observation_utility.unit AS BDU ON BDU.id = OIB.bulk_density_unit_id \
            LEFT JOIN observation_utility.unit AS RDU ON RDU.id = OIB.ring_diameter_unit_id \
            LEFT JOIN observation_utility.unit AS WVU ON WVU.id = OIB.water_volume_unit_id \
            WHERE OS.id IN (%s) ORDER BY OS.id, OIB.subsample, OIB.replicate;' % scope_sql

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Retrieve_sample_texture(self, sample_ids, provision_id, indicators, pg_session_C):
        '''Return the particle size (texture) measurements of the samples from one provision (e.g. the wetlab).

        indicators: indicator names or aliases (e.g. clay, fine silt, ...). One row per measurement:
        (sample id, subsample, replicate, indicator name, indicator alias, value, unit name, analysis method name).
        '''
        sql = 'SELECT OO.sample_id, OO.subsample, OO.replicate, OUI.name, OUI.alias, OOM.value, OUU.name, OUAM.name \
            FROM observation.observation_measurement AS OOM \
            INNER JOIN observation.observation AS OO ON OO.id = OOM.observation_id \
            INNER JOIN observation.observation_log AS OOL ON OOL.id = OO.observation_log_id \
            INNER JOIN observation_utility.indicator AS OUI ON OUI.id = OOM.indicator_id \
            LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            LEFT JOIN observation_utility.analysis_method AS OUAM ON OUAM.id = OUPI.analysis_method_id \
            WHERE OO.sample_id = ANY(%s) AND OOL.provision_id = %s \
                AND (OUI.name = ANY(%s) OR OUI.alias = ANY(%s)) \
            ORDER BY OO.sample_id, OO.subsample, OO.replicate, OUI.name;'

        params = [[int(i) for i in sample_ids], int(provision_id), list(indicators), list(indicators)]

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Retrieve_sample_texture_any(self, sample_ids, indicators, pg_session_C):
        '''Particle size measurements of the samples from all provisions (for texture-dependent translations):
        (sample id, provision name, indicator name, indicator alias, value), one row per measurement.'''

        sql = 'SELECT OO.sample_id, OUP.name, OUI.name, OUI.alias, OOM.value \
            FROM observation.observation_measurement AS OOM \
            INNER JOIN observation.observation AS OO ON OO.id = OOM.observation_id \
            INNER JOIN observation.observation_log AS OOL ON OOL.id = OO.observation_log_id \
            INNER JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            INNER JOIN observation_utility.indicator AS OUI ON OUI.id = OOM.indicator_id \
            WHERE OO.sample_id = ANY(%s) AND (OUI.name = ANY(%s) OR OUI.alias = ANY(%s)) \
            ORDER BY OO.sample_id, OUP.name, OUI.name;'

        params = [[int(i) for i in sample_ids], list(indicators), list(indicators)]

        return pg_session_C._Execute_search_all_sql(sql, params) or []

    def _Retrieve_sample_profile(self, sample_ids, pg_session_C):
        '''Return (sample id, profile_min, profile_max) (cm) of the samples (observation.sample_profile).'''

        sql = 'SELECT sample_id, profile_min, profile_max FROM observation.sample_profile \
            WHERE sample_id = ANY(%s) ORDER BY sample_id;'

        return pg_session_C._Execute_search_all_sql(sql, [[int(i) for i in sample_ids]]) or []

    def _Retrieve_observations_for_scope(self, scope_D, indicator_ids, pg_session_C, observation_logs=None, provision_id=None):
        '''Return one row per measurement, unaggregated, for numeric indicators of samples in scope:
        (observation_id, sample_id, observation_log_name, observation_log_tag, serial_nr, subsample, replicate,
        observed_at, indicator_id, value, below_dl, uncertain, unit_name, analysis_method_name, provision_name).

        Optionally restricted to observation logs (names or tags) and to one provision (instrument/service).
        serial_nr is the provision serial nr of the observation (observation_provision_serial_nr), None if not
        recorded (serial nr id 0). unit_name as in _Retrieve_measurements_for_scope.
        '''
        scope_sql, params = self._Scope_sql(scope_D)

        log_sql, log_params = self._Observation_log_sql(observation_logs)

        provision_sql, provision_params = '', []

        if provision_id is not None:

            provision_sql, provision_params = ' AND OOL.provision_id = %s', [int(provision_id)]

        sql = 'SELECT OO.id, OO.sample_id, OOL.name, OOL.tag, \
                CASE WHEN COALESCE(OOPS.provision_serial_nr_id, 0) = 0 THEN NULL ELSE OUPS.serial_nr END, \
                OO.subsample, OO.replicate, OO.observed_at, OOM.indicator_id, OOM.value, OOM.below_dl, OOM.uncertain, OUU.name, \
                OUAM.name, OUP.name \
            FROM observation.observation_measurement AS OOM \
            INNER JOIN observation.observation AS OO ON OOM.observation_id = OO.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            LEFT JOIN observation.observation_provision_serial_nr AS OOPS ON OOPS.observation_id = OO.id \
            LEFT JOIN observation_utility.provision_serial_nr AS OUPS ON OUPS.id = OOPS.provision_serial_nr_id \
            LEFT JOIN observation_utility.provision_indicator AS OUPI \
                ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id \
            LEFT JOIN observation_utility.unit AS OUU ON OUU.id = OUPI.unit_id \
            LEFT JOIN observation_utility.analysis_method AS OUAM ON OUAM.id = OUPI.analysis_method_id \
            LEFT JOIN observation_utility.provision AS OUP ON OUP.id = OOL.provision_id \
            WHERE OOM.indicator_id = ANY(%%s) AND OO.sample_id IN (%s)%s%s \
            ORDER BY OO.id;' % (scope_sql, log_sql, provision_sql)

        return pg_session_C._Execute_search_all_sql(
            sql, [list(indicator_ids)] + params + log_params + provision_params) or []

    def _Retrieve_classifications_for_scope(self, scope_D, indicator_ids, pg_session_C):
        '''Return (sample_id, indicator_id, class_name, observation_log_id, observation_log_name,
        observation_log_tag) for nominal (class) indicators of samples in scope.'''

        scope_sql, params = self._Scope_sql(scope_D)

        sql = 'SELECT OO.sample_id, OOC.indicator_id, OUNC.name, OOL.id, OOL.name, OOL.tag \
            FROM observation.observation_classification AS OOC \
            INNER JOIN observation.observation AS OO ON OOC.observation_id = OO.id \
            INNER JOIN observation.observation_log AS OOL ON OO.observation_log_id = OOL.id \
            INNER JOIN observation_utility.nominal_classification AS OUNC ON OUNC.id = OOC.value_id \
            WHERE OOC.indicator_id = ANY(%%s) AND OO.sample_id IN (%s);' % scope_sql

        return pg_session_C._Execute_search_all_sql(sql, [list(indicator_ids)] + params) or []

    def _Retrieve_landscape_table(self, name, pg_session_C):
        '''For a landscape covariate name (e.g. landcover, landuse, biogeo16) return a dict
        {value_column, lookup_table, hierarchical, label_columns}, where landscape.<name>_observation.<value_column>
        references landscape_utility.<lookup_table>. hierarchical is True when the lookup table holds all
        ranks of a classification (parent_<lookup>_id + class_rank_id, as land cover and land use).
        Returns None if there is no such landscape table.'''

        if not re.fullmatch(r'[a-z0-9_]+', name or ''):

            return None

        cols = [r[0] for r in pg_session_C._Execute_search_all_sql(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = 'landscape' AND table_name = %s;",
            ('%s_observation' % name,))]

        value_cols = [c for c in cols if c.endswith('_id') and c not in ('id', 'observation_log_id', 'geolocation_id')]

        if len(value_cols) != 1:

            return None

        lookup = value_cols[0][:-3]

        lookup_cols = {r[0] for r in pg_session_C._Execute_search_all_sql(
            "SELECT column_name FROM information_schema.columns WHERE table_schema = 'landscape_utility' AND table_name = %s;",
            (lookup,))}

        return {'value_column': value_cols[0], 'lookup_table': lookup,
                'hierarchical': {'parent_%s_id' % lookup, 'class_rank_id'} <= lookup_cols,
                'label_columns': [c for c in ('tag', 'display_name', 'alias') if c in lookup_cols]}

    def _Retrieve_class_rank_id(self, rank, pg_session_C):
        '''Return the id of a class rank (order, family, genus) by name or alias, or None.'''

        rec = pg_session_C._Execute_search_single_sql(
            'SELECT id FROM landscape_utility.class_rank WHERE name = %s OR alias = %s;', (rank, rank))

        return rec[0] if rec else None

    def _Retrieve_landscape_for_scope(self, scope_D, name, landscape_D, rank_id, pg_session_C):
        '''Return (sample_id, value, name, display_name, alias, rank) for a landscape covariate, joined to the
        samples in scope by position (sample geolocation). value is the class tag (name if the class has no tag).

        If a geolocation has several observations, the one from the sample's own sampling_log is preferred,
        then the most recent. For a hierarchical classification the recorded class is rolled up through its
        parents to rank_id (1 = order, 2 = family, 3 = genus); a class recorded at a coarser rank than rank_id
        is kept as recorded. rank_id None keeps the rank recorded (lowest).'''

        scope_sql, params = self._Scope_sql(scope_D)

        lookup = landscape_D['lookup_table']

        label_cols = landscape_D['label_columns']

        sql_D = {'table': pgsql_quote_col('%s_observation' % name), 'lookup': pgsql_quote_col(lookup),
                 'col': pgsql_quote_col(landscape_D['value_column']), 'scope': scope_sql,
                 'parent': pgsql_quote_col('parent_%s_id' % lookup),
                 'value': 'COALESCE(LU.tag, LU.name)' if 'tag' in label_cols else 'LU.name',
                 'display': 'LU.display_name' if 'display_name' in label_cols else 'NULL',
                 'alias': 'LU.alias' if 'alias' in label_cols else 'NULL'}

        observed = 'SELECT DISTINCT ON (OS.id) OS.id AS sample_id, LO.%(col)s AS class_id \
            FROM observation.sample AS OS \
            INNER JOIN observation.sample_geotag AS OSGT ON OSGT.sample_id = OS.id \
            INNER JOIN landscape.%(table)s AS LO ON LO.geolocation_id = OSGT.geolocation_id \
            INNER JOIN observation.observation_log AS OOL ON OOL.id = LO.observation_log_id \
            WHERE OS.id IN (%(scope)s) \
            ORDER BY OS.id, (OOL.sampling_log_id = OS.sampling_log_id) DESC, LO.observed_at DESC' % sql_D

        sql_D['observed'] = observed

        if not landscape_D['hierarchical']:

            sql = 'WITH obs AS (%(observed)s) \
                SELECT obs.sample_id, %(value)s, LU.name, %(display)s, %(alias)s, NULL \
                FROM obs INNER JOIN landscape_utility.%(lookup)s AS LU ON LU.id = obs.class_id;' % sql_D

            return pg_session_C._Execute_search_all_sql(sql, params) or []

        # Climb from the recorded class while it is finer than the requested rank; the coarsest node
        # reached per sample is the class at (or above, if not recorded that fine) the requested rank
        sql = 'WITH RECURSIVE obs AS (%(observed)s), \
            chain AS ( \
                SELECT obs.sample_id, obs.class_id AS node_id FROM obs \
                UNION ALL \
                SELECT C.sample_id, LU.%(parent)s FROM chain AS C \
                INNER JOIN landscape_utility.%(lookup)s AS LU ON LU.id = C.node_id \
                WHERE LU.%(parent)s IS NOT NULL AND LU.class_rank_id > %%s) \
            SELECT DISTINCT ON (C.sample_id) C.sample_id, %(value)s, LU.name, %(display)s, %(alias)s, LCR.name \
            FROM chain AS C \
            INNER JOIN landscape_utility.%(lookup)s AS LU ON LU.id = C.node_id \
            LEFT JOIN landscape_utility.class_rank AS LCR ON LCR.id = LU.class_rank_id \
            ORDER BY C.sample_id, LU.class_rank_id;' % sql_D

        return pg_session_C._Execute_search_all_sql(sql, params + [rank_id if rank_id else 99]) or []

    def _Retrieve_observation_id_from_observationOLD(self, query_D):

        sql = "SELECT OO.id FROM observation.observation as OO \
                INNER JOIN observation.sample  as OS\
                ON OO.sample_id = OS.id\
                INNER JOIN observation.observation_log as OOL \
                ON OO.observation_log_id = OOL.id\
                WHERE OS.name ='%(sample_id__sample_name)s' AND OOL.name = '%(observation_log_id__observation_log_name)s'\
                AND OO.subsample = '%(subsample)s' AND OO.replicate = %(replicate)s;" %query_D
        
        rec = self._Execute_search_single_sql(sql)

        if not rec:

            raise Exception('No record found for query: %s' %sql)
        
            return None
        
        return (rec[0])        
    
    
    def _Retrieve_observation_log_indicators_from_log_nameOLD(self, observation_log_name):
        ''' Retrieve observation log indicators based on the query dictionary
        '''
        
        sql = "SELECT OUI.alias, OUI.id FROM observation_utility.indicator AS OUI \
            INNER JOIN observation_utility.provision_indicator AS OUPI \
            ON OUPI.indicator_id = OUI.id \
            INNER JOIN observation.observation_log_provision AS OOLP \
            ON OOLP.provision_id = OUPI.provision_id \
            INNER JOIN observation.observation_log AS OOL \
            ON OOLP.observation_log_id = OOL.id \
            WHERE OOL.name = '%s';" %observation_log_name

        recs = self._Execute_search_all_sql(sql)
        
        return recs
    
    def _Retrieve_sample_id_from_sample_nameOLD(self, sample_name):
        ''' Retrieve sample id based on the query dictionary
        '''
        
        sql = "SELECT id FROM observation.sample WHERE name = '%s';" %sample_name

        rec = self._Execute_search_single_sql(sql)
        
        return ('sample_name','sample_id', rec[0])