"""
 @file pg_common.py

 @brief Common PostgreSQL query helper module.

 @details Provides reusable SQL builders and record management helpers for select,
 insert, update, delete, and key lookup operations across schemas and tables.

 *Version History*:
 - Created: 2018-02-21
 - Updated: 2025-09-09 (Split common helpers into a dedicated module and added documentation)
 - Updated: 2026-03-11 (Added psycopg2.sql identifiers and parameterized queries)

 @author Thomas Gumbricht

 @date Created: 2018-02-21
 @date Updated: 2025-09-09 (Split common helpers into a dedicated module and added documentation)
 @date Updated: 2026-03-11 (Added psycopg2.sql identifiers and parameterized queries)
"""

from copy import deepcopy
from itertools import product
import re
from tabnanny import verbose

from psycopg2 import sql as pgsql


# Operators permitted in _Dict_to_select WHERE clauses
_VALID_OPS = frozenset({'=', '!=', '<>', '<', '>', '<=', '>=', 'LIKE', 'ILIKE', 'IS', 'IS NOT', 'BETWEEN'})

# Auto name concat arguments that may be empty and then get a strict null value: '0' in a tag, else the text below
# (e.g. a campaign without territory, a sampling_log without date)
AUTO_NAME_NULL_D = {'territory': 'no location', 'datetime_tag': 'no date'}

# Max nesting when disentangling composed names (observation_log -> sampling_log -> campaign -> dataset)
_COMPOSED_NAME_MAX_DEPTH = 3

def Parse_concat(expr):
    """
    @brief Split an auto name concat rule, e.g. "'%s@%s' %(sampling_log_id__sampling_log_name, provision_id__provision_name)".

    @param expr The concat rule.

    @return (format_string, values_list), format_string is None if the rule has no quoted string.
    """
    # Extract quoted string
    quote_match = re.search(r"'([^']*)'", expr)
    format_string = quote_match.group(1) if quote_match else None

    # Extract last parenthesis content
    paren_match = re.search(r'\(([^()]*)\)\s*$', expr)
    if paren_match:
        content = paren_match.group(1)
        values = [v.strip() for v in content.split(',') if v.strip()]
    else:
        values = []

    return format_string, values

def _Split_at_separators(text, joiner_L):
    """
    @brief Yield every split of <text> into len(joiner_L) + 1 non-empty parts separated by joiner_L in order.

    @details Names may contain the separators themselves (e.g. spaces in "'%s %s' %(campaign_name, datetime_tag)"),
    so every position of each separator is tried, not just the first.
    """

    if not joiner_L:

        if text:

            yield [text]

        return

    joiner = joiner_L[0]

    pos = text.find(joiner, 1)

    while pos > 0:

        for rest_L in _Split_at_separators(text[pos + len(joiner):], joiner_L[1:]):

            yield [text[:pos]] + rest_L

        pos = text.find(joiner, pos + 1)

class PG_common():
    """
    @brief Base class with reusable PostgreSQL command helpers.

    @details Provides low-level query execution and SQL-building utilities shared
    by higher-level PostgreSQL session and process-management classes.
    """

    def __init__(self):
        """
        @brief Initialize shared PostgreSQL command helpers.
        """
        pass

    def _Execute_search_single_sql(self, sql, params=None):
        """
        @brief Execute the sql statement and return one record.

        @param sql The sql statement to execute (string or psycopg2.sql.Composed).
        @param params Optional tuple/list of query parameters.

        @return The first record found.
        """
        
        self.cursor.execute(sql, params)

        return self.cursor.fetchone()

    def _Execute_search_all_sql(self, sql, params=None):
        """
        @brief Execute the sql statement and return all records.

        @param sql The sql statement to execute (string or psycopg2.sql.Composed).
        @param params Optional tuple/list of query parameters.

        @return All records found.
        """

        self.cursor.execute(sql, params)

        return self.cursor.fetchall()

    def _Execute_commit_sql(self, sql, params=None):
        """
        @brief Execute and commit the sql statement.

        @param sql The sql statement to execute (string or psycopg2.sql.Composed).
        @param params Optional tuple/list of query parameters.

        @return None
        """

        self.cursor.execute(sql, params)

        self.conn.commit()

    def _Execute_return_commit_sql(self, sql, params=None):
        """
        @brief Execute, fetch the serial number, and commit.

        @param sql The sql statement to execute (string or psycopg2.sql.Composed).
        @param params Optional tuple/list of query parameters.

        @return The serial_nr of the inserted row.
        """

        self.cursor.execute(sql, params)

        serial_nr = self.cursor.fetchone()[0]

        self.conn.commit()

        return serial_nr

    def _Get_table_keys(self, schema, table):
        """
        @brief Get the primary keys of a table.

        @param schema The schema of the table.
        @param table The name of the table.

        @return A list of primary key column names.
        """

        sql = """
            SELECT column_name
            FROM information_schema.table_constraints
            JOIN information_schema.key_column_usage
                USING (constraint_catalog, constraint_schema, constraint_name,
                       table_catalog, table_schema, table_name)
            WHERE constraint_type = 'PRIMARY KEY'
              AND table_schema = %s
              AND table_name = %s;
        """

        self.tab_keys = self._Execute_search_all_sql(sql, (schema, table))

        return self.tab_keys
    
    def _Get_unique_keys(self, schema, table):
        """
        @brief Get the unique keys of a table.

        @param schema The schema of the table.
        @param table The name of the table.

        @return A list of primary key column names.
        """

        sql = """
            SELECT column_name
            FROM information_schema.table_constraints
            JOIN information_schema.key_column_usage
                USING (constraint_catalog, constraint_schema, constraint_name,
                       table_catalog, table_schema, table_name)
            WHERE constraint_type = 'UNIQUE'
              AND table_schema = %s
              AND table_name = %s;
        """

        self.unique_keys = self._Execute_search_all_sql(sql, (schema, table))

        return self.unique_keys

    def _Get_unique_key_groups(self, schema, table):
        """
        @brief Get the table's UNIQUE constraints, columns grouped per constraint.

        @param schema The schema of the table.
        @param table The name of the table.

        @details A multi-column UNIQUE constraint (e.g. UNIQUE (name, system)) only
        conflicts when ALL of its columns match together - unlike _Get_unique_keys,
        which flattens every UNIQUE-constrained column into one list and loses which
        columns belong to the same constraint. Use this version wherever columns
        matching independently (rather than jointly, per constraint) would misreport
        an existence check - e.g. two different rows sharing just one column of a
        multi-column constraint must NOT be treated as the same row.

        @return A list of column-name lists, one inner list per UNIQUE constraint,
                columns in ordinal_position order.
        """

        sql = """
            SELECT constraint_name, column_name
            FROM information_schema.table_constraints
            JOIN information_schema.key_column_usage
                USING (constraint_catalog, constraint_schema, constraint_name,
                       table_catalog, table_schema, table_name)
            WHERE constraint_type = 'UNIQUE'
              AND table_schema = %s
              AND table_name = %s
            ORDER BY constraint_name, ordinal_position;
        """

        rows = self._Execute_search_all_sql(sql, (schema, table))

        groups_D = {}

        for constraint_name, column_name in (rows or []):

            groups_D.setdefault(constraint_name, []).append(column_name)

        return list(groups_D.values())

    def _Get_primary_keys(self, schema, table):
        """
        @brief Get the primary key columns of a table.

        @param schema The schema of the table.
        @param table The name of the table.

        @return A list of (column_name,) tuples making up the table's PRIMARY KEY.
        """

        sql = """
            SELECT column_name
            FROM information_schema.table_constraints
            JOIN information_schema.key_column_usage
                USING (constraint_catalog, constraint_schema, constraint_name,
                       table_catalog, table_schema, table_name)
            WHERE constraint_type = 'PRIMARY KEY'
              AND table_schema = %s
              AND table_name = %s;
        """

        return self._Execute_search_all_sql(sql, (schema, table))

    def _Get_text_columns(self, schema, table):
        """
        @brief Get the set of text/char/varchar column names for a table.

        @param schema The schema of the table.
        @param table The name of the table.

        @return A set of lowercase column names whose type is text, character, or
                character varying.
        """

        sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = %s
              AND table_name = %s
              AND data_type IN ('text', 'character varying', 'character');
        """

        rows = self._Execute_search_all_sql(sql, (schema, table))

        return {row[0].lower() for row in rows}

    def _Get_table_columns(self, schema, table):
        """
        @brief Get all column names for a table.

        @param schema The schema of the table.
        @param table The name of the table.

        @return A set of lowercase column names.
        """

        sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = %s
              AND table_name = %s;
        """

        rows = self._Execute_search_all_sql(sql, (schema, table))

        return {row[0].lower() for row in rows}

    def _Dict_to_select(self, queryD):
        """
        @brief Converts a dictionary to parameterized WHERE conditions.

        @param queryD A dictionary where keys are column names and values are dicts
               with 'op' (SQL operator) and 'val' (value or tuple for BETWEEN).

        @details
        - Column names are wrapped with pgsql.Identifier to prevent injection.
        - Operators are validated against a whitelist.
        - Values are returned as parameters, never interpolated into SQL.

        @return Tuple (conditions_sql, params):
               - conditions_sql: psycopg2.sql.Composed fragment (no WHERE keyword).
               - params: list of parameter values for cursor.execute().

        @raises ValueError if an unsupported operator is supplied.
        """

        conditions = []
        params = []

        for key in queryD:

            col = key.replace('#', '')
            op = queryD[key]['op'].upper().strip()
            val = queryD[key]['val']

            if op not in _VALID_OPS:
                raise ValueError('_Dict_to_select: unsupported operator %r' % op)

            if op == 'BETWEEN':

                conditions.append(
                    pgsql.SQL('{} BETWEEN %s AND %s').format(pgsql.Identifier(col))
                )
                params.extend([val[0], val[1]])

            else:

                conditions.append(
                    pgsql.SQL('{} ').format(pgsql.Identifier(col))
                    + pgsql.SQL(op + ' %s')
                )
                params.append(val)

        if not conditions:
            return pgsql.SQL('TRUE'), []

        return pgsql.SQL(' AND ').join(conditions), params

    def _Dict_to_columns_values(self, queryD, schema, table):
        """
        @brief Converts a dictionary to column name and value lists for insertion.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to insert.
        @param schema The schema of the table.
        @param table The name of the table.

        @return None. Sets self.query with keys 'schema', 'table', 'cols' (list of
                column name strings), and 'vals' (list of Python values).
        """

        self.query = {
            'schema': schema,
            'table': table,
            'cols': list(queryD.keys()),
            'vals': list(queryD.values()),
        }

    def _Single_search(self, queryD, paramL, schema, table):
        """
        @brief Select a single record from any schema.table.

        @param queryD A dictionary where keys are column names and values are
               the corresponding values to search for (or dicts with 'op'/'val').
        @param paramL A list of column names to retrieve.
        @param schema The schema of the table.
        @param table The name of the table.

        @return The first record found.
        """

        selectQuery = {}

        for item in queryD:

            if isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_sql, params = self._Dict_to_select(selectQuery)

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        sql = pgsql.SQL('SELECT {} FROM {}.{} WHERE {};').format(
            cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        return self._Execute_search_single_sql(sql, params)

    def _Single_search_between(self, queryD, paramL, schema, table, between_param_L, tolerance):
        """
        @brief Select a single record with BETWEEN for specified parameters.

        @param queryD A dictionary where keys are column names and values are
               the corresponding values to search for.
        @param paramL A list of column names to retrieve.
        @param schema The schema of the table.
        @param table The name of the table.
        @param between_param_L A list of column names for which to apply BETWEEN.
        @param tolerance The tolerance value to define the range for BETWEEN.

        @return The first record found.
        """

        selectQuery = {}

        for item in queryD:

            if item in between_param_L:
                selectQuery[item] = {
                    'op': 'BETWEEN',
                    'val': (queryD[item] - tolerance, queryD[item] + tolerance)
                }
            elif isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_sql, params = self._Dict_to_select(selectQuery)

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        sql = pgsql.SQL('SELECT {} FROM {}.{} WHERE {};').format(
            cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        return self._Execute_search_single_sql(sql, params)

    def _Single_search_tab_keys(self, queryD, paramL, schema, table):
        """
        @brief Select a single record using the table's primary keys.

        @param queryD A dictionary where keys are column names and values are
               the corresponding values to search for.
        @param paramL A list of column names to retrieve.
        @param schema The schema of the table.
        @param table The name of the table.

        @return A tuple containing the first record found and the WHERE clause used.
        """

        search_L = self._Create_search_sql_from_tab_keys(queryD, schema, table)

        if not search_L or search_L == 'fk_error':
            return search_L

        unique_keys, where_sql, where_params, _ = search_L

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        sql = pgsql.SQL('SELECT {} FROM {}.{} WHERE {};').format(
            cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        return self._Execute_search_single_sql(sql, where_params)
    
    def _Single_search_foreign_key(self, queryD, paramL, schema, table):
        """
        @brief Select a single record using the table's unique keys (exact-case match).

        @details Identical in behaviour to _Single_search_tab_keys but named
                 separately so callers can express intent (searching by a foreign-key
                 value rather than a primary key).  Values are passed to the database
                 exactly as supplied; no case conversion is applied.

        @param queryD A dictionary where keys are column names and values are
               the corresponding values to search for.
        @param paramL A list of column names to retrieve.
        @param schema The schema of the table.
        @param table The name of the table.

        @return The first record found, or None.
        """

        search_L = self._Create_search_sql_from_tab_keys(queryD, schema, table)

        if not search_L:
            pass
            '''
            # Inverted foreign key: find keys whose last '_'-split segment is 'name'
            name_keys = [key for key in queryD if key.split('_')[-1] == 'name']

            for key in name_keys:
                queryD['name'] = queryD[key].lower()

                tab_cols = self._Get_table_columns(schema, table)
                filtered_queryD = {k: v for k, v in queryD.items() if k in tab_cols}
                
                paramL = list(filtered_queryD.keys())

                search_L = self._Create_search_sql_from_tab_keys(filtered_queryD, schema, table)

                if search_L:
                    break
                '''
        if not search_L or search_L == 'fk_error':
            return search_L

        _, where_sql, where_params, _ = search_L

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        sql = pgsql.SQL('SELECT {} FROM {}.{} WHERE {};').format(
            cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        return self._Execute_search_single_sql(sql, where_params)

    def _Insert_record(self, queryD, schema, table):
        """
        @brief Insert a new record into the specified schema and table.

        @param queryD A dictionary where keys are column names and values are
               the corresponding values to insert.
        @param schema The schema of the table.
        @param table The name of the table.

        @return True if the insertion was successful, False otherwise.
        """

        self._Dict_to_columns_values(queryD, schema, table)

        cols = self.query['cols']
        vals = self.query['vals']

        sql = pgsql.SQL('INSERT INTO {}.{} ({}) VALUES ({});').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            pgsql.SQL(', ').join(map(pgsql.Identifier, cols)),
            pgsql.SQL(', ').join([pgsql.Placeholder()] * len(vals))
        )

        try:
            self._Execute_commit_sql(sql, vals)
            return True

        except Exception as e:
            print ('    ⚠️ WARNING - Insertion failed for table %s.%s' % (schema, table))
            log = '      error: %s' % e
            self.log(log, '      ')
            return False

    def _Insert_return_record(self, queryD, schema, table):
        """
        @brief Insert a new record and return the generated serial_nr.

        @param queryD A dictionary where keys are column names and values are
               the corresponding values to insert.
        @param schema The schema of the table.
        @param table The name of the table.

        @return The serial_nr of the inserted row, or None on failure.
        """

        self._Dict_to_columns_values(queryD, schema, table)

        cols = self.query['cols']
        vals = self.query['vals']

        sql = pgsql.SQL('INSERT INTO {}.{} ({}) VALUES ({}) RETURNING serial_nr;').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            pgsql.SQL(', ').join(map(pgsql.Identifier, cols)),
            pgsql.SQL(', ').join([pgsql.Placeholder()] * len(vals))
        )

        try:
            return self._Execute_return_commit_sql(sql, vals)

        except Exception as e:
            print ('    ❌ ERROR - Insertion return failed for table %s.%s' % (schema, table))
            log = '      error: %s' % e
            self.log(log, '      ')
            return None

    def _Convert_id_code(self, queryD):
        """
        @brief Converts keys in a query dictionary from code/id/source/model notation
               to database foreign key values.

        @param queryD Dictionary containing query parameters, possibly with keys using
               '__code', '__id', '__source', or '__model' suffixes.

        @return Updated dictionary with keys converted to database foreign key values,
                or None if a required foreign key is not found.
        """

        def _Get_code(key):
            rec = self._Check_get_foreign_code_key(key, queryD[key])
            if not rec:
                error_msg = '❌ ERROR Can not find foreign key: %s' % (queryD[key])
                error_msg += '    queryD: %s' % (queryD)
                self.log(error_msg)
                return None
            updated_query_D.pop(key)
            updated_query_D[key.split('__')[0]] = rec[0]
            return rec

        def _Get_id(key, value):
            # An empty parent key (e.g. parent_landuse_id of an order, the top rank) is left out, so it is NULL.
            # Other empty keys resolve to id 0, the "none" row of catalogues such as setting_system
            if key.startswith('parent_') and value in ('', 'none', 'null'):
                updated_query_D.pop(key)
                return True
            #rec = self._Check_get_foreign_id_key(key, value)
            rec = self._Check_get_foreign_key(key, value)
            if not rec:
                #error_msg = '❌ ERROR Can not find foreign key: %s\n' % (value)
                #error_msg += '    queryD: %s' % (queryD)
                #self.log(error_msg)
                return 'fk_error'
            updated_query_D.pop(key)
            updated_query_D[key.split('__')[0]] = rec[0]
            return rec

        def _Get_array_id(key, value):
            #rec = self._Check_get_foreign_id_key(key, value)
            rec = self._Check_get_foreign_key(key, value)
            if not rec:
                error_msg = '❌ ERROR Can not find foreign key: %s\n' % (value)
                error_msg += '    queryD: %s' % (queryD)
                self.log(error_msg)
                return None
            return rec

        updated_query_D = deepcopy(queryD)

        for key in queryD:

            if '__' in key:

                if key.endswith('_array'):

                    updated_query_D.pop(key)

                    id_key = key.removesuffix("_array")

                    value_csv = queryD[key][queryD[key].index("{") + 1:queryD[key].rindex("}")]

                    value_in_L = value_csv.split(',')

                    value_out_L = []

                    for value in value_in_L:

                        if not value or value in ('', 'none', 'null'):
                            continue

                        if value.endswith('__code'):
                            rec = _Get_code(id_key)
                        else:
                            rec = _Get_array_id(id_key, value)

                        if not rec:
                            return None

                        value_out_L.append(str(rec[0]))

                    if value_out_L:
                        updated_query_D[id_key.split('__')[0]] = '{%s}' % ','.join(value_out_L)

                elif key.endswith('__code'):

                    rec = _Get_code(key)

                    if not rec:
                        return None

                else:

                    rec = _Get_id(key, queryD[key])

                    # _Get_id returns the (truthy) string 'fk_error' when the value is not found; without
                    # this check the unresolved key (e.g. parent_landuse_id__landuse_alias) was passed on
                    # to the INSERT as a column name
                    if not rec or rec == 'fk_error':

                        print('   ❌ ERROR Can not find foreign key value <%s> for %s' % (queryD[key], key))

                        return 'fk_error'

        return updated_query_D

    def _Create_search_sql_from_tab_keys(self, queryD, schema, table):
        """
        @brief Build a parameterized WHERE clause based on the primary keys of a table.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for.
        @param schema The schema of the table.
        @param table The name of the table.

        @return A list containing:
            - A list of primary key column names.
            - Composed WHERE conditions (psycopg2.sql.Composed, no WHERE keyword).
            - List of parameter values for those conditions.
            - The updated query dictionary with foreign keys converted.
        Or None if conversion fails.
        """

        updated_query_D = self._Convert_id_code(queryD)

        if not updated_query_D or updated_query_D == 'fk_error':
            return updated_query_D

        #tab_keys = self._Get_table_keys(schema, table)

        unique_groups = self._Get_unique_key_groups(schema, table)

        #if not tab_keys:
        #    tab_keys = list(updated_query_D.keys())
        #else:
        #    tab_keys = [item[0] for item in tab_keys]

        if not unique_groups:
            # No UNIQUE constraint on this table - prefer its PRIMARY KEY
            # (a bare PK, e.g. observation_log_method_tier_pkey, is not
            # reported as constraint_type = 'UNIQUE' by information_schema)
            # over matching on every column supplied, which is brittle and
            # can wrongly report an existing row as "not found".
            tab_primary = self._Get_primary_keys(schema, table)

            if tab_primary:
                unique_groups = [[item[0] for item in tab_primary]]
            else:
                unique_groups = [list(updated_query_D.keys())]

        # A multi-column UNIQUE constraint (e.g. UNIQUE (name, system)) only conflicts
        # when ALL of its columns match together - two rows sharing just one of those
        # columns (e.g. the same "system") are NOT the same row. So AND the columns
        # within one constraint's group, then OR the groups together: different
        # constraints are independent, and a match on ANY one constraint's full
        # column set means an insert would conflict.
        usable_groups = [group for group in unique_groups if all(col in updated_query_D for col in group)]

        if not usable_groups:

            error_msg = '⚠️ WARNING no UNIQUE constraint fully present in queryD for table %s.%s (have: %s, need one of: %s)' % (
                schema, table, list(updated_query_D.keys()), unique_groups
            )
            self.log(error_msg)
            return None

        group_fragments = []
        where_params = []
        flat_columns = []

        for group in usable_groups:

            selectQuery = {col: {'op': '=', 'val': updated_query_D[col]} for col in group}

            group_sql, group_params = self._Dict_to_select(selectQuery)

            group_fragments.append(pgsql.SQL('(') + group_sql + pgsql.SQL(')'))
            where_params.extend(group_params)
            flat_columns.extend(group)

        where_sql = pgsql.SQL(' OR ').join(group_fragments)

        return flat_columns, where_sql, where_params, updated_query_D

    def _Check_get_foreign_code_key(self, key, value):
        """
        @brief Get foreign key based on code.

        @param key The key in the query dictionary that ends with '__code'.
        @param value The value associated with the key in the query dictionary.

        @return The record containing the foreign key, or None if not found.
        """

        keyL = key.split('__')

        if value == 0:
            return (0,)

        if value.isdigit():
            queryD = {'value': int(value)}
        else:
            queryD = {'alias': value}

        parameter_L = ['value', 'alias']

        rec = self._Single_search(queryD, parameter_L, 'utility', keyL[0])

        return rec

    def _Check_get_foreign_id_key(self, key, value):
        """
        @brief Get foreign key based on ID.

        @param key The key in the query dictionary that ends with '__id'.
        @param value The value associated with the key in the query dictionary.

        @return The record containing the foreign key, or None if not found.
        """

        keyL = key.split('__')

        if value in [0, 'none', 'null', '']:
            return (0,)
 
        queryD = {'id_code': keyL[1]}

        parameter_L = ["id_code", "id_schema", "id_table", "name_column", "alt_column"]

        search_rec = self._Single_search(queryD, parameter_L, 'utility', 'id_code_schema_table')

        if not search_rec:
            error_msg = '   ❌ ERROR Can not find foreign key: %s with queryD\n   %s' % (keyL[1], queryD)
            self.log(error_msg)
            return search_rec

        parameter_L = ["id"]

        if value.isdigit():

            queryD = {'id': value}
            rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

        else:

            queryD = {search_rec[3]: value}
            rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

            if not rec:
                queryD = {search_rec[3]: value.lower()}
                rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

                if not rec and search_rec[3] != search_rec[4]:

                    queryD = {search_rec[4]: value}
                    rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

                    if not rec:
                        queryD = {search_rec[4]: value.lower()}
                        rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

        return rec
    
    def _Check_get_foreign_key(self, key, value):
        """
        @brief Get foreign key based on ID.

        @param key The key in the query dictionary that ends with '__id'.
        @param value The value associated with the key in the query dictionary.

        @return The record containing the foreign key, or None if not found.
        """

        # Find the table of the foreign key: 1. from the prefix (<table>_id__...), 2. from the suffix when the prefix
        # carries a role (<role>_<table>_id__<table>_<column>), 3. from the table utility.foreign_key
        keyL = key.split('__')

        if value in [0, 'none', 'null', '']:
            return (0,)
        
        def _Search_table(table_name):
            # Search value in the unique text columns of table_name, then as a composed name.
            # Returns (rec, error_msg); error_msg is '' when the table does not exist.
            sql = "SELECT table_schema FROM information_schema.tables WHERE table_name = '%s';" %table_name

            schema_name = self._Execute_search_single_sql(sql)

            if not schema_name:
                return None, ''

            # SELECT the unique columns from the matching table
            unique_columns = self._Get_unique_keys(schema_name[0], table_name)

            # A value written with a micro sign (Greek mu U+03BC or micro sign U+00B5, e.g. μs*cm^-1) is also
            # searched with the ASCII u that the catalogues use (us*cm^-1), so the two spellings never become two
            # records (2026-12-30)
            candidate_L = [value]

            if isinstance(value, str) and ('\u03bc' in value or '\u00b5' in value):
                candidate_L.append(value.replace('\u03bc', 'u').replace('\u00b5', 'u'))

            for candidate in candidate_L:

                for column in unique_columns:

                    # It is not possible to search an fk value in a column that ends with _id, because it is not possible to know the name of the column in the foreign table that should be searched for the value
                    if column[0].endswith('_id'):
                        continue

                    queryD = {column[0]: candidate}
                    parameter_L = ['id']
                    rec = self._Single_search(queryD, parameter_L, schema_name[0], table_name)

                    if rec:

                        if verbose > 2 or candidate != value:

                            msg = '    Found foreign key <%s> in schema.table <%s.%s> ' % (candidate, schema_name[0], table_name)

                            if candidate != value:
                                msg += '(given as <%s>)' % value

                            print (msg)

                        return rec, ''

            # A composed name (e.g. sampling_log_name@provision_name) given with an alias or tag for one of its parts
            rec = self._Resolve_composed_name(table_name, value)

            if rec:

                return rec, ''

            msg = '     🔺 WARNING Cannot find foreign key <%s> in schema.table <%s.%s>\n ' %(value, schema_name[0], table_name)

            # unique_columns can be empty (table with only a PRIMARY KEY): no loop variable to report
            searched_columns = ', '.join(c[0] for c in unique_columns if not c[0].endswith('_id')) or 'no unique text column'
            msg += '    🔑 Check spelling or add the value <%s> to the column <%s> in schema.table <%s.%s>' % (value, searched_columns, schema_name[0], table_name)

            return None, msg

        # 1. The table from the prefix: observation_log_id__observation_log_name -> observation_log
        prefix_table = keyL[0].rsplit('_', 1)[0]

        rec, error_msg = _Search_table(prefix_table)

        if rec:
            return rec

        # 2. The table from the suffix, when the prefix carries a role (dst_unit_id__unit_name -> unit,
        # parent_landuse_id__landuse_alias -> landuse): drop the trailing _<column>, the longest existing table wins
        if not error_msg and len(keyL) > 1:

            suffix_L = keyL[1].split('_')

            for n in range(len(suffix_L) - 1, 0, -1):

                suffix_table = '_'.join(suffix_L[:n])

                if suffix_table == prefix_table:
                    continue

                rec, error_msg = _Search_table(suffix_table)

                if rec:
                    return rec

                if error_msg:
                    # the table exists but the value is not in it: report this table
                    break

        if verbose > 2:
        
            msg = '   Searching utility.foreign_key with key %s' % (keyL[1])
        
            print(msg)
        #queryD = {'id_code': keyL[1]}

        queryD = {'foreign_key': keyL[0]}

        #parameter_L = ["id_code", "id_schema", "id_table", "name_column", "alt_column"]
        parameter_L = ["foreign_key", "dst_schema", "dst_table", "dst_search_column", "dst_alt_search_column"]

        search_rec = self._Single_search(queryD, parameter_L, 'utility', 'foreign_key')

        if not search_rec:
            if error_msg:
                error_msg += '\n     🔑 or enter schema, table and column(s) to search in utility.foreign_key.' 
            else:
                error_msg = '   ❌ ERROR Can not find foreign key: %s with queryD\n   %s' % (keyL[1], queryD)
            print (error_msg)
            #self.log(error_msg)
            return None

        parameter_L = ["id"]

        if value.isdigit():

            queryD = {'id': value}
            rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

        else:

            queryD = {search_rec[3]: value}
            rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

            if not rec:
                queryD = {search_rec[3]: value.lower()}
                rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

                if not rec and search_rec[3] != search_rec[4]:

                    queryD = {search_rec[4]: value}
                    rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

                    if not rec:
                        queryD = {search_rec[4]: value.lower()}
                        rec = self._Single_search(queryD, parameter_L, search_rec[1], search_rec[2])

        return rec

    def _Text_column_schema(self, table, column):
        """
        @brief Return the schema of <table> if it has the text column <column>, else None.
        """

        sql = """
            SELECT table_schema FROM information_schema.columns
            WHERE table_name = %s AND column_name = %s
              AND data_type IN ('text', 'character varying', 'character');
        """

        rec = self._Execute_search_single_sql(sql, (table, column))

        return rec[0] if rec else None

    def _Find_identified_ids(self, table, value):
        """
        @brief Find the ids of the records in <table> identified by <value>.

        @details As in the auto name composition (find_record in src/lib/structure.py) the value is
        searched in the columns name, tag and alias, then in any other single column UNIQUE text column
        (e.g. territory iso_code_a2_ext); the first column with a hit wins.

        @return (schema, [id, ...]); the id list is empty if not found, schema is None if <table> is unknown.
        """

        schema = self._Text_column_schema(table, 'name') or self._Text_column_schema(table, 'tag')

        if not schema:

            return None, []

        search_column_L = [c for c in ['name', 'tag', 'alias'] if self._Text_column_schema(table, c) == schema]

        for group in self._Get_unique_key_groups(schema, table):

            if len(group) == 1 and group[0] not in search_column_L and self._Text_column_schema(table, group[0]) == schema:

                search_column_L.append(group[0])

        for column in search_column_L:

            recs = self._Multi_search({column: value}, ['id'], schema, table)

            if recs:

                return schema, [rec[0] for rec in recs]

        return schema, []

    def _Resolve_composed_name(self, table, value, depth=0):
        """
        @brief Find a record whose auto named (composed) value was given with the wrong form of one or more parts.

        @details Auto names compose the parts of other records, e.g. an observation_log name is
        "'%s@%s' %(sampling_log_id__sampling_log_name, provision_id__provision_name)". A value naming the
        record must hold each part in the form of the rule (here the names), but users often give the
        alias or the tag of a part instead (e.g. "ai4sh-dk-foulum 2024@ai4sh-metabarcod").

        For each auto name rule of the process manage_<table> (name, tag, display_name ...) the value is
        split at every possible position of the rule's separators. Each part referring to another record
        (<t>_id__<t>_<column>) is looked up in <t> by name, tag, alias or other unique column - or, if it is
        itself a composed value, recursively by this function - and replaced by <column> of that record.
        Other parts (datetime_tag, site ...) are kept as given. The rebuilt value is then searched in the
        column of <table> that the rule composes.

        @param table The table the value refers to (e.g. observation_log).
        @param value The value given for the foreign key (e.g. observation_log_id__observation_log_name).
        @param depth Recursion depth (internal).

        @return (id,) if exactly one record matches, else None (an ambiguous match is reported).
        """

        if depth > _COMPOSED_NAME_MAX_DEPTH or not isinstance(value, str) or not any(c in value for c in '@_ '):

            return None

        # Only successes are cached: a record not found may be inserted later in the same session
        cache_D = self.__dict__.setdefault('_composed_name_cache_D', {})

        if (table, value) in cache_D:

            return cache_D[(table, value)]

        schema = self._Text_column_schema(table, 'name') or self._Text_column_schema(table, 'tag')

        if not schema:

            return None

        rule_recs = self._Multi_search({'process': 'manage_%s' % table}, ['parameter', 'concat'], 'process', 'process_parameter_auto_name')

        match_D = {}

        for parameter, concat in rule_recs or []:

            if not self._Text_column_schema(table, parameter):

                continue

            for composed in self._Composed_name_candidates(parameter, concat, value, depth):

                for rec in self._Multi_search({parameter: composed}, ['id'], schema, table):

                    match_D[rec[0]] = composed

        if len(match_D) == 1:

            record_id, composed = next(iter(match_D.items()))

            if getattr(self, 'verbose', 0) >= 1 and depth == 0:

                # Report the name, the form the foreign key parameter (<table>_id__<table>_name) should be given in
                name_rec = self._Single_search({'id': record_id}, ['name'], schema, table) if self._Text_column_schema(table, 'name') else None

                print('    ℹ️ <%s> resolved as <%s> in %s.%s' % (value, name_rec[0] if name_rec else composed, schema, table))

            cache_D[(table, value)] = (record_id,)

            return (record_id,)

        if len(match_D) > 1:

            print('   ❌ ERROR <%s> matches %s records in %s.%s: %s - give the full name'
                  % (value, len(match_D), schema, table, ', '.join(sorted(set(match_D.values())))))

        return None

    def _Composed_name_candidates(self, parameter, concat, value, depth):
        """
        @brief Yield the values that <value> may stand for under one auto name rule.

        @details See _Resolve_composed_name. Mirrors compose_auto_name in src/lib/structure.py: an
        optional argument ('site?') is dropped together with the separator before it, and a nullable
        argument (AUTO_NAME_NULL_D) given as its null text or '0' gets the null value of <parameter>.

        @param parameter The column the rule composes (name, tag ...).
        @param concat The auto name rule.
        @param value The given value.
        @param depth Recursion depth.
        """

        format_string, keys = Parse_concat(concat)

        if not format_string or not keys:

            return

        separator_L = format_string.split('%s')

        if len(separator_L) != len(keys) + 1:

            return

        optional_L = [i for i, key in enumerate(keys) if key.endswith('?')]

        # One variant per combination of optional arguments present/dropped
        for drop_L in product([False, True], repeat=len(optional_L)):

            dropped = set(i for i, drop in zip(optional_L, drop_L) if drop)

            kept_L = [i for i in range(len(keys)) if i not in dropped]

            if not kept_L:

                continue

            # The separator before each kept argument; the first kept argument follows the prefix only
            joiner_L = [separator_L[i] for i in kept_L[1:]]

            prefix, suffix = separator_L[0], separator_L[-1]

            if '' in joiner_L or not value.startswith(prefix) or not value.endswith(suffix) or len(value) <= len(prefix) + len(suffix):

                continue

            body = value[len(prefix):len(value) - len(suffix)]

            for part_L in _Split_at_separators(body, joiner_L):

                option_L = []

                for i, part in zip(kept_L, part_L):

                    options = self._Composed_part_options(parameter, keys[i].rstrip('?'), part, depth)

                    if not options:

                        break

                    option_L.append(options)

                else:

                    for combination in product(*option_L):

                        composed = prefix

                        for n, part in enumerate(combination):

                            composed += part if n == 0 else joiner_L[n - 1] + part

                        yield composed + suffix

    def _Composed_part_options(self, parameter, key, part, depth):
        """
        @brief Return the possible values of one argument of a composed value, as the rule wants it.

        @return A list of values (empty if the part can not be resolved).
        """

        fk_match = re.fullmatch(r'(\w+)_id__\1_(\w+)', key)

        null_key = fk_match.group(1) if fk_match else key

        if null_key in AUTO_NAME_NULL_D and part in ['0', AUTO_NAME_NULL_D[null_key]]:

            return ['0' if parameter == 'tag' else AUTO_NAME_NULL_D[null_key]]

        if not fk_match:

            return [part]

        ref_table, column = fk_match.groups()

        ref_schema, id_L = self._Find_identified_ids(ref_table, part)

        if not id_L:

            rec = self._Resolve_composed_name(ref_table, part, depth + 1)

            id_L = [rec[0]] if rec else []

        if not id_L or not self._Text_column_schema(ref_table, column):

            return []

        options = []

        for record_id in id_L:

            rec = self._Single_search({'id': record_id}, [column], ref_schema, ref_table)

            if rec and rec[0] not in [None, ''] and rec[0] not in options:

                options.append(rec[0])

        return options

    def _Check_insert_single_record(self, queryD, schema, table):
        """
        @brief Check if a record exists based on unique/primary keys, and insert if not.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for or insert.
        @param schema The schema of the table.
        @param table The name of the table.

        @return True if a new record was inserted, or True if a matching record
                already exists (no-op), or None/False on failure.
        """

        search_L = self._Create_search_sql_from_tab_keys(queryD, schema, table)

        if not search_L or search_L == 'fk_error':
            # 'fk_error'/None reasons are already logged by _Create_search_sql_from_tab_keys
            # (or the foreign-key lookup it calls into) - normalize both to a plain falsy
            # None here so callers' "if not success" checks can't mistake the truthy
            # 'fk_error' string for a successful insert.
            return None

        _tab_unique, where_sql, where_params, updated_query_D = search_L

        select_sql = pgsql.SQL('SELECT * FROM {}.{} WHERE {};').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        rec = self._Execute_search_single_sql(select_sql, where_params)

        if rec is None:

            return self._Insert_record(updated_query_D, schema, table)

        else:

            return True

    def _Check_insert_return_single_record(self, query_D, schema, table):
        """
        @brief Check if a record exists based on primary keys; insert and return serial_nr.

        @param query_D A dictionary where keys are column names and values to insert.
        @param schema The schema of the table.
        @param table The name of the table.

        @return The serial_nr of the inserted row, or None on failure.
        """

        return self._Insert_return_record(query_D, schema, table)

    def _Check_update_single_record(self, queryD, schema, table):
        """
        @brief Update a single record in the specified schema and table based on primary keys.
               Skips the UPDATE (and any audit trigger it would fire) when every column to be
               written already holds the same value in the database.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to update.
        @param schema The schema of the table.
        @param table The name of the table.

        @return True on success (including a same-value no-op), None on failure.
        """

        # _Create_search_sql_from_tab_keys already runs the query dict through
        # _Convert_id_code internally - converting it again here first was redundant,
        # and worse, didn't check for its 'fk_error' return (a truthy string), which
        # then went on to blow up trying to unpack it as the 4-tuple below.
        search_L = self._Create_search_sql_from_tab_keys(queryD, schema, table)

        if not search_L or search_L == 'fk_error':
            # Reason already logged by _Create_search_sql_from_tab_keys or the
            # foreign-key lookup it calls into.
            return None

        tab_keys, where_sql, where_params, updated_query_D = search_L

        # Columns to update are those not part of the primary/unique key
        update_cols = [k for k in updated_query_D if k not in tab_keys]
        update_vals = [updated_query_D[k] for k in update_cols]

        if not update_cols:
            self.log('⚠️ WARNING could not update %s.%s - every supplied column is part of its unique/primary key, nothing left to update' % (schema, table))
            return None

        current_cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, update_cols))

        select_sql = pgsql.SQL('SELECT {} FROM {}.{} WHERE {};').format(
            current_cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        if self.verbose >= 3:
            self.log('\n               %s' % select_sql)

        records = self._Execute_search_all_sql(select_sql, where_params)

        if len(records) != 1:
            self.log('⚠️ WARNING could not update %s.%s - expected exactly 1 matching record, found %s' % (schema, table, len(records)))
            return None

        if list(records[0]) == update_vals:

            if self.verbose > 1:
                self.log('    🟡 No change detected, skipping UPDATE for %s.%s' % (schema, table))

            return True

        set_clause = pgsql.SQL(', ').join(
            pgsql.SQL('{} = %s').format(pgsql.Identifier(col))
            for col in update_cols
        )

        update_sql = pgsql.SQL('UPDATE {}.{} SET {} WHERE {};').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            set_clause,
            where_sql
        )

        if self.verbose >= 3:
            self.log('\n               %s' % update_sql)

        self._Execute_commit_sql(update_sql, update_vals + where_params)

        return True

    def _Check_delete_single_record(self, queryD, schema, table):
        """
        @brief Delete a single record in the specified schema and table based on
               unique/primary keys.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values identifying the row to delete.
        @param schema The schema of the table.
        @param table The name of the table.

        @return True on success, None on failure.
        """

        search_L = self._Create_search_sql_from_tab_keys(queryD, schema, table)

        if not search_L or search_L == 'fk_error':
            return None

        _tab_keys, where_sql, where_params, _updated_query_D = search_L

        select_sql = pgsql.SQL('SELECT * FROM {}.{} WHERE {};').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        records = self._Execute_search_all_sql(select_sql, where_params)

        if len(records) != 1:
            self.log('⚠️ WARNING could not delete from %s.%s - expected exactly 1 matching record, found %s' % (schema, table, len(records)))
            return None

        delete_sql = pgsql.SQL('DELETE FROM {}.{} WHERE {};').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        self._Execute_commit_sql(delete_sql, where_params)

        return True

    def _Distinct_search(self, queryD, paramL, schema, table, distinctcolsL):
        """
        @brief Select distinct records from any schema.table based on specified columns.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for.
        @param paramL A list of column names to retrieve.
        @param schema The schema of the table.
        @param table The name of the table.
        @param distinctcolsL A list of column names to apply the DISTINCT ON clause.

        @return A list of distinct records found.
        """

        selectQuery = {}

        for item in queryD:
            if isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_sql, params = self._Dict_to_select(selectQuery)

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))
        dcols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, distinctcolsL))

        sql = pgsql.SQL('SELECT DISTINCT ON ({}) {} FROM {}.{} WHERE {};').format(
            dcols_sql,
            cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        if self.verbose > 1:
            self.log(str(sql))

        return self._Execute_search_all_sql(sql, params)

    def _Count_search(self, queryD, schema, table):
        """
        @brief Count records in any schema.table based on specified conditions.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for.
        @param schema The schema of the table.
        @param table The name of the table.

        @return The count of records found.
        """

        selectQuery = {}

        for item in queryD:
            if isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_sql, params = self._Dict_to_select(selectQuery)

        sql = pgsql.SQL('SELECT COUNT(*) FROM {}.{} WHERE {};').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        rec = self._Execute_search_single_sql(sql, params)

        if rec is None:
            self.log(str(sql))

        return rec

    def _Single_join_search(self, queryD, paramL, joinTables):
        """
        @brief Select a single record from joined schema.table.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for.
        @param paramL A list of column names to retrieve.
        @param joinTables A joined-tables expression string (e.g. 'a.table1 JOIN b.table2 ON ...').

        @return The record found or None if not found.

        @note joinTables is a pre-built SQL fragment from trusted internal code. It is
              embedded as a literal SQL string and must NOT contain user input.
        """

        selectQuery = {}

        for item in queryD:
            if isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_sql, params = self._Dict_to_select(selectQuery)

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        # joinTables is a trusted internal SQL fragment — not user input
        sql = pgsql.SQL('SELECT {} FROM {} WHERE {};').format(
            cols_sql,
            pgsql.SQL(joinTables),
            where_sql
        )

        rec = self._Execute_search_single_sql(sql, params)

        if rec is None:
            self.log(str(sql))

        return rec

    def _Multi_search(self, queryD, paramL, schema, table):
        """
        @brief Select multiple records from any schema.table.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for.
        @param paramL A list of column names to retrieve.
        @param schema The schema of the table.
        @param table The name of the table.

        @return A list of records found.
        """

        selectQuery = {}

        for item in queryD:
            if isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_sql, params = self._Dict_to_select(selectQuery)

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        sql = pgsql.SQL('SELECT {} FROM {}.{} WHERE {};').format(
            cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        return self._Execute_search_all_sql(sql, params)

    def _Multi_search_list(self, queryD, anyD, paramL, schema, table):
        """
        @brief Select multiple records from any schema.table with = ANY(%s) for list columns.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for (equality conditions).
        @param anyD A dictionary where keys are column names and values are lists of
               values for ANY() conditions.
        @param paramL A list of column names to retrieve.
        @param schema The schema of the table.
        @param table The name of the table.

        @return A list of records found.
        """

        selectQuery = {}

        for item in queryD:
            if isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_conditions, params = self._Dict_to_select(selectQuery)

        # Append = ANY(%s) conditions for anyD — values passed as list parameters
        any_conditions = []

        for key in anyD:
            any_conditions.append(
                pgsql.SQL('{} = ANY(%s)').format(pgsql.Identifier(key))
            )
            params.append(list(anyD[key]))

        all_conditions = [where_conditions] + any_conditions if any_conditions else [where_conditions]

        combined_where = pgsql.SQL(' AND ').join(all_conditions)

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        sql = pgsql.SQL('SELECT {} FROM {}.{} WHERE {};').format(
            cols_sql,
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            combined_where
        )

        if self.verbose > 1:
            self.log(str(sql))

        return self._Execute_search_all_sql(sql, params)

    def _Multi_join_search(self, queryD, paramL, joinTables):
        """
        @brief Select multiple records from joined schema.table.

        @param queryD A dictionary where keys are column names and values are the
               corresponding values to search for.
        @param paramL A list of column names to retrieve.
        @param joinTables A joined-tables expression string from trusted internal code.

        @return A list of records found.

        @note joinTables must NOT contain user input — it is embedded as literal SQL.
        """

        selectQuery = {}

        for item in queryD:
            if isinstance(queryD[item], dict):
                selectQuery[item] = queryD[item]
            else:
                selectQuery[item] = {'op': '=', 'val': queryD[item]}

        where_sql, params = self._Dict_to_select(selectQuery)

        cols_sql = pgsql.SQL(', ').join(map(pgsql.Identifier, paramL))

        sql = pgsql.SQL('SELECT {} FROM {} WHERE {};').format(
            cols_sql,
            pgsql.SQL(joinTables),
            where_sql
        )

        records = self._Execute_search_all_sql(sql, params)

        if len(records) == 0:
            print ('   ⚠️ WARNING - No records found for multi-join search with queryD: %s' % (queryD))
            self.log(str(sql))

        return records

    def _Delete_records(self, schema, table, where_D):
        """
        @brief Deletes records from the specified schema and table.

        @param schema The schema of the table.
        @param table The name of the table.
        @param where_D Dict of {column_name: value} specifying which records to delete.
               IMPORTANT: must be a dict, NOT a raw SQL string.

        @return None
        """

        selectQuery = {col: {'op': '=', 'val': val} for col, val in where_D.items()}

        where_sql, params = self._Dict_to_select(selectQuery)

        sql = pgsql.SQL('DELETE FROM {}.{} WHERE {};').format(
            pgsql.Identifier(schema),
            pgsql.Identifier(table),
            where_sql
        )

        self._Execute_commit_sql(sql, params)