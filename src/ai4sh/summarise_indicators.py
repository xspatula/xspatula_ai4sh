'''
Summarise the indicators and provisions available in the database (process summarise_indicators, root search_data).

The summary is a hierarchy dataset → campaign → sampling_log → observation_log → indicator, starting at the lowest of
the levels given (dataset, campaign, sampling_log or observation_log; the parents are looked up). depth sets how many
levels below the top are shown (0 = the top only, -1 = all; the level below observation_log is indicator). Every
node lists its provisions. The top node carries the indicator summary of everything below it (indicator @ provision:
observations, values, samples with a value); observation_log nodes carry their own when depth reaches indicator.
With list_samples, every observation_log shown lists the samples of its sampling_log that have data and the ones
that are missing; per indicator, the samples with data in the log that lack the indicator.

Data kinds: see SUMMARY_KINDS in src/postgres/pg_ai4sh.py (measurements, arrays/spectra, classifications, eDNA as
the pseudo-indicator edna, Beerkan tests as beerkan infiltration, ...). Values equal to a missing-value code count
as n_missing_code, not as a sample with a value.

Output: printed tree, plus {output_name}.json (nested) and/or .xlsx (one flat sheet per level) under
output_root_fp/summary/{top tag}/. Nothing is written to the database.

Created on 26 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os

# Third-party imports
import pandas as pd

# Application package imports
from src.lib.pilot import Get_project_path

from src.utils.json_read_write import Dump_json


LEVELS = ['dataset', 'campaign', 'sampling_log', 'observation_log']

# Plural key of the children of each level in the JSON and the sheet name in the xlsx
CHILD_KEY = {'dataset': 'campaigns', 'campaign': 'sampling_logs', 'sampling_log': 'observation_logs'}

SHEET = {'dataset': 'datasets', 'campaign': 'campaigns', 'sampling_log': 'sampling_logs',
         'observation_log': 'observation_logs'}

REPORT_BY = ('indicator', 'provision', 'both')

OUTPUT_FORMATS = ('json', 'xlsx', 'both')


class Summarise_indicators_mixin:
    '''summarise_indicators; mixed into Process_search (uses _Param, _Param_bool and _Find_one of Process_select).'''

    # ---- Parameters and scope ----

    def _Si_parameters(self):
        '''Return the checked parameters as a dict, or None on error.'''

        try:
            depth = int(str(self._Param('depth', 1)) or 1)

        except ValueError:

            print('    ❌ ERROR: depth must be an integer (0 = top only, -1 = all levels)')

            return None

        report_by = str(self._Param('report_by', 'both')).lower()

        output_format = str(self._Param('output_format', 'both')).lower()

        if report_by not in REPORT_BY:

            print('    ❌ ERROR: report_by must be one of %s, got <%s>' % (', '.join(REPORT_BY), report_by))

            return None

        if output_format not in OUTPUT_FORMATS:

            print('    ❌ ERROR: output_format must be one of %s, got <%s>' % (', '.join(OUTPUT_FORMATS), output_format))

            return None

        return {'depth': depth, 'report_by': report_by, 'output_format': output_format,
                'list_samples': self._Param_bool('list_samples'),
                'indicators': report_by in ('indicator', 'both'), 'provisions': report_by in ('provision', 'both')}

    def _Si_resolve_top(self):
        '''Resolve the levels given to (top level, top record, {level: id} of all levels given); None on error.

        A level is looked up within the level directly above it when that is given too; a level given further up is
        checked against the hierarchy afterwards (_Si_check_given).
        '''
        top, given_D, previous = None, {}, None

        for level in LEVELS:

            value = self._Param(level)

            if not value:

                previous = None

                continue

            parent_D = {'%s_id' % previous[0]: previous[1]} if previous else None

            rec = self._Find_one('observation', level, value, parent_D)

            if not rec:
                return None

            top, given_D[level], previous = (level, rec), rec[0], (level, rec[0])

        if not top:

            print('    ❌ ERROR: summarise_indicators requires one of dataset, campaign, sampling_log or observation_log')

            return None

        return top[0], top[1], given_D

    def _Si_check_given(self, logs, given_D):
        '''Check that every level given belongs to the hierarchy of the top level.'''

        for level, id_ in given_D.items():

            if not any(r['%s_id' % level] == id_ for r in logs):

                print('    ❌ ERROR: the %s given does not belong to the %s given below it' % (level, LEVELS[
                    max(LEVELS.index(l) for l in given_D)]))

                return False

        return True

    # ---- Main ----

    def _Summarise_indicators(self):
        '''Summarise the indicators and provisions below a dataset, campaign, sampling_log or observation_log.'''

        from src.ai4sh.select import MISSING_VALUE_CODES

        params_D = self._Si_parameters()

        if not params_D:
            return

        top = self._Si_resolve_top()

        if not top:
            return

        top_level, top_rec, given_D = top

        cols = ['dataset_id', 'dataset', 'dataset_tag', 'campaign_id', 'campaign', 'campaign_tag', 'sampling_log_id',
                'sampling_log', 'sampling_log_tag', 'observation_log_id', 'observation_log', 'observation_log_tag',
                'provision', 'provision_tag']

        logs = [dict(zip(cols, r)) for r in self.pg_ai4sh_C._Retrieve_summary_logs(
            top_level, top_rec[0], self.pg_session_C)]

        if not logs or not self._Si_check_given(logs, given_D):
            return

        log_ids = sorted({r['observation_log_id'] for r in logs if r['observation_log_id']})

        codes = sorted(MISSING_VALUE_CODES)

        # Per observation log: count rows, and the samples with a value per indicator
        self.si_counts_D, self.si_presence_D = {}, {}

        for log_id, kind, indicator, unit, n_obs, n_values, n_missing in \
                self.pg_ai4sh_C._Retrieve_summary_counts(log_ids, codes, self.pg_session_C) if log_ids else []:

            self.si_counts_D.setdefault(log_id, []).append({
                'indicator': indicator, 'kind': kind, 'unit': unit, 'n_observations': n_obs, 'n_values': n_values,
                'n_missing_code': n_missing})

        for log_id, sample_id, indicator in \
                self.pg_ai4sh_C._Retrieve_summary_presence(log_ids, codes, self.pg_session_C) if log_ids else []:

            self.si_presence_D.setdefault(log_id, {}).setdefault(indicator, set()).add(sample_id)

        # Samples per sampling log, and the provisions listed per campaign
        self.si_samples_D = {}

        sampling_log_ids = sorted({r['sampling_log_id'] for r in logs if r['sampling_log_id']})

        self.si_profile_D = {}

        for sl_id, sample_id, name, pmin, pmax in self.pg_ai4sh_C._Retrieve_samples_of_sampling_logs(
                sampling_log_ids, self.pg_session_C) if sampling_log_ids else []:

            self.si_samples_D.setdefault(sl_id, {})[sample_id] = name

            self.si_profile_D[sample_id] = (pmin, pmax)

        self.si_listed_D = {}

        campaign_ids = sorted({r['campaign_id'] for r in logs if r['campaign_id']})

        for campaign_id, _, name, _, _ in self.pg_ai4sh_C._Retrieve_campaign_provisions(
                campaign_ids, self.pg_session_C) if campaign_ids else []:

            self.si_listed_D.setdefault(campaign_id, []).append(name)

        # Depth limited provisions per campaign (top layer only = profile_min 0): {campaign_id: {provision: depth_limit}}
        self.si_limits_D = {}

        for campaign_id, _, name, _, depth_limit in self.pg_ai4sh_C._Retrieve_campaign_depth_limits(
                campaign_ids, self.pg_session_C) if campaign_ids else []:

            self.si_limits_D.setdefault(campaign_id, {})[name] = depth_limit

        # Provision aliases (as used in campaign.xlsx), for the listed provisions and those of the observation logs
        names = {r['provision'] for r in logs if r['provision']} | {n for L in self.si_listed_D.values() for n in L}

        self.si_alias_D = self.pg_ai4sh_C._Retrieve_provision_aliases(names, self.pg_session_C) if names else {}

        # Levels shown: the top, then depth levels below it (indicator is the level below observation_log)
        top_i = LEVELS.index(top_level)

        depth = params_D['depth']

        last_i = len(LEVELS) if depth < 0 else min(top_i + depth, len(LEVELS))

        params_D['last_i'] = last_i

        self.si_rows_D = {level: [] for level in LEVELS}

        self.si_rows_D.update({'provisions': [], 'indicators': [], 'samples_missing': []})

        summary_D = self._Si_node(top_level, logs, params_D, top=True)

        summary_D = dict({'level': top_level, 'depth': depth, 'report_by': params_D['report_by'],
                          'list_samples': params_D['list_samples']}, **summary_D)

        print()

        self._Si_print(top_level, summary_D, params_D, '    ')

        self._Si_save(top_rec, summary_D, params_D)

    # ---- Hierarchy ----

    def _Si_node(self, level, logs, params_D, top=False):
        '''Return the summary node of one record at level, given its rows of logs (one per observation log);
        appends the flat row(s) for the xlsx to self.si_rows_D.'''

        first = logs[0]

        level_i = LEVELS.index(level)

        node = {'name': first[level], 'tag': first['%s_tag' % level]}

        row = {l: first[l] for l in LEVELS[:level_i + 1]}

        self.si_rows_D[level].append(row)

        node_logs = [r for r in logs if r['observation_log_id']]

        if level == 'campaign':

            node['listed_in_campaign_xlsx'] = self.si_listed_D.get(first['campaign_id'], [])

            row['listed_in_campaign_xlsx'] = ', '.join(node['listed_in_campaign_xlsx'])

            # Paste-ready for campaign.xlsx: the aliases of the provisions with data, plus the listed ones that have an
            # observation log without data (data perhaps not imported yet), comma separated as in the xlsx; the same
            # rule as corrected_provision_array of check_campaign_provision
            listed = node['listed_in_campaign_xlsx']

            with_data = [n for n, v in self._Si_provisions(node_logs).items()
                         if v['n_samples'] or (n in listed and v['n_observation_logs'])]

            node['provision_id__provision_name_array'] = row['provision_id__provision_name_array'] = ','.join(
                self.si_alias_D.get(n, n) for n in with_data)

        if level != 'observation_log':

            sl_ids = {r['sampling_log_id'] for r in logs if r['sampling_log_id']}

            node['n_samples'] = row['n_samples'] = sum(len(self.si_samples_D.get(i, {})) for i in sl_ids)

        if level == 'observation_log':

            self._Si_observation_log(node, row, first, params_D, top)

        else:

            node['n_observation_logs'] = row['n_observation_logs'] = len(node_logs)

            if params_D['provisions']:

                node['provisions'] = self._Si_provision_rows(level, first, self._Si_provisions(node_logs))

                row['provisions'] = ', '.join('%s [%s] (%d logs, %d samples)' % (
                    p, v['alias'], v['n_observation_logs'], v['n_samples']) for p, v in node['provisions'].items())

        # Children within depth
        child_i = level_i + 1

        if level != 'observation_log' and child_i <= params_D['last_i']:

            child_level = LEVELS[child_i]

            children, seen = [], {}

            for r in logs:

                if r['%s_id' % child_level] is not None:
                    seen.setdefault(r['%s_id' % child_level], []).append(r)

            for child_logs in seen.values():
                children.append(self._Si_node(child_level, child_logs, params_D))

            node['n_%s' % CHILD_KEY[level]] = row['n_%s' % CHILD_KEY[level]] = len(children)

            node[CHILD_KEY[level]] = children

        # Indicator summary of everything below the top (observation logs: _Si_observation_log)
        if params_D['indicators'] and top and level != 'observation_log':

            node['indicators'] = self._Si_indicators(node_logs)

            row['n_indicators'] = len(node['indicators'])

        return node

    def _Si_observation_log(self, node, row, log, params_D, top=False):
        '''Fill the node and flat row of one observation log; its indicators when it is the top or depth reaches
        the indicator level.'''

        log_id = log['observation_log_id']

        samples_D = self.si_samples_D.get(log['sampling_log_id'], {})

        presence_D = self.si_presence_D.get(log_id, {})

        with_data = set().union(*presence_D.values()) if presence_D else set()

        node['provision'] = row['provision'] = log['provision']

        node['n_samples'] = row['n_samples'] = len(samples_D)

        # A depth limited provision is applied to the top layer only: the samples expected to have data are those with
        # profile_min = 0 (or no profile); data below the top layer and top samples deeper than depth_limit are flagged
        limits = self.si_limits_D.get(log['campaign_id'], {})

        expected = set(samples_D)

        below, beyond = [], []

        if log['provision'] in limits:

            limit = limits[log['provision']]

            expected = {s for s in samples_D if (self.si_profile_D.get(s) or (None, None))[0] in (None, 0)}

            below = sorted(samples_D[s] for s in with_data if s in samples_D and s not in expected)

            beyond = sorted(samples_D[s] for s in with_data & expected if limit is not None
                            and (self.si_profile_D.get(s) or (None, None))[1] is not None
                            and self.si_profile_D[s][1] > limit)

            node['depth_limit'] = row['depth_limit'] = limit

            node['n_samples_expected'] = row['n_samples_expected'] = len(expected)

            node['n_samples_below_top'] = row['n_samples_below_top'] = len(below)

            node['n_top_samples_beyond_limit'] = row['n_top_samples_beyond_limit'] = len(beyond)

        node['n_samples_with_data'] = row['n_samples_with_data'] = len(with_data)

        missing = sorted(samples_D[s] for s in expected if s not in with_data)

        node['n_samples_missing'] = row['n_samples_missing'] = len(missing)

        if not self.si_counts_D.get(log_id):

            node['no_data'] = row['no_data'] = True

        if params_D['list_samples']:

            node['samples_with_data'] = sorted(samples_D[s] for s in with_data if s in samples_D)

            node['samples_missing'] = missing

            for name in missing:
                self.si_rows_D['samples_missing'].append(dict(self._Si_parents(log), indicator='', sample=name))

            if log['provision'] in limits:

                node['samples_below_top'] = below

                node['top_samples_beyond_limit'] = beyond

        if not params_D['indicators'] or not (top or params_D['last_i'] == len(LEVELS)):
            return

        node['indicators'] = self._Si_indicators([log])

        row['n_indicators'] = len(node['indicators'])

        for ind in node['indicators']:

            flat = dict(self._Si_parents(log), **{k: v for k, v in ind.items() if k != 'samples_missing'})

            self.si_rows_D['indicators'].append(flat)

            if params_D['list_samples']:

                # Among the samples with data in this log; the ones without any are in the log's samples_missing
                ind_missing = sorted(samples_D[s] for s in with_data & expected
                                     if s in samples_D and s not in presence_D.get(ind['indicator'], ()))

                ind['samples_missing'] = ind_missing

                for name in ind_missing:
                    self.si_rows_D['samples_missing'].append(dict(self._Si_parents(log), indicator=ind['indicator'],
                                                                  sample=name))

    def _Si_parents(self, log):
        '''The names of the levels of one observation log row, for the flat sheets.'''

        return {l: log[l] for l in LEVELS}

    def _Si_provision_rows(self, level, first, provisions):
        '''Return the provisions of a dataset, campaign or sampling log node for the json, and append the same as
        flat rows to the provisions sheet. At campaign level the provisions listed in campaign.xlsx without an
        observation log are included too (0 logs); listed (yes/no, '' at dataset level) says whether the provision is
        in the campaign's provision_id__provision_name_array.'''

        listed = self.si_listed_D.get(first['campaign_id'], []) if level != 'dataset' else None

        names = set(provisions) | (set(listed) if level == 'campaign' else set())

        limits = self.si_limits_D.get(first['campaign_id'], {}) if level != 'dataset' else {}

        out = {}

        for name in sorted(names):

            v = provisions.get(name, {'n_observation_logs': 0, 'n_samples': 0})

            out[name] = {'alias': self.si_alias_D.get(name, name),
                         'listed': '' if listed is None else ('yes' if name in listed else 'no'),
                         'n_observation_logs': v['n_observation_logs'], 'n_samples': v['n_samples']}

            if name in limits:
                out[name]['depth_limit'] = limits[name]

            row = {l: first[l] for l in LEVELS[:LEVELS.index(level) + 1]}

            row.update({'provision': name, 'alias': out[name]['alias'], 'listed': out[name]['listed'],
                        'depth_limit': limits.get(name),
                        'n_observation_logs': v['n_observation_logs'], 'n_samples_with_data': v['n_samples']})

            self.si_rows_D['provisions'].append(row)

        return out

    def _Si_provisions(self, logs):
        '''{provision: {n_observation_logs, n_samples (with data)}} over the observation logs.'''

        out = {}

        for r in logs:

            p = out.setdefault(r['provision'], {'n_observation_logs': 0, 'samples': set()})

            p['n_observation_logs'] += 1

            for samples in self.si_presence_D.get(r['observation_log_id'], {}).values():
                p['samples'] |= samples

        return {name: {'alias': self.si_alias_D.get(name, name), 'n_observation_logs': v['n_observation_logs'],
                       'n_samples': len(v['samples'])} for name, v in sorted(out.items())}

    def _Si_indicators(self, logs):
        '''Indicator summary over the observation logs: one entry per indicator @ provision.'''

        agg = {}

        for r in logs:

            log_id, provision = r['observation_log_id'], r['provision']

            presence_D = self.si_presence_D.get(log_id, {})

            for c in self.si_counts_D.get(log_id, []):

                a = agg.setdefault((c['indicator'], provision), {
                    'indicator': c['indicator'], 'provision': provision, 'kind': c['kind'], 'units': set(),
                    'n_observation_logs': 0, 'n_observations': 0, 'n_values': 0, 'n_missing_code': 0,
                    'samples': set()})

                if c['unit']:
                    a['units'].add(c['unit'])

                # One count row per unit: count the log once
                if log_id not in a.setdefault('logs', set()):

                    a['logs'].add(log_id)

                    a['n_observation_logs'] += 1

                for k in ('n_observations', 'n_values', 'n_missing_code'):
                    a[k] += c[k]

                a['samples'] |= presence_D.get(c['indicator'], set())

        out = []

        for key in sorted(agg):

            a = agg[key]

            out.append({'indicator': a['indicator'], 'provision': a['provision'], 'kind': a['kind'],
                        'unit': ', '.join(sorted(a['units'])), 'n_observation_logs': a['n_observation_logs'],
                        'n_observations': a['n_observations'], 'n_values': a['n_values'],
                        'n_missing_code': a['n_missing_code'], 'n_samples': len(a['samples'])})

        return out

    # ---- Print and save ----

    def _Si_print(self, level, node, params_D, indent):
        '''Print the summary tree.'''

        counts = []

        for key, label in (('n_campaigns', 'campaigns'), ('n_sampling_logs', 'sampling logs'), ('n_samples', 'samples'),
                           ('n_observation_logs', 'observation logs'), ('n_samples_expected', 'expected (top layer)'),
                           ('n_samples_with_data', 'with data'), ('n_samples_missing', 'missing')):

            if key in node:
                counts.append('%d %s' % (node[key], label))

        provision = ' [%s]' % node['provision'] if 'provision' in node else ''

        no_data = '  ⚠️  no data' if node.get('no_data') else ''

        print('%s%s %s%s: %s%s' % (indent, level, node['name'], provision, ', '.join(counts), no_data))

        sub = indent + '    '

        if 'depth_limit' in node:

            print('%sdepth limited to the top layer (profile_min 0, nominal %s cm)' % (sub, node['depth_limit']))

            if node['n_samples_below_top']:
                print('%s⚠️  %d samples with data below the top layer%s' % (
                    sub, node['n_samples_below_top'],
                    ': ' + ', '.join(node['samples_below_top']) if node.get('samples_below_top') else ''))

            if node['n_top_samples_beyond_limit']:
                print('%s⚠️  %d top samples deeper than %s cm%s' % (
                    sub, node['n_top_samples_beyond_limit'], node['depth_limit'],
                    ': ' + ', '.join(node['top_samples_beyond_limit']) if node.get('top_samples_beyond_limit') else ''))

        def Alias(name):
            alias = self.si_alias_D.get(name, name)
            return name if alias == name else '%s (%s)' % (name, alias)

        if 'listed_in_campaign_xlsx' in node:
            print('%sprovisions listed for the campaign: %s' % (
                sub, ', '.join(Alias(n) for n in node['listed_in_campaign_xlsx']) or 'none'))

        for name, v in node.get('provisions', {}).items():
            flag = {'no': '  ⚠️  not listed', 'yes': '' if v['n_samples'] else '  ⚠️  listed, no data'}.get(
                v.get('listed'), '')

            top_only = ', top layer only' if 'depth_limit' in v else ''

            print('%sprovision %s: %d observation logs, %d samples with data%s%s' % (
                sub, Alias(name), v['n_observation_logs'], v['n_samples'], top_only, flag))

        if 'provision_id__provision_name_array' in node:
            print('%spaste into campaign.xlsx provision_id__provision_name_array (provisions with data, and listed ones '
                  'with an observation log):\n%s    %s' % (
                sub, sub, node['provision_id__provision_name_array']))

        if 'samples_missing' in node and node['samples_missing']:
            print('%ssamples missing: %s' % (sub, ', '.join(node['samples_missing'])))

        for ind in node.get('indicators', []):

            unit = ' [%s]' % ind['unit'] if ind['unit'] else ''

            prov = '' if 'provision' in node else ' @ %s' % ind['provision']

            missing = ', %d missing-value codes' % ind['n_missing_code'] if ind['n_missing_code'] else ''

            print('%s- %s%s%s: %d samples, %d observations%s' % (sub, ind['indicator'], prov, unit, ind['n_samples'],
                                                                ind['n_observations'], missing))

            if ind.get('samples_missing'):
                print('%s    samples missing: %s' % (sub, ', '.join(ind['samples_missing'])))

        if level in CHILD_KEY:

            for child in node.get(CHILD_KEY[level], []):
                self._Si_print(LEVELS[LEVELS.index(level) + 1], child, params_D, sub)

    def _Si_save(self, top_rec, summary_D, params_D):
        '''Save the summary as json and/or xlsx under output_root_fp/summary/{top tag}/.'''

        output_root_fp = self._Param('output_root_fp', './data')

        if not os.path.isabs(output_root_fp):
            output_root_fp = Get_project_path(self.project_root_FP, output_root_fp)

        out_dir = os.path.join(output_root_fp, 'summary', top_rec[2] or top_rec[1])

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):

            output_name = 'summary_d%s_%s%s' % (params_D['depth'], params_D['report_by'],
                                               '_samples' if params_D['list_samples'] else '')

        os.makedirs(out_dir, exist_ok=True)

        targets = []

        if params_D['output_format'] in ('json', 'both'):
            targets.append(('json', os.path.join(out_dir, '%s.json' % output_name)))

        if params_D['output_format'] in ('xlsx', 'both'):
            targets.append(('xlsx', os.path.join(out_dir, '%s.xlsx' % output_name)))

        for fmt, fpn in targets:

            if os.path.exists(fpn) and not self.process_S.process.overwrite:

                print('    File exists, not overwritten: %s' % fpn)

                continue

            if fmt == 'json':

                Dump_json(fpn, summary_D, indent=2)

            else:

                with pd.ExcelWriter(fpn) as writer:

                    for key in LEVELS + ['provisions', 'indicators', 'samples_missing']:

                        if self.si_rows_D[key]:

                            df = pd.DataFrame(self.si_rows_D[key])

                            # The level columns first (dataset rows lack the lower levels)
                            df = df[[l for l in LEVELS if l in df] + [c for c in df if c not in LEVELS]]

                            df.to_excel(writer, sheet_name=SHEET.get(key, key), index=False)

                    if 'indicators' in summary_D:
                        pd.DataFrame(summary_D['indicators']).to_excel(writer, sheet_name='summary', index=False)

            print('    Saved: %s' % fpn)
