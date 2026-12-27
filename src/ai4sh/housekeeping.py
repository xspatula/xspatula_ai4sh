'''
Housekeeping processes (root housekeeping): check database entries against the data actually stored.

check_campaign_provision compares, for each campaign of a dataset (or one campaign), the provisions listed as
applied (observation.campaign_provision, from the provisions column of campaign.xlsx) with the provisions actually
applied: the provisions of the campaign's observation logs that hold at least one observation (any data kind, see
SUMMARY_KINDS in src/postgres/pg_ai4sh.py, Beerkan tests included). It also checks the depth limited provisions
(observation.campaign_provision_depth_limit, applied to the top layer only = samples with profile_min = 0):
limited but not listed, limited with data below the top layer, and top samples with data deeper than the nominal
depth_limit. Provisions with data only in the top layer of a campaign that also has deeper samples are suggested as
depth limited.

Printed, saved as json and xlsx, and the corrected provisions/depth_limited_provision_array strings are printed
ready to paste into campaign.xlsx. With apply (default false) the listed provisions in observation.campaign_provision
are corrected after the report: remove_unapplied removes listed provisions without data (and their depth limit),
add_applied adds applied provisions that are not listed; every change is confirmed (y/n/a/q).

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

from src.ai4sh.search import Process_search


class Process_housekeeping(Process_search):
    '''Housekeeping; reuses the parameter and lookup helpers of Process_select.'''

    def _Sub_process(self, json_file_key):

        process = self.process_S.process.process

        if process == 'check_campaign_provision':

            self._Check_campaign_provision()

        else:
            raise ValueError('Unknown housekeeping process: %s' % process)

    # ---- Scope ----

    def _Ccp_scope(self):
        '''Return (level, record) for the campaign or dataset given; None on error.'''

        dataset = None

        if self._Param('dataset'):

            dataset = self._Find_one('observation', 'dataset', self._Param('dataset'))

            if not dataset:
                return None

        if self._Param('campaign'):

            parent_D = {'dataset_id': dataset[0]} if dataset else None

            campaign = self._Find_one('observation', 'campaign', self._Param('campaign'), parent_D)

            return ('campaign', campaign) if campaign else None

        if dataset:
            return 'dataset', dataset

        print('    ❌ ERROR: check_campaign_provision requires dataset and/or campaign')

        return None

    # ---- Main ----

    def _Check_campaign_provision(self):
        '''Check the listed against the applied provisions, and the depth limits, for each campaign in scope.'''

        from src.ai4sh.select import MISSING_VALUE_CODES

        scope = self._Ccp_scope()

        if not scope:
            return

        level, rec = scope

        cols = ['dataset_id', 'dataset', 'dataset_tag', 'campaign_id', 'campaign', 'campaign_tag', 'sampling_log_id',
                'sampling_log', 'sampling_log_tag', 'observation_log_id', 'observation_log', 'observation_log_tag',
                'provision', 'provision_tag']

        logs = [dict(zip(cols, r)) for r in self.pg_ai4sh_C._Retrieve_summary_logs(level, rec[0], self.pg_session_C)]

        campaigns = {}

        for r in logs:

            if r['campaign_id']:
                campaigns.setdefault(r['campaign_id'], {'name': r['campaign'], 'tag': r['campaign_tag'], 'logs': []})

            if r['observation_log_id']:
                campaigns[r['campaign_id']]['logs'].append(r)

        if not campaigns:

            print('    ⚠️  No campaigns found')

            return

        log_ids = sorted({r['observation_log_id'] for r in logs if r['observation_log_id']})

        # Samples with data per observation log (any indicator), and the profile of every sample
        with_data_D = {}

        for log_id, sample_id, _ in self.pg_ai4sh_C._Retrieve_summary_presence(
                log_ids, sorted(MISSING_VALUE_CODES), self.pg_session_C) if log_ids else []:

            with_data_D.setdefault(log_id, set()).add(sample_id)

        sl_ids = sorted({r['sampling_log_id'] for r in logs if r['sampling_log_id']})

        profile_D, deeper_sl = {}, set()

        for sl_id, sample_id, _, pmin, pmax in self.pg_ai4sh_C._Retrieve_samples_of_sampling_logs(
                sl_ids, self.pg_session_C) if sl_ids else []:

            profile_D[sample_id] = (pmin, pmax)

            if pmin is not None and pmin > 0:
                deeper_sl.add(sl_id)

        listed_D, limits_D = {}, {}

        for campaign_id, _, name, _, alias in self.pg_ai4sh_C._Retrieve_campaign_provisions(
                list(campaigns), self.pg_session_C):

            listed_D.setdefault(campaign_id, {})[name] = alias or name

        for campaign_id, _, name, alias, depth_limit in self.pg_ai4sh_C._Retrieve_campaign_depth_limits(
                list(campaigns), self.pg_session_C):

            limits_D.setdefault(campaign_id, {})[name] = depth_limit

        applied_names = {r['provision'] for c in campaigns.values() for r in c['logs']}

        alias_D = self.pg_ai4sh_C._Retrieve_provision_aliases(applied_names, self.pg_session_C) if applied_names else {}

        for listed in listed_D.values():
            alias_D.update(listed)

        results, rows, n_issues = [], [], 0

        print()

        for campaign_id, c in sorted(campaigns.items(), key=lambda kv: kv[1]['name']):

            result = self._Ccp_campaign(c, listed_D.get(campaign_id, {}), limits_D.get(campaign_id, {}), with_data_D,
                                        profile_D, deeper_sl, alias_D)

            result['campaign_id'] = campaign_id

            n_issues += result['n_issues']

            results.append(result)

            rows.extend(dict(campaign=c['name'], **p) for p in result['provisions'])

            self._Ccp_print(result)

        print('\n    %d campaigns checked, %d issues' % (len(results), n_issues))

        self._Ccp_save(rec, {'level': level, 'name': rec[1], 'n_issues': n_issues, 'campaigns': results}, results, rows)

        if self._Param_bool('apply'):
            self._Ccp_apply(results)

    # ---- Apply ----

    def _Ccp_apply(self, results):
        '''Correct observation.campaign_provision after the report: remove listed provisions without data
        (remove_unapplied) and/or add applied provisions that are not listed (add_applied). Every change is confirmed:
        y = yes, n = no, a = yes to all remaining, q = stop. Removing a provision also removes its depth limit.'''

        remove, add = self._Param_bool('remove_unapplied'), self._Param_bool('add_applied')

        if not remove and not add:

            print('\n    ⚠️  apply is true, but neither remove_unapplied nor add_applied is set - nothing to change')

            return

        changes = []

        for r in results:

            n_logs = {p['provision']: p['n_observation_logs'] for p in r['provisions']}

            if remove:
                for name in r['issues']['listed_not_applied']:
                    reason = 'observation log(s) without data' if n_logs.get(name) else 'no observation log'
                    changes.append(('remove', r, name, reason))

            if add:
                for name in r['issues']['applied_not_listed']:
                    changes.append(('add', r, name, 'has data'))

        if not changes:

            print('\n    ✅ Nothing to correct in observation.campaign_provision')

            return

        ids = self.pg_ai4sh_C._Retrieve_provision_ids({c[2] for c in changes}, self.pg_session_C)

        print('\n    %d changes to observation.campaign_provision; answer y (yes), n (no), a (yes to all), q (stop)'
              % len(changes))

        done, yes_all, changed = {'remove': 0, 'add': 0}, False, {}

        for action, r, name, reason in changes:

            label = '%s <%s> %s campaign %s (%s)' % (
                'Remove' if action == 'remove' else 'Add', name, 'from' if action == 'remove' else 'to', r['campaign'],
                reason)

            if not yes_all:

                answer = input('    %s? [y/n/a/q]: ' % label).strip().lower()

                if answer == 'q':

                    print('    Stopped')

                    break

                if answer == 'a':
                    yes_all = True

                elif answer != 'y':

                    print('        skipped')

                    continue

            if action == 'remove':
                self.pg_ai4sh_C._Delete_campaign_provision(r['campaign_id'], ids[name], self.pg_session_C)

            else:
                self.pg_ai4sh_C._Insert_campaign_provision(r['campaign_id'], ids[name], self.pg_session_C)

            done[action] += 1

            changed.setdefault(r['campaign_id'], {'remove': set(), 'add': set()})[action].add(name)

            print('        ✅ %s' % label)

        print('\n    %d removed, %d added in observation.campaign_provision' % (done['remove'], done['add']))

        if not (done['remove'] or done['add']):
            return

        # The lists as they now are in the database, for campaign.xlsx (a re-import with overwrite would add the old
        # listed provisions back, as the import may not delete them)
        print('    ⚠️  Update campaign.xlsx too - paste for each changed campaign (matches the database now):')

        for r in results:

            if r['campaign_id'] not in changed:
                continue

            listed_now = {p['provision'] for p in r['provisions'] if p['listed']} - changed[r['campaign_id']]['remove'] \
                | changed[r['campaign_id']]['add']

            alias = {p['provision']: p['alias'] for p in r['provisions']}

            limited_now = {p['provision'] for p in r['provisions'] if p['depth_limited']} - \
                changed[r['campaign_id']]['remove']

            print('        %s\n            provision_id__provision_name_array: %s\n            depth_limited_provision_array:      %s'
                  % (r['campaign'], ','.join(alias[n] for n in sorted(listed_now)),
                     ','.join(alias[n] for n in sorted(limited_now & listed_now))))

    def _Ccp_campaign(self, c, listed, limits, with_data_D, profile_D, deeper_sl, alias_D):
        '''The check of one campaign.'''

        provisions = {}

        empty_logs = []

        for r in c['logs']:

            p = provisions.setdefault(r['provision'], {'n_observation_logs': 0, 'n_logs_with_data': 0,
                                                       'samples': set(), 'sampling_logs': set()})

            p['n_observation_logs'] += 1

            p['sampling_logs'].add(r['sampling_log_id'])

            samples = with_data_D.get(r['observation_log_id'], set())

            if samples:

                p['n_logs_with_data'] += 1

                p['samples'] |= samples

            else:
                empty_logs.append(r['observation_log'])

        applied = {name for name, p in provisions.items() if p['samples']}

        issues = {'listed_not_applied': sorted(set(listed) - applied),
                  'applied_not_listed': sorted(applied - set(listed)),
                  'limited_not_listed': sorted(set(limits) - set(listed)),
                  'limited_below_top': [], 'top_beyond_limit': []}

        suggested_limited, out = [], []

        for name in sorted(set(listed) | set(provisions) | set(limits)):

            p = provisions.get(name, {'n_observation_logs': 0, 'n_logs_with_data': 0, 'samples': set(),
                                      'sampling_logs': set()})

            # Top layer = profile_min 0 or no profile (the same rule as summarise_indicators)
            top = [s for s in p['samples'] if profile_D.get(s, (None, None))[0] in (None, 0)]

            below = [s for s in p['samples'] if (profile_D.get(s, (None, None))[0] or 0) > 0]

            status = 'listed and applied' if name in listed and name in applied else (
                'listed, not applied' if name in listed else ('applied, not listed' if name in applied else
                                                              'not listed, no data'))

            row = {'provision': name, 'alias': alias_D.get(name, name), 'status': status, 'listed': name in listed,
                   'applied': name in applied, 'n_observation_logs': p['n_observation_logs'],
                   'n_logs_with_data': p['n_logs_with_data'], 'n_samples_with_data': len(p['samples']),
                   'n_top_samples_with_data': len(top), 'n_deeper_samples_with_data': len(below),
                   'depth_limited': name in limits, 'depth_limit': limits.get(name)}

            if name in limits:

                limit = limits[name]

                beyond = [s for s in top if limit is not None and (profile_D[s][1] or 0) > limit]

                row['n_top_samples_beyond_limit'] = len(beyond)

                if below:
                    issues['limited_below_top'].append((name, len(below)))

                if beyond:
                    issues['top_beyond_limit'].append((name, len(beyond)))

            # Data only in the top layer although the sampling logs have deeper samples: candidate for a limit
            elif name in applied and not below and p['sampling_logs'] & deeper_sl:

                suggested_limited.append(name)

                row['suggest_depth_limit'] = True

            out.append(row)

        # Corrected lists: the applied provisions, plus the listed ones that have an observation log without data
        # (data perhaps not imported yet - remove those by hand or with apply); the depth limits of the kept
        # provisions that have no data below the top layer
        pending = sorted(n for n in set(listed) - applied if provisions.get(n, {}).get('n_observation_logs'))

        kept = applied | set(pending)

        corrected = [alias_D.get(n, n) for n in sorted(kept)]

        below_names = {n for n, _ in issues['limited_below_top']}

        corrected_limited = [alias_D.get(n, n) for n in sorted(set(limits) & kept - below_names)]

        left_out = {'listed, no observation log': sorted(set(listed) - kept),
                    'depth limit, data below the top layer': sorted(set(limits) & below_names),
                    'depth limit, provision left out': sorted(set(limits) - kept)}

        depth_values = sorted({v for v in limits.values() if v is not None})

        n_issues = sum(len(v) for v in issues.values()) + len(empty_logs)

        return {'campaign': c['name'], 'tag': c['tag'], 'n_listed': len(listed), 'n_applied': len(applied),
                'n_issues': n_issues, 'depth_limit': depth_values, 'issues': issues,
                'observation_logs_without_data': sorted(empty_logs),
                'suggested_depth_limited': [alias_D.get(n, n) for n in suggested_limited],
                'corrected_provision_array': ','.join(corrected),
                'corrected_depth_limited_provision_array': ','.join(corrected_limited),
                'kept_listed_with_empty_logs': pending, 'left_out': {k: v for k, v in left_out.items() if v},
                'provisions': out}

    # ---- Print and save ----

    def _Ccp_print(self, r):
        '''Print the check of one campaign.'''

        flag = '✅' if not r['n_issues'] else '⚠️ '

        print('    %s campaign %s: %d provisions listed, %d applied, %d issues' % (
            flag, r['campaign'], r['n_listed'], r['n_applied'], r['n_issues']))

        sub = '        '

        ok = [p['provision'] for p in r['provisions'] if p['status'] == 'listed and applied']

        print('%slisted and applied: %s' % (sub, ', '.join(ok) or 'none'))

        issues = r['issues']

        for key, label in (('listed_not_applied', 'listed, but no data'),
                           ('applied_not_listed', 'data, but not listed'),
                           ('limited_not_listed', 'depth limited, but not listed')):

            if issues[key]:
                print('%s⚠️  %s: %s' % (sub, label, ', '.join(issues[key])))

        if r['observation_logs_without_data']:
            print('%s⚠️  observation logs without data: %s' % (sub, ', '.join(r['observation_logs_without_data'])))

        if issues['limited_below_top']:
            print('%s⚠️  depth limited, but data below the top layer: %s' % (
                sub, ', '.join('%s (%d samples)' % x for x in issues['limited_below_top'])))

        if issues['top_beyond_limit']:
            print('%s⚠️  top samples deeper than depth_limit %s cm: %s' % (
                sub, '/'.join(str(v) for v in r['depth_limit']),
                ', '.join('%s (%d samples)' % x for x in issues['top_beyond_limit'])))

        if r['suggested_depth_limited']:
            print('%s💡 data only in the top layer (candidates for depth_limited_provision_array): %s' % (
                sub, ', '.join(r['suggested_depth_limited'])))

        if r['n_issues']:

            print('%spaste provision_id__provision_name_array: %s' % (sub, r['corrected_provision_array']))

            print('%spaste depth_limited_provision_array:      %s' % (sub, r['corrected_depth_limited_provision_array']))

            if r['kept_listed_with_empty_logs']:
                print('%s    kept although without data (observation log exists, data perhaps not imported yet): %s' % (
                    sub, ', '.join(r['kept_listed_with_empty_logs'])))

            for why, names in r['left_out'].items():
                print('%s    left out (%s): %s' % (sub, why, ', '.join(names)))

    def _Ccp_save(self, rec, report_D, results, rows):
        '''Save the report as json and xlsx under output_root_fp/housekeeping/{tag}/.'''

        output_root_fp = self._Param('output_root_fp', './data')

        if not os.path.isabs(output_root_fp):
            output_root_fp = Get_project_path(self.project_root_FP, output_root_fp)

        out_dir = os.path.join(output_root_fp, 'housekeeping', rec[2] or rec[1])

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):
            output_name = 'check_campaign_provision'

        os.makedirs(out_dir, exist_ok=True)

        def Flat(v):
            return ', '.join(('%s (%s)' % x) if isinstance(x, tuple) else str(x) for x in v) if isinstance(v, list) else v

        campaign_rows = []

        for r in results:

            row = {k: Flat(v) for k, v in r.items() if k not in ('issues', 'provisions')}

            row.update({k: Flat(v) for k, v in r['issues'].items()})

            campaign_rows.append(row)

        for fpn in (os.path.join(out_dir, '%s.json' % output_name), os.path.join(out_dir, '%s.xlsx' % output_name)):

            if os.path.exists(fpn) and not self.process_S.process.overwrite:

                print('    File exists, not overwritten: %s' % fpn)

                continue

            if fpn.endswith('.json'):

                Dump_json(fpn, report_D, indent=2)

            else:

                with pd.ExcelWriter(fpn) as writer:

                    pd.DataFrame(campaign_rows).to_excel(writer, sheet_name='campaigns', index=False)

                    pd.DataFrame(rows).to_excel(writer, sheet_name='provisions', index=False)

            print('    Saved: %s' % fpn)
