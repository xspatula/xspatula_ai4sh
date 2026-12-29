'''
Calculate process soil_water_capacity (root calculate_data): soil water capacity from the raw Beerkan tests with
Monte Carlo uncertainty, compared to the euptfv2 pedotransfer functions.

Mixin of Process_calculate (src/ai4sh/calculate.py); the calculation is in src/ai4sh/soil_hydraulics.py (BEST Monte
Carlo, texture conversion) and src/ai4sh/euptf.py (euptfv2 through Rscript). Nothing is written to the database.

Outputs in output_root_fp (output_name default soil-water-capacity_{sampling log tag}):
- {name}.parquet / .xlsx        one row per Beerkan test: BEST central value + Monte Carlo quantiles, euptfv2
                                prediction + quantiles, PTF predictors, stored BEST values (cross-check), flags
- {name}_curves.parquet         retention curves, long format: label, source (best | euptfv2), h_m, theta,
                                theta_pXX (BEST: Monte Carlo quantiles over the successful runs)
- {name}_infiltration.parquet   cumulative infiltration per test: label, t_s, I_mm
- {name}.json                   settings, Monte Carlo sigmas, R and euptf2 versions, PTFs used, diagnostics

Created on 17 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import json
import math
import os
import re

# Third-party imports
import numpy as np
import pandas as pd

# Application package imports
from src.lib.pilot import Get_project_path

from src.ai4sh import best_infiltration as best

from src.ai4sh import soil_hydraulics as sh

from src.ai4sh import euptf

from src.ai4sh.harmonise import Harmoniser, MissingTranslation, Values_by_priority

# Short column names of the BEST results
BEST_SHORT_D = {'saturated water content': 'theta_s', 'saturated hydraulic conductivity': 'ks',
                'hg water pressure head scale parameter': 'hg', 'n shape parameter of retention curve': 'n',
                'field capacity': 'fc', 'wilting point': 'wp', 'plant available water': 'paw'}

# euptfv2 targets stored in the database (insert files), indicator -> ptf_ column short name. The van Genuchten
# parameters (ptf_vg_*) are not stored: only meaningful as a complete set, and a different curve form than BEST
PTF_IMPORT_D = {'saturated water content': 'ths', 'field capacity': 'fc', 'wilting point': 'wp',
                'plant available water': 'awc', 'saturated hydraulic conductivity': 'ks'}

# Support predictors of euptfv2 (besides USSAND, USSILT, USCLAY, DEPTH_M): indicator names/aliases in the database
# and the unit euptfv2 expects (unit names of observation_utility.unit). BD comes from the Beerkan test.
SUPPORT_INDICATORS_D = {'OC': (['c-org', 'organic carbon'], ('weight percent', '%')),
                        'CACO3': (['caco3-tot', 'caco3', 'calcium carbonate'], ('weight percent', '%')),
                        'PH_H2O': (['ph-h2o'], ('ph', 'unitless', '')),
                        'CEC': (['cec'], ('cmol*kg^-1', 'meq*100g^-1'))}

DEFAULT_PREDICTORS = ['OC', 'BD', 'PH_H2O', 'CEC', 'CACO3']

# Texture classes read from the texture provisions (as calculate.TEXTURE_CLASSES; not imported: calculate imports this module)
TEXTURE_CLASSES = [c for c, _ in best.PSD_CLASS_LIMITS] + ['silt', 'sand']


class Soil_water_capacity_mixin:
    '''soil_water_capacity process; needs the helpers of Process_select and Process_calculate.'''

    def _Soil_water_capacity(self):

        sampling_log = self._Find_one('observation', 'sampling_log', self._Param('sampling_log'))

        if not sampling_log:
            return

        raw_log_id = None

        if self._Param('beerkan_observation_log'):

            raw_log = self._Find_one('observation', 'observation_log', self._Param('beerkan_observation_log'))

            if not raw_log:
                return

            raw_log_id = raw_log[0]

        texture_provision_L = self._Swc_provisions('texture_provision_array', 'texture_provision', 'ai4sh-agrolab')

        if not texture_provision_L:
            return

        support_provision_L = self._Swc_provisions('ptf_support_provision_array', 'ptf_support_provision', '')

        if support_provision_L is None:
            return

        support_provision_L = support_provision_L or texture_provision_L

        harmoniser = Harmoniser(self._Param('harmonise', 'none'), self._Param('harmonise_species', 'soil'),
                                self.pg_ai4sh_C, self.pg_session_C, self.verbose)

        if not harmoniser.ok:
            return

        combine = (self._Param('texture_combine', 'first') or 'first').lower()

        if combine not in ('first', 'mean'):

            print('    ❌ ERROR: texture_combine must be first or mean, not %s' % combine)

            return

        # The texture source(s) as one name for the output files and the provenance (e.g. ai4sh-agrolab+ai4sh-ibec)
        texture_provision = (None, '+'.join(p[1] for p in texture_provision_L), None)

        settings_D = self._Best_settings()

        if settings_D is None:
            return

        mc_D = self._Mc_settings()

        output_root_fp, output_name = self._Swc_output(sampling_log)

        main_fpn = os.path.join(output_root_fp, '%s.parquet' % output_name)

        if os.path.exists(main_fpn) and not self.process_S.process.overwrite:

            print('    File exists, not overwritten (set overwrite true): %s' % main_fpn)

            return

        samples = [s.lower() for s in self._Parse_array('sample_array')]

        tests = self.pg_ai4sh_C._Retrieve_beerkan_tests(sampling_log[0], self.pg_session_C, samples, raw_log_id)

        if not tests:

            print('    ⚠️  No Beerkan tests found in %s' % sampling_log[1])

            return

        sample_ids = {t[1] for t in tests}

        texture_D, texture_source_D = self._Texture_by_priority(sample_ids, texture_provision_L, combine, harmoniser)

        if texture_D is None:
            return

        stored_D = self._Stored_best(sample_ids)

        rows, curve_L, infil_L, side_L = [], [], [], []

        labels = self._Test_labels(tests)

        for i, (test, label) in enumerate(zip(tests, labels)):

            # Own random stream per test (seed + test index): reproducible, uncorrelated between tests
            mc_test_D = dict(mc_D, seed=int(mc_D['seed']) + i)

            row_D, side_D, curves, infil = self._Swc_one_test(test, label, texture_D, settings_D, mc_test_D, stored_D)

            rows.append(row_D)

            side_L.append(side_D)

            curve_L.extend(curves)

            infil_L.extend(infil)

        df = pd.DataFrame(rows)

        # The provision(s) whose texture each test used
        df['texture_provision'] = df['sample_id'].map(texture_source_D) if 'sample_id' in df.columns else None

        # Optional BEST model-consistency outputs, as calculate_best_infiltration writes them: the settings, inputs,
        # diagnostics and values of every test (json) and I(t) with the steady line and the two-term fit (png)
        best_side_L, best_plot_L, best_row_L = [], [], []

        best_json, best_plot = self._Swc_flag('best_json'), self._Swc_flag('best_plot')

        import_files = self._Swc_flag('import_files')

        best_log = '%s@%s' % (sampling_log[1], self._Param('best_provision', 'best-steady xspatula'))

        if best_json or best_plot or import_files:

            for test in tests:

                row_D, side_D, plot_D = self._Best_one_test(test, texture_D, settings_D, best_log)

                best_side_L.append(side_D)

                if row_D:
                    best_row_L.append(row_D)

                if plot_D:
                    best_plot_L.append(plot_D)

        ptf_D = {'applied': False}

        if self._Param('ptf', 'euptfv2').lower() == 'euptfv2':

            df, ptf_curves, ptf_D = self._Apply_euptf(df, sample_ids, support_provision_L, harmoniser)

            if df is None:
                return

            curve_L.extend(ptf_curves)

        self.swc_sources_D = {
            'texture_provision_array': [p[1] for p in texture_provision_L], 'texture_combine': combine,
            'ptf_support_provision_array': [p[1] for p in support_provision_L],
            'texture_provision_per_sample': {str(k): v for k, v in sorted(texture_source_D.items())},
            'harmonise': harmoniser.raw, 'harmonise_species': harmoniser.species,
            'harmonisation': harmoniser.report_D}

        self._Print_swc_summary(df)

        self._Save_swc(output_root_fp, output_name, df, curve_L, infil_L, side_L, settings_D, mc_D, ptf_D,
                       sampling_log, texture_provision)

        stem = os.path.join(output_root_fp, output_name)

        if best_json:

            best_D = {'process': 'soil_water_capacity', 'sampling_log': sampling_log[1],
                      'best_observation_log': best_log, 'texture_provision': texture_provision[1], **self.swc_sources_D,
                      'settings': settings_D, 'tests': best_side_L}

            with open('%s_best.json' % stem, 'w') as f:
                json.dump(best_D, f, indent=2, default=_Json_default)

            print('    Saved: %s_best.json' % stem)

        if best_plot and best_plot_L:
            self._Plot_best(best_plot_L, settings_D, '%s_best.png' % stem)

        if import_files:
            self._Swc_import_files(stem, sampling_log, texture_provision, best_log, best_row_L, df, settings_D, mc_D,
                                   ptf_D)

    # ------------------------------------------------------------------
    # Settings and inputs
    # ------------------------------------------------------------------

    def _Mc_settings(self):
        '''MC_D of soil_hydraulics overridden by the process parameters mc_runs, mc_seed, mc_sigma_*.'''

        mc_D = dict(sh.MC_D)

        for key in ('runs', 'seed'):

            value = self._Param('mc_%s' % key, mc_D[key])

            if value not in ('', None):
                mc_D[key] = int(value)

        for key in ('sigma_theta_0', 'sigma_theta_final', 'sigma_bulk_density', 'sigma_texture', 'sigma_pour_s'):

            value = self._Param('mc_%s' % key, mc_D[key])

            if value not in ('', None):
                mc_D[key] = float(value)

        mc_D['quantiles'] = list(mc_D['quantiles'])

        return mc_D

    def _Swc_import_files(self, stem, sampling_log, texture_provision, best_log, best_row_L, df, settings_D, mc_D,
                          ptf_D):
        '''Import-ready files for storing the results (insert_tabular_data, after the user has iterated):
        {stem}_best_observation.xlsx      BEST central values (as calculate_best_infiltration) with the Monte Carlo
                                          standard deviation as value±sd, sd = (p95 - p05) / 3.29
        {stem}_euptfv2_observation.xlsx   euptfv2 point predictions of THS, FC, WP, AWC, KS with sd from the quantiles
        {stem}_observation_log.xlsx       the two observation logs, with their provenance (observation_log_algorithm)
        '''
        z = 2 * 1.6448536269514722     # p95 - p05 of a normal distribution in standard deviations

        def With_sd(value, p05, p95, log10=False):
            '''value±sd; log10 (Ks, strongly skewed): sd of log10(value), (log10 p95 - log10 p05) / 3.29.'''

            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                return None

            if p05 is None or p95 is None or not (math.isfinite(p05) and math.isfinite(p95)):
                return value

            if log10:

                if p05 <= 0 or p95 <= 0:
                    return value

                return '%s±%.6g' % (value, (math.log10(p95) - math.log10(p05)) / z)

            return '%s±%.6g' % (value, (p95 - p05) / z)

        key_D = {(r['sample'], r['subsample'], r['replicate']): r for r in df.to_dict('records')}

        rows = []

        for row_D in best_row_L:

            r = key_D.get((row_D['sample_id__sample_name'], row_D['subsample'], row_D['replicate']), {})

            row_D = dict(row_D)

            for indicator, short in BEST_SHORT_D.items():

                col = '@%s' % indicator

                if col in row_D:
                    row_D[col] = With_sd(row_D[col], r.get('best_%s_p05' % short), r.get('best_%s_p95' % short),
                                         log10=short == 'ks')

            rows.append(row_D)

        log_rows = []

        best_provision = best_log.split('@', 1)[1]

        if rows:

            pd.DataFrame(rows).to_excel('%s_best_observation.xlsx' % stem, index=False)

            log_rows.append(self._Calculated_log_row(
                sampling_log, best_provision, 'BEST %s calculated in xspatula with Monte Carlo standard deviations '
                '(soil_water_capacity)' % settings_D['variant'],
                {'process': 'soil_water_capacity', 'sampling_log': sampling_log[1],
                 'texture_provision': texture_provision[1], **self.swc_sources_D, 'settings': settings_D, 'monte_carlo': mc_D,
                 'standard_deviation': '(p95 - p05) / 3.29 of the Monte Carlo runs; saturated hydraulic conductivity: '
                                       'sd of log10(Ks), (log10 p95 - log10 p05) / 3.29'}))

        ptf_provision = self._Param('ptf_provision', 'euptfv2 xspatula')

        ptf_log = '%s@%s' % (sampling_log[1], ptf_provision)

        observed_D = {(r['sample_id__sample_name'], r['subsample'], r['replicate']): r.get('observed_at')
                      for r in best_row_L}

        ptf_rows = []

        if ptf_D.get('applied'):

            for r in df.to_dict('records'):

                row_D = {'observation_log_id__observation_log_name': ptf_log, 'sample_id__sample_name': r['sample'],
                         'subsample': r['subsample'], 'replicate': r['replicate']}

                observed = observed_D.get((r['sample'], r['subsample'], r['replicate']))

                if observed:
                    row_D['observed_at'] = observed

                for indicator, short in PTF_IMPORT_D.items():

                    value = r.get('ptf_%s' % short)

                    if value is not None and isinstance(value, float) and math.isfinite(value):
                        row_D['@%s' % indicator] = With_sd(round(float(value), 6), r.get('ptf_%s_p05' % short),
                                                           r.get('ptf_%s_p95' % short), log10=short == 'ks')

                if any(k.startswith('@') for k in row_D):
                    ptf_rows.append(row_D)

            if ptf_rows:

                pd.DataFrame(ptf_rows).to_excel('%s_euptfv2_observation.xlsx' % stem, index=False)

                log_rows.append(self._Calculated_log_row(
                    sampling_log, ptf_provision, 'euptfv2 pedotransfer functions run by xspatula (soil_water_capacity)',
                    {'process': 'soil_water_capacity', 'sampling_log': sampling_log[1],
                     'texture_provision': texture_provision[1], **self.swc_sources_D, 'ptf': ptf_D, 'value': 'point prediction (pred)',
                     'standard_deviation': '(p95 - p05) / 3.29 of the euptfv2 quantile prediction; saturated hydraulic '
                                           'conductivity: sd of log10(Ks), (log10 p95 - log10 p05) / 3.29'}))

        if log_rows:

            pd.DataFrame(log_rows).to_excel('%s_observation_log.xlsx' % stem, index=False)

            print('    Saved import files: %s_observation_log.xlsx, %s%s' % (
                stem, '_best_observation.xlsx (%d tests)' % len(rows) if rows else '',
                ', _euptfv2_observation.xlsx (%d tests)' % len(ptf_rows) if ptf_rows else ''))

    def _Swc_flag(self, parameter):
        '''A boolean parameter that defaults to true when it is not given (older registrations / job files).'''

        value = getattr(self.process_S.process.parameters, parameter, True)

        if value is None or (isinstance(value, str) and not value.strip()):
            return True

        if isinstance(value, str):
            return value.strip().lower() in ('true', '1', 'yes')

        return bool(value)

    def _Swc_output(self, sampling_log):
        '''(output_root_fp, output_name), defaults ./project_soil_hydraulics/data and soil-water-capacity_{tag}.'''

        output_root_fp = self._Param('output_root_fp', './project_soil_hydraulics/data')

        if not os.path.isabs(output_root_fp):
            output_root_fp = Get_project_path(self.project_root_FP, output_root_fp)

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):
            output_name = re.sub(r'[^a-z0-9._-]+', '-', ('soil-water-capacity_%s' % sampling_log[2]).lower())

        return output_root_fp, output_name

    def _Test_labels(self, tests):
        '''Plot label per test: the sample name, with subsample/replicate when a sample has more than one test.'''

        names = [t[2] for t in tests]

        return [t[2] if names.count(t[2]) == 1 else '%s_%s_%s' % (t[2], t[3], t[4]) for t in tests]

    def _Stored_best(self, sample_ids):
        '''{sample_id: {indicator: value}} of the BEST provision in the database (best_provision; '' skips), for the
        cross-check of the central values.'''

        name = self._Param('best_provision', 'best-steady xspatula')

        if not name:
            return {}

        provision = self._Find_one('observation_utility', 'provision', name)

        if not provision:

            print('    ⚠️  best_provision <%s> not found: no cross-check against stored BEST values' % name)

            return {}

        recs = self.pg_ai4sh_C._Retrieve_sample_texture(sample_ids, provision[0], list(BEST_SHORT_D),
                                                        self.pg_session_C)

        out_D = {}

        for sample_id, _sub, _rep, ind_name, _alias, value, _unit, _method in recs:

            if value is not None:
                out_D.setdefault(sample_id, {}).setdefault(ind_name, []).append(float(value))

        return {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in out_D.items()}

    # ------------------------------------------------------------------
    # One test: BEST central value + Monte Carlo
    # ------------------------------------------------------------------

    def _Swc_one_test(self, test, label, texture_D, settings_D, mc_D, stored_D):
        '''Returns (row dict, sidecar dict, curve rows, infiltration rows).'''

        test_D, fractions_D, settings_run_D, side_D = self._Parse_beerkan_test(test, texture_D, settings_D)

        sample_id = side_D.pop('sample_id')

        side_D.pop('observed_at')

        side_D['label'] = label

        row_D = {'label': label, 'sample': side_D['sample'], 'sample_id': sample_id,
                 'subsample': side_D['subsample'], 'replicate': side_D['replicate']}

        if fractions_D:
            row_D.update(sh.Usda_texture(fractions_D) or {})

        # No texture: no BEST curve or Monte Carlo here (the import file still gets the texture-independent values
        # through _Best_one_test)
        if test_D is None or fractions_D is None:

            side_D['status'] = 'failed'

            row_D.update(status='failed', flags='; '.join(side_D['flags']))

            return row_D, side_D, [], []

        row_D['bulk_density'] = test_D['bulk_density']

        curves, infil = [], []

        t, infiltration, _ = best.Cumulative_infiltration(test_D['pour_seconds'], test_D['water_volume_ml'],
                                                          test_D['ring_diameter_cm'])

        infil = [{'label': label, 't_s': float(tt), 'I_mm': float(ii)} for tt, ii in zip(t, infiltration)]

        try:
            values_D, diag_D = best.Run_best(test_D, fractions_D, settings_run_D)

        except (ValueError, RuntimeError, ZeroDivisionError) as e:

            side_D['flags'].append('BEST failed: %s' % e)

            row_D.update(status='failed', flags='; '.join(side_D['flags']))

            return row_D, side_D, [], infil

        side_D['flags'].extend(diag_D.pop('flags'))

        central_D = sh.Best_values(values_D, settings_run_D)

        uncertain = bool(diag_D.get('uncertain'))

        status = 'ok' if central_D['saturated hydraulic conductivity'] is not None else 'partial'

        if status == 'ok' and uncertain:
            status = 'uncertain'

        row_D.update(status=status, uncertain=uncertain, n_pours=diag_D.get('n_pours'),
                     two_term_a_mm_s05=diag_D.get('two_term_a_mm_s05'), two_term_b_mm_s=diag_D.get('two_term_b_mm_s'),
                     m=values_D.get('m shape parameter of retention curve'))

        for key, short in BEST_SHORT_D.items():
            row_D['best_%s' % short] = central_D.get(key)

        # Cross-check against the stored BEST values (same settings should give the same numbers)
        stored = stored_D.get(sample_id, {})

        for key, short in BEST_SHORT_D.items():

            if key in stored:
                row_D['db_%s' % short] = stored[key]

        if status == 'partial':

            row_D['flags'] = '; '.join(side_D['flags'])

            return row_D, side_D, [], infil

        mc_R = sh.Monte_carlo_best(test_D, fractions_D, settings_run_D, mc_D)

        row_D['mc_n_ok'] = mc_R['n_ok']

        side_D['monte_carlo'] = {'runs': mc_R['runs'], 'n_ok': mc_R['n_ok'], 'seed': mc_D['seed'], 'sigma': mc_R['sigma']}

        if mc_R['n_ok'] < 0.8 * mc_R['runs']:
            side_D['flags'].append('Monte Carlo: only %d of %d runs gave a BEST fit' % (mc_R['n_ok'], mc_R['runs']))

        for key, q_D in mc_R['quantiles'].items():

            for q_label, value in q_D.items():
                row_D['best_%s_%s' % (BEST_SHORT_D[key], q_label)] = value

        theta = sh.Theta_curve(sh.H_GRID_M, central_D['saturated water content'],
                               central_D['hg water pressure head scale parameter'],
                               central_D['n shape parameter of retention curve'], row_D['m'])

        for i, h in enumerate(sh.H_GRID_M):

            c_D = {'label': label, 'source': 'best', 'h_m': float(h), 'theta': float(theta[i])}

            for q_label, arr in mc_R['curve'].items():
                c_D['theta_%s' % q_label] = float(arr[i])

            curves.append(c_D)

        row_D['flags'] = '; '.join(side_D['flags'])

        side_D['values'] = {k: v for k, v in row_D.items() if k.startswith('best_')}

        return row_D, side_D, curves, infil

    # ------------------------------------------------------------------
    # euptfv2
    # ------------------------------------------------------------------

    def _Swc_provisions(self, array_param, single_param, default):
        '''The provisions of a priority list parameter (highest priority first), or of the single (older) parameter
        when the list is empty. Returns [(id, name, tag)], [] if neither is set, or None if one is not found.'''

        names = self._Parse_array(array_param)

        if not names:

            single = self._Param(single_param, default)

            names = [single] if single else []

        provision_L = []

        for name in names:

            provision = self._Find_one('observation_utility', 'provision', name)

            if not provision:
                return None

            provision_L.append(provision)

        return provision_L

    def _Harmonised_recs(self, sample_ids, provision_L, indicators, key_fn, harmoniser):
        '''[(sample_id, provision_name, key, value, unit, source_D)] of the indicators from every provision of
        provision_L, each value translated to its harmonise target (src/ai4sh/harmonise.py); source_D is reported
        (harmoniser.Report) by the caller for the values it uses. key_fn(name, alias) gives the key of an indicator or
        None to skip it. Returns None if the user stops at a missing translation.'''

        out_L, skipped = [], set()

        for provision in provision_L:

            recs = self.pg_ai4sh_C._Retrieve_sample_texture(sample_ids, provision[0], indicators, self.pg_session_C)

            for sample_id, _sub, _rep, ind_name, alias, value, unit, method in recs:

                key = key_fn(ind_name, alias)

                if key is None or value is None or (provision[1], key) in skipped:
                    continue

                dst_method, dst_unit = harmoniser.Target(key, aliases=(alias, ind_name))

                try:
                    value, source_D = harmoniser.Translate(float(value), key, unit, method, dst_unit, dst_method,
                                                           provision[1], report=False)

                except MissingTranslation as e:

                    print('    ⚠️  %s' % e)

                    confirm = input("⚠️ Continue without %s from %s (%s translation missing)? (y); stop(n): "
                                    % (key, provision[1], e.kind))

                    if confirm.lower() != 'y':
                        return None

                    skipped.add((provision[1], key))

                    continue

                out_L.append((sample_id, provision[1], key, value, dst_unit or unit, source_D))

        return out_L

    def _Texture_by_priority(self, sample_ids, provision_L, combine, harmoniser):
        '''({sample_id: {class: percent}}, {sample_id: provision name(s)}) of the texture provisions, harmonised.

        combine first: per sample the first provision (in the list order) with a complete texture (clay, silt and sand,
        directly or as fine + coarse); mean: the mean of all provisions with a complete texture (in their common
        classes, else as clay/silt/sand). Returns (None, None) if the user stops at a missing translation.
        '''
        recs = self._Harmonised_recs(sample_ids, provision_L, TEXTURE_CLASSES,
                                     lambda name, alias: alias if alias in TEXTURE_CLASSES else name, harmoniser)

        if recs is None:
            return None, None

        def Complete(v_D):

            def Has(direct, fine, coarse):
                return direct in v_D or (fine in v_D and coarse in v_D)

            return 'clay' in v_D and Has('silt', 'fine silt', 'coarse silt') and Has('sand', 'fine sand', 'coarse sand')

        names = [p[1] for p in provision_L]

        quads = [(r[0], r[1], r[2], r[3]) for r in recs]

        def Report_used(source_D):
            # Report the translations of the values that went into the texture of each sample
            for r in recs:
                if r[1] in source_D.get(r[0], '').split('+'):
                    harmoniser.Report(r[2], r[5])

        if combine == 'first':

            texture_D, source_D = Values_by_priority(quads, names, Complete)

            Report_used(source_D)

            return texture_D, source_D

        texture_D, source_D = {}, {}

        for sample_id in {q[0] for q in quads}:

            sample_quads = [q for q in quads if q[0] == sample_id]

            complete_L = []

            for name in names:

                v_D, _ = Values_by_priority([q for q in sample_quads if q[1] == name], [name], Complete)

                if v_D:
                    complete_L.append((name, v_D[sample_id]))

            if not complete_L:
                continue

            if len({frozenset(v) for _, v in complete_L}) > 1:

                def Three(v_D):
                    return {'clay': v_D['clay'],
                            'silt': v_D.get('silt', (v_D.get('fine silt') or 0) + (v_D.get('coarse silt') or 0)),
                            'sand': v_D.get('sand', (v_D.get('fine sand') or 0) + (v_D.get('coarse sand') or 0))}

                complete_L = [(n, Three(v)) for n, v in complete_L]

            keys = complete_L[0][1].keys()

            texture_D[sample_id] = {k: float(np.mean([v[k] for _, v in complete_L])) for k in keys}

            source_D[sample_id] = '+'.join(n for n, _ in complete_L)

        Report_used(source_D)

        return texture_D, source_D

    def _Support_predictors(self, sample_ids, provision_L, harmoniser):
        '''{sample_id: {OC|CACO3|PH_H2O|CEC: value}}: per sample and predictor the first provision of provision_L that
        has it, harmonised; values in another unit than euptfv2 expects are skipped with a warning. None if the user
        stops at a missing translation.'''

        alias_D = {a: key for key, (aliases, _units) in SUPPORT_INDICATORS_D.items() for a in aliases}

        recs = self._Harmonised_recs(sample_ids, provision_L, list(alias_D),
                                     lambda name, alias: alias_D.get(alias) or alias_D.get(name), harmoniser)

        if recs is None:
            return None

        quads, warned = [], set()

        for sample_id, provision, key, value, unit, _source in recs:

            if str(unit or '').lower() not in SUPPORT_INDICATORS_D[key][1]:

                if key not in warned:
                    print('    ⚠️  %s skipped: unit <%s>, euptfv2 expects %s' % (key, unit, SUPPORT_INDICATORS_D[key][1]))

                warned.add(key)

                continue

            quads.append((sample_id, provision, key, value))

        # Priority per predictor: a sample may get OC from one provision and CEC from another
        support_D = {}

        for key in SUPPORT_INDICATORS_D:

            values_D, used_D = Values_by_priority([q for q in quads if q[2] == key], [p[1] for p in provision_L])

            for sample_id, v_D in values_D.items():
                support_D.setdefault(sample_id, {})[key] = v_D[key]

            for r in recs:
                if r[2] == key and used_D.get(r[0]) == r[1] and str(r[4] or '').lower() in SUPPORT_INDICATORS_D[key][1]:
                    harmoniser.Report(key, r[5])

        return support_D

    def _Apply_euptf(self, df, sample_ids, support_provision_L, harmoniser):
        '''Add the euptfv2 predictions (pred + quantiles) to df; returns (df, PTF curve rows, sidecar dict), df None if
        the user stops at a missing translation.'''

        predictors = [p.upper() for p in (self._Parse_array('ptf_predictor_array') or DEFAULT_PREDICTORS)]

        unknown = [p for p in predictors if p not in euptf.SUPPORT_PREDICTORS]

        if unknown:
            print('    ⚠️  ptf_predictor_array: unknown %s (allowed %s)' % (unknown, euptf.SUPPORT_PREDICTORS))

        support_D = self._Support_predictors(sample_ids, support_provision_L, harmoniser)

        if support_D is None:
            return None, [], {'applied': False}

        depth_cm = self._Param('ptf_depth_cm', 0)

        depth_cm = float(depth_cm) if depth_cm not in ('', None) else 0.0

        profile_D = {} if depth_cm > 0 else {
            r[0]: r[1:] for r in self.pg_ai4sh_C._Retrieve_sample_profile(sample_ids, self.pg_session_C)}

        pred_rows = []

        for i, r in df.iterrows():

            if pd.isna(r.get('USSAND')):
                continue

            if depth_cm > 0:
                depth = depth_cm

            else:
                p_min, p_max = profile_D.get(r['sample_id'], (None, None))

                if p_min is None or p_max is None:

                    print('    ⚠️  %s: no sample profile; set ptf_depth_cm for a fixed depth' % r['label'])

                    continue

                depth = (float(p_min) + float(p_max)) / 2.0

            p_D = {'OBS_ID': int(i), 'USSAND': r['USSAND'], 'USSILT': r['USSILT'], 'USCLAY': r['USCLAY'],
                   'DEPTH_M': depth}

            s_D = support_D.get(r['sample_id'], {})

            for key in predictors:

                if key == 'BD' and not pd.isna(r.get('bulk_density')):
                    p_D['BD'] = r['bulk_density']

                elif key in s_D:
                    p_D[key] = s_D[key]

            pred_rows.append(p_D)

        if not pred_rows:

            print('    ⚠️  euptfv2: no test with texture and depth')

            return df, [], {'applied': False}

        pred_df = pd.DataFrame(pred_rows)

        quantiles = list(sh.MC_D['quantiles'])

        try:
            long_df, info_D = euptf.Predict_euptf(pred_df, quantiles=quantiles, r_library=self._Param('r_library'),
                                                  verbose=self.verbose)

        except (RuntimeError, FileNotFoundError) as e:

            print('    ❌ ERROR euptfv2: %s' % e)

            return df, [], {'applied': False, 'error': str(e)}

        df = df.copy()

        for col in pred_df.columns:

            if col not in ('OBS_ID', 'USSAND', 'USSILT', 'USCLAY'):
                df.loc[pred_df['OBS_ID'], 'ptf_in_%s' % col] = pred_df[col].values

        wide = euptf.Wide_predictions(long_df)

        for col in wide.columns:
            df.loc[wide.index, col] = wide[col]

        # PTF retention curves from the predicted VG parameters (median prediction)
        curves = []

        h_cm = sh.H_GRID_M * 100.0

        for i in wide.index:

            vg = [wide.at[i, c] if c in wide.columns else np.nan for c in
                  ('ptf_vg_thr', 'ptf_vg_ths', 'ptf_vg_alp', 'ptf_vg_n')]

            if any(pd.isna(v) for v in vg):
                continue

            theta = sh.Theta_vg(h_cm, *vg)

            label = df.at[i, 'label']

            curves.extend({'label': label, 'source': 'euptfv2', 'h_m': float(h), 'theta': float(th)}
                          for h, th in zip(sh.H_GRID_M, theta))

        info_D.update(applied=True, predictors_requested=predictors, depth_cm=depth_cm or 'profile mean')

        return df, curves, info_D

    # ------------------------------------------------------------------
    # Print and save
    # ------------------------------------------------------------------

    def _Print_swc_summary(self, df):

        cols = [c for c in ('label', 'status', 'best_ks', 'best_fc', 'best_fc_p05', 'best_fc_p95', 'best_wp',
                            'best_paw', 'best_paw_p05', 'best_paw_p95', 'ptf_ks', 'ptf_fc', 'ptf_wp', 'ptf_awc',
                            'mc_n_ok') if c in df.columns]

        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250):
            print(df[cols].round(3).to_string(index=False))

        # Cross-check central value vs stored BEST
        dev = []

        for short in BEST_SHORT_D.values():

            if 'db_%s' % short in df.columns and 'best_%s' % short in df.columns:

                rel = (df['best_%s' % short] / df['db_%s' % short] - 1.0).abs()

                if rel.notna().any():
                    dev.append('%s %.3g %%' % (short, 100.0 * rel.max()))

        if dev:
            print('    Max deviation from stored BEST values: %s' % ', '.join(dev))

    def _Save_swc(self, output_root_fp, output_name, df, curve_L, infil_L, side_L, settings_D, mc_D, ptf_D,
                  sampling_log, texture_provision):

        os.makedirs(output_root_fp, exist_ok=True)

        stem = os.path.join(output_root_fp, output_name)

        df.to_parquet('%s.parquet' % stem, index=False)

        df.to_excel('%s.xlsx' % stem, index=False)

        pd.DataFrame(curve_L).to_parquet('%s_curves.parquet' % stem, index=False)

        pd.DataFrame(infil_L).to_parquet('%s_infiltration.parquet' % stem, index=False)

        sidecar_D = {'process': 'soil_water_capacity', 'sampling_log': sampling_log[1],
                     'texture_provision': texture_provision[1], **self.swc_sources_D, 'best_settings': settings_D, 'monte_carlo': mc_D,
                     'field_capacity_head_cm': settings_D['field_capacity_head_cm'],
                     'wilting_point_head_cm': settings_D['wilting_point_head_cm'], 'ptf': ptf_D, 'tests': side_L}

        with open('%s.json' % stem, 'w') as f:
            json.dump(sidecar_D, f, indent=2, default=_Json_default)

        print('    Saved: %s.parquet/.xlsx, _curves.parquet, _infiltration.parquet, .json (%d tests)' % (stem, len(df)))


def _Json_default(value):

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return None if not math.isfinite(value) else float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    return str(value)
