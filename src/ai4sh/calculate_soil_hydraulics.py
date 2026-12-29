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

        texture_provision = self._Find_one('observation_utility', 'provision',
                                           self._Param('texture_provision', 'ai4sh-agrolab'))

        if not texture_provision:
            return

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

        texture_D = self._Texture_by_sample(sample_ids, texture_provision[0])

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

            df, ptf_curves, ptf_D = self._Apply_euptf(df, sample_ids, texture_provision)

            curve_L.extend(ptf_curves)

        self._Print_swc_summary(df)

        self._Save_swc(output_root_fp, output_name, df, curve_L, infil_L, side_L, settings_D, mc_D, ptf_D,
                       sampling_log, texture_provision)

        stem = os.path.join(output_root_fp, output_name)

        if best_json:

            best_D = {'process': 'soil_water_capacity', 'sampling_log': sampling_log[1],
                      'best_observation_log': best_log, 'texture_provision': texture_provision[1],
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
                 'texture_provision': texture_provision[1], 'settings': settings_D, 'monte_carlo': mc_D,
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
                     'texture_provision': texture_provision[1], 'ptf': ptf_D, 'value': 'point prediction (pred)',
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

        for sample_id, _sub, _rep, ind_name, _alias, value, _unit in recs:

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

    def _Support_predictors(self, sample_ids, texture_provision):
        '''{sample_id: {OC|CACO3|PH_H2O|CEC: value}} from the support provision (default: the texture provision);
        values in another unit than euptfv2 expects are skipped with a warning.'''

        provision = texture_provision

        name = self._Param('ptf_support_provision')

        if name:

            provision = self._Find_one('observation_utility', 'provision', name)

            if not provision:
                return {}

        alias_D = {a: key for key, (aliases, _units) in SUPPORT_INDICATORS_D.items() for a in aliases}

        recs = self.pg_ai4sh_C._Retrieve_sample_texture(sample_ids, provision[0], list(alias_D), self.pg_session_C)

        values_D, warned = {}, set()

        for sample_id, _sub, _rep, ind_name, alias, value, unit in recs:

            key = alias_D.get(alias) or alias_D.get(ind_name)

            if key is None or value is None:
                continue

            if str(unit or '').lower() not in SUPPORT_INDICATORS_D[key][1]:

                if key not in warned:
                    print('    ⚠️  %s skipped: unit <%s>, euptfv2 expects %s' % (key, unit, SUPPORT_INDICATORS_D[key][1]))

                warned.add(key)

                continue

            values_D.setdefault(sample_id, {}).setdefault(key, []).append(float(value))

        return {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in values_D.items()}

    def _Apply_euptf(self, df, sample_ids, texture_provision):
        '''Add the euptfv2 predictions (pred + quantiles) to df; returns (df, PTF curve rows, sidecar dict).'''

        predictors = [p.upper() for p in (self._Parse_array('ptf_predictor_array') or DEFAULT_PREDICTORS)]

        unknown = [p for p in predictors if p not in euptf.SUPPORT_PREDICTORS]

        if unknown:
            print('    ⚠️  ptf_predictor_array: unknown %s (allowed %s)' % (unknown, euptf.SUPPORT_PREDICTORS))

        support_D = self._Support_predictors(sample_ids, texture_provision)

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
                     'texture_provision': texture_provision[1], 'best_settings': settings_D, 'monte_carlo': mc_D,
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
