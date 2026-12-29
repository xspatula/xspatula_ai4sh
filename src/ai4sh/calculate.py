'''
Calculate processes: derive new observations from observations already in the database.

Root process calculate_data. A calculation reads from the database and writes import-format files (Excel) plus a
JSON sidecar with settings and diagnostics; the results are inserted with an ordinary insert_tabular_data process, so
nothing is written to the database here.

calculate_best_infiltration: BEST (Beerkan Estimation of Soil Transfer parameters) from the raw Beerkan tests
(observation.infiltration_beerkan) and the texture of the same samples; see src/ai4sh/best_infiltration.py.

soil_water_capacity: retention curves, field capacity, wilting point and plant available water from the raw Beerkan
tests with Monte Carlo uncertainty, compared to euptfv2; files only, see src/ai4sh/calculate_soil_hydraulics.py.

Created on 16 Dec 2026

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

from src.ai4sh.select import Process_select

from src.ai4sh import best_infiltration as best

from src.ai4sh.calculate_soil_hydraulics import Soil_water_capacity_mixin

from src.ai4sh.harmonise import Harmoniser

# Unit factors to the units best_infiltration expects (cm, ml, g*cm^-3)
RING_TO_CM_D = {'cm': 1.0, 'mm': 0.1, 'm': 100.0}

VOLUME_TO_ML_D = {'ml': 1.0, 'cm^3': 1.0, 'cm3': 1.0, 'l': 1000.0}

BULK_DENSITY_UNITS = ('g*cm^-3', 'g*ml^-1', 'kg*dm^-3', 'mg*m^-3', 't*m^-3')

# Texture classes read from the database (indicator alias = key in best_infiltration)
TEXTURE_CLASSES = [c for c, _ in best.PSD_CLASS_LIMITS] + ['silt', 'sand']

# Order of the result columns (indicator names)
RESULT_INDICATORS = ['porosity', 'saturated water content', 'final infiltration rate', 'sorptivity',
                     'saturated hydraulic conductivity', 'hg water pressure head scale parameter',
                     'n shape parameter of retention curve', 'm shape parameter of retention curve', 'field capacity',
                     'wilting point', 'plant available water', 'infiltration suction', 'infiltration depth 100s',
                     'infiltration depth 1000s']


class Process_calculate(Soil_water_capacity_mixin, Process_select):
    '''Calculate observations from database content; reuses the parameter and lookup helpers of Process_select.'''

    def _Sub_process(self, json_file_key):

        process = self.process_S.process.process

        if process == 'calculate_best_infiltration':

            self._Calculate_best_infiltration()

        elif process == 'soil_water_capacity':

            self._Soil_water_capacity()

        else:
            raise ValueError('Unknown calculate process: %s' % process)

    # ------------------------------------------------------------------
    # BEST
    # ------------------------------------------------------------------

    def _Calculate_best_infiltration(self):
        '''BEST soil hydraulic properties for the Beerkan tests of one sampling log.

        Writes {output_name}.xlsx (observations, import format for manage_observation),
        {output_name}_observation_log.xlsx (for manage_observation_log) and {output_name}.json (settings, inputs and
        diagnostics of every test) to output_root_fp; optionally {output_name}.png with I(t) per test.
        Tests that fail (no steady state, Ks <= 0, missing texture ...) are listed in the sidecar and printed, and
        only the indicators that do not need the fit (porosity, theta_s, n, m, infiltration depths) are written.
        '''
        sampling_log = self._Find_one('observation', 'sampling_log', self._Param('sampling_log'))

        if not sampling_log:
            return

        raw_log_id = None

        raw_log_value = self._Param('beerkan_observation_log')

        if raw_log_value:

            raw_log = self._Find_one('observation', 'observation_log', raw_log_value)

            if not raw_log:
                return

            raw_log_id = raw_log[0]

        # Texture provisions in priority order + harmonisation, as soil_water_capacity (Soil_water_capacity_mixin)
        texture_provision_L = self._Swc_provisions('texture_provision_array', 'texture_provision', 'ai4sh-agrolab')

        if not texture_provision_L:
            return

        harmoniser = Harmoniser(self._Param('harmonise', 'none'), self._Param('harmonise_species', 'soil'),
                                self.pg_ai4sh_C, self.pg_session_C, self.verbose)

        if not harmoniser.ok:
            return

        combine = (self._Param('texture_combine', 'first') or 'first').lower()

        if combine not in ('first', 'mean'):

            print('    ❌ ERROR: texture_combine must be first or mean, not %s' % combine)

            return

        texture_provision = (None, '+'.join(p[1] for p in texture_provision_L), None)

        settings_D = self._Best_settings()

        if settings_D is None:
            return

        samples = [s.lower() for s in self._Parse_array('sample_array')]

        tests = self.pg_ai4sh_C._Retrieve_beerkan_tests(sampling_log[0], self.pg_session_C, samples, raw_log_id)

        if not tests:

            print('    ⚠️  No Beerkan tests found in %s%s' % (sampling_log[1],
                                                             ' for %s' % samples if samples else ''))

            return

        if samples:

            missing = sorted(set(samples) - {t[2] for t in tests})

            if missing:
                print('    ⚠️  No Beerkan test for: %s' % missing)

        texture_D, texture_source_D = self._Texture_by_priority({t[1] for t in tests}, texture_provision_L, combine,
                                                                harmoniser)

        if texture_D is None:
            return

        self.best_sources_D = {
            'texture_provision_array': [p[1] for p in texture_provision_L], 'texture_combine': combine,
            'texture_provision_per_sample': {str(k): v for k, v in sorted(texture_source_D.items())},
            'harmonise': harmoniser.raw, 'harmonise_species': harmoniser.species, 'harmonisation': harmoniser.report_D}

        dst_log = self._Param('dst_observation_log', 'default')

        dst_provision = self._Param('dst_provision', 'default')

        if dst_provision in ('', 'default'):
            dst_provision = '%s xspatula' % settings_D['variant']

        if dst_log in ('', 'default'):
            dst_log = '%s@%s' % (sampling_log[1], dst_provision)

        # The results can only be inserted under a registered provision (utility provision + provision_indicator)
        if '@' not in dst_log:

            print('    ❌ ERROR: dst_observation_log <%s> must be {sampling log}@{provision}' % dst_log)

            return

        if not self._Find_one('observation_utility', 'provision', dst_log.split('@', 1)[1]):

            print('    ❌ ERROR: register the provision (provision.xlsx, provision_indicator.xlsx) before calculating')

            return

        rows, sidecar_L, plot_L = [], [], []

        for test in tests:

            row_D, side_D, plot_D = self._Best_one_test(test, texture_D, settings_D, dst_log)

            sidecar_L.append(side_D)

            if row_D:
                rows.append(row_D)

            if plot_D:
                plot_L.append(plot_D)

        self._Print_best_summary(sidecar_L, settings_D)

        self._Save_best(sampling_log, dst_log, rows, sidecar_L, plot_L, settings_D, texture_provision)

    def _Best_settings(self):
        '''SETTINGS_D of best_infiltration overridden by the process parameters; None on an invalid value.'''

        settings_D = dict(best.SETTINGS_D)

        variant = self._Param('variant', settings_D['variant']).lower()

        if variant not in ('best-steady', 'best-slope'):

            print('    ❌ ERROR: variant must be best-steady or best-slope, not <%s>' % variant)

            return None

        theta_s = self._Param('theta_s', settings_D['theta_s_source']).lower()

        if theta_s not in ('final', 'porosity'):

            print('    ❌ ERROR: theta_s must be final or porosity, not <%s>' % theta_s)

            return None

        psd_classes = self._Param('psd_classes', 'all').lower()

        if psd_classes not in ('all', 'three'):

            print('    ❌ ERROR: psd_classes must be all or three, not <%s>' % psd_classes)

            return None

        settings_D.update(variant=variant, theta_s_source=theta_s, psd_classes=psd_classes)

        for key in ('particle_density', 'beta', 'gamma', 'steady_r2', 'short_max_nrmse', 'min_pour_seconds'):

            value = self._Param(key, settings_D[key])

            if value not in ('', None):
                settings_D[key] = float(value)

        for key in ('steady_points', 'steady_min_points', 'transient_min_points', 'min_pours', 'short_min_pours',
                    'short_steady_points'):

            value = self._Param(key, settings_D[key])

            if value not in ('', None):
                settings_D[key] = int(value)

        if hasattr(self.process_S.process.parameters, 'transient_tmax_check'):
            settings_D['transient_tmax_check'] = self._Param_bool('transient_tmax_check')

        settings_D['depth_times_s'] = list(settings_D['depth_times_s'])

        value = str(self._Param('depth_beyond_test', settings_D['depth_beyond_test']) or '').strip().lower()

        if value:
            settings_D['depth_beyond_test'] = value

        return settings_D

    def _Texture_by_sample(self, sample_ids, provision_id):
        '''{sample_id: {class: percent}}, the mean over subsamples and replicates of the texture provision.'''

        recs = self.pg_ai4sh_C._Retrieve_sample_texture(sample_ids, provision_id, TEXTURE_CLASSES,
                                                        self.pg_session_C)

        values_D = {}

        for sample_id, _subsample, _replicate, name, alias, value, _unit, _method in recs:

            if value is None:
                continue

            key = alias if alias in TEXTURE_CLASSES else name

            values_D.setdefault(sample_id, {}).setdefault(key, []).append(float(value))

        return {s: {c: float(np.mean(v)) for c, v in c_D.items()} for s, c_D in values_D.items()}

    def _Parse_beerkan_test(self, test, texture_D, settings_D):
        '''Inputs of Run_best from one test record (_Retrieve_beerkan_tests row).

        Returns (test_D, fractions_D, settings_run_D, side_D); test_D is None when the record cannot be used (the
        reason is in side_D['flags'], side_D['status'] = 'failed').
        '''
        (raw_log, sample_id, sample, subsample, replicate, theta_0, theta_final, bd_unit, bd_0, _bd_final,
         ring_unit, ring, volume_unit, volume, pour_seconds, observed_at) = test

        side_D = {'sample': sample, 'sample_id': sample_id, 'subsample': subsample, 'replicate': replicate,
                  'beerkan_observation_log': raw_log, 'observed_at': observed_at, 'flags': []}

        def _Fail(message):

            side_D['flags'].append(message)

            side_D['status'] = 'failed'

            return None, None, None, side_D

        if isinstance(pour_seconds, str):
            pour_seconds = [int(x) for x in re.split(r'[,{}\s]+', pour_seconds) if x]

        pour_seconds = list(pour_seconds or [])

        if len(pour_seconds) < 2:
            return _Fail('fewer than 2 pours')

        ring_factor = RING_TO_CM_D.get(str(ring_unit).lower())

        volume_factor = VOLUME_TO_ML_D.get(str(volume_unit).lower())

        if ring_factor is None or volume_factor is None:
            return _Fail('unknown unit: ring <%s>, water volume <%s>' % (ring_unit, volume_unit))

        if str(bd_unit).lower() not in BULK_DENSITY_UNITS:
            return _Fail('bulk density unit <%s> is not g*cm^-3 or equivalent' % bd_unit)

        if None in (theta_0, theta_final, bd_0, ring, volume):
            return _Fail('missing soil moisture, bulk density, ring diameter or water volume')

        fractions_D = texture_D.get(sample_id)

        # Without texture there is no BEST fit, but the texture-independent values (porosity, theta_s, infiltration
        # suction and depths) are still computed (best.Run_no_texture; fractions_D None, status partial)
        if not fractions_D:
            side_D['flags'].append('no texture from the texture provision')

            fractions_D = None

        settings_run_D = dict(settings_D)

        if fractions_D and settings_D['psd_classes'] == 'all' and not all(c in fractions_D for c, _ in best.PSD_CLASS_LIMITS):

            settings_run_D['psd_classes'] = 'three'

            side_D['flags'].append('five texture classes not available, three used')

        test_D = {'pour_seconds': pour_seconds, 'water_volume_ml': float(volume) * volume_factor,
                  'ring_diameter_cm': float(ring) * ring_factor, 'theta_0': float(theta_0),
                  'theta_final': float(theta_final), 'bulk_density': float(bd_0),
                  'theta_s_source': settings_D['theta_s_source']}

        side_D['input'] = dict(test_D, texture=fractions_D or {})

        return test_D, fractions_D, settings_run_D, side_D

    def _Best_one_test(self, test, texture_D, settings_D, dst_log):
        '''Run BEST on one test record. Returns (import row or None, sidecar dict, plot dict or None).'''

        test_D, fractions_D, settings_run_D, side_D = self._Parse_beerkan_test(test, texture_D, settings_D)

        # Sidecar as before the refactoring (no sample id / observed_at)
        observed_at = side_D.pop('observed_at')

        side_D.pop('sample_id')

        if test_D is None:
            return None, side_D, None

        sample, subsample, replicate = side_D['sample'], side_D['subsample'], side_D['replicate']

        def _Fail(message):

            side_D['flags'].append(message)

            side_D['status'] = 'failed'

            return None, side_D, None

        try:
            if fractions_D is None:
                values_D, diag_D = best.Run_no_texture(test_D, settings_run_D)

            else:
                values_D, diag_D = best.Run_best(test_D, fractions_D, settings_run_D)

        except (ValueError, RuntimeError, ZeroDivisionError) as e:
            return _Fail('BEST failed: %s' % e)

        side_D['flags'].extend(diag_D.pop('flags'))

        side_D['diagnostics'] = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                                 for k, v in diag_D.items()}

        side_D['values'] = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in values_D.items()}

        side_D['status'] = 'ok' if 'saturated hydraulic conductivity' in values_D else 'partial'

        if side_D['status'] == 'ok' and diag_D.get('uncertain'):
            side_D['status'] = 'uncertain'

        row_D = {'observation_log_id__observation_log_name': dst_log, 'sample_id__sample_name': sample,
                 'subsample': subsample, 'replicate': replicate}

        if observed_at is not None and hasattr(observed_at, 'strftime'):
            row_D['observed_at'] = int(observed_at.strftime('%Y%m%d'))

        for indicator in RESULT_INDICATORS:

            value = values_D.get(indicator)

            if value is not None and math.isfinite(value):

                row_D['@%s' % indicator] = round(float(value), 6)

                # '?value' is stored with observation_measurement.uncertain = True (see pg_ai4sh import)
                # also a single value flagged by BEST, e.g. an infiltration depth beyond the end of the test
                if (diag_D.get('uncertain') and indicator in best.UNCERTAIN_INDICATORS) or \
                        indicator in diag_D.get('uncertain_values', ()):
                    row_D['@%s' % indicator] = '?%s' % row_D['@%s' % indicator]

        t, infiltration, _ = best.Cumulative_infiltration(test_D['pour_seconds'], test_D['water_volume_ml'],
                                                          test_D['ring_diameter_cm'])

        plot_D = {'sample': sample, 't': t, 'I': infiltration, 'is': diag_D.get('is_'), 'b': diag_D.get('b'),
                  'k': diag_D.get('k'), 'S': diag_D.get('S'), 'A': diag_D.get('A'), 'B': diag_D.get('B'),
                  'k_transient': diag_D.get('k_transient'), 'status': side_D['status'],
                  'a': diag_D.get('two_term_a_mm_s05'), 'b2': diag_D.get('two_term_b_mm_s')}

        return row_D, side_D, plot_D

    def _Print_best_summary(self, sidecar_L, settings_D):
        '''One line per test: sample, status, Ks, S, n, theta_s, flags.'''

        print('    BEST %s, theta_s = %s, PSD classes %s: %d tests' % (
            settings_D['variant'], settings_D['theta_s_source'], settings_D['psd_classes'], len(sidecar_L)))

        lines = []

        for side_D in sidecar_L:

            v_D = side_D.get('values', {})

            lines.append({'sample': side_D['sample'], 'status': side_D['status'],
                          'Ks m/d': v_D.get('saturated hydraulic conductivity'),
                          'S m/d^0.5': v_D.get('sorptivity'),
                          'is m/d': v_D.get('final infiltration rate'),
                          'n': v_D.get('n shape parameter of retention curve'),
                          'theta_s': v_D.get('saturated water content'),
                          'nRMSE': side_D.get('diagnostics', {}).get('steady_nrmse'),
                          'flags': '; '.join(side_D['flags'])})

        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250,
                               'display.max_colwidth', 120):
            print(pd.DataFrame(lines).round(4).to_string(index=False))

    def _Save_best(self, sampling_log, dst_log, rows, sidecar_L, plot_L, settings_D, texture_provision):
        '''Write the observations xlsx, the observation log xlsx, the JSON sidecar and optionally the PNG.'''

        output_root_fp = self._Param('output_root_fp', './import_data/infiltration/excel/calculated')

        if not os.path.isabs(output_root_fp):
            output_root_fp = Get_project_path(self.project_root_FP, output_root_fp)

        output_name = self._Param('output_name', 'default')

        if output_name in ('', 'default'):
            output_name = re.sub(r'[^a-z0-9._-]+', '-', ('%s_%s' % (settings_D['variant'], sampling_log[2])).lower())

        xlsx_fpn = os.path.join(output_root_fp, '%s.xlsx' % output_name)

        if os.path.exists(xlsx_fpn) and not self.process_S.process.overwrite:

            print('    File exists, not overwritten (set overwrite true): %s' % xlsx_fpn)

            return

        os.makedirs(output_root_fp, exist_ok=True)

        if rows:
            pd.DataFrame(rows).to_excel(xlsx_fpn, index=False)

            print('    Saved: %s (%d tests)' % (xlsx_fpn, len(rows)))

        else:
            print('    ⚠️  No test gave results; no observation file written')

        dst_provision = dst_log.split('@', 1)[1] if '@' in dst_log else ''

        log_D = self._Calculated_log_row(
            sampling_log, dst_provision, 'BEST %s calculated in xspatula; settings in %s.json' % (
                settings_D['variant'], output_name),
            {'process': 'calculate_best_infiltration', 'sampling_log': sampling_log[1],
             'beerkan_observation_log': self._Param('beerkan_observation_log'),
             'texture_provision': texture_provision[1], **self.best_sources_D, 'settings': settings_D})

        log_fpn = os.path.join(output_root_fp, '%s_observation_log.xlsx' % output_name)

        pd.DataFrame([log_D]).to_excel(log_fpn, index=False)

        print('    Saved: %s' % log_fpn)

        sidecar_D = {'process': 'calculate_best_infiltration', 'sampling_log': sampling_log[1],
                     'dst_observation_log': dst_log, 'texture_provision': texture_provision[1], **self.best_sources_D,
                     'settings': settings_D, 'tests': sidecar_L}

        json_fpn = os.path.join(output_root_fp, '%s.json' % output_name)

        with open(json_fpn, 'w') as f:
            json.dump(sidecar_D, f, indent=2, default=_Json_default)

        print('    Saved: %s' % json_fpn)

        if self._Param_bool('plot') and plot_L:
            self._Plot_best(plot_L, settings_D, os.path.join(output_root_fp, '%s.png' % output_name))

    def _Algorithm_version(self):
        '''The git commit of the xspatula code (short hash, + "-modified" with uncommitted changes); '' if unknown.'''

        import subprocess

        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        try:

            commit = subprocess.run(['git', '-C', repo, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                    text=True, timeout=10).stdout.strip()

            dirty = subprocess.run(['git', '-C', repo, 'status', '--porcelain', '--untracked-files=no', '--', 'src'],
                                   capture_output=True, text=True, timeout=10).stdout.strip()

        except (OSError, subprocess.SubprocessError):
            return ''

        return '%s%s' % (commit, '-modified' if commit and dirty else '')

    def _Calculated_log_row(self, sampling_log, provision, abstract, settings_D):
        '''One row of an observation log import file (manage_observation_log) for a calculated log, with its
        provenance (observation_log_algorithm): software xspatula, the git commit and the settings as JSON.'''

        settings_json = json.dumps(settings_D, default=_Json_default)

        if len(settings_json) > 32000:
            print('    ⚠️  algorithm_settings has %d characters, more than an Excel cell holds; shorten the settings'
                  % len(settings_json))

        return {'sampling_log_id__sampling_log_name': sampling_log[1], 'provision_id__provision_name': provision,
                'contact_name': self._Param('contact_name'), 'contact_email': self._Param('contact_email'),
                'name': 'auto', 'abstract': abstract,
                'preparation_id__preparation_name': 'none', 'preservation_id__preservation_name': 'none',
                'storage_id__storage_name': 'none', 'transportation_id__transportation_name': 'none',
                'field': True, 'algorithm_software': 'xspatula', 'algorithm_version': self._Algorithm_version(),
                'algorithm_settings': settings_json}

    def _Plot_best(self, plot_L, settings_D, png_fpn):
        '''Cumulative infiltration I(t) per test with the steady state line, the two-term fit (suction, depths) and,
        for best-slope, the transient fit.'''

        # A pyplot-free Figure renders to file without switching the backend: matplotlib.use('Agg') here made every
        # later plt.show() of the kernel fail ("FigureCanvasAgg is non-interactive") - 2026-12-30
        from matplotlib.figure import Figure

        n = len(plot_L)

        ncols = min(4, n)

        nrows = int(math.ceil(n / ncols))

        fig = Figure(figsize=(3.2 * ncols, 2.6 * nrows))

        axes = fig.subplots(nrows, ncols, squeeze=False)

        for ax, p_D in zip(axes.flat, plot_L):

            ax.plot(p_D['t'], p_D['I'], 'o', ms=4, color='#1f5fa8', label='measured')

            if p_D['is'] is not None:

                k = p_D['k'] or len(p_D['t'])

                tt = np.linspace(p_D['t'][-k], p_D['t'][-1], 20)

                ax.plot(tt, p_D['is'] * tt + p_D['b'], '-', lw=1.5, color='#c2410c', label='steady')

            if p_D.get('S') is not None and p_D.get('B') is not None and p_D.get('k_transient'):

                tt = np.linspace(0, p_D['t'][p_D['k_transient'] - 1], 50)

                ax.plot(tt, p_D['S'] * np.sqrt(tt) + (p_D['A'] * (1 - p_D['B']) * p_D['S'] ** 2 +
                                                      p_D['B'] * p_D['is']) * tt,
                        '--', lw=1.2, color='#15803d', label='transient')

            if p_D.get('a') is not None:

                tt = np.linspace(0, p_D['t'][-1], 50)

                ax.plot(tt, p_D['a'] * np.sqrt(tt) + p_D['b2'] * tt, ':', lw=1.2, color='#6b7280', label='two-term')

            ax.set_title('%s (%s)' % (p_D['sample'], p_D['status']), fontsize=9)

            ax.tick_params(labelsize=7)

            ax.grid(alpha=0.3, lw=0.5)

        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)

        axes[0, 0].legend(fontsize=7, frameon=False)

        fig.supxlabel('time (s)', fontsize=9)

        fig.supylabel('cumulative infiltration (mm)', fontsize=9)

        fig.suptitle('BEST %s' % settings_D['variant'], fontsize=10)

        fig.tight_layout()

        fig.savefig(png_fpn, dpi=150)

        print('    Saved: %s' % png_fpn)


def _Json_default(value):
    '''JSON encoder for numpy values in the sidecar.'''

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    return str(value)
