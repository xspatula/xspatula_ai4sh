'''
Created on 30 December 2026

@author: thomasgumbricht

Harmonisation of indicator values from different provisions (laboratories, instruments) to one analysis method and
unit per indicator, shared by select (select_indicator_only, select_observations, compile_dataset_from_db,
select_covariate_only) and soil_water_capacity.

Targets (process parameter harmonise):
    none                    no method harmonisation (the unit still follows targetfeaturesymbols in select)
    default                 <project>/default/harmonise/harmonise_default.json
    provision:<name>        the analysis methods and units of that provision (name, alias or tag) as template
    <path>                  a harmonise JSON file ({"harmonise": {indicator: {"analysis_method", "unit"}}})

Translation, per source (analysis method, unit) group: first the unit (observation_utility.unit_translate), then the
method (observation_utility.analysis_method_translate, for the substance species of harmonise_species), both as
(value * factor + addon) ** exponent. The method translation is thus defined in the target unit. Every applied
translation is collected in Harmoniser.report_D, which the processes save in their params/settings JSON.

Provision priority (Values_by_priority): per sample and key the value of the first provision in a priority list that
has it, so data from several laboratories can be combined without mixing two values of the same sample.
'''

# Third-party imports
import pandas as pd

# Application package imports
from src.ai4sh.feature_symbols import Load_harmonise


class MissingTranslation(Exception):
    '''A unit or analysis method translation is not in the database. kind: unit or analysis method.'''

    def __init__(self, kind, message):

        super().__init__(message)

        self.kind = kind


class Harmoniser:
    '''Targets and translations of one process run; report_D collects what was applied, per indicator label.'''

    def __init__(self, raw, species, pg_ai4sh_C, pg_session_C, verbose=0):

        self.raw = (raw or 'none').strip() or 'none'

        self.species = (species or 'soil').strip() or 'soil'

        self.pg_ai4sh_C, self.pg_session_C, self.verbose = pg_ai4sh_C, pg_session_C, verbose

        self.report_D = {}

        self.targets_D = self._Load_targets()

    @property
    def ok(self):
        '''False if the targets could not be loaded (the error is printed).'''

        return self.targets_D is not None

    @property
    def active(self):
        '''True if analysis methods are harmonised (harmonise is not none).'''

        return self.raw.lower() not in ('none', 'false', '0')

    def _Load_targets(self):
        '''{indicator name or alias: {'analysis_method', 'unit'}}, {} for none, or None on error.'''

        if not self.active:
            return {}

        if self.raw.lower().startswith('provision:'):

            provision_name = self.raw.split(':', 1)[1].strip()

            recs = self.pg_ai4sh_C._Retrieve_provision_targets(provision_name, self.pg_session_C)

            if not recs:

                print('    ❌ ERROR: harmonise template provision not found or without indicators: %s' % provision_name)

                return None

            targets_D = {}

            for indicator_name, indicator_alias, method_name, unit_name in recs:

                if unit_name == 'class':
                    continue

                for key in (indicator_name, indicator_alias):
                    if key:
                        targets_D[key] = {'analysis_method': method_name, 'unit': unit_name}

            return targets_D

        return Load_harmonise(self.raw, self.verbose)

    def Target(self, label, aliases=(), fallback_unit=None):
        '''(target analysis method or None = native, target unit or None = native) of an indicator.

        label and aliases: the names the indicator may be listed under in the targets; the indicator's name and alias
        from the DB are tried as well (a job may select by either). fallback_unit: the unit to use when the target has
        none (or native), e.g. from targetfeaturesymbols.
        '''
        target_D = {}

        for key in (label,) + tuple(a for a in aliases if a) + self._Indicator_names(label):

            if key in (self.targets_D or {}):

                target_D = self.targets_D[key]

                break

        dst_method = target_D.get('analysis_method') or None

        dst_unit = target_D.get('unit')

        if not dst_unit or dst_unit == 'native':
            dst_unit = fallback_unit

        if dst_unit == 'native':
            dst_unit = None

        return dst_method, dst_unit

    def _Indicator_names(self, label):
        '''(name, alias) of the indicator with name or alias label, from the DB (cached), so a target listed under the
        alias is found for an indicator selected by its full name and vice versa; () if not found or not harmonising.'''

        if not self.targets_D or label in self.targets_D:
            return ()

        cache_D = self.__dict__.setdefault('_names_D', {})

        if label not in cache_D:

            rec = None

            try:
                rec = self.pg_ai4sh_C._Retrieve_indicator_for_select(label, self.pg_session_C)

            except Exception:
                pass

            cache_D[label] = tuple(x for x in (rec[1], rec[2]) if x) if rec else ()

        return cache_D[label]

    def Translate(self, values, label, src_unit, src_method, dst_unit, dst_method, provision=None, report=True):
        '''Translate values (scalar or pandas Series) of one source (unit, method) group to the target.

        Returns (values, source_D); source_D (method, unit, provision, n, applied translations) is also appended to
        report_D[label], unless report is False (the caller then reports only the values it uses, with Report).
        Raises MissingTranslation if a needed translation is not in the database.
        '''
        n = int(len(values)) if hasattr(values, '__len__') else 1

        source_D = {'analysis_method': src_method, 'unit': src_unit, 'n': n,
                    'unit_translation': None, 'method_translation': None}

        if provision:
            source_D['provision'] = provision

        if dst_unit and src_unit and src_unit != dst_unit:

            try:
                values = self.pg_ai4sh_C._Translate_unit_value(values, src_unit, dst_unit, self.pg_session_C)

            except Exception as e:
                raise MissingTranslation('unit', str(e))

            factor, addon, exponent = self.pg_ai4sh_C._unit_translation_cache[(src_unit, dst_unit)][:3]

            source_D['unit_translation'] = {'factor': factor, 'addon': addon, 'exponent': exponent}

        if dst_method and src_method and src_method != dst_method:

            trans = self.pg_ai4sh_C._Retrieve_method_translation(
                {'species_name': self.species, 'src_method_name': src_method, 'dst_method_name': dst_method},
                self.pg_session_C)

            if trans is None:

                raise MissingTranslation(
                    'analysis method',
                    'Missing analysis method translation (%s): "%s" -> "%s" for indicator %s.\n'
                    '    Add a row to import_data/utility/observation/excel/analysis_method_translate.xlsx and re-run '
                    'the utility data import.' % (self.species, src_method, dst_method, label))

            factor = 1.0 if trans[0] is None else float(trans[0])

            addon = 0.0 if trans[1] is None else float(trans[1])

            exponent = 1.0 if trans[2] is None else float(trans[2])

            values = (values * factor + addon) ** exponent

            source_D['method_translation'] = {'factor': factor, 'addon': addon, 'exponent': exponent}

        elif dst_method and not src_method and self.verbose:

            print('    ⚠️  Indicator %s: %d values without an analysis method (no provision link) kept as recorded'
                  % (label, n))

        source_D['_target'] = (dst_method, dst_unit or src_unit)

        if report:
            self.Report(label, source_D)

        return values, source_D

    def Report(self, label, source_D):
        '''Add one used source (as returned by Translate) to report_D[label].'''

        dst_method, dst_unit = source_D['_target']

        self.report_D.setdefault(label, {'analysis_method': dst_method or 'native', 'unit': dst_unit,
                                         'species': self.species if dst_method else None, 'sources': []})

        self._Merge_source(self.report_D[label]['sources'], {k: v for k, v in source_D.items() if k != '_target'})

    @staticmethod
    def _Merge_source(sources_L, source_D):
        '''Add source_D to the report list, summing n with an identical source (same method, unit, provision and
        translations), so a per-sample loop gives one entry per source.'''

        key = {k: v for k, v in source_D.items() if k != 'n'}

        for s in sources_L:

            if {k: v for k, v in s.items() if k != 'n'} == key:

                s['n'] += source_D['n']

                return

        sources_L.append(dict(source_D))


def Values_by_priority(recs_L, priority_L, complete=None):
    '''Per sample the values of the first provision in priority_L that has them.

    recs_L: [(sample_id, provision_name, key, value)] (several values of a sample/provision/key are averaged).
    priority_L: provision names, highest priority first. complete: optional function {key: value} -> bool; a provision
    is used for a sample only if its values pass (e.g. a complete texture), else the next one is tried.

    Returns ({sample_id: {key: value}}, {sample_id: provision_name}).
    '''
    by_D = {}

    for sample_id, provision, key, value in recs_L:

        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue

        by_D.setdefault(sample_id, {}).setdefault(provision, {}).setdefault(key, []).append(float(value))

    values_D, source_D = {}, {}

    for sample_id, prov_D in by_D.items():

        for provision in priority_L:

            if provision not in prov_D:
                continue

            v_D = {k: sum(v) / len(v) for k, v in prov_D[provision].items()}

            if complete is None or complete(v_D):

                values_D[sample_id], source_D[sample_id] = v_D, provision

                break

    return values_D, source_D


# Texture classes and the complete-texture rule, shared by soil_water_capacity / calculate_best_infiltration
# (_Texture_by_priority) and select (provision_scope sample)
TEXTURE_KEYS = ('clay', 'fine silt', 'coarse silt', 'fine sand', 'coarse sand', 'silt', 'sand')


def Texture_complete(keys):
    '''True if the texture keys (indicator aliases: clay, silt, sand, fine/coarse silt/sand) give a complete
    texture: clay, silt and sand, each directly or as fine + coarse.'''

    keys = set(keys)

    def Has(direct, fine, coarse):
        return direct in keys or (fine in keys and coarse in keys)

    return 'clay' in keys and Has('silt', 'fine silt', 'coarse silt') and Has('sand', 'fine sand', 'coarse sand')
