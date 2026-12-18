'''
Created on 22 April 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import re
import json
from fnmatch import fnmatchcase
from math import ceil

# Third-party imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Application package imports
from src.postgres import Get_schema_table

from src.postgres.pg_ai4sh import PG_manage_AI4SH

from src.lib.pilot import Get_project_path

from src.ai4sh.chemometrics import (apply_transformations, apply_standardisation,
                                    apply_scatter_correction, apply_scaling, SCATTER_CORRECTIONS)
from src.ai4sh.chemometric_chain import Parse_chain, Apply_chain

from src.ai4sh.filter import apply_filter, apply_multi_filter, _load_filter_config

from src.ai4sh.feature_symbols import Load_feature_symbols
from src.ai4sh.ml_setting import Spectra_colormap

from src.ai4sh.parquet_units import Read_parquet_with_units, Find_selected_parquet

from src.ai4sh.spectral_columns import Band_value, Is_band_col, Parse_band_col, Signal_type_of, SIGNAL_TYPE_LABELS

from src.ai4sh.ml_transformers import Holdout_test_mask

from src.ai4sh.plot_soil_hydraulics import Plot_soil_hydraulics_mixin

from src.ai4sh.correlate_features import Correlate_features_mixin

from src.ai4sh.machine_learning_preprocess import _resolve_dataframe, _is_spectral_col, _col_to_index

# Columns never correlated (identifiers, location, depth)
CORRELATION_SKIP_COLS = ('sample_id', 'sample_name', 'campaign_tag', 'sampling_log_tag', 'campaign_name',
                         'latitude_dd', 'longitude_dd', 'profile_min', 'profile_max')

# Default colour ramp of the correlation matrix: red (-1) - orange - yellow (0) - green - blue (+1)
CORRELATION_COLORMAP = 'Spectral'

# Above this number of features the coefficients are not written in the cells
CORRELATION_MAX_ANNOTATED = 20

# Kind of a spectral column (see _DERIVED_SPECTRAL_COL_RE in machine_learning_preprocess) → x-axis label.
# None = the wavelength/wavenumber of the band (derivative columns d<n> carry the midpoint wavelength).
SPECTRAL_KIND_AXIS = {'band': None, 'd': None, 'pc': 'Principal component', 'wc': 'Ward cluster',
                      'wt': 'Wavelet coefficient'}


# plot_group_scatter: group_by parameter → column of a select_observations Parquet
GROUP_BY_COLUMNS = {'serial_nr': 'provision_serial_nr', 'observation_log': 'observation_log_tag',
                    'sampling_log': 'sampling_log_tag', 'campaign': 'campaign_tag', 'dataset': 'dataset_tag'}

GROUP_BY_LABELS = {'serial_nr': 'serial nr', 'observation_log': 'observation log', 'sampling_log': 'sampling log',
                   'campaign': 'campaign', 'dataset': 'dataset'}

# Categorical hues in fixed order (blue, orange, aqua, yellow, magenta, green, violet, red); a group keeps its slot
# (by sorted group value over the whole file) whatever is filtered. Past 8 groups the hues repeat, but colour and
# marker together stay unique, and the marker is a second cue on its own (colour is never the only identity)
GROUP_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']

GROUP_MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', 'p', 'h', '*']

# Prefix of the below detection limit flag column per indicator (see select.BELOW_DL_PREFIX)
BELOW_DL_PREFIX = 'below_dl__'

# Prefix of the uncertain flag column per indicator (see select.UNCERTAIN_PREFIX)
UNCERTAIN_PREFIX = 'uncertain__'


def _Spectral_kind(col):
    '''Return the kind of a spectral column: band (wl_*/wn_*), d (derivative), pc, wc or wt.'''
    if Is_band_col(col):
        return 'band'
    s = str(col)
    return s[:2] if s[:2] in ('pc', 'wc', 'wt') else 'd'

def _spectra_x_axis(columns):
    '''Return (x_values, x_label) appropriate for the given spectral column list.'''
    if not columns:
        return [], 'x'
    first = str(columns[0])
    if first.startswith('pc'):
        return list(range(1, len(columns) + 1)), 'Component'
    try:
        vals = [int(str(c).lstrip('d')) for c in columns]
        return vals, 'Wavelength (nm)'
    except (ValueError, TypeError):
        return list(range(len(columns))), 'Band'

def _step_to_abbrev(step_label):
    '''Return a short abbreviation for an individual chemometric step label.

    See ai4sh/default/chemometric/chemometric_abbreviations.md for the full table.
    '''
    if step_label == 'raw':
        return 'raw'
    if step_label.startswith('derivative:'):
        if 'order ' in step_label:
            n = step_label.split('order ')[-1].rstrip(')').strip()
            return 'd%s' % n
        return 'd1'
    if step_label.startswith('scatter_correction:'):
        scaler = step_label.split(':', 1)[-1].strip()
        return scaler.replace('+', '')
    if step_label.startswith('scaling:'):
        method = step_label.split(':', 1)[-1].strip()
        return {'meancentring': 'mc', 'autoscaling': 'as',
                'paretoscaling': 'ps', 'poissonscaling': 'poi'}.get(method, method[:4])
    if step_label.startswith('decomposition:'):
        if 'pca' in step_label:
            parts = step_label.split('(')
            n = parts[1].split(' ')[0] if len(parts) > 1 else '?'
            return 'pca%s' % n
        return 'decomp'
    if step_label.startswith('filter:'):
        method = step_label.split(':', 1)[-1]
        return {'moving_average': 'ma', 'gauss': 'gf', 'savitzky-golay': 'sg',
                'lowess': 'lw', 'loess': 'lo', 'multi_filter': 'mf'}.get(method, method[:4])
    return ''.join(c if c.isalnum() else '' for c in step_label.lower())[:6]

class Process_plot(Plot_soil_hydraulics_mixin, Correlate_features_mixin, Get_schema_table):
    '''Plot indicator distributions (boxplot, histogram) from a saved Parquet dataset.'''

    def __init__(self, process_S, pg_session_C, project_root_FP):

        self.verbose = process_S.process.verbose

        self.process_S = process_S

        self.pg_session_C = pg_session_C

        self.project_root_FP = project_root_FP

        self.pg_ai4sh_C = PG_manage_AI4SH(pg_session_C)

        # y-axis label for spectra, set from header row 2 when the Parquet is loaded
        self.signal_label = SIGNAL_TYPE_LABELS['refl']

    def _Sub_process(self, _json_file_key):

        if self.process_S.process.process == 'plot_indicators':

            self._Plot_indicators()

        elif self.process_S.process.process == 'plot_spectra':

            self._Plot_spectra()

        # Old names (renamed 2026-10-27) kept as aliases
        elif self.process_S.process.process in ('plot_spectra_scatter_correction',
                                                'plot_spectra_scattercorrection_scalers'):

            self._Plot_spectra_scatter_correction()

        elif self.process_S.process.process in ('plot_spectra_variable_scaling',
                                                'plot_spectra_scaling_methods'):

            self._Plot_spectra_variable_scaling()

        elif self.process_S.process.process == 'plot_correlation_matrix':

            self._Plot_correlation_matrix()

        elif self.process_S.process.process == 'plot_correlation_spectrum':

            self._Plot_correlation_spectrum()

        elif self.process_S.process.process == 'plot_group_scatter':

            self._Plot_group_scatter()

        elif self.process_S.process.process == 'plot_soil_hydraulics':

            self._Plot_soil_hydraulics()

        elif self.process_S.process.process == 'correlate_features':

            self._Correlate_features()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _Parse_indicator_array(self):
        '''Return list of indicator and covariate names from the indicator_array and covariate_array
        parameters (in that order, without duplicates).

        Handles JSON list, CSV string, or postgres "{a,b,c}" format.
        '''
        names = []

        for key in ('indicator_array', 'covariate_array'):

            for name in self._Parse_chemometrics_array(getattr(self.process_S.process.parameters, key, '')):

                if name not in names:
                    names.append(name)

        return names

    def _Load_parquet_data(self, project_root_fp):
        '''Find and load the selected {name}.parquet + {name}.json from project_root_fp
        (see Find_selected_parquet).

        Returns (DataFrame, params_dict). Raises FileNotFoundError if not found.
        '''
        parquet_fpn, params_fpn = Find_selected_parquet(project_root_fp)

        df, units_D = Read_parquet_with_units(parquet_fpn)

        params_D = {}
        if params_fpn:
            with open(params_fpn) as f:
                params_D = json.load(f)

        # Units embedded in the Parquet's column MultiIndex take priority over the (legacy)
        # JSON copy, which is kept only as a fallback for older files.
        if units_D:
            params_D['indicator_units'] = units_D

        self.signal_label = SIGNAL_TYPE_LABELS[
            Signal_type_of(units_D, [c for c in df.columns if Is_band_col(c)])]

        if self.verbose >= 1:
            n_samples = params_D.get('n_samples', len(df))
            print('    Loaded %d rows (%d expected) from %s' % (
                len(df), n_samples, os.path.basename(parquet_fpn)))

        return df, params_D

    def _Load_feature_symbols(self):
        '''Load targetfeaturesymbols JSON. Returns the inner dict keyed by indicator name.

        "default" → loads from <project>/default/plot/targetfeaturesymbols.json.
        Any other value is treated as a file path.
        '''
        raw = getattr(self.process_S.process.parameters, 'targetfeaturesymbols', 'default')

        return Load_feature_symbols(raw, self.verbose)

    def _Build_plot_output_path(self, project_root_fp):
        '''Create and return the plot output directory under project_root_fp/plot/.'''

        plot_dir = os.path.join(project_root_fp, 'plot')

        os.makedirs(plot_dir, exist_ok=True)

        return plot_dir

    def _Get_symbol(self, symbols, indicator, applied_units_D=None):
        '''Return (color, label, unit) for an indicator, with fallback to indicator name.

        If the symbol's unit is "native", resolve to the actual DB-recorded unit saved in
        applied_units_D (params_D['indicator_units']) instead of the literal "native".
        '''

        sym = symbols.get(indicator, {})

        color = sym.get('color', 'steelblue')
        label = sym.get('label', indicator)
        unit = sym.get('unit', '')

        if unit == 'native' and applied_units_D:
            unit = applied_units_D.get(indicator, unit)

        return color, label, unit

    def _Axis_unit(self, unit, indicator, transform_dict, standard_dict):
        '''Axis label for the plotted values: the unit wrapped in the applied transform (log is natural log),
        or "z-score" when the values are standardised, so a transformed axis never shows the raw unit.'''

        if standard_dict.get(indicator, 'none') != 'none':
            return 'z-score'
        transform = transform_dict.get(indicator, 'linear')
        fmt = {'log': 'ln(%s)', 'sqrt': 'sqrt(%s)', 'reciprocal': '1/(%s)', 'boxcox': 'Box-Cox(%s)'}.get(transform)
        return fmt % unit if fmt and unit else unit

    def _build_transform_info(self, indicator, transform_dict, standard_dict):
        '''Return (annotation_str, filename_suffix) for an individual indicator.'''

        transform = transform_dict.get(indicator, 'linear')
        standardised = standard_dict.get(indicator, 'none') != 'none'

        transform_label = 'none' if transform == 'linear' else transform
        ann = 'standard: %s  transform: %s' % (str(standardised).lower(), transform_label)

        parts = []
        if standardised:
            parts.append('z')
        if transform != 'linear':
            parts.append(transform)
        suffix = ('_' + '_'.join(parts)) if parts else ''

        return ann, suffix

    def _build_combined_suffix(self, indicators, transform_dict, standard_dict):
        '''Return filename suffix for an all-indicators plot combining all applied operations.'''

        has_z = any(standard_dict.get(i, 'none') != 'none' for i in indicators)
        transforms = sorted(set(
            transform_dict.get(i, 'linear') for i in indicators
            if transform_dict.get(i, 'linear') != 'linear'
        ))

        parts = []
        if has_z:
            parts.append('z')
        parts.extend(transforms)

        return ('_' + '_'.join(parts)) if parts else ''

    def _Parse_chemometrics_array(self, raw):
        '''Return list of chemometric step names from array parameter.'''
        if not raw:
            return []
        if isinstance(raw, list):
            return [x.strip() for x in raw if x.strip()]
        s = str(raw).strip()
        if s.startswith('{') and s.endswith('}'):
            s = s[1:-1]
        return [x.strip() for x in s.split(',') if x.strip()]

    def _Plot_spectra_panel(self, df_step, step_cols, colors, step_label, ann,
                            chain_ann, file_suffix, show, save, plot_dir):
        '''Render one spectral panel and optionally save/show it.

        chain_ann: accumulated preprocessing history shown upper-right (e.g. "snv→mc").
        file_suffix: filename stem derived from chain_ann (e.g. "snv.mc").
        '''
        x_vals, x_label = _spectra_x_axis(step_cols)
        y_label = 'Score' if step_cols and str(step_cols[0]).startswith('pc') else self.signal_label

        fig, ax = plt.subplots(figsize=(10, 5))
        for i, (_, row) in enumerate(df_step.iterrows()):
            ax.plot(x_vals, row[step_cols].values, color=colors[i], linewidth=0.8)

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(step_label)
        ax.text(0.02, 0.04, ann, transform=ax.transAxes, fontsize=8, verticalalignment='bottom')
        ax.text(0.98, 0.98, chain_ann, transform=ax.transAxes, fontsize=8,
                ha='right', va='top', color='gray')
        fig.tight_layout()

        if save:
            fpn = os.path.join(plot_dir, 'spectra_%s.png' % file_suffix)
            fig.savefig(fpn, bbox_inches='tight')
            if self.verbose >= 1:
                print('    Saved: %s' % fpn)

        if show:
            plt.show()

        plt.close(fig)

    def _Histogram_plot(self, df, indicators, symbols, bins, show, save, plot_dir,
                        transform_dict=None, standard_dict=None,
                        individual_canvas_plot=True, single_canvas_plot=False, applied_units_D=None):
        '''Plot histograms for each indicator — individual canvases then multi-column grid canvas.'''

        n_cols = 3

        transform_dict = transform_dict or {}
        standard_dict = standard_dict or {}

        # --- Individual canvases ---
        if individual_canvas_plot:
            for indicator in indicators:

                if indicator not in df.columns:
                    if self.verbose >= 1:
                        print('    Warning: indicator "%s" not in DataFrame — skipping.' % indicator)
                    continue

                series = df[indicator].dropna()
                color, label, unit = self._Get_symbol(symbols, indicator, applied_units_D)
                ann, suffix = self._build_transform_info(indicator, transform_dict, standard_dict)

                fig, ax = plt.subplots(figsize=(6, 4))
                series.plot.hist(bins=bins, color=color, ax=ax)
                ax.set_title(label)
                ax.set_xlabel(self._Axis_unit(unit, indicator, transform_dict, standard_dict))
                ax.text(0.98, 0.98, ann, transform=ax.transAxes, fontsize=7,
                        ha='right', va='top', color='gray')

                if save:
                    fpn = os.path.join(plot_dir, 'histogram_%s%s.png' % (indicator, suffix))
                    fig.savefig(fpn, bbox_inches='tight')
                    if self.verbose >= 1:
                        print('    Saved: %s' % fpn)

                if show:
                    plt.show()

                plt.close(fig)

        # --- Multi-column grid (separate pass so individual plots are fully closed first) ---
        if len(indicators) > 1 and single_canvas_plot:

            n_rows = ceil(len(indicators) / n_cols)
            multi_fig, multi_axs = plt.subplots(
                n_rows, n_cols,
                figsize=(n_cols * 4, n_rows * 3)
            )
            axs_flat = np.array(multi_axs).flatten()

            f = 0
            for indicator in indicators:

                if indicator not in df.columns:
                    continue

                series = df[indicator].dropna()
                color, label, unit = self._Get_symbol(symbols, indicator, applied_units_D)
                ann, _ = self._build_transform_info(indicator, transform_dict, standard_dict)
                ax = axs_flat[f]
                series.plot.hist(bins=bins, color=color, ax=ax)
                ax.set_title(label)
                ax.set_xlabel(self._Axis_unit(unit, indicator, transform_dict, standard_dict))
                ax.text(0.98, 0.98, ann, transform=ax.transAxes, fontsize=6,
                        ha='right', va='top', color='gray')
                if f % n_cols != 0:
                    ax.set_ylabel('')
                f += 1

            for idx in range(f, len(axs_flat)):
                axs_flat[idx].set_visible(False)

            multi_fig.tight_layout()

            if save:
                combined_suffix = self._build_combined_suffix(indicators, transform_dict, standard_dict)
                fpn = os.path.join(plot_dir, 'histogram_all-indicators%s.png' % combined_suffix)
                multi_fig.savefig(fpn, bbox_inches='tight')
                if self.verbose >= 1:
                    print('    Saved: %s' % fpn)

            if show:
                plt.show()

            plt.close(multi_fig)

    def _Class_style(self, symbols, name):
        '''Return bar style kwargs for a nominal covariate from its symbol: color, alpha, hatch
        (e.g. "//", "xx", ".."), fill (false = outline only) and edgecolor (default = color).'''

        sym = symbols.get(name, {})

        color = sym.get('color', 'steelblue')

        fill = sym.get('fill', True)

        return dict(color=color if fill else 'none', alpha=sym.get('alpha', 1.0), hatch=sym.get('hatch'),
                    edgecolor=sym.get('edgecolor', color), linewidth=0.8)

    def _Class_counts(self, series, max_classes):
        '''Return class counts (largest first), the classes beyond max_classes summed as "other".'''

        counts = series.dropna().astype(str).value_counts()

        if max_classes and len(counts) > max_classes:

            other = counts.iloc[max_classes:].sum()

            counts = counts.iloc[:max_classes]

            counts['other (%s classes)' % (len(series.dropna().unique()) - max_classes)] = other

        return counts

    def _Relabel_classes(self, df, nominal, params_D, class_label):
        '''Return df with the nominal class values (tags) shown as class_label: tag, display_name, name or alias.

        The lookup is the class_labels of the selection params JSON; values without a lookup (older
        selections, nominal indicators) are shown as stored.
        '''
        lookup_D = (params_D or {}).get('class_labels', {})

        if class_label == 'tag' or not lookup_D:
            return df

        df = df.copy()

        for name in nominal:

            classes_D = lookup_D.get(name, {})

            mapping = {tag: info.get(class_label) or tag for tag, info in classes_D.items()}

            df[name] = df[name].map(lambda v: mapping.get(v, v))

        return df

    def _Class_bar_axes(self, ax, counts, label, style, fontsize):
        '''Draw class counts as horizontal bars (largest on top) on ax.'''

        names = [n if len(n) <= 40 else n[:39] + '…' for n in counts.index]

        ax.barh(names[::-1], counts.values[::-1], height=0.7, **style)

        # Same bar thickness for few classes: room for at least 5 bars, bars at the top
        n_bars = len(counts)

        ax.set_ylim(n_bars - max(n_bars, 5) - 0.6, n_bars - 0.4)

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax.set_title(label)

        ax.set_xlabel('samples')

        ax.tick_params(axis='y', labelsize=fontsize)

        ax.text(0.98, 0.02, '%s class%s, n = %s' % (len(counts), '' if len(counts) == 1 else 'es', int(counts.sum())), transform=ax.transAxes,
                fontsize=fontsize, ha='right', va='bottom', color='gray')

    def _Class_bar_plot(self, df, covariates, symbols, max_classes, show, save, plot_dir,
                        individual_canvas_plot=True, single_canvas_plot=False, ranks_D=None):
        '''Plot class counts for each nominal covariate — individual canvases then a grid canvas.
        ranks_D: {covariate: rank} of hierarchical covariates, added to the title unless lowest.'''

        def _Title(name):
            rank = (ranks_D or {}).get(name, 'lowest')
            label = self._Get_symbol(symbols, name)[1]
            return label if rank == 'lowest' else '%s (%s)' % (label, rank)

        if individual_canvas_plot:

            for name in covariates:

                counts = self._Class_counts(df[name], max_classes)

                fig, ax = plt.subplots(figsize=(7, 0.3 * max(len(counts), 5) + 1.5))

                self._Class_bar_axes(ax, counts, _Title(name), self._Class_style(symbols, name), 8)

                fig.tight_layout()

                if save:
                    fpn = os.path.join(plot_dir, 'classes_%s.png' % name)
                    fig.savefig(fpn, bbox_inches='tight')
                    if self.verbose >= 1:
                        print('    Saved: %s' % fpn)

                if show:
                    plt.show()

                plt.close(fig)

        if len(covariates) > 1 and single_canvas_plot:

            n_cols = 2

            n_rows = ceil(len(covariates) / n_cols)

            all_counts = [self._Class_counts(df[name], max_classes) for name in covariates]

            row_height = 0.3 * max(max(len(c) for c in all_counts), 5) + 1.5

            multi_fig, multi_axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6, n_rows * row_height))

            axs_flat = np.array(multi_axs).flatten()

            for f, (name, counts) in enumerate(zip(covariates, all_counts)):

                self._Class_bar_axes(axs_flat[f], counts, _Title(name), self._Class_style(symbols, name), 7)

            for idx in range(len(covariates), len(axs_flat)):
                axs_flat[idx].set_visible(False)

            multi_fig.tight_layout()

            if save:
                fpn = os.path.join(plot_dir, 'classes_all-covariates.png')
                multi_fig.savefig(fpn, bbox_inches='tight')
                if self.verbose >= 1:
                    print('    Saved: %s' % fpn)

            if show:
                plt.show()

            plt.close(multi_fig)

    def _Boxplot_plot(self, df, indicators, symbols, show, save, plot_dir,
                      transform_dict=None, standard_dict=None,
                      individual_canvas_plot=True, single_canvas_plot=False, applied_units_D=None):
        '''Plot boxplots for each indicator — individual canvases then multi-column grid canvas.'''

        n_cols = 3
        transform_dict = transform_dict or {}
        standard_dict = standard_dict or {}

        # --- Individual canvases ---
        if individual_canvas_plot:
            for indicator in indicators:

                if indicator not in df.columns:
                    if self.verbose >= 1:
                        print('    Warning: indicator "%s" not in DataFrame — skipping.' % indicator)
                    continue

                color, label, unit = self._Get_symbol(symbols, indicator, applied_units_D)
                ann, suffix = self._build_transform_info(indicator, transform_dict, standard_dict)

                fig, ax = plt.subplots(figsize=(4, 5))
                df.boxplot(
                    column=[indicator],
                    patch_artist=True,
                    boxprops=dict(facecolor=color),
                    ax=ax
                )
                ax.set_title(label)
                ax.set_xlabel(self._Axis_unit(unit, indicator, transform_dict, standard_dict))
                ax.text(0.98, 0.98, ann, transform=ax.transAxes, fontsize=7,
                        ha='right', va='top', color='gray')

                if save:
                    fpn = os.path.join(plot_dir, 'boxplot_%s%s.png' % (indicator, suffix))
                    fig.savefig(fpn, bbox_inches='tight')
                    if self.verbose >= 1:
                        print('    Saved: %s' % fpn)

                if show:
                    plt.show()

                plt.close(fig)

        # --- Multi-column grid (separate pass so individual canvases are fully closed first) ---
        if len(indicators) > 1 and single_canvas_plot:

            n_rows = ceil(len(indicators) / n_cols)
            multi_fig, multi_axs = plt.subplots(
                n_rows, n_cols,
                figsize=(n_cols * 3, n_rows * 4)
            )
            axs_flat = np.array(multi_axs).flatten()

            f = 0
            for indicator in indicators:

                if indicator not in df.columns:
                    continue

                color, label, unit = self._Get_symbol(symbols, indicator, applied_units_D)
                ann, _ = self._build_transform_info(indicator, transform_dict, standard_dict)
                ax = axs_flat[f]
                df.boxplot(
                    column=[indicator],
                    patch_artist=True,
                    boxprops=dict(facecolor=color),
                    ax=ax
                )
                ax.set_title(label)
                ax.set_xlabel(self._Axis_unit(unit, indicator, transform_dict, standard_dict))
                ax.text(0.98, 0.98, ann, transform=ax.transAxes, fontsize=6,
                        ha='right', va='top', color='gray')
                if f % n_cols != 0:
                    ax.set_ylabel('')
                f += 1

            for idx in range(f, len(axs_flat)):
                axs_flat[idx].set_visible(False)

            multi_fig.tight_layout()

            if save:
                combined_suffix = self._build_combined_suffix(indicators, transform_dict, standard_dict)
                fpn = os.path.join(plot_dir, 'boxplot_all-indicators%s.png' % combined_suffix)
                multi_fig.savefig(fpn, bbox_inches='tight')
                if self.verbose >= 1:
                    print('    Saved: %s' % fpn)

            if show:
                plt.show()

            plt.close(multi_fig)

    # ------------------------------------------------------------------
    # Main process
    # ------------------------------------------------------------------

    def _Plot_indicators(self):
        '''Read saved Parquet data and plot indicator distributions.'''

        p = self.process_S.process.parameters

        # Resolve project root path
        project_root_fp = str(p.project_root_fp).strip()

        # Support relative paths via Full_path_locate if not absolute
        if not os.path.isabs(project_root_fp):
            # Resolve relative to repo root
            project_root_fp = Get_project_path(self.project_root_FP, project_root_fp)

        if not os.path.exists(project_root_fp):
            print('    ERROR: project_root_fp not found: %s' % project_root_fp)
            return

        # Load data
        try:
            df, params_D = self._Load_parquet_data(project_root_fp)
        except FileNotFoundError as e:
            print('    ERROR: %s' % e)
            return

        if self.verbose >= 2 and params_D:
            provision = params_D.get('provision_name', '')
            bw = params_D.get('output_bandwidth', '')
            beg = params_D.get('begin_wavelength', '')
            end = params_D.get('end_wavelength', '')
            print('    Dataset: %s  provision: %s  range: %s-%s nm  bw: %s nm' % (
                params_D.get('dataset_name', ''), provision, beg, end, bw))

        # Determine which indicators to plot
        indicators = self._Parse_indicator_array()

        if not indicators:
            # Use all non-spectral, non-metadata columns
            skip_cols = {'sample_id', 'sample_name', 'campaign_tag', 'sampling_log_tag', 'campaign_name', 'latitude_dd',
                         'longitude_dd', 'profile_min', 'profile_max'}
            indicators = [
                c for c in df.columns
                if c not in skip_cols and not c.startswith('class_') and not Is_band_col(c)
            ]

        # Keep only indicators that exist in the DataFrame
        indicators = [i for i in indicators if i in df.columns]

        if not indicators:
            print('    No indicators found in the data. Available columns: %s' % list(df.columns))
            return

        # Nominal (class) indicators/covariates are plotted as class counts, numeric ones as
        # histograms and boxplots
        nominal = [i for i in indicators if not pd.api.types.is_numeric_dtype(df[i])]

        indicators = [i for i in indicators if i not in nominal]

        if self.verbose >= 1:
            print('    Plotting %d numeric: %s and %d nominal: %s' % (len(indicators), indicators, len(nominal), nominal))

        # Apply transformation and standardisation before plotting
        transformation_param = getattr(p, 'transformation', 'default')
        standardisation_param = getattr(p, 'standardisation', 'default')
        try:
            df, transform_dict = apply_transformations(df, indicators, transformation_param, self.verbose)
            df, standard_dict = apply_standardisation(df, indicators, standardisation_param, self.verbose)
        except (FileNotFoundError, ValueError) as e:
            print('    ERROR: %s' % e)
            return

        if params_D and 'indicator_units' not in params_D:
            print('    Warning: this Parquet was built before unit tracking was added to select_spectra — '
                  'units are not guaranteed to match targetfeaturesymbols.json. Re-run select to be sure.')

        # Load symbols
        symbols = self._Load_feature_symbols()

        # Read plot control flags
        do_histogram = getattr(p, 'histogram', True)
        do_boxplot = getattr(p, 'boxplot', True)
        show = getattr(p, 'show', True)
        save = getattr(p, 'save', False)
        bins = getattr(p, 'bins', 10)
        single_canvas_plot = getattr(p, 'single_canvas_plot', False)
        individual_canvas_plot = getattr(p, 'individual_canvas_plot', True)

        plot_dir = self._Build_plot_output_path(project_root_fp) if save else None

        applied_units_D = params_D.get('indicator_units', {}) if params_D else {}

        if nominal and (do_histogram or do_boxplot):
            class_label = (getattr(p, 'class_label', 'display_name') or 'display_name').strip().lower()

            if class_label not in ('tag', 'display_name', 'name', 'alias'):

                print('    ⚠️  Unknown class_label "%s" (tag, display_name, name or alias); using display_name' % class_label)

                class_label = 'display_name'

            self._Class_bar_plot(self._Relabel_classes(df, nominal, params_D, class_label), nominal, symbols,
                                 getattr(p, 'max_classes', 15), show, save, plot_dir,
                                 individual_canvas_plot, single_canvas_plot, (params_D or {}).get('covariate_rank'))

        if not indicators:
            return

        if do_histogram:
            self._Histogram_plot(df, indicators, symbols, bins, show, save, plot_dir,
                                 transform_dict, standard_dict,
                                 individual_canvas_plot, single_canvas_plot, applied_units_D)

        if do_boxplot:
            self._Boxplot_plot(df, indicators, symbols, show, save, plot_dir,
                               transform_dict, standard_dict,
                               individual_canvas_plot, single_canvas_plot, applied_units_D)

    def _Plot_spectra(self):
        '''Plot spectra through each chemometric step from a saved Parquet dataset.'''

        p = self.process_S.process.parameters

        project_root_fp = str(p.project_root_fp).strip()
        if not os.path.isabs(project_root_fp):
            project_root_fp = Get_project_path(self.project_root_FP, project_root_fp)
        if not os.path.exists(project_root_fp):
            print('    ERROR: project_root_fp not found: %s' % project_root_fp)
            return

        try:
            df, params_D = self._Load_parquet_data(project_root_fp)
        except FileNotFoundError as e:
            print('    ERROR: %s' % e)
            return

        spectral_cols = [c for c in df.columns if Is_band_col(c)]
        if not spectral_cols:
            print('    ERROR: no spectral columns (wl_*, wn_*) found in the data.')
            return

        # Subsample rows
        n_total = len(df)
        max_spectra = int(getattr(p, 'max_spectra', 0))
        skip = max(1, ceil(n_total / max_spectra)) if max_spectra > 0 else 1
        df_sub = df.iloc[::skip].reset_index(drop=True)
        n_plot = len(df_sub)

        if self.verbose >= 1:
            print('    Plotting %d of %d spectra (%d bands, skip=%d)' % (
                n_plot, n_total, len(spectral_cols), skip))

        colormap = Spectra_colormap(getattr(p, 'colormap', 'default'), self.verbose)
        colors = plt.get_cmap(colormap)(np.linspace(0, 1, n_plot))

        show = getattr(p, 'show', True)
        save = getattr(p, 'save', False)
        plot_dir = self._Build_plot_output_path(project_root_fp) if save else None

        # Build spectral-only DataFrame with integer wavelength column names
        wavelengths = [Band_value(c) for c in spectral_cols]
        spec_df = df_sub[spectral_cols].copy()
        spec_df.columns = wavelengths

        # Parse filter parameters
        filter_param       = str(getattr(p, 'filter', 'none')).strip() or 'none'
        multi_filter_param = str(getattr(p, 'multi_filter', 'none')).strip() or 'none'

        # Parse the chemometric chain (same syntax as chemometric_chain, see src/ai4sh/chemometric_chain.py)
        try:
            chem_steps = Parse_chain(getattr(p, 'chemometrics_array', []),
                                     lambda s: Get_project_path(self.project_root_FP, s))
        except ValueError as e:
            print('    ERROR: %s' % e)
            return

        # Build panels list: always start with raw
        panels   = [('raw', spec_df, wavelengths)]
        base_df  = spec_df
        base_cols = wavelengths

        # Apply filter (multi_filter takes priority)
        if multi_filter_param.lower() not in ('none', 'no', ''):
            multi_cfg = _load_filter_config(multi_filter_param, 'multi_filter')
            if multi_cfg is not None:
                df_f, cols_f, flabel = apply_multi_filter(base_df, base_cols, multi_cfg)
                panels.append((flabel, df_f, cols_f))
                base_df, base_cols = df_f, cols_f
        elif filter_param.lower() not in ('none', 'no', ''):
            filter_cfg = _load_filter_config(filter_param)
            if filter_cfg is not None:
                df_f, cols_f, flabel = apply_filter(base_df, base_cols, filter_cfg)
                panels.append((flabel, df_f, cols_f))
                base_df, base_cols = df_f, cols_f

        # Append chemometric steps (Apply_chain starts with the input; skip it)
        try:
            chem_results = Apply_chain(base_df, base_cols, chem_steps)
        except ValueError as e:
            print('    ERROR: %s' % e)
            return
        chain_suffix = {r['label']: r['suffix'] for r in chem_results[1:]}
        panels.extend((r['label'], r['df'], r['cols']) for r in chem_results[1:])

        bw = params_D.get('output_bandwidth', '')
        ann = 'n=%d  shown=%d' % (n_total, n_plot)
        if bw:
            ann += '  bw=%s nm' % bw

        chain_abbrevs = []
        for step_label, df_step, step_cols in panels:
            abbrev = chain_suffix.get(step_label) or _step_to_abbrev(step_label)
            if step_label != 'raw':
                chain_abbrevs.append(abbrev)
            chain_ann = '→'.join(chain_abbrevs) if chain_abbrevs else 'raw'
            file_suffix = '.'.join(chain_abbrevs) if chain_abbrevs else 'raw'
            self._Plot_spectra_panel(df_step, step_cols, colors, step_label, ann,
                                     chain_ann, file_suffix, show, save, plot_dir)

    def _Load_spec_df(self, p):
        '''Load parquet, subsample, and return (spec_df, wavelengths, colors, ann, params_D, show, save, plot_dir).

        spec_df has integer wavelength column names. Returns None as first element on error.
        '''
        project_root_fp = str(p.project_root_fp).strip()
        if not os.path.isabs(project_root_fp):
            project_root_fp = Get_project_path(self.project_root_FP, project_root_fp)
        if not os.path.exists(project_root_fp):
            print('    ERROR: project_root_fp not found: %s' % project_root_fp)
            return None, None, None, None, None, None, None, None

        try:
            df, params_D = self._Load_parquet_data(project_root_fp)
        except FileNotFoundError as e:
            print('    ERROR: %s' % e)
            return None, None, None, None, None, None, None, None

        spectral_cols = [c for c in df.columns if Is_band_col(c)]
        if not spectral_cols:
            print('    ERROR: no spectral columns (wl_*, wn_*) found in the data.')
            return None, None, None, None, None, None, None, None

        n_total = len(df)
        max_spectra = int(getattr(p, 'max_spectra', 0))
        skip = max(1, ceil(n_total / max_spectra)) if max_spectra > 0 else 1
        df_sub = df.iloc[::skip].reset_index(drop=True)
        n_plot = len(df_sub)

        if self.verbose >= 1:
            print('    Loaded %d spectra, plotting %d (skip=%d)' % (n_total, n_plot, skip))

        colormap = Spectra_colormap(getattr(p, 'colormap', 'default'), self.verbose)
        colors = plt.get_cmap(colormap)(np.linspace(0, 1, n_plot))

        bw = params_D.get('output_bandwidth', '')
        ann = 'n=%d  shown=%d' % (n_total, n_plot)
        if bw:
            ann += '  bw=%s nm' % bw

        wavelengths = [Band_value(c) for c in spectral_cols]
        spec_df = df_sub[spectral_cols].copy()
        spec_df.columns = wavelengths

        show = getattr(p, 'show', True)
        save = getattr(p, 'save', False)
        plot_dir = self._Build_plot_output_path(project_root_fp) if save else None

        return spec_df, wavelengths, colors, ann, params_D, show, save, plot_dir

    def _Plot_spectra_comparison(self, panels, colors, ann, title, filename_stem,
                                  show, save, plot_dir):
        '''Render a vertically-stacked comparison multiplot.

        panels: list of (abbrev, label, df_out, cols_out).
        Each panel is 2 inches tall, x-axis shared, y-axis independent.
        Saved as spectra_{filename_stem}.png.
        '''
        n = len(panels)
        panel_h = 2.0
        fig, axs = plt.subplots(nrows=n, ncols=1, figsize=(10, panel_h * n),
                                 sharex=True, sharey=False)
        if n == 1:
            axs = [axs]

        for ax, (abbrev, label, df_step, step_cols) in zip(axs, panels):
            x_vals, _ = _spectra_x_axis(step_cols)
            y_label = 'Score' if step_cols and str(step_cols[0]).startswith('pc') else self.signal_label
            for i, (_, row) in enumerate(df_step.iterrows()):
                ax.plot(x_vals, row[step_cols].values, color=colors[i], linewidth=0.5)
            ax.set_ylabel(y_label, fontsize=7)
            ax.tick_params(labelsize=7)
            ax.text(0.98, 0.95, abbrev, transform=ax.transAxes, fontsize=8,
                    ha='right', va='top', color='gray')

        axs[-1].set_xlabel('Wavelength (nm)', fontsize=8)
        axs[0].text(0.02, 0.95, ann, transform=axs[0].transAxes, fontsize=7,
                    va='top', color='gray')
        fig.suptitle(title, fontsize=9, y=1.0)
        fig.tight_layout()

        if save:
            fpn = os.path.join(plot_dir, 'spectra_%s.png' % filename_stem)
            fig.savefig(fpn, bbox_inches='tight')
            if self.verbose >= 1:
                print('    Saved: %s' % fpn)

        if show:
            plt.show()

        plt.close(fig)

    def _Plot_spectra_scatter_correction(self):
        '''Compare all scatter corrections (per spectrum: l1, l2, max, snv, msc, detrend) in a stacked multiplot.'''
        p = self.process_S.process.parameters
        spec_df, wavelengths, colors, ann, _, show, save, plot_dir = self._Load_spec_df(p)
        if spec_df is None:
            return

        scalers = SCATTER_CORRECTIONS
        panels = [('raw', 'raw', spec_df, wavelengths)]

        for sc in scalers:
            try:
                df_out, cols_out, _ = apply_scatter_correction(
                    spec_df, wavelengths, {'scaler': [sc]})
                panels.append((sc, 'scatter_correction: %s' % sc, df_out, cols_out))
            except Exception as exc:
                if self.verbose >= 1:
                    print('    Warning: scatter correction "%s" failed: %s' % (sc, exc))

        self._Plot_spectra_comparison(
            panels, colors, ann,
            title='Scatter correction comparison',
            filename_stem='compare_scatter_correction',
            show=show, save=save, plot_dir=plot_dir)

    def _Plot_spectra_variable_scaling(self):
        '''Compare all variable (band-wise) scaling methods in a stacked multiplot.'''
        p = self.process_S.process.parameters
        spec_df, wavelengths, colors, ann, _, show, save, plot_dir = self._Load_spec_df(p)
        if spec_df is None:
            return

        methods = ['meancentring', 'autoscaling', 'paretoscaling', 'poissonscaling']
        panels = [('raw', 'raw', spec_df, wavelengths)]

        for method in methods:
            abbrev = {'meancentring': 'mc', 'autoscaling': 'as',
                      'paretoscaling': 'ps', 'poissonscaling': 'poi'}[method]
            try:
                df_out, cols_out, _ = apply_scaling(
                    spec_df, wavelengths, {'method': method})
                panels.append((abbrev, 'scaling: %s' % method, df_out, cols_out))
            except Exception as exc:
                if self.verbose >= 1:
                    print('    Warning: scaling "%s" failed: %s' % (method, exc))

        self._Plot_spectra_comparison(
            panels, colors, ann,
            title='Variable scaling comparison',
            filename_stem='compare_variable_scaling',
            show=show, save=save, plot_dir=plot_dir)

    # ------------------------------------------------------------------
    # Correlation matrix
    # ------------------------------------------------------------------

    def _Expand_feature_array(self, df, raw):
        '''Return the feature columns of df named in the feature_array parameter (in the given order, no duplicates).

        Each entry is a column name or a glob pattern (e.g. "wl_nm_1*", "pc*", "class_*"). An empty
        feature_array means all numeric columns that are neither metadata nor spectral bands.
        '''
        tokens = self._Parse_chemometrics_array(raw)

        if not tokens:
            return [c for c in df.columns if c not in CORRELATION_SKIP_COLS and not _is_spectral_col(c)
                    and pd.api.types.is_numeric_dtype(df[c])]

        features = []

        for token in tokens:

            hits = [c for c in df.columns if fnmatchcase(str(c), token)] if any(
                ch in token for ch in '*?[') else ([token] if token in df.columns else [])

            if not hits:
                print('    ⚠️  feature "%s" not found in the dataframe — skipped' % token)

            for c in hits:
                if c not in features:
                    features.append(c)

        return features

    def _Load_correlation_input(self, p):
        '''Shared input of the correlation processes: resolve project_root_fp and the dataframe parameter
        (raw / previous / file name), load the parquet, read the methods and drop the test_size holdout
        (Holdout_test_mask, the same split as band selection and regression; 0 keeps all samples).

        Also sets self.companion_D: the companion JSON ({stem}.json) of the parquet, {} if there is none.

        Returns (project_root_fp, df, stem, methods, holdout_txt), or None (error printed).
        '''
        project_root_fp = str(p.project_root_fp).strip()
        if not os.path.isabs(project_root_fp):
            project_root_fp = Get_project_path(self.project_root_FP, project_root_fp)
        if not os.path.exists(project_root_fp):
            print('    ERROR: project_root_fp not found: %s' % project_root_fp)
            return None

        methods = [m for m in ('spearman', 'pearson') if getattr(p, m, m == 'spearman')]
        if not methods:
            print('    ERROR: set spearman and/or pearson to true.')
            return None

        parquet_fpn = _resolve_dataframe(project_root_fp, getattr(p, 'dataframe', 'raw') or 'raw')
        if parquet_fpn is None:
            return None

        df, units_D = Read_parquet_with_units(parquet_fpn)
        stem = os.path.splitext(os.path.basename(parquet_fpn))[0]

        self.companion_D = {}
        companion_fpn = os.path.splitext(parquet_fpn)[0] + '.json'
        if os.path.exists(companion_fpn):
            with open(companion_fpn) as f:
                self.companion_D = json.load(f)

        if units_D:
            self.signal_label = SIGNAL_TYPE_LABELS[
                Signal_type_of(units_D, [c for c in df.columns if Is_band_col(c)])]

        if self.verbose >= 1:
            print('    Loaded %d rows from %s' % (len(df), os.path.basename(parquet_fpn)))

        test_size = float(getattr(p, 'test_size', 0.2) or 0)
        if test_size > 0:
            test_mask, key_col = Holdout_test_mask(df, test_size)
            df = df.loc[~test_mask]
            holdout_txt = 'holdout %.0f%% (%s)' % (100 * test_size, key_col)
        else:
            holdout_txt = 'no holdout'

        return project_root_fp, df, stem, methods, holdout_txt

    def _Correlation_heatmap(self, corr_lower, corr_upper, labels, colormap, title, ann, show, save, plot_dir,
                             filename):
        '''Draw a correlation matrix. corr_upper None → one method in the full matrix; otherwise corr_lower is
        drawn below and corr_upper above the diagonal (the diagonal left blank).'''

        n = len(labels)

        mat = corr_lower.values.copy()

        if corr_upper is not None:
            upper = np.triu_indices(n, 1)
            mat[upper] = corr_upper.values[upper]
            np.fill_diagonal(mat, np.nan)

        size = max(5.0, 0.55 * n + 2.5)

        fig, ax = plt.subplots(figsize=(size + 1.0, size))

        cmap = plt.get_cmap(colormap).copy()
        cmap.set_bad('white')

        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=-1, vmax=1)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='correlation')

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))

        fontsize = 9 if n <= 12 else max(5, 9 - (n - 12) // 4)

        ax.set_xticklabels(labels, rotation=90, fontsize=fontsize)
        ax.set_yticklabels(labels, fontsize=fontsize)

        if n <= CORRELATION_MAX_ANNOTATED:
            for i in range(n):
                for j in range(n):
                    v = mat[i, j]
                    if np.isnan(v):
                        continue
                    # dark text on the light (yellow) middle of the ramp, white on the saturated ends
                    ax.text(j, i, '%.2f' % v, ha='center', va='center', fontsize=fontsize - 1,
                            color='white' if abs(v) > 0.6 else 'black')

        ax.set_title(title, fontsize=11)
        ax.set_xlabel(ann, fontsize=8)

        plt.tight_layout()

        if save and plot_dir:
            fpn = os.path.join(plot_dir, filename)
            fig.savefig(fpn, dpi=150, bbox_inches='tight')
            if self.verbose >= 1:
                print('    Plot saved: %s' % fpn)

        if show:
            plt.show()
        else:
            plt.close(fig)

    def _Plot_correlation_matrix(self):
        '''Spearman and/or Pearson correlation between indicators, covariates, spectral bands or components.

        Correlation is pairwise (each pair uses the samples where both features have values) and computed on
        the training samples only: the test_size holdout (Holdout_test_mask, the same split as the band
        selection and regression processes) is left out, so a correlation used to choose features never sees
        the test samples. test_size 0 uses all samples.
        '''
        p = self.process_S.process.parameters

        loaded = self._Load_correlation_input(p)
        if loaded is None:
            return
        project_root_fp, df, stem, methods, holdout_txt = loaded

        features = self._Expand_feature_array(df, getattr(p, 'feature_array', ''))

        nominal = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
        if nominal:
            print('    ⚠️  nominal (class) features can not be correlated — skipped: %s' % ', '.join(nominal))
            features = [c for c in features if c not in nominal]

        if len(features) < 2:
            print('    ERROR: at least 2 numeric features are needed, found: %s' % features)
            return

        # Transformation only changes Pearson (Spearman is rank based, so any monotone transform leaves it
        # unchanged); standardisation (an affine rescaling) changes neither, so it is not applied.
        transform_dict = {}
        if 'pearson' in methods:
            try:
                df, transform_dict = apply_transformations(df, [f for f in features if not _is_spectral_col(f)],
                                                           getattr(p, 'transformation', 'default'), self.verbose)
            except (FileNotFoundError, ValueError) as e:
                print('    ERROR: %s' % e)
                return

        data = df[features].astype(float)

        # Pairwise sample counts, reported as the min - max over all pairs
        valid = data.notna().astype(int)
        n_pairs = valid.T.dot(valid).values[np.triu_indices(len(features), 1)]

        corr_D = {m: data.corr(method=m) for m in methods}

        # Labels: plot symbol label (fallback the column name), with the transform for Pearson
        symbols = self._Load_feature_symbols()
        transforms = {f: t for f, t in transform_dict.items() if t != 'linear'}
        labels = []
        for f in features:
            label = symbols.get(f, {}).get('label', f)
            if f in transforms:
                label = '%s(%s)' % (transforms[f], label)
            labels.append(label)

        ann = 'n=%d-%d pairwise  %s  %s' % (n_pairs.min(), n_pairs.max(), holdout_txt, stem)
        if transforms and len(methods) == 2:
            ann += '\nPearson on transformed values; Spearman unaffected (rank based)'

        colormap = str(getattr(p, 'colormap', 'default') or 'default').strip()
        if colormap.lower() == 'default':
            colormap = CORRELATION_COLORMAP

        show = getattr(p, 'show', True)
        save = getattr(p, 'save', False)
        plot_dir = self._Build_plot_output_path(project_root_fp) if save else None

        if self.verbose >= 1:
            for m in methods:
                print('\n    %s correlation (%d features):' % (m.capitalize(), len(features)))
                print(corr_D[m].round(2).to_string())

        if save:
            for m in methods:
                fpn = os.path.join(plot_dir, 'correlation_%s_%s.csv' % (m, stem))
                corr_D[m].to_csv(fpn, float_format='%.4f')
                if self.verbose >= 1:
                    print('    Table saved: %s' % fpn)

        if len(methods) == 2:
            self._Correlation_heatmap(corr_D['spearman'], corr_D['pearson'], labels, colormap,
                                      'Correlation: Spearman (lower) / Pearson (upper)', ann,
                                      show, save, plot_dir, 'correlation_spearman_pearson_%s.png' % stem)
        else:
            m = methods[0]
            self._Correlation_heatmap(corr_D[m], None, labels, colormap, '%s correlation' % m.capitalize(), ann,
                                      show, save, plot_dir, 'correlation_%s_%s.png' % (m, stem))

    # ------------------------------------------------------------------
    # Correlation spectrum
    # ------------------------------------------------------------------

    def _Plot_correlation_spectrum(self):
        '''Correlation of each indicator (or covariate) with every spectral band, plotted against wavelength.

        One line per indicator, one panel per method (Spearman, Pearson). The band with the strongest absolute
        correlation is marked per indicator. Spectral columns are the bands (wl_*/wn_*) or the derived columns of
        a preprocessed dataframe: derivatives (d<nm>, plotted at the midpoint wavelength), principal components
        (pc<n>), Ward clusters (wc<n>) or wavelet coefficients (wt<n>). Same input, holdout and pairwise
        handling as plot_correlation_matrix.
        '''
        p = self.process_S.process.parameters

        loaded = self._Load_correlation_input(p)
        if loaded is None:
            return
        project_root_fp, df, stem, methods, holdout_txt = loaded

        # Spectral columns: bands (wl_*/wn_*) or derived columns (d<nm>, pc<n>, wc<n>, wt<n>). A dataframe
        # with several kinds (e.g. a derivative appended to the bands) uses the last kind, i.e. the latest
        # preprocessing step.
        spectral_cols = [c for c in df.columns if _is_spectral_col(c)]
        if not spectral_cols:
            print('    ERROR: no spectral columns (wl_*, wn_*, d*, pc*, wc*, wt*) in the dataframe.')
            return
        kind = _Spectral_kind(spectral_cols[-1])
        band_cols = [c for c in spectral_cols if _Spectral_kind(c) == kind]
        skipped = len(spectral_cols) - len(band_cols)
        if skipped and self.verbose >= 1:
            print('    Note: %d spectral columns of another kind than "%s" are not plotted' % (skipped, kind))
        x_vals = [_col_to_index(c) for c in band_cols]

        if kind == 'band':
            domain, unit, _ = Parse_band_col(band_cols[0])
            x_label = '%s (%s)' % ('Wavelength' if domain == 'wl' else 'Wavenumber', unit)
        elif kind == 'd':
            x_label = 'Wavelength (nm), derivative midpoint'
        else:
            x_label = SPECTRAL_KIND_AXIS[kind]

        # Spectral signal named in the title: the preprocessing chain of a derived dataframe, else the signal type
        chain = [str(st.get('id', st.get('process', ''))) for st in self.companion_D.get('preprocessing_chain', [])]
        signal_txt = 'chain: %s' % '+'.join(chain) if chain else self.signal_label

        # Optional wavelength window
        band_min = getattr(p, 'band_min', None)
        band_max = getattr(p, 'band_max', None)
        keep = [i for i, x in enumerate(x_vals)
                if (band_min in (None, '', 0) or x >= float(band_min))
                and (band_max in (None, '', 0) or x <= float(band_max))]
        band_cols = [band_cols[i] for i in keep]
        x_vals = [x_vals[i] for i in keep]
        if len(band_cols) < 2:
            print('    ERROR: fewer than 2 bands inside band_min - band_max.')
            return

        indicators = [c for c in self._Parse_chemometrics_array(getattr(p, 'indicator_array', ''))]
        if not indicators:
            indicators = [c for c in df.columns if c not in CORRELATION_SKIP_COLS and not _is_spectral_col(c)
                          and pd.api.types.is_numeric_dtype(df[c])]
        missing = [c for c in indicators if c not in df.columns]
        if missing:
            print('    ⚠️  not in the dataframe — skipped: %s' % ', '.join(missing))
        nominal = [c for c in indicators if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
        if nominal:
            print('    ⚠️  nominal (class) features can not be correlated — skipped: %s' % ', '.join(nominal))
        indicators = [c for c in indicators if c in df.columns and c not in nominal]
        if not indicators:
            print('    ERROR: no numeric indicators to correlate.')
            return

        transform_dict = {}
        if 'pearson' in methods:
            try:
                df, transform_dict = apply_transformations(df, indicators, getattr(p, 'transformation', 'default'),
                                                           self.verbose)
            except (FileNotFoundError, ValueError) as e:
                print('    ERROR: %s' % e)
                return

        X = df[band_cols].astype(float)

        # corr_D[method]: DataFrame bands x indicators; each indicator uses the samples where it has a value
        corr_D = {}
        n_D = {}
        for m in methods:
            cols = {}
            for ind in indicators:
                y = df[ind].astype(float)
                ok = y.notna() & X.notna().all(axis=1)
                n_D[ind] = int(ok.sum())
                cols[ind] = X.loc[ok].corrwith(y.loc[ok], method=m) if n_D[ind] > 2 else pd.Series(np.nan, index=band_cols)
            corr_D[m] = pd.DataFrame(cols, index=band_cols)

        symbols = self._Load_feature_symbols()
        # Line colours: default = the plot symbol colour of each indicator (tab10 when it has none or a grey
        # placeholder); a colormap name colours the indicators along that ramp instead
        colormap = str(getattr(p, 'colormap', 'default') or 'default').strip()
        use_symbols = colormap.lower() == 'default'
        palette = (plt.get_cmap('tab10')(np.arange(10)) if use_symbols
                   else plt.get_cmap(colormap)(np.linspace(0, 1, max(len(indicators), 2))))

        show = getattr(p, 'show', True)
        save = getattr(p, 'save', False)
        plot_dir = self._Build_plot_output_path(project_root_fp) if save else None

        fig, axes = plt.subplots(len(methods), 1, figsize=(10, 3.8 * len(methods)), sharex=True, squeeze=False)

        for ax, m in zip(axes[:, 0], methods):
            ax.axhline(0, color='grey', linewidth=0.8)
            for k, ind in enumerate(indicators):
                sym = symbols.get(ind, {})
                color = palette[k % len(palette)]
                if use_symbols and sym.get('color') not in (None, 'grey'):
                    color = sym['color']
                label = sym.get('label', ind)
                if m == 'pearson' and transform_dict.get(ind, 'linear') != 'linear':
                    label = '%s(%s)' % (transform_dict[ind], label)
                r = corr_D[m][ind]
                ax.plot(x_vals, r.values, color=color, linewidth=1.5, marker='.' if len(x_vals) <= 30 else None,
                        label='%s  n=%d' % (label, n_D[ind]))
                if r.notna().any():
                    i_max = int(np.nanargmax(np.abs(r.values)))
                    ax.plot(x_vals[i_max], r.values[i_max], 'o', color=color, markersize=5)
                    ax.annotate('%g' % x_vals[i_max], (x_vals[i_max], r.values[i_max]), fontsize=7,
                                xytext=(3, 4), textcoords='offset points', color=color)
            ax.set_ylim(-1, 1)
            ax.set_ylabel('%s r' % m.capitalize())
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc='best')

        axes[-1, 0].set_xlabel(x_label)
        axes[0, 0].set_title('Correlation spectrum — %s  (%s, %s)' % (stem, holdout_txt, signal_txt),
                             fontsize=10)
        plt.tight_layout()

        if self.verbose >= 1:
            for m in methods:
                r = corr_D[m]
                best = pd.DataFrame({'band': r.abs().idxmax(), 'r': [r.loc[r[c].abs().idxmax(), c]
                                     if r[c].notna().any() else np.nan for c in r.columns]})
                print('\n    %s: strongest band per indicator\n%s' % (m.capitalize(), best.round(3).to_string()))

        if save:
            for m in methods:
                fpn = os.path.join(plot_dir, 'correlation_spectrum_%s_%s.csv' % (m, stem))
                corr_D[m].to_csv(fpn, float_format='%.4f')
                if self.verbose >= 1:
                    print('    Table saved: %s' % fpn)
            fpn = os.path.join(plot_dir, 'correlation_spectrum_%s_%s.png' % ('_'.join(methods), stem))
            fig.savefig(fpn, dpi=150, bbox_inches='tight')
            if self.verbose >= 1:
                print('    Plot saved: %s' % fpn)

        if show:
            plt.show()
        else:
            plt.close(fig)

    # ------------------------------------------------------------------
    # Group scatter (instrument / log / campaign comparison)
    # ------------------------------------------------------------------

    def _Group_styles(self, groups):
        '''Return {group: (color, marker)} for the sorted group values: colour slot i % 8, marker i % 12, so
        every group up to 24 gets its own combination.'''

        return {g: (GROUP_COLORS[i % len(GROUP_COLORS)], GROUP_MARKERS[i % len(GROUP_MARKERS)])
                for i, g in enumerate(groups)}

    def _Scatter_group(self, ax, x, y, censored, uncertain, color, marker):
        '''Draw one group: filled markers; hollow (same colour) where a value replaces a below-detection-limit
        recording (censored), hollow with a dashed edge where a value is uncertain (?value, or negative recording stored as
        absolute). The masks are already off when marking is not wanted. A thin surface ring separates overlapping
        filled markers.'''

        uncertain = uncertain & ~censored

        plain = ~(censored | uncertain)

        if plain.any():
            ax.scatter(x[plain], y[plain], s=40, color=color, marker=marker, edgecolors='white',
                       linewidths=0.6, alpha=0.85, zorder=3)

        if censored.any():
            ax.scatter(x[censored], y[censored], s=40, facecolors='none', edgecolors=color, marker=marker,
                       linewidths=1.2, alpha=0.85, zorder=3)

        if uncertain.any():
            ax.scatter(x[uncertain], y[uncertain], s=48, facecolors='none', edgecolors=color, marker=marker,
                       linewidths=1.2, linestyles=(0, (2, 1.5)), alpha=0.95, zorder=3)

    def _No_data_panel(self, ax, xlabel, ylabel):
        '''Panel without observations (e.g. a pair with no common values after the good-values screening):
        no axes scale, the labels kept and "no data" in the middle.'''

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center', va='center', fontsize=9, color='#555555')
        ax.set_title('n=0', fontsize=8, loc='right', color='#555555')

    def _Plot_group_scatter(self):
        '''Scatter plot of observations coloured/marked by a group column of a select_observations Parquet, to
        compare instruments (group_by serial_nr, default), observation logs, sampling logs, campaigns or datasets.

        plot_type indicator_scatter (default): every pair of indicator_array, x = first, y = second indicator; a
        group with a bias shows as a shifted cloud. plot_type strip: one panel per indicator, the values per group
        (jittered) with the group median as a bar. observation_log_array restricts the observations, e.g. to one
        site, so that a site effect is not read as an instrument bias. mark_below_dl draws values that replace a
        below-detection-limit recording as hollow markers, mark_uncertain draws uncertain values (?value, or negative recordings
        stored as absolute) hollow with a dashed edge. mean_detected draws, where below-detection-limit values are
        in the data, the mean of the detected values (not below DL) as a dashed line: strip per group, beside the
        median of all values; indicator_scatter one line per axis over all groups. log_scale uses log axes (values
        <= 0 are left out).
        '''
        p = self.process_S.process.parameters

        project_root_fp = str(getattr(p, 'project_root_fp', '') or '').strip()

        if not os.path.isabs(project_root_fp):
            project_root_fp = Get_project_path(self.project_root_FP, project_root_fp)

        if not os.path.exists(project_root_fp):
            print('    ERROR: project_root_fp not found: %s' % project_root_fp)
            return

        parquet_fpn = _resolve_dataframe(project_root_fp, getattr(p, 'dataframe', 'raw') or 'raw')

        if parquet_fpn is None:
            return

        df, units_D = Read_parquet_with_units(parquet_fpn)

        stem = os.path.splitext(os.path.basename(parquet_fpn))[0]

        group_by = str(getattr(p, 'group_by', 'serial_nr') or 'serial_nr').strip().lower()

        if group_by not in GROUP_BY_COLUMNS:
            print('    ERROR: group_by <%s> - use %s' % (group_by, ', '.join(GROUP_BY_COLUMNS)))
            return

        group_col = GROUP_BY_COLUMNS[group_by]

        if group_col not in df.columns:
            print('    ERROR: column %s not in %s - plot_group_scatter needs a select_observations Parquet'
                  % (group_col, os.path.basename(parquet_fpn)))
            return

        plot_type = str(getattr(p, 'plot_type', 'indicator_scatter') or 'indicator_scatter').strip().lower()

        if plot_type not in ('indicator_scatter', 'strip'):
            print('    ERROR: plot_type <%s> - use indicator_scatter or strip' % plot_type)
            return

        indicators = self._Parse_chemometrics_array(getattr(p, 'indicator_array', ''))

        if not indicators:
            indicators = [c for c in df.columns if BELOW_DL_PREFIX + c in df.columns]

        missing = [i for i in indicators if i not in df.columns]

        if missing:
            print('    ERROR: indicators not in %s: %s' % (os.path.basename(parquet_fpn), missing))
            return

        if plot_type == 'indicator_scatter' and len(indicators) < 2:
            print('    ERROR: indicator_scatter needs at least 2 indicators, got %s' % indicators)
            return

        # Styles from all groups in the file, so a filter never changes a group's colour/marker
        df[group_col] = df[group_col].fillna('none').astype(str)

        styles = self._Group_styles(sorted(df[group_col].unique()))

        logs = self._Parse_chemometrics_array(getattr(p, 'observation_log_array', ''))

        if logs:

            df = df[df['observation_log_name'].isin(logs) | df['observation_log_tag'].isin(logs)]

            if df.empty:
                print('    ERROR: no observations in observation_log_array %s' % logs)
                return

        def as_bool(name, default):
            value = getattr(p, name, default)
            if isinstance(value, str):
                return value.strip().lower() in ('true', '1', 'yes')
            return bool(value)

        mark_below_dl = as_bool('mark_below_dl', True)

        mark_uncertain = as_bool('mark_uncertain', True)

        mean_detected = as_bool('mean_detected', True)

        log_scale = as_bool('log_scale', False)

        symbols = self._Load_feature_symbols()

        def axis_label(ind):
            _, label, unit = self._Get_symbol(symbols, ind, units_D)
            unit = units_D.get(ind, '') if unit in ('', 'native') else unit
            return '%s [%s]' % (label, unit) if unit else label

        def flag_of(prefix, ind, frame):
            col = prefix + ind
            return frame[col].fillna(False).astype(bool).values if col in frame.columns else np.zeros(len(frame), bool)

        def censored_of(ind, frame):
            return flag_of(BELOW_DL_PREFIX, ind, frame)

        def uncertain_of(ind, frame):
            return flag_of(UNCERTAIN_PREFIX, ind, frame)

        detected_mean_style = dict(color='#222222', linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)

        mean_drawn = False

        groups = [g for g in styles if g in set(df[group_col])]

        counts = df[group_col].value_counts()

        if plot_type == 'indicator_scatter':

            pairs = [(a, b) for i, a in enumerate(indicators) for b in indicators[i + 1:]]

            n_cols = min(3, len(pairs))

            n_rows = ceil(len(pairs) / n_cols)

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 4.2 * n_rows), squeeze=False)

            for ax, (xi, yi) in zip(axes.flat, pairs):

                frame = df[df[xi].notna() & df[yi].notna()]

                if log_scale:
                    frame = frame[(frame[xi] > 0) & (frame[yi] > 0)]

                if frame.empty:
                    self._No_data_panel(ax, axis_label(xi), axis_label(yi))
                    continue

                cens_x, cens_y = censored_of(xi, frame), censored_of(yi, frame)

                cens = (cens_x | cens_y) if mark_below_dl else np.zeros(len(frame), bool)

                unc = (uncertain_of(xi, frame) | uncertain_of(yi, frame)) if mark_uncertain else np.zeros(len(frame), bool)

                for g in groups:

                    mask = (frame[group_col] == g).values

                    if mask.any():
                        color, marker = styles[g]
                        self._Scatter_group(ax, frame[xi].values[mask], frame[yi].values[mask], cens[mask],
                                            unc[mask], color, marker)

                # Mean of the detected values per axis (all groups), where below-DL values are in the data
                if mean_detected:

                    if cens_x.any() and (~cens_x).any():
                        ax.axvline(frame[xi].values[~cens_x].mean(), **detected_mean_style)
                        mean_drawn = True

                    if cens_y.any() and (~cens_y).any():
                        ax.axhline(frame[yi].values[~cens_y].mean(), **detected_mean_style)
                        mean_drawn = True

                ax.set_xlabel(axis_label(xi), fontsize=9)
                ax.set_ylabel(axis_label(yi), fontsize=9)

                if log_scale:
                    ax.set_xscale('log')
                    ax.set_yscale('log')

                ax.grid(True, color='#e6e6e6', linewidth=0.6, zorder=0)
                ax.tick_params(labelsize=8)
                ax.set_title('n=%d' % len(frame), fontsize=8, loc='right', color='#555555')

            for ax in list(axes.flat)[len(pairs):]:
                ax.set_visible(False)

        else:

            n_cols = min(3, len(indicators))

            n_rows = ceil(len(indicators) / n_cols)

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(max(4.6, 0.55 * len(groups) + 2) * n_cols,
                                                               4.2 * n_rows), squeeze=False)

            rng = np.random.default_rng(0)

            for ax, ind in zip(axes.flat, indicators):

                frame = df[df[ind].notna()]

                if log_scale:
                    frame = frame[frame[ind] > 0]

                if frame.empty:
                    self._No_data_panel(ax, '', axis_label(ind))
                    continue

                cens = censored_of(ind, frame)

                unc = uncertain_of(ind, frame) if mark_uncertain else np.zeros(len(frame), bool)

                for pos, g in enumerate(groups):

                    mask = (frame[group_col] == g).values

                    if not mask.any():
                        continue

                    color, marker = styles[g]

                    y = frame[ind].values[mask]

                    x = pos + rng.uniform(-0.25, 0.25, size=len(y))

                    g_cens = cens[mask]

                    self._Scatter_group(ax, x, y, g_cens if mark_below_dl else np.zeros(len(y), bool), unc[mask],
                                        color, marker)

                    ax.hlines(np.median(y), pos - 0.35, pos + 0.35, color='#222222', linewidth=2, zorder=4)

                    # Mean of the detected values of the group, where the group has below-DL values
                    if mean_detected and g_cens.any() and (~g_cens).any():
                        ax.hlines(y[~g_cens].mean(), pos - 0.35, pos + 0.35, **detected_mean_style)
                        mean_drawn = True

                ax.set_xticks(range(len(groups)))
                ax.set_xticklabels(groups, rotation=45, ha='right', fontsize=8)
                ax.set_xlim(-0.6, len(groups) - 0.4)
                ax.set_ylabel(axis_label(ind), fontsize=9)

                if log_scale:
                    ax.set_yscale('log')

                ax.grid(True, axis='y', color='#e6e6e6', linewidth=0.6, zorder=0)
                ax.tick_params(axis='y', labelsize=8)
                ax.set_title('n=%d' % len(frame), fontsize=8, loc='right', color='#555555')

            for ax in list(axes.flat)[len(indicators):]:
                ax.set_visible(False)

        # One legend for the figure: group (n observations), plus the hollow-marker key
        handles = [plt.Line2D([], [], linestyle='none', marker=styles[g][1], markersize=7, color=styles[g][0],
                              markeredgecolor='white', label='%s (%d)' % (g, counts.get(g, 0))) for g in groups]

        def any_flag(prefix):
            return any(df[c].any() for c in df.columns if c.startswith(prefix))

        if mark_below_dl and any_flag(BELOW_DL_PREFIX):
            handles.append(plt.Line2D([], [], linestyle='none', marker='o', markersize=7, markerfacecolor='none',
                                      markeredgecolor='#555555', label='below detection limit'))

        if mark_uncertain and any_flag(UNCERTAIN_PREFIX):
            # an empty scatter as legend key, as a Line2D marker cannot have a dashed edge
            handles.append(axes.flat[0].scatter([], [], s=48, facecolors='none', edgecolors='#555555', marker='o',
                                                linewidths=1.2, linestyles=(0, (2, 1.5)),
                                                label='uncertain (negative as absolute)'))

        if plot_type == 'strip':
            handles.append(plt.Line2D([], [], color='#222222', linewidth=2, label='median, all values'))

        if mean_drawn:
            handles.append(plt.Line2D([], [], **{k: v for k, v in detected_mean_style.items() if k != 'zorder'},
                                      label='mean, values above DL'))

        fig.legend(handles=handles, title=GROUP_BY_LABELS[group_by], loc='center left', bbox_to_anchor=(1.0, 0.5),
                   fontsize=8, title_fontsize=9, frameon=False)

        scope_txt = ', '.join(logs) if logs else 'all observation logs'

        fig.suptitle('%s by %s — %s' % ('Indicators' if plot_type == 'indicator_scatter' else 'Values',
                                        GROUP_BY_LABELS[group_by], scope_txt), fontsize=11)

        fig.text(0.01, 0.005, '%d observations  %s' % (len(df), stem), fontsize=7, color='#555555')

        plt.tight_layout(rect=(0, 0.02, 1, 0.96))

        if as_bool('save', False):

            plot_dir = self._Build_plot_output_path(project_root_fp)

            log_part = ('__' + re.sub(r'[^a-z0-9.-]+', '-', '+'.join(logs).lower()).strip('-')[:60]) if logs else ''

            fpn = os.path.join(plot_dir, 'group_%s_%s_%s%s.png' % (plot_type, group_by, stem, log_part))

            fig.savefig(fpn, dpi=150, bbox_inches='tight')

            if self.verbose >= 1:
                print('    Plot saved: %s' % fpn)

        if as_bool('show', True):
            plt.show()
        else:
            plt.close(fig)
