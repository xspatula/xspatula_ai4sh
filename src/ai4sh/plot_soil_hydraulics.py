'''
Plot process plot_soil_hydraulics (root plot): figures of the soil_water_capacity output
(src/ai4sh/calculate_soil_hydraulics.py), modelled on BEST_calc/SwedenInfiltration.pptx.

plot_type (array; empty = all):
- legend             the sample colours on their own (figure sized to the number of samples)
- texture_triangle   USDA texture triangle (sand vs clay), one point per test
- infiltration       cumulative infiltration (cm) vs time (s), points + Philip two-term fit
- ksat_histogram     frequency of BEST Ksat (m/day), bars stacked by sample
- ksat_ptf           BEST Ksat vs euptfv2 Ksat with 5-95 % bars, 1:1 line
- retention          log10|h| (m) vs water content, BEST curves with the Monte Carlo band, field capacity (blue) and
                     wilting point (red) lines; optional euptfv2 curves (ptf_curves, dotted)
- fc_wp_ptf          theta at field capacity (circles) and wilting point (squares), BEST vs euptfv2
- paw                plant available water per test, BEST (solid) vs euptfv2 AWC (hatched), 5-95 % bars

Every sample (test) has its own colour from the matplotlib colormap (parameter colormap, default jet), the same in
all plots. sample_legend: first (default; legend beside the first plot), all, or none. Tests with status uncertain
(short Beerkan tests) are drawn hollow when mark_uncertain is true; tests without a BEST fit (status partial/failed)
are drawn as crosses with a dotted two-term line and marked † in the legend.

Created on 17 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import json
import math
import os

# Third-party imports
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Application package imports
from src.lib.pilot import Get_project_path

PLOT_TYPES = ('legend', 'texture_triangle', 'infiltration', 'ksat_histogram', 'ksat_ptf', 'retention', 'fc_wp_ptf',
              'paw')

DEFAULT_COLORMAP = 'jet'

COLOR_FC = '#2563eb'         # blue line, field capacity

COLOR_WP = '#dc2626'         # red line, wilting point

# USDA texture classes as polygons in (sand %, clay %)
USDA_CLASSES_D = {
    'S': [(85, 0), (100, 0), (90, 10)],
    'LS': [(70, 0), (85, 0), (90, 10), (85, 15)],
    'SL': [(50, 0), (70, 0), (85, 15), (80, 20), (52, 20), (52, 7), (43, 7)],
    'L': [(43, 7), (52, 7), (52, 20), (45, 27), (23, 27)],
    'SiL': [(20, 0), (50, 0), (43, 7), (23, 27), (0, 27), (0, 12), (8, 12)],
    'Si': [(0, 0), (20, 0), (8, 12), (0, 12)],
    'SCL': [(52, 20), (80, 20), (65, 35), (45, 35), (45, 27)],
    'cL': [(20, 27), (45, 27), (45, 40), (20, 40)],
    'SiCL': [(0, 27), (20, 27), (20, 40), (0, 40)],
    'SC': [(45, 35), (65, 35), (45, 55)],
    'SiC': [(0, 40), (20, 40), (0, 60)],
    'C': [(20, 40), (45, 40), (45, 55), (0, 100), (0, 60)],
}


def Sample_colors(labels, colormap=DEFAULT_COLORMAP):
    '''{label: RGBA} evenly spread over the colormap, in the order of labels; unknown colormap -> jet.'''

    try:
        cmap = matplotlib.colormaps[colormap]

    except KeyError:

        print('    ⚠️  Unknown colormap <%s>, %s used' % (colormap, DEFAULT_COLORMAP))

        cmap = matplotlib.colormaps[DEFAULT_COLORMAP]

    n = len(labels)

    positions = np.linspace(0.0, 1.0, n) if n > 1 else [0.5]

    return {label: cmap(pos) for label, pos in zip(labels, positions)}


class Plot_soil_hydraulics_mixin:
    '''plot_soil_hydraulics process; mixin of Process_plot.'''

    def _Plot_soil_hydraulics(self):

        p = self.process_S.process.parameters

        root = getattr(p, 'project_root_fp', '') or './project_soil_hydraulics/data'

        if not os.path.isabs(root):
            root = Get_project_path(self.project_root_FP, root)

        name = getattr(p, 'dataframe', '') or ''

        stem = os.path.join(root, name)

        if not name or not os.path.exists('%s.parquet' % stem):

            print('    ❌ ERROR: soil_water_capacity output not found: %s.parquet (set dataframe to the output_name)'
                  % stem)

            return

        df = pd.read_parquet('%s.parquet' % stem)

        curves = pd.read_parquet('%s_curves.parquet' % stem) if os.path.exists('%s_curves.parquet' % stem) \
            else pd.DataFrame()

        infil = pd.read_parquet('%s_infiltration.parquet' % stem) if os.path.exists(
            '%s_infiltration.parquet' % stem) else pd.DataFrame()

        sidecar_D = {}

        if os.path.exists('%s.json' % stem):

            with open('%s.json' % stem) as f:
                sidecar_D = json.load(f)

        plot_types = self._Parse_chemometrics_array(getattr(p, 'plot_type', '')) or list(PLOT_TYPES)

        unknown = [t for t in plot_types if t not in PLOT_TYPES]

        if unknown:
            print('    ⚠️  Unknown plot_type %s (available: %s)' % (unknown, ', '.join(PLOT_TYPES)))

        colormap = str(getattr(p, 'colormap', '') or '').strip()

        if colormap.lower() in ('', 'default'):
            colormap = DEFAULT_COLORMAP

        sample_legend = str(getattr(p, 'sample_legend', 'first') or 'first').strip().lower()

        if sample_legend not in ('first', 'all', 'none'):

            print('    ⚠️  sample_legend must be first, all or none, not <%s>: first used' % sample_legend)

            sample_legend = 'first'

        mark_uncertain = self._Swc_bool('mark_uncertain', True)

        uncertain_D = dict(zip(df['label'], (df['status'] == 'uncertain') & mark_uncertain))

        no_fit_D = dict(zip(df['label'], df['status'].isin(['partial', 'failed'])))

        self.swc_D = {'df': df, 'curves': curves, 'infil': infil, 'sidecar': sidecar_D, 'name': name,
                      'colors': Sample_colors(list(df['label']), colormap), 'uncertain': uncertain_D, 'no_fit': no_fit_D,
                      'show': self._Swc_bool('show', True), 'save': self._Swc_bool('save', True),
                      'plot_dir': os.path.join(root, 'plot')}

        first = True

        for plot_type in plot_types:

            if plot_type not in PLOT_TYPES:
                continue

            fig = getattr(self, '_Swc_%s' % plot_type)()

            if fig is None:
                continue

            if plot_type != 'legend' and (sample_legend == 'all' or (sample_legend == 'first' and first)):
                self._Swc_add_sample_legend(fig.axes[0])

            if plot_type != 'legend':
                first = False

            self._Swc_finish(fig, plot_type)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _Swc_bool(self, key, default):

        value = getattr(self.process_S.process.parameters, key, default)

        if isinstance(value, str):
            return value.strip().lower() in ('true', '1', 'yes', 't')

        return bool(default if value is None else value)

    def _Swc_finish(self, fig, plot_type):

        if self.swc_D['save']:

            os.makedirs(self.swc_D['plot_dir'], exist_ok=True)

            fpn = os.path.join(self.swc_D['plot_dir'], '%s_%s.png' % (self.swc_D['name'], plot_type))

            fig.savefig(fpn, dpi=200, bbox_inches='tight')

            print('    Saved: %s' % fpn)

        if self.swc_D['show']:
            plt.show()

        plt.close(fig)

    def _Swc_color(self, label):

        return self.swc_D['colors'].get(label, (0.4, 0.4, 0.4, 1.0))

    def _Swc_sample_handles(self, labels=None):
        '''Legend handles, one per sample (hollow = short test).'''

        labels = labels if labels is not None else list(self.swc_D['colors'])

        handles = []

        for label in labels:

            color = self._Swc_color(label)

            hollow = self.swc_D['uncertain'].get(label, False)

            no_fit = self.swc_D['no_fit'].get(label, False)

            handles.append(Line2D([], [], marker='x' if no_fit else 'o', ls='', ms=7, markeredgecolor=color,
                                  markeredgewidth=1.5, markerfacecolor='none' if hollow else color,
                                  label='%s%s' % (label, ' †' if no_fit else ' *' if hollow else '')))

        return handles

    def _Swc_legend_title(self):

        notes = (['* short test'] if any(self.swc_D['uncertain'].values()) else []) + \
                (['† no BEST fit'] if any(self.swc_D['no_fit'].values()) else [])

        return 'sample' + (' (%s)' % ', '.join(notes) if notes else '')

    def _Swc_add_sample_legend(self, ax):
        '''Sample legend outside the right edge of ax (keeps an existing legend).'''

        old = ax.get_legend()

        if old is not None:
            ax.add_artist(old)

        title = self._Swc_legend_title()

        ax.legend(handles=self._Swc_sample_handles(), loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False,
                  fontsize=7, title=title, title_fontsize=8, ncol=1 if len(self.swc_D['colors']) <= 25 else 2)

    def _Swc_square_axes(self, ax, vmax, xlabel, ylabel):

        ax.plot([0, vmax], [0, vmax], '--', color='black', lw=1.2)

        ax.set_xlim(0, vmax)

        ax.set_ylim(0, vmax)

        ax.set_aspect('equal')

        ax.set_xlabel(xlabel, fontweight='bold')

        ax.set_ylabel(ylabel, fontweight='bold')

    def _Swc_err(self, row, prefix):
        '''Asymmetric error [[lo], [hi]] of one row from {prefix}_p05/_p95; None if missing.'''

        lo, hi = '%s_p05' % prefix, '%s_p95' % prefix

        if lo not in row or hi not in row or pd.isna(row[lo]) or pd.isna(row[hi]):
            return None

        return [[max(0.0, row[prefix] - row[lo])], [max(0.0, row[hi] - row[prefix])]]

    def _Swc_scatter(self, ax, df, x, y, marker, xerr_prefix=None, yerr_prefix=None, size=60):
        '''One point per test in its sample colour, with 5-95 % bars; uncertain tests hollow.'''

        for _, r in df.iterrows():

            color = self._Swc_color(r['label'])

            if xerr_prefix or yerr_prefix:
                ax.errorbar(r[x], r[y], xerr=self._Swc_err(r, xerr_prefix) if xerr_prefix else None,
                            yerr=self._Swc_err(r, yerr_prefix) if yerr_prefix else None, fmt='none', ecolor=color,
                            elinewidth=0.8, alpha=0.6)

            hollow = self.swc_D['uncertain'].get(r['label'], False)

            if self.swc_D['no_fit'].get(r['label'], False):

                ax.scatter(r[x], r[y], s=size, marker='x', c=[color], linewidths=2.0, zorder=3)

                continue

            ax.scatter(r[x], r[y], s=size, marker=marker, edgecolors=[color], linewidths=1.5,
                       facecolors='none' if hollow else [color[:3] + (0.6,)], zorder=3)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def _Swc_legend(self):
        '''The sample colours on their own; figure size fitted to the number of samples.'''

        labels = list(self.swc_D['colors'])

        if not labels:
            return None

        ncol = 1 if len(labels) <= 20 else int(math.ceil(len(labels) / 20.0))

        rows = int(math.ceil(len(labels) / float(ncol)))

        width = ncol * (0.6 + 0.075 * max(len(lab) for lab in labels))

        fig = plt.figure(figsize=(max(1.5, width), 0.24 * rows + 0.5))

        title = self._Swc_legend_title()

        fig.legend(handles=self._Swc_sample_handles(labels), loc='center', ncol=ncol, frameon=False, fontsize=8,
                   title=title, title_fontsize=9)

        return fig

    def _Swc_texture_triangle(self):

        df = self.swc_D['df'].dropna(subset=['USSAND', 'USCLAY'])

        fig, ax = plt.subplots(figsize=(5.5, 5))

        for cls, poly in USDA_CLASSES_D.items():

            xy = np.array(poly + [poly[0]], dtype=float)

            ax.plot(xy[:, 0], xy[:, 1], '-', color='black', lw=1.2)

            cx, cy = np.mean(np.array(poly, dtype=float), axis=0)

            ax.text(cx, cy, cls, ha='center', va='center', fontsize=9, fontweight='bold')

        self._Swc_scatter(ax, df, 'USSAND', 'USCLAY', 'o')

        ax.set_xlim(0, 100)

        ax.set_ylim(0, 100)

        ax.set_aspect('equal')

        ax.set_xlabel('Sand fraction [%]', fontweight='bold')

        ax.set_ylabel('Clay fraction [%]', fontweight='bold')

        ax.set_title('USDA texture (sand > 0.05 mm)', fontsize=10)

        return fig

    def _Swc_infiltration(self):

        infil, df = self.swc_D['infil'], self.swc_D['df']

        if infil.empty:

            print('    ⚠️  No infiltration data')

            return None

        fig, ax = plt.subplots(figsize=(5, 5))

        for label, g in infil.groupby('label', sort=False):

            color = self._Swc_color(label)

            hollow = self.swc_D['uncertain'].get(label, False)

            no_fit = self.swc_D['no_fit'].get(label, False)

            if no_fit:
                ax.plot(g['t_s'], g['I_mm'] / 10.0, 'x', ms=6, mew=2.0, color=color)

            else:
                ax.plot(g['t_s'], g['I_mm'] / 10.0, 'o', ms=5, markeredgecolor=color,
                        markerfacecolor='none' if hollow else color)

            r = df[df['label'] == label]

            if r.empty or pd.isna(r['two_term_a_mm_s05'].iloc[0]):
                continue

            a, b = r['two_term_a_mm_s05'].iloc[0], r['two_term_b_mm_s'].iloc[0]

            tt = np.linspace(0, g['t_s'].max() * 1.1, 100)

            ax.plot(tt, (a * np.sqrt(tt) + b * tt) / 10.0, ':' if no_fit else '--' if hollow else '-', color=color,
                    lw=1.5)

        ax.set_xlim(left=0)

        ax.set_ylim(bottom=0)

        ax.set_xlabel('time [sec]', fontweight='bold')

        ax.set_ylabel('cumulative infiltration [cm]', fontweight='bold')

        return fig

    def _Swc_ksat_histogram(self):

        df = self.swc_D['df']

        df = df.dropna(subset=['best_ks']) if 'best_ks' in df else df.iloc[0:0]

        if df.empty:

            print('    ⚠️  No BEST Ksat')

            return None

        width = float(getattr(self.process_S.process.parameters, 'ksat_bin_width', 2) or 2)

        edges = np.arange(0, math.ceil(df['best_ks'].max() / width) * width + width, width)

        counts, edges = np.histogram(df['best_ks'], bins=edges)

        fig, ax = plt.subplots(figsize=(5, 5))

        # Each test is one block (1/n) of its bin, stacked in sample order
        bottom = np.zeros(len(edges) - 1)

        step = 1.0 / len(df)

        for _, r in df.iterrows():

            i = min(int(np.searchsorted(edges, r['best_ks'], side='right')) - 1, len(edges) - 2)

            hollow = self.swc_D['uncertain'].get(r['label'], False)

            color = self._Swc_color(r['label'])

            ax.bar(edges[i], step, width=width, bottom=bottom[i], align='edge', edgecolor=color,
                   facecolor='none' if hollow else color[:3] + (0.75,), lw=1.2, hatch='///' if hollow else None)

            bottom[i] += step

        ax.stairs(counts / counts.sum(), edges, color='black', lw=1.5)

        ax.set_xlim(0, edges[-1])

        ax.set_ylim(bottom=0)

        ax.set_xlabel('K$_{sat}$ [m/day]', fontweight='bold')

        ax.set_ylabel('frequency [-]', fontweight='bold')

        return fig

    def _Swc_ksat_ptf(self):

        df = self.swc_D['df']

        if 'ptf_ks' not in df or 'best_ks' not in df:

            print('    ⚠️  ksat_ptf needs BEST and euptfv2 Ksat (run soil_water_capacity with ptf euptfv2)')

            return None

        df = df.dropna(subset=['ptf_ks', 'best_ks'])

        fig, ax = plt.subplots(figsize=(5, 5))

        self._Swc_scatter(ax, df, 'ptf_ks', 'best_ks', 'D', xerr_prefix='ptf_ks', yerr_prefix='best_ks')

        vmax = max(df[[c for c in ('best_ks_p95', 'ptf_ks_p95', 'best_ks', 'ptf_ks') if c in df]].max()) * 1.1

        self._Swc_square_axes(ax, math.ceil(vmax), 'PTF predicted K$_{sat}$ [m/day]', 'measured K$_{sat}$ [m/day]')

        return fig

    def _Swc_retention(self):

        curves = self.swc_D['curves']

        if curves.empty:

            print('    ⚠️  No retention curves')

            return None

        side = self.swc_D['sidecar']

        fc_m = side.get('field_capacity_head_cm', 330) / 100.0

        wp_m = side.get('wilting_point_head_cm', 15000) / 100.0

        fig, ax = plt.subplots(figsize=(5, 5.5))

        for label, g in curves[curves['source'] == 'best'].groupby('label', sort=False):

            color = self._Swc_color(label)

            y = np.log10(g['h_m'])

            if 'theta_p05' in g and g['theta_p05'].notna().any():
                ax.fill_betweenx(y, g['theta_p05'], g['theta_p95'], color=color, alpha=0.12, lw=0)

            ax.plot(g['theta'], y, '--' if self.swc_D['uncertain'].get(label, False) else '-', color=color, lw=1.2)

        handles = [Line2D([], [], color='black', lw=1.2, label='BEST (band: Monte Carlo 5-95 %)')]

        if self._Swc_bool('ptf_curves', False):

            for label, g in curves[curves['source'] == 'euptfv2'].groupby('label', sort=False):
                ax.plot(g['theta'], np.log10(g['h_m']), ':', color=self._Swc_color(label), lw=1.0)

            handles.append(Line2D([], [], color='black', ls=':', lw=1.0, label='euptfv2'))

        ax.axhline(math.log10(fc_m), color=COLOR_FC, lw=2.5, alpha=0.6)

        ax.axhline(math.log10(wp_m), color=COLOR_WP, lw=2.5, alpha=0.6)

        handles += [Line2D([], [], color=COLOR_FC, lw=2.5, alpha=0.6, label='field capacity'),
                    Line2D([], [], color=COLOR_WP, lw=2.5, alpha=0.6, label='wilting point')]

        ax.set_ylim(-2, 3)

        theta_max = curves[[c for c in ('theta', 'theta_p95') if c in curves]].max().max()

        ax.set_xlim(0, max(0.6, math.ceil(theta_max * 10.0) / 10.0))

        ax.set_xlabel('Water content [m$^3$ m$^{-3}$]', fontweight='bold')

        ax.set_ylabel('log$_{10}$ |h| [m]', fontweight='bold')

        ax.legend(handles=handles, frameon=False, fontsize=7, loc='upper right')

        return fig

    def _Swc_fc_wp_ptf(self):

        df = self.swc_D['df']

        if 'ptf_fc' not in df or 'best_fc' not in df:

            print('    ⚠️  fc_wp_ptf needs BEST and euptfv2 FC/WP (run soil_water_capacity with ptf euptfv2)')

            return None

        fig, ax = plt.subplots(figsize=(5, 5))

        for key, marker in (('fc', 'o'), ('wp', 's')):

            d = df.dropna(subset=['ptf_%s' % key, 'best_%s' % key])

            self._Swc_scatter(ax, d, 'ptf_%s' % key, 'best_%s' % key, marker, xerr_prefix='ptf_%s' % key,
                              yerr_prefix='best_%s' % key)

        cols = [c for c in df.columns if c.startswith(('best_fc', 'ptf_fc'))]

        vmax = max(0.3, math.ceil(df[cols].max().max() * 10.0) / 10.0)

        self._Swc_square_axes(ax, vmax, r'$\theta$ PTF predicted [m$^3$ m$^{-3}$]',
                              r'$\theta$ from infiltration [m$^3$ m$^{-3}$]')

        ax.legend(handles=[Line2D([], [], marker='o', ls='', color='black', mfc='none', label='field capacity'),
                           Line2D([], [], marker='s', ls='', color='black', mfc='none', label='wilting point')],
                  frameon=False, fontsize=8, loc='upper left')

        return fig

    def _Swc_paw(self):

        df = self.swc_D['df']

        if 'best_paw' not in df:

            print('    ⚠️  No BEST plant available water')

            return None

        df = df.dropna(subset=['best_paw']).reset_index(drop=True)

        y = np.arange(len(df))

        fig, ax = plt.subplots(figsize=(6, 0.35 * len(df) + 1.5))

        has_ptf = 'ptf_awc' in df

        h = 0.38 if has_ptf else 0.7

        for i, r in df.iterrows():

            color = self._Swc_color(r['label'])

            ax.barh(y[i] - (h / 2 if has_ptf else 0), r['best_paw'], height=h, color=color, alpha=0.75,
                    xerr=self._Swc_err(r, 'best_paw'), ecolor='black', capsize=2)

            if has_ptf and not pd.isna(r['ptf_awc']):
                ax.barh(y[i] + h / 2, r['ptf_awc'], height=h, facecolor='none', edgecolor=color, hatch='///',
                        xerr=self._Swc_err(r, 'ptf_awc'), ecolor='black', capsize=2)

        labels = [('%s *' % lab) if self.swc_D['uncertain'].get(lab, False) else lab for lab in df['label']]

        ax.set_yticks(y, labels, fontsize=8)

        ax.invert_yaxis()

        ax.set_xlabel('Plant available water [m$^3$ m$^{-3}$]', fontweight='bold')

        handles = [Patch(facecolor='grey', alpha=0.75, label='BEST (Monte Carlo 5-95 %)')]

        if has_ptf:
            handles.append(Patch(facecolor='none', edgecolor='grey', hatch='///', label='euptfv2 (5-95 %)'))

        note = '* short Beerkan test, uncertain' if any(self.swc_D['uncertain'].values()) else None

        ax.legend(handles=handles, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12),
                  ncol=2, title=note, title_fontsize=8)

        return fig
