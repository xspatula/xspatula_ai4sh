'''
Machine learning process select_model_covariates (root machine_learning): selects the covariates of a model dataset
(e.g. a compile_model_data output) by their importance in one regressor, using the training samples only, and saves
a reduced dataset for regression_modeling.

The test samples (bool is_test column, else the hash holdout of test_size, as in regression_modeling) are never
used: every score is a repeated k-fold cross-validation (cv_folds x cv_repeats) inside the training samples, so the
test score of the following regression_modeling run stays independent of the selection.

Importance (importance):
- permutation (default): the drop in the r2 of the pooled out-of-fold predictions when a covariate is shuffled
  within each held-out fold (pooled like the score, never r2 per fold)
- model: |coefficient| (ols, huber, theil_sen), impurity importance (dectree, randfor) or PLS loadings, from a fit on
  all training samples; always >= 0, so only usable with iterate true

iterate:
- false: one pass, keep the covariates with a positive (permutation) importance
- true: backward elimination, the least important covariate dropped and the importance recomputed at every step,
  until stop_rule:
    cv_best (default)  the full path down to one covariate; the smallest set whose mean cross-validated r2 is within
                       one standard error of the best (one-standard-error rule)
    cv_max             the full path down to one covariate; the set with the highest mean cross-validated r2
    all_positive       stop as soon as every remaining covariate has a positive importance
    n_features         stop at n_features covariates

Score: per repeat, r2 of the pooled out-of-fold predictions of all training samples (as the k-fold r2 of
regression_modeling); its standard error from the squared errors of the samples, se = sd(e^2) / sqrt(n) / var(y).
Reported: the mean r2 and the mean se over the repeats.

The model is the regression_modeling model: the same regressor and hyper parameters (model_parameters_fp), the
numeric covariates standardised (CovariateBlocks), and the same indicator_transformation/standardisation.

Output: {output_name}.parquet + .json in project_root_fp, the input rows with the selected covariates only; the json
is the input companion with covariate_array replaced and a covariate_selection block (parameters, path, chosen).
Plot: cross-validated r2 (mean +- standard error) against the number of covariates, chosen set marked.

Created on 21 Dec 2026

@author: thomasgumbricht
'''

# Standard library imports
import os
import json

# Third-party imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline

# Application package imports
from src.lib.pilot import Get_project_path
from src.ai4sh.machine_learning_preprocess import (
    HOLDOUT_COLUMN, _resolve_input_parquet, _load_companion_json, _parse_array_param,
)
from src.ai4sh.machine_learning_model import (
    Process_regression_model, _build_regressor, _feature_importance, _Fitted_regressor, _DEFAULT_MODEL_PARAMS_FP,
)
from src.ai4sh.chemometrics import _load_transform_config, _DEFAULT_TRANSFORMATION_FPN, _DEFAULT_STANDARDISE_FPN
from src.ai4sh.ml_transformers import (Chain_to_steps, CovariateBlocks, Holdout_test_mask, IndicatorTransformer,
                                       Indicator_target_settings, RegressorFrame, Target_domain_mask)
from src.ai4sh.parquet_units import Read_parquet_with_units, Save_parquet_with_units

STOP_RULES = ('cv_best', 'cv_max', 'all_positive', 'n_features')

PERMUTATION_REPEATS = 5


def One_se_choice(path):
    '''Index in path of the smallest set whose mean cv r2 is within one standard error of the best.

    path: list of {n, mean, se}. Ties in n cannot occur (one covariate dropped per step).'''
    best = max(range(len(path)), key=lambda i: path[i]['mean'])
    limit = path[best]['mean'] - path[best]['se']
    ok = [i for i in range(len(path)) if path[i]['mean'] >= limit]
    return min(ok, key=lambda i: path[i]['n'])


class Process_select_model_covariates(Process_regression_model):
    '''select_model_covariates process (root machine_learning); reuses the settings helpers of regression_modeling.'''

    def _Sub_process(self, _):
        if self.process_S.process.process == 'select_model_covariates':
            self._Select_model_covariates()

    # ------------------------------------------------------------------ cross-validation

    def _Smc_cv(self, make_model, X, y, features):
        '''(mean, se, per-feature mean permutation importance or None) of a repeated k-fold cv on X[features].

        Per repeat: r2 of the pooled out-of-fold predictions, se from the per-sample squared errors (r2 of a fold of
        a few samples is too noisy to score on). Permutation importance, pooled the same way: in every fold each
        covariate of the held-out samples is shuffled (PERMUTATION_REPEATS times) and predicted; per repeat and
        shuffle, the r2 of the pooled permuted out-of-fold predictions; importance = the mean drop from the r2.'''
        n, k = len(y), len(features)
        pred = np.full((self.smc_repeats, n), np.nan)
        do_pi = self.smc_importance == 'permutation'
        pred_pi = np.full((self.smc_repeats, k, PERMUTATION_REPEATS, n), np.nan) if do_pi else None
        rng = np.random.default_rng(42)
        for i, (tr, te) in enumerate(self.smc_splits):
            model = make_model(features).fit(X.iloc[tr][features], y[tr])
            Xte = X.iloc[te][features]
            rep = i // self.smc_folds
            pred[rep, te] = model.predict(Xte)
            if do_pi:
                for j, col in enumerate(features):
                    for r in range(PERMUTATION_REPEATS):
                        Xp = Xte.copy()
                        Xp[col] = rng.permutation(Xp[col].values)
                        pred_pi[rep, j, r, te] = model.predict(Xp)
        sst = float(np.mean((y - y.mean()) ** 2))

        def r2_of(p):
            return 1.0 - float(np.mean((y - p) ** 2)) / sst if sst > 0 else 0.0

        r2, se = [], []
        for p in pred:
            e2 = (y - p) ** 2
            r2.append(r2_of(p))
            se.append(float(e2.std(ddof=1) / np.sqrt(n) / sst) if sst > 0 else 0.0)
        pi = None
        if do_pi:
            pi = np.array([np.mean([r2[rep] - r2_of(pred_pi[rep, j, r]) for rep in range(self.smc_repeats)
                                    for r in range(PERMUTATION_REPEATS)]) for j in range(k)])
        return float(np.mean(r2)), float(np.mean(se)), pi

    def _Smc_model_importance(self, make_model, X, y, features, regressor_key):
        '''Model importance from a fit on all training samples, in the order of features; None if unavailable.'''
        model = make_model(features).fit(X[features], y)
        imp = _feature_importance(_Fitted_regressor(model), regressor_key)
        if imp is None or len(np.ravel(imp)) != len(features):
            return None
        return np.ravel(np.asarray(imp, dtype=float))

    # ------------------------------------------------------------------ main

    def _Select_model_covariates(self):
        p = self.process_S.process.parameters

        project_root_fp = str(getattr(p, 'project_root_fp', '') or '').strip()
        if not os.path.isabs(project_root_fp):
            project_root_fp = Get_project_path(self.project_root_FP, project_root_fp)
        if not os.path.exists(project_root_fp):
            print('    ERROR: project_root_fp not found: %s' % project_root_fp)
            return

        dataframe_param = str(getattr(p, 'dataframe', '') or '').strip()
        indicator_array = _parse_array_param(getattr(p, 'indicator_array', []))
        covariate_array = _parse_array_param(getattr(p, 'covariate_array', [])) or ['all']
        regressor_key   = str(getattr(p, 'regressor', 'huber') or 'huber').strip().lower()
        model_params_param = str(getattr(p, 'model_parameters_fp', 'default') or 'default').strip()
        importance      = str(getattr(p, 'importance', 'permutation') or 'permutation').strip().lower()
        iterate         = bool(getattr(p, 'iterate', True))
        stop_rule       = str(getattr(p, 'stop_rule', 'cv_best') or 'cv_best').strip().lower()
        n_features      = int(getattr(p, 'n_features', 0) or 0)
        cv_folds        = int(getattr(p, 'cv_folds', 5) or 5)
        cv_repeats      = int(getattr(p, 'cv_repeats', 10) or 10)
        test_size       = float(getattr(p, 'test_size', 0.3) or 0.3)
        transformation_param  = str(getattr(p, 'indicator_transformation', 'none') or 'none').strip()
        standardisation_param = str(getattr(p, 'indicator_standardisation', 'none') or 'none').strip()
        show_plot       = bool(getattr(p, 'show_plot', True))
        save_plot       = bool(getattr(p, 'save_plot', True))
        output_name     = str(getattr(p, 'output_name', '') or '').strip()

        # ---- parameter checks ----
        if importance not in ('permutation', 'model'):
            print('    ERROR: importance must be permutation or model, not %s' % importance)
            return
        if stop_rule not in STOP_RULES:
            print('    ERROR: stop_rule must be one of %s, not %s' % (', '.join(STOP_RULES), stop_rule))
            return
        if not iterate and importance == 'model':
            print('    ERROR: iterate false keeps the covariates with a positive importance; model importance is '
                  'never negative - use importance permutation')
            return
        if iterate and importance == 'model' and stop_rule == 'all_positive':
            print('    ERROR: stop_rule all_positive needs importance permutation (model importance is never negative)')
            return
        if iterate and stop_rule == 'n_features' and n_features < 1:
            print('    ERROR: stop_rule n_features needs n_features >= 1')
            return
        if cv_folds < 2 or cv_repeats < 1:
            print('    ERROR: cv_folds must be >= 2 and cv_repeats >= 1')
            return
        if len(indicator_array) != 1:
            print('    ERROR: indicator_array must name exactly one indicator (the selection is per indicator)')
            return
        indicator = indicator_array[0]

        # ---- data ----
        try:
            parquet_fp = _resolve_input_parquet(project_root_fp, dataframe_param)
        except FileNotFoundError as e:
            print('    ERROR: %s' % e)
            return
        df, units_D = Read_parquet_with_units(parquet_fp)
        df = df.reset_index(drop=True)
        stem = os.path.splitext(os.path.basename(parquet_fp))[0]
        companion = _load_companion_json(project_root_fp, stem) or {}
        output_name = output_name or stem + '_sel'
        if output_name == stem:
            print('    ERROR: output_name must differ from the input dataframe (%s)' % stem)
            return

        if indicator not in df.columns:
            print('    ERROR: indicator "%s" not in %s' % (indicator, os.path.basename(parquet_fp)))
            return

        covariates = self._Covariates(df, units_D, companion, covariate_array, {})
        if covariates is None:
            return
        numeric_cov, nominal_cov = covariates
        if nominal_cov:
            print('    ERROR: nominal covariates are not supported by select_model_covariates: %s'
                  % ', '.join(nominal_cov))
            return
        numeric_cov = [c for c in numeric_cov if c != indicator]
        if len(numeric_cov) < 2:
            print('    ERROR: %d covariate(s) - nothing to select' % len(numeric_cov))
            return

        # ---- regressor and indicator settings, as regression_modeling ----
        model_params = self._Settings('regressor', model_params_param, _DEFAULT_MODEL_PARAMS_FP)
        if model_params is None:
            return
        hp = model_params.get(regressor_key, {}).get('hyper_parameters', {})
        regressor = _build_regressor(regressor_key, hp)
        if regressor is None:
            print('    ERROR: unknown or unavailable regressor %s' % regressor_key)
            return
        try:
            transformation_raw = _load_transform_config(self._Settings_fp(transformation_param),
                                                        _DEFAULT_TRANSFORMATION_FPN, self.verbose)
            standardise_raw    = _load_transform_config(self._Settings_fp(standardisation_param),
                                                        _DEFAULT_STANDARDISE_FPN, self.verbose, 'standardisation')
        except (FileNotFoundError, ValueError) as e:
            print('    ERROR: %s' % e)
            return
        transform, standardise = Indicator_target_settings(indicator, transformation_raw, standardise_raw)
        steps, _ = Chain_to_steps([], indicator, test_size)

        def make_model(features):
            blocks = CovariateBlocks(Pipeline(steps), tuple(features), (), {})
            model = Pipeline([('blocks', blocks), ('frame', RegressorFrame()), ('regressor', clone(regressor))])
            if transform != 'linear' or standardise:
                model = TransformedTargetRegressor(regressor=model, transformer=IndicatorTransformer(
                    transform, standardise), check_inverse=False)
            return model

        # ---- training samples only ----
        if HOLDOUT_COLUMN in df.columns and pd.api.types.is_bool_dtype(df[HOLDOUT_COLUMN]):
            test_rows = df[HOLDOUT_COLUMN].values.astype(bool)
            holdout_txt = '%s column' % HOLDOUT_COLUMN
        else:
            test_rows = Holdout_test_mask(df, test_size)[0]
            holdout_txt = 'hash holdout, test_size %g' % test_size
        y_all = df[indicator].values.astype(float)
        in_domain = Target_domain_mask(np.nan_to_num(y_all, nan=1.0), transform)
        train = (~test_rows & ~np.isnan(y_all) & in_domain & df[numeric_cov].notna().all(axis=1).values)
        n_train = int(train.sum())
        if n_train < 2 * cv_folds:
            print('    ERROR: %d training samples, too few for %d-fold cross-validation' % (n_train, cv_folds))
            return
        X = df.loc[train, numeric_cov].reset_index(drop=True)
        y = y_all[train]
        self.smc_folds = cv_folds
        self.smc_repeats = cv_repeats
        self.smc_importance = importance
        self.smc_splits = list(RepeatedKFold(n_splits=cv_folds, n_repeats=cv_repeats, random_state=42).split(X))

        print('    %s: %d covariates, %d training samples (%d test samples left out: %s), %s, %s importance, '
              '%d-fold x %d cv%s' % (indicator, len(numeric_cov), n_train, int(test_rows.sum()), holdout_txt,
                                     regressor_key, importance, cv_folds, cv_repeats,
                                     ', transform %s' % transform if transform != 'linear' else ''))

        # ---- selection ----
        def importance_of(features, pi):
            if importance == 'permutation':
                return pi
            return self._Smc_model_importance(make_model, X, y, features, regressor_key)

        current = list(numeric_cov)
        path = []
        mean, se, pi = self._Smc_cv(make_model, X, y, current)
        imp = importance_of(current, pi)
        if imp is None:
            print('    ERROR: %s has no model importance - use importance permutation' % regressor_key)
            return
        path.append({'step': 0, 'n': len(current), 'dropped': None, 'mean': mean, 'se': se,
                     'covariates': list(current), 'importance': dict(zip(current, np.round(imp, 5).tolist()))})

        if not iterate:
            kept = [c for c, v in zip(current, imp) if v > 0]
            if not kept:
                print('    ⚠️  no covariate has a positive permutation importance - the most important one is kept')
                kept = [current[int(np.argmax(imp))]]
            if len(kept) < len(current):
                mean, se, pi = self._Smc_cv(make_model, X, y, kept)
                path.append({'step': 1, 'n': len(kept), 'dropped': [c for c in current if c not in kept],
                             'mean': mean, 'se': se, 'covariates': kept,
                             'importance': dict(zip(kept, np.round(pi, 5).tolist())) if pi is not None else {}})
            chosen = len(path) - 1
        else:
            while len(current) > 1:
                if stop_rule == 'all_positive' and min(imp) > 0:
                    break
                if stop_rule == 'n_features' and len(current) <= n_features:
                    break
                drop = current[int(np.argmin(imp))]
                current = [c for c in current if c != drop]
                mean, se, pi = self._Smc_cv(make_model, X, y, current)
                imp = importance_of(current, pi)
                path.append({'step': len(path), 'n': len(current), 'dropped': drop, 'mean': mean, 'se': se,
                             'covariates': list(current), 'importance': dict(zip(current, np.round(imp, 5).tolist()))})
            if stop_rule == 'cv_best':
                chosen = One_se_choice(path)
            elif stop_rule == 'cv_max':
                chosen = max(range(len(path)), key=lambda i: path[i]['mean'])
            else:
                chosen = len(path) - 1

        # ---- report ----
        print('    step  n   cv r2 (mean ± se)   dropped')
        for i, s in enumerate(path):
            dropped = s['dropped'] if not isinstance(s['dropped'], list) else '%d with importance <= 0' % len(
                s['dropped'])
            print('    %s%3d %3d   %+.3f ± %.3f      %s' % ('*' if i == chosen else ' ', s['step'], s['n'],
                                                        s['mean'], s['se'], dropped or '-'))
        selected = path[chosen]['covariates']
        if max(s['mean'] for s in path) <= 0:
            print('    ⚠️  no covariate set has a positive cross-validated r2: the covariates do not predict %s better '
                  'than its mean in the training samples' % indicator)
        rule_txt = {'cv_best': ' (one-standard-error rule)', 'cv_max': ' (highest cv r2)'}.get(stop_rule, '')
        print('    * chosen: %d of %d covariates%s' % (len(selected), len(numeric_cov), rule_txt if iterate else ''))
        if self.verbose >= 1:
            print('      %s' % ', '.join(selected))

        # ---- save ----
        dropped_cols = [c for c in numeric_cov if c not in selected]
        out_df = df.drop(columns=dropped_cols)
        out_fpn = os.path.join(project_root_fp, output_name + '.parquet')
        Save_parquet_with_units(out_df, out_fpn, {c: u for c, u in units_D.items() if c not in dropped_cols})
        out_companion = dict(companion)
        out_companion['covariate_array'] = selected
        if isinstance(out_companion.get('features'), dict):
            out_companion['features'] = {c: v for c, v in out_companion['features'].items() if c in selected}
        out_companion['covariate_selection'] = {
            'process': 'select_model_covariates', 'input': stem, 'indicator': indicator, 'regressor': regressor_key,
            'hyper_parameters': hp, 'importance': importance, 'iterate': iterate,
            'stop_rule': stop_rule if iterate else None, 'n_features': n_features if stop_rule == 'n_features' else None,
            'cv_folds': cv_folds, 'cv_repeats': cv_repeats, 'transform': transform, 'n_train': n_train,
            'holdout': holdout_txt, 'path': path, 'chosen_step': path[chosen]['step'], 'selected': selected,
            'dropped': dropped_cols}
        with open(os.path.join(project_root_fp, output_name + '.json'), 'w') as fh:
            json.dump(out_companion, fh, indent=2, default=str)
        print('    Saved %s (%d covariates) + .json' % (out_fpn, len(selected)))

        if show_plot or save_plot:
            self._Smc_plot(path, chosen, indicator, regressor_key, importance, project_root_fp, output_name,
                           show_plot, save_plot)

    def _Smc_plot(self, path, chosen, indicator, regressor_key, importance, project_root_fp, output_name,
                  show_plot, save_plot):
        '''Cross-validated r2 (mean ± se) against the number of covariates, the chosen set marked.'''
        n = np.array([s['n'] for s in path])
        mean = np.array([s['mean'] for s in path])
        se = np.array([s['se'] for s in path])
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(n, mean, yerr=se, fmt='o-', color='steelblue', ecolor='lightsteelblue', capsize=3)
        ax.plot(n[chosen], mean[chosen], 'o', color='crimson', markersize=10, label='chosen (%d)' % n[chosen])
        ax.axhline(0, color='grey', lw=0.8, ls=':')
        ax.set_xlabel('number of covariates')
        ax.set_ylabel('cross-validated r², training samples')
        ax.set_title('%s — %s, %s importance' % (indicator, regressor_key, importance), fontsize=10)
        ax.invert_xaxis()
        ax.legend(fontsize=8)
        fig.tight_layout()
        if save_plot:
            plot_dir = os.path.join(project_root_fp, 'plot')
            os.makedirs(plot_dir, exist_ok=True)
            fp = os.path.join(plot_dir, output_name + '_selection.png')
            fig.savefig(fp, dpi=150, bbox_inches='tight')
            if self.verbose >= 1:
                print('    Saved: %s' % fp)
        if show_plot:
            plt.show()
        plt.close(fig)
