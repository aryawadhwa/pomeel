"""
Econometric & Behavioral Audit Suite:
1. Weighted prevalence and standardized probability contrasts
2. Weighted logit gap decomposition and reference-model sensitivity
3. Subgroup Heterogeneity, Carded Sub-Cohort Isolation & Covariate / Age Sensitivity
4. 2024 Digital Connectivity Tracker Deep-Dive (Smartphone con9, English SMS con15, PIN con19),
   Intensive-Margin Payment Frequency (fin25e3), Merchant Refusal Logit (fin25e4==1),
   and Cash-Reliant Behavioral Archetypes.
"""

import os
import warnings
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import shap

from models import development_cv_folds, make_xgb_classifier, paired_weighted_intervals, score_development_folds
from preprocessor import TRACKER_ITEMS, TRACKER_SKILL_ROUTES, WAGE_CHANNEL_LABELS, tracker_response_states

from survey_inference import respondent_se, weighted_logit_summary

warnings.filterwarnings('ignore')

CORE_GLM_FEATURES: List[str] = [
    'age',
    'female',
    'educ',
    'inc_q',
    'is_urban',
    'emp_in',
    'wage_cash',
    'wage_bank',
    'gov_bank',
    'ag_cash',
    'has_debit_card',
    'saved_any',
    'borrowed_any',
    'emergency_possible',
    'emergency_not_difficult',
]


def _fit_weighted_logit_ame(df: pd.DataFrame, feature_cols: List[str], target_col: str = 'no_digital_merchant_payment') -> pd.DataFrame:
    """Standardize weighted logits over the estimation sample's covariates."""
    wage_factors = {1: 'wage_bank', 2: 'wage_cash', 3: 'wage_other'}
    use_wage_factor = {'wage_bank', 'wage_cash'}.issubset(feature_cols)
    if use_wage_factor:
        df = df.loc[df['wage_channel_code'].isin([1, 2, 3, 4])]
        if not df['wage_channel_code'].eq(4).any():
            raise ValueError('Full-cohort wage contrasts require a no-wage reference group')
        feature_cols = [col for col in feature_cols if col not in wage_factors.values()]

    active_cols = [
        c for c in feature_cols
        if df[c].nunique() > 1 and (df[c].nunique() > 2 or int(df[c].value_counts().min()) >= 10)
    ]
    model_data = df[active_cols].astype(float).copy()
    categorical = {}
    for feature in ('educ', 'inc_q'):
        if feature in model_data:
            codes = model_data.pop(feature).astype(int)
            reference, *levels = sorted(codes.unique())
            columns = [f'{feature}_{level}_vs_{reference}' for level in levels]
            categorical[feature] = columns
            for level, col in zip(levels, columns):
                model_data[col] = (codes == level).astype(float)
    if use_wage_factor:
        categorical['wage_channel'] = []
        for code, col in wage_factors.items():
            member = df['wage_channel_code'].eq(code)
            if member.any():
                model_data[col] = member.astype(float)
                categorical['wage_channel'].append(col)

    design = sm.add_constant(model_data, has_constant='add')
    x = design.to_numpy()
    y = df[target_col].to_numpy(dtype=float)
    w = df['wgt'].to_numpy(dtype=float)
    if not (np.isfinite(w) & (w > 0)).all():
        raise ValueError('Standardization requires finite positive survey weights')
    waves = df['survey_wave'].to_numpy() if 'survey_wave' in df else np.zeros(len(df))
    beta = sm.GLM(y, x, family=sm.families.Binomial(), freq_weights=w).fit().params
    eta = x @ beta
    p = expit(eta)
    slope = p * (1 - p)
    information = x.T @ ((w * slope)[:, None] * x)
    scores = (w * (y - p))[:, None] * x
    rows = []

    for col in model_data:
        j = design.columns.get_loc(col)
        if col == 'age':
            individual = beta[j] * slope
            gradient = beta[j] * (slope * (1 - 2 * p))[:, None] * x
            gradient[:, j] += slope
        else:
            indicators = next((cols for cols in categorical.values() if col in cols), [col])
            x0 = x.copy()
            x0[:, design.columns.get_indexer(indicators)] = 0
            x1 = x0.copy()
            x1[:, j] = 1
            p0, p1 = expit(x0 @ beta), expit(x1 @ beta)
            individual = p1 - p0
            gradient = (p1 * (1 - p1))[:, None] * x1 - (p0 * (1 - p0))[:, None] * x0

        estimate = np.average(individual, weights=w)
        # Include uncertainty in both the logit fit and the standardization averages.
        gradient_mean = np.average(gradient, axis=0, weights=w)
        influence = scores @ np.linalg.solve(information, gradient_mean)
        influence += w * (individual - estimate) / w.sum()
        se = respondent_se(influence, waves)
        z = estimate / se
        half_width = norm.ppf(0.975) * se
        rows.append((col, estimate, se, z, 2 * norm.sf(abs(z)), estimate - half_width, estimate + half_width))

    return pd.DataFrame(rows, columns=['Feature', 'AME_dy_dx', 'Std_Err', 'z', 'p_value', 'CI_Low', 'CI_High'])


def run_weighted_prevalence(capable_df: pd.DataFrame, output_dir: str = 'figures') -> pd.DataFrame:
    """Estimate domain rates and a between-wave difference with approximate intervals."""
    target = 'no_digital_merchant_payment'
    summaries = []
    for label, group in [('Pooled', capable_df), *capable_df.groupby('survey_wave', sort=True)]:
        w = group['wgt'].to_numpy(dtype=float)
        y = group[target].to_numpy(dtype=float)
        rate = np.average(y, weights=w)
        influence = w * (y - rate) / w.sum()
        se = respondent_se(influence, group['survey_wave'].to_numpy())
        summaries.append((str(label), len(group), int(y.sum()), w.sum(), w.sum() ** 2 / (w @ w), rate, se))

    table = pd.DataFrame(summaries, columns=['Population', 'N', 'N_No_Digital_Payment', 'Weight_Sum', 'Kish_Effective_N', 'Estimate', 'SE_Approx'])
    wave_rows = table.set_index('Population')
    if {'2021', '2024'}.issubset(wave_rows.index):
        difference = wave_rows.loc['2024', 'Estimate'] - wave_rows.loc['2021', 'Estimate']
        se = np.hypot(wave_rows.loc['2024', 'SE_Approx'], wave_rows.loc['2021', 'SE_Approx'])
        table.loc[len(table)] = ['2024 minus 2021', np.nan, np.nan, np.nan, np.nan, difference, se]
    bound = norm.ppf(0.975) * table['SE_Approx']
    table['CI_Low_Approx'] = table['Estimate'] - bound
    table['CI_High_Approx'] = table['Estimate'] + bound
    table['CI_Low_Variance_x2'] = table['Estimate'] - np.sqrt(2) * bound
    table['CI_High_Variance_x2'] = table['Estimate'] + np.sqrt(2) * bound
    os.makedirs(output_dir, exist_ok=True)
    table.to_csv(os.path.join(output_dir, 'weighted_merchant_payment_prevalence.csv'), index=False)
    return table


def run_wave_separated_ames(capable_df: pd.DataFrame, output_dir: str = 'figures') -> pd.DataFrame:
    """Compute weighted contrasts and approximate 95% intervals by wave and pooled."""
    os.makedirs(output_dir, exist_ok=True)
    df21 = capable_df[capable_df['survey_wave'] == 2021].copy()
    df24 = capable_df[capable_df['survey_wave'] == 2024].copy()

    ame21 = _fit_weighted_logit_ame(df21, CORE_GLM_FEATURES)[
        ['Feature', 'AME_dy_dx', 'Std_Err', 'p_value', 'CI_Low', 'CI_High']
    ].rename(columns={
        'AME_dy_dx': 'AME_2021', 'Std_Err': 'SE_2021', 'p_value': 'p_2021',
        'CI_Low': 'CI_Low_2021', 'CI_High': 'CI_High_2021',
    })
    ame24 = _fit_weighted_logit_ame(df24, CORE_GLM_FEATURES)[
        ['Feature', 'AME_dy_dx', 'Std_Err', 'p_value', 'CI_Low', 'CI_High']
    ].rename(columns={
        'AME_dy_dx': 'AME_2024', 'Std_Err': 'SE_2024', 'p_value': 'p_2024',
        'CI_Low': 'CI_Low_2024', 'CI_High': 'CI_High_2024',
    })
    ame_pool = _fit_weighted_logit_ame(capable_df, CORE_GLM_FEATURES + ['wave_2024'])[
        ['Feature', 'AME_dy_dx', 'Std_Err', 'p_value', 'CI_Low', 'CI_High']
    ].rename(columns={
        'AME_dy_dx': 'AME_Pooled', 'Std_Err': 'SE_Pooled', 'p_value': 'p_Pooled',
        'CI_Low': 'CI_Low_Pooled', 'CI_High': 'CI_High_Pooled',
    })

    merged = ame_pool.merge(ame21, on='Feature', how='left').merge(ame24, on='Feature', how='left')
    merged.to_csv(os.path.join(output_dir, 'econometric_ames_by_wave.csv'), index=False)
    return merged


def _decomposition_components(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, group_a: np.ndarray,
) -> np.ndarray:
    """Return observed gap, composition component, and residual for each reference."""
    group_b = ~group_a
    raw_gap = np.average(y[group_a], weights=w[group_a]) - np.average(y[group_b], weights=w[group_b])
    components = []
    for reference in (np.ones(len(y), dtype=bool), group_a, group_b):
        design = X[reference]
        if np.unique(y[reference]).size != 2 or np.linalg.matrix_rank(design) != X.shape[1]:
            raise ValueError('Reference logit requires both outcomes and a full-rank design')
        with warnings.catch_warnings():
            warnings.simplefilter('error', PerfectSeparationWarning)
            fit = sm.GLM(y[reference], design, family=sm.families.Binomial(), freq_weights=w[reference]).fit()
        if not fit.converged or not np.isfinite(fit.params).all():
            raise ValueError('Reference logit failed to converge to finite coefficients')
        predicted = fit.predict(X)
        composition = (
            np.average(predicted[group_a], weights=w[group_a])
            - np.average(predicted[group_b], weights=w[group_b])
        )
        components.append((raw_gap, composition, raw_gap - composition))
    return 100.0 * np.asarray(components)


def _bootstrap_gap_decomposition(
    df: pd.DataFrame,
    group_a: np.ndarray,
    feature_cols: List[str],
    comparison: str,
    references: tuple[str, str, str],
    n_boot: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Refit all three reference logits on common draws within group and survey wave."""
    X = np.column_stack((np.ones(len(df)), df[feature_cols].to_numpy(dtype=float)))
    y = df['no_digital_merchant_payment'].to_numpy(dtype=float)
    w = df['wgt'].to_numpy(dtype=float)
    wave = df['survey_wave'].to_numpy()
    strata = [
        np.flatnonzero(group_a == is_a)
        for is_a in (True, False)
    ]
    cells = [
        group[wave[group] == year]
        for group in strata
        for year in np.unique(wave[group])
    ]

    point = _decomposition_components(X, y, w, group_a)
    rng = np.random.default_rng(random_state)
    draws = []
    for _ in range(n_boot):
        rows = np.concatenate([rng.choice(cell, size=len(cell), replace=True) for cell in cells])
        try:
            draws.append(_decomposition_components(X[rows], y[rows], w[rows], group_a[rows]))
        except (ValueError, PerfectSeparationError, PerfectSeparationWarning, np.linalg.LinAlgError):
            continue
    if len(draws) < 2:
        raise ValueError(f'{comparison}: too few valid bootstrap draws to estimate intervals')

    low, high = np.percentile(np.asarray(draws), [2.5, 97.5], axis=0)
    result = pd.DataFrame({
        'Comparison': comparison,
        'Reference_Model': references,
        'Group_A_N': len(strata[0]),
        'Group_B_N': len(strata[1]),
        'Rate_Group_A_Pct': 100.0 * np.average(y[group_a], weights=w[group_a]),
        'Rate_Group_B_Pct': 100.0 * np.average(y[~group_a], weights=w[~group_a]),
    })
    for column, name in enumerate(('Observed_Gap', 'Covariate_Composition', 'Model_Residual')):
        result[f'{name}_pp'] = point[:, column]
        result[f'{name}_CI_Low_pp'] = low[:, column]
        result[f'{name}_CI_High_pp'] = high[:, column]
    return result.assign(Bootstrap_Attempted=n_boot, Bootstrap_Valid=len(draws))


def run_gap_decomposition(capable_df: pd.DataFrame, output_dir: str = 'figures') -> pd.DataFrame:
    """Compare pooled and group-specific reference models for the temporal and gender gaps."""
    os.makedirs(output_dir, exist_ok=True)
    # All five 2024 respondents with emergency_possible == 0 have the outcome.
    # Use the same supported design in all references and retain emergency_not_difficult.
    features = [c for c in CORE_GLM_FEATURES if c != 'emergency_possible']
    gender_features = [c for c in features if c != 'female'] + ['wave_2024']
    results = pd.concat([
        _bootstrap_gap_decomposition(
            capable_df, capable_df['survey_wave'].eq(2021).to_numpy(), features,
            '2021 minus 2024', ('Pooled', '2021', '2024'),
        ),
        _bootstrap_gap_decomposition(
            capable_df, capable_df['female'].eq(1).to_numpy(), gender_features,
            'Women minus men', ('Pooled', 'Women', 'Men'),
        ),
    ], ignore_index=True)
    results.to_csv(os.path.join(output_dir, 'decomposition_results.csv'), index=False)
    return results


def run_subgroup_heterogeneity(capable_df: pd.DataFrame, output_dir: str = 'figures') -> pd.DataFrame:
    """Compute weighted contrasts by residence, gender, and age group."""
    os.makedirs(output_dir, exist_ok=True)
    strata = [
        ('Urban', capable_df[capable_df['is_urban'] == 1], [c for c in CORE_GLM_FEATURES if c != 'is_urban'] + ['wave_2024']),
        ('Rural', capable_df[capable_df['is_urban'] == 0], [c for c in CORE_GLM_FEATURES if c != 'is_urban'] + ['wave_2024']),
        ('Female', capable_df[capable_df['female'] == 1], [c for c in CORE_GLM_FEATURES if c != 'female'] + ['wave_2024']),
        ('Male', capable_df[capable_df['female'] == 0], [c for c in CORE_GLM_FEATURES if c != 'female'] + ['wave_2024']),
        ('Age < 40', capable_df[capable_df['age'] < 40], CORE_GLM_FEATURES + ['wave_2024']),
        ('Age >= 40', capable_df[capable_df['age'] >= 40], CORE_GLM_FEATURES + ['wave_2024']),
    ]

    all_rows = []
    for label, sub_df, feats in strata:
        ame = _fit_weighted_logit_ame(sub_df, feats)
        ame['Subgroup'] = label
        ame['N'] = len(sub_df)
        all_rows.append(ame)

    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(os.path.join(output_dir, 'subgroup_heterogeneity_ames.csv'), index=False)
    wave_contrasts = out.loc[out['Feature'].eq('wave_2024')].set_index('Subgroup')
    comparisons = [('Urban', 'Rural'), ('Age >= 40', 'Age < 40')]
    critical = norm.ppf(1 - 0.05 / (2 * len(comparisons)))
    rows = []
    for group_a, group_b in comparisons:
        a, b = wave_contrasts.loc[group_a], wave_contrasts.loc[group_b]
        difference = a.AME_dy_dx - b.AME_dy_dx
        # The groups are disjoint within each comparison under respondent independence.
        se = np.hypot(a.Std_Err, b.Std_Err)
        p = 2 * norm.sf(abs(difference / se))
        rows.append({
            'Group_A': group_a, 'Group_B': group_b,
            'Wave_Contrast_A_pp': 100 * a.AME_dy_dx, 'Wave_Contrast_B_pp': 100 * b.AME_dy_dx,
            'Difference_pp': 100 * difference, 'SE_Approx_pp': 100 * se,
            'Simultaneous_CI_Low_pp': 100 * (difference - critical * se),
            'Simultaneous_CI_High_pp': 100 * (difference + critical * se),
            'p_value': p, 'p_bonferroni': min(1.0, len(comparisons) * p),
        })
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, 'subgroup_wave_contrast_tests.csv'), index=False)
    return out


def run_age_and_endogeneity_tests(capable_df: pd.DataFrame, output_dir: str = 'figures') -> pd.DataFrame:
    """Compare age specifications and report sensitivity to financial-depth controls."""
    os.makedirs(output_dir, exist_ok=True)
    df = capable_df.copy()
    w = df['wgt'].astype(float).values
    y = df['no_digital_merchant_payment'].astype(float).values

    base_cols = CORE_GLM_FEATURES + ['wave_2024']
    X_lin = sm.add_constant(df[base_cols].astype(float))
    X_hinge = X_lin.copy()
    X_hinge['age_post40_hinge'] = np.maximum(0.0, df['age'].astype(float) - 40.0)
    X_quad = X_lin.copy()
    X_quad['age_sq'] = df['age'].astype(float) ** 2

    waves = df['survey_wave'].to_numpy()
    rows = []
    for label, term, design in [
        ('Linear age', 'age', X_lin),
        ('Age hinge at 40', 'age_post40_hinge', X_hinge),
        ('Quadratic age', 'age_sq', X_quad),
    ]:
        fit, summary = weighted_logit_summary(design, y, w, waves)
        coefficient = summary.loc[term]
        rows.append({
            'Check': label,
            'Term': term,
            'Coef_or_AME': coefficient['Coefficient'],
            'Std_Err': coefficient['Std_Error'],
            'p_value': coefficient['p_value'],
            'CI_Low': coefficient['CI_Low'],
            'CI_High': coefficient['CI_High'],
            'Weighted_Mean_LogLik': fit.llf / len(df),
        })

    depth_controls = {'has_debit_card', 'saved_any', 'borrowed_any'}
    reduced_cols = [c for c in base_cols if c not in depth_controls]
    ame_full = _fit_weighted_logit_ame(df, base_cols).set_index('Feature')
    ame_reduced = _fit_weighted_logit_ame(df, reduced_cols).set_index('Feature')
    contrasts = [c for c in ame_full.index if c.startswith(('educ_', 'inc_q_'))]
    for feat in ['female', *contrasts, 'wage_cash', 'wage_bank', 'ag_cash', 'age', 'is_urban']:
        for label, estimates in [('Full controls', ame_full), ('Without financial-depth controls', ame_reduced)]:
            contrast = estimates.loc[feat]
            rows.append({
                'Check': label,
                'Term': feat,
                'Coef_or_AME': contrast['AME_dy_dx'],
                'Std_Err': contrast['Std_Err'],
                'p_value': contrast['p_value'],
                'CI_Low': contrast['CI_Low'],
                'CI_High': contrast['CI_High'],
                'Weighted_Mean_LogLik': np.nan,
            })

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(output_dir, 'robustness_age_and_endogeneity.csv'), index=False)
    return out


def run_carded_cash_audit(capable_df: pd.DataFrame, output_dir: str = 'figures') -> pd.DataFrame:
    """
    Describe payment participation and adjusted associations among debit card holders.
    """
    os.makedirs(output_dir, exist_ok=True)
    carded = capable_df[capable_df['has_debit_card'] == 1].copy()
    feats = [c for c in CORE_GLM_FEATURES if c != 'has_debit_card'] + ['wave_2024']
    ame_carded = _fit_weighted_logit_ame(carded, feats)
    ame_carded['N_Carded'] = len(carded)
    ame_carded['Weighted_Cash_Rate_Carded'] = float(np.average(carded['no_digital_merchant_payment'], weights=carded['wgt']))
    ame_carded.to_csv(os.path.join(output_dir, 'carded_subcohort_ames.csv'), index=False)

    # Archetype shares inside cash-reliant capable cohort
    cash_only = capable_df[capable_df['no_digital_merchant_payment'] == 1].copy()
    wc = cash_only['wgt'].values
    arch_rows = [
        ('Total Cash-Reliant Capable Adults', len(cash_only), 100.0),
        ('Does not report owning a debit card', int((cash_only['has_debit_card'] == 0).sum()), float(np.average(cash_only['has_debit_card'] == 0, weights=wc) * 100)),
        ('Reports owning a debit card', int((cash_only['has_debit_card'] == 1).sum()), float(np.average(cash_only['has_debit_card'] == 1, weights=wc) * 100)),
        ('Rural Residents', int((cash_only['is_urban'] == 0).sum()), float(np.average(cash_only['is_urban'] == 0, weights=wc) * 100)),
        ('Female Adults (Gender Usage Gap)', int((cash_only['female'] == 1).sum()), float(np.average(cash_only['female'] == 1, weights=wc) * 100)),
        ('Adults Aged >= 40 (Older Cohort)', int((cash_only['age'] >= 40).sum()), float(np.average(cash_only['age'] >= 40, weights=wc) * 100)),
        ('Receives wages in cash only', int((cash_only['wage_cash'] == 1).sum()), float(np.average(cash_only['wage_cash'] == 1, weights=wc) * 100)),
    ]
    pd.DataFrame(arch_rows, columns=['Cash_Reliant_Segment', 'Unweighted_N', 'Weighted_Share_Pct']).to_csv(
        os.path.join(output_dir, 'cash_reliant_archetypes.csv'), index=False
    )
    return ame_carded


def wage_recipient_contrast(cohort: pd.DataFrame, pooled: bool) -> dict:
    """Compare account vs. cash-only wages among recipients of these methods."""
    codes = cohort['wage_channel_code']
    eligible = codes.isin([1, 2])
    recipients = cohort.loc[eligible].assign(account_vs_cash=codes.loc[eligible].eq(1).astype(int))
    features = ['age', 'female', 'educ', 'inc_q', 'is_urban', 'emp_in', 'account_vs_cash']
    if pooled:
        features += ['wave_2024']
    counts = recipients['account_vs_cash'].value_counts().reindex([0, 1], fill_value=0)
    estimates = {'Account_Minus_Cash': np.nan, 'SE_Approx': np.nan, 'CI_Low_Approx': np.nan, 'CI_High_Approx': np.nan}
    if counts.min() >= 10:
        contrast = _fit_weighted_logit_ame(recipients, features).set_index('Feature').loc['account_vs_cash']
        estimates = dict(zip(estimates, contrast[['AME_dy_dx', 'Std_Err', 'CI_Low', 'CI_High']]))
    return {'N_Recipients': len(recipients), 'N_Account': int(counts[1]), 'N_Cash': int(counts[0]), **estimates}


def debit_card_contrast(cohort: pd.DataFrame, features=CORE_GLM_FEATURES) -> dict:
    """Return the wave-specific card contrast and its wage-response-adjusted sample size."""
    # The core logit includes the wage factor and uses substantive wage responses.
    eligible = cohort['wage_channel_code'].isin([1, 2, 3, 4])
    if {'wage_bank', 'wage_cash'}.issubset(features):
        cohort = cohort.loc[eligible]
    contrast = _fit_weighted_logit_ame(cohort, features).set_index('Feature').loc['has_debit_card']
    return {'N': len(cohort), 'Estimate': contrast['AME_dy_dx'], 'CI_Low': contrast['CI_Low'], 'CI_High': contrast['CI_High']}


def run_wage_channel_audit(capable_df: pd.DataFrame, output_dir: str = 'figures') -> Dict[str, pd.DataFrame]:
    """Describe all wage responses and compare account vs. cash among recipients."""
    os.makedirs(output_dir, exist_ok=True)
    target = 'no_digital_merchant_payment'
    descriptive_rows, adjusted_rows = [], []
    channel_labels = {**WAGE_CHANNEL_LABELS, 0: 'Missing'}
    for label, cohort in [('Pooled', capable_df), *capable_df.groupby('survey_wave')]:
        wave = str(label)
        codes = cohort['wage_channel_code'].fillna(0)
        for code, channel in channel_labels.items():
            group = cohort.loc[codes == code]
            weighted_rate = np.average(group[target], weights=group['wgt']) if len(group) else np.nan
            descriptive_rows.append((wave, channel, len(group), group['wgt'].sum(), weighted_rate))

        adjusted_rows.append({'Population': wave, **wage_recipient_contrast(cohort, pooled=label == 'Pooled')})

    descriptive = pd.DataFrame(descriptive_rows, columns=['Population', 'Wage_Channel', 'N', 'Weight_Sum', 'Weighted_Nonuse'])
    adjusted = pd.DataFrame(adjusted_rows)
    descriptive.to_csv(os.path.join(output_dir, 'wage_channel_outcomes.csv'), index=False)
    adjusted.to_csv(os.path.join(output_dir, 'wage_recipient_contrasts.csv'), index=False)
    return {'descriptive': descriptive, 'adjusted': adjusted}


def run_2024_tracker_and_merchant_refusal_audit(
    c24: pd.DataFrame,
    capable_2024: pd.DataFrame,
    development_index: pd.Index,
    output_dir: str = 'figures',
) -> Dict[str, Any]:
    """Analyze the connectivity questions and in-store outcomes in the 2024 cohort."""
    os.makedirs(output_dir, exist_ok=True)
    target = 'no_digital_merchant_payment'
    core_cols = [c for c in CORE_GLM_FEATURES if c not in ('ag_cash', 'emergency_possible')]
    d = capable_2024.loc[c24.index, [*core_cols, 'wage_channel_code', target, 'wgt']].copy()
    states = tracker_response_states(c24)
    responses = states.melt(ignore_index=False, var_name='Feature', value_name='Response')
    responses = responses.join(d[[target, 'wgt']])
    responses['Weight_Nonuse'] = responses['wgt'] * responses[target]
    response_audit = responses.groupby(['Feature', 'Response']).agg(
        N=('wgt', 'size'), Weight_Sum=('wgt', 'sum'), Weight_Nonuse=('Weight_Nonuse', 'sum'),
    ).reset_index()
    response_audit['Weighted_Nonuse'] = response_audit['Weight_Nonuse'] / response_audit['Weight_Sum']
    response_audit.to_csv(os.path.join(output_dir, 'tracker_2024_responses.csv'), index=False)

    binary = states.replace({'yes': 1, 'no': 0}).apply(pd.to_numeric, errors='coerce')
    general_items = [feature for code, feature in TRACKER_ITEMS.items() if code not in TRACKER_SKILL_ROUTES]
    general = d.join(binary[general_items]).dropna(subset=general_items)
    tracker_cols = core_cols + general_items
    ame_24_tracker = _fit_weighted_logit_ame(general, tracker_cols)
    ame_24_tracker['N_Model'] = len(general)
    ame_24_tracker.to_csv(os.path.join(output_dir, 'tracker_2024_ames.csv'), index=False)

    eligible_rows = []
    for code, parent in TRACKER_SKILL_ROUTES.items():
        feature = TRACKER_ITEMS[code]
        eligible = states[TRACKER_ITEMS[parent]].eq('yes')
        subset = general.join(binary[feature]).loc[eligible].dropna(subset=[feature])
        result = _fit_weighted_logit_ame(subset, tracker_cols + [feature])
        focus = result.loc[result['Feature'] == feature].copy()
        focus['Question'] = code
        focus['Eligibility_Question'] = parent
        focus['N_Eligible'] = int(eligible.sum())
        focus['N_Yes'] = int(subset[feature].eq(1).sum())
        focus['N_No'] = int(subset[feature].eq(0).sum())
        eligible_rows.append(focus)
    skill_ames = pd.concat(eligible_rows, ignore_index=True)
    skill_ames.to_csv(os.path.join(output_dir, 'tracker_2024_eligible_skill_ames.csv'), index=False)

    d_sm = general[general['uses_smartphone'] == 1]
    sm_cols = [c for c in tracker_cols if c != 'uses_smartphone']
    ame_24_sm = _fit_weighted_logit_ame(d_sm, sm_cols)
    smartphone = d.loc[states['uses_smartphone'].eq('yes')]
    ame_24_sm['N_Smartphone'] = len(smartphone)
    ame_24_sm['N_Model'] = len(d_sm)
    ame_24_sm['Weighted_Cash_Rate_Smartphone'] = np.average(smartphone[target], weights=smartphone['wgt'])
    ame_24_sm.to_csv(os.path.join(output_dir, 'tracker_2024_smartphone_ames.csv'), index=False)

    # Compare feature sets on the same development folds and 2024 holdout.
    X24 = d[core_cols].join(states)
    y24 = d[target].to_numpy()
    w24 = d['wgt'].to_numpy()
    waves = c24['survey_wave'].to_numpy()
    dev = X24.index.isin(development_index)
    folds = development_cv_folds(y24[dev], waves[dev])
    tracker_cols = list(states.columns)

    def make_tracker_model():
        encoder = ColumnTransformer([
            ('core', 'passthrough', core_cols),
            ('tracker', OneHotEncoder(handle_unknown='ignore', sparse_output=False), tracker_cols),
        ]).set_output(transform='pandas')
        return Pipeline([('encode', encoder), ('xgb', make_xgb_classifier())])

    predictions, fitted_models = {}, {}
    scores = []
    for name, factory, cols in [
        ('Core XGBoost', make_xgb_classifier, core_cols),
        ('Core + Tracker XGBoost', make_tracker_model, list(X24)),
    ]:
        design = X24[cols]
        fold_scores = score_development_folds(factory, design.loc[dev], y24[dev], w24[dev], folds)
        scores.append(fold_scores.assign(Model=name))
        fitted = factory().fit(design.loc[dev], y24[dev], sample_weight=w24[dev])
        fitted_models[name] = fitted
        predictions[name] = fitted.predict_proba(design.loc[~dev])[:, 1]

    pairs = pd.concat(scores, ignore_index=True)
    pairs.to_csv(os.path.join(output_dir, 'tracker_2024_fold_scores.csv'), index=False)
    cv_summary = pairs.groupby('Model', sort=False).agg(
        N_Folds=('Fold', 'size'), ROC_AUC_Mean=('ROC_AUC', 'mean'),
        Average_Precision_Mean=('Average_Precision', 'mean'),
        Brier_Score_Mean=('Brier_Score', 'mean'), Weighted_ECE_Mean=('Weighted_ECE', 'mean'),
    ).reset_index().assign(Development_N=int(dev.sum()), Holdout_N=int((~dev).sum()))
    cv_summary.to_csv(os.path.join(output_dir, 'tracker_2024_cv.csv'), index=False)

    tracker_intervals = paired_weighted_intervals(
        '2024 tracker holdout', y24[~dev], w24[~dev], waves[~dev], predictions, 'Core XGBoost',
    )
    tracker_intervals.to_csv(os.path.join(output_dir, 'tracker_2024_holdout_intervals.csv'), index=False)

    tracker_model = fitted_models['Core + Tracker XGBoost']
    tracker_holdout = tracker_model.named_steps['encode'].transform(X24.loc[~dev])
    sv = shap.TreeExplainer(tracker_model.named_steps['xgb'])(tracker_holdout)
    groups = {feature: tracker_holdout.columns == f'core__{feature}' for feature in core_cols}
    groups.update({
        feature: tracker_holdout.columns.str.startswith(f'tracker__{feature}_') for feature in tracker_cols
    })
    shap_24_df = pd.DataFrame({
        'Feature': list(groups),
        'Mean_Absolute_SHAP': [np.abs(sv.values[:, cols].sum(axis=1)).mean() for cols in groups.values()],
    }).sort_values('Mean_Absolute_SHAP', ascending=False)
    shap_24_df.to_csv(os.path.join(output_dir, 'tracker_2024_shap.csv'), index=False)

    # 2. Intensive Margin Analysis (fin25e3: 1=Weekly, 2=Monthly, 3=<Monthly among digital payers)
    sub_int = d.join(binary['reads_text_messages']).loc[c24['fin25e3'].isin([1, 2, 3])]
    sub_int = sub_int.dropna(subset=['reads_text_messages']).copy()
    # Recode so higher = more frequent digital payment: 0=<Monthly, 1=Monthly, 2=Weekly
    sub_int['freq_score'] = (4 - c24.loc[sub_int.index, 'fin25e3']).astype(int) - 1
    int_cols = ['age', 'female', 'educ', 'inc_q', 'is_urban', 'wage_bank', 'has_debit_card', 'reads_text_messages']
    ord_mod = OrderedModel(sub_int['freq_score'], sub_int[int_cols].astype(float), distr='logit')
    ord_res = ord_mod.fit(method='bfgs', disp=False)
    int_df = pd.DataFrame({
        'Feature': int_cols,
        'Ordered_Logit_Coef': [ord_res.params[c] for c in int_cols],
        'Std_Err': [ord_res.bse[c] for c in int_cols],
        'Odds_Ratio': [np.exp(ord_res.params[c]) for c in int_cols],
        'p_value': [ord_res.pvalues[c] for c in int_cols],
        'N_Digital_Payers': len(sub_int),
    })
    int_df.to_csv(os.path.join(output_dir, 'intensive_margin_fin25e3.csv'), index=False)

    # 3. Stated Merchant-Refusal Logit (fin25e4 == 1 among cash-reliant capable adults)
    m_cols = ['age', 'female', 'educ', 'inc_q', 'is_urban', 'wage_cash', 'has_debit_card']
    selected = d[target].eq(1) & c24['fin25e4'].isin([1, 2, 3, 4, 5])
    m_df = d.loc[selected, [*m_cols, 'wgt']].copy()
    m_df['merchant_cash_only'] = c24.loc[selected, 'fin25e4'].eq(1).astype(int)
    merchant_ame = _fit_weighted_logit_ame(m_df, m_cols, target_col='merchant_cash_only')
    merchant_ame.to_csv(os.path.join(output_dir, 'merchant_refusal_logit.csv'), index=False)

    return {
        'tracker_2024_cv': cv_summary,
        'tracker_2024_ames': ame_24_tracker,
        'tracker_2024_eligible_skill_ames': skill_ames,
        'tracker_2024_smartphone_ames': ame_24_sm,
        'tracker_2024_shap': shap_24_df,
        'intensive_margin': int_df,
        'merchant_refusal_ames': merchant_ame,
        'merchant_refusal_n': len(m_df),
    }


def run_full_econometric_suite(
    capable_df: pd.DataFrame, raw_capable_2024: pd.DataFrame, development_index: pd.Index,
    output_dir: str = 'figures', *, prevalence_cohort: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Runs all econometric pillars and prints concise summaries."""
    print("\n[Econometrics 1/6] Computing weighted prevalence and probability contrasts...")
    prevalence = run_weighted_prevalence(
        capable_df if prevalence_cohort is None else prevalence_cohort, output_dir=output_dir,
    )
    ames_wave = run_wave_separated_ames(capable_df, output_dir=output_dir)
    wage_channels = run_wage_channel_audit(capable_df, output_dir=output_dir)

    print("[Econometrics 2/6] Running weighted gap decomposition and reference-model sensitivity...")
    decomp = run_gap_decomposition(capable_df, output_dir=output_dir)
    print(decomp[['Comparison', 'Reference_Model', 'Observed_Gap_pp', 'Covariate_Composition_pp', 'Model_Residual_pp', 'Bootstrap_Valid']].to_string(index=False))

    print("\n[Econometrics 3/6] Running Subgroup Heterogeneity AMEs (Urban/Rural, Gender, Age)...")
    hetero = run_subgroup_heterogeneity(capable_df, output_dir=output_dir)

    print("[Econometrics 4/6] Running age and covariate sensitivity checks...")
    robustness = run_age_and_endogeneity_tests(capable_df, output_dir=output_dir)

    print("[Econometrics 5/6] Auditing Carded Sub-Cohort (has_debit_card == 1) & Cash-Reliant Archetypes...")
    carded_ame = run_carded_cash_audit(capable_df, output_dir=output_dir)

    print("[Econometrics 6/6] Running 2024 Connectivity Tracker, Smartphone Robustness, Intensive Margin & Merchant Refusal...")
    tracker_res = {}
    if not raw_capable_2024.empty:
        tracker_res = run_2024_tracker_and_merchant_refusal_audit(
            raw_capable_2024, capable_df, development_index, output_dir=output_dir,
        )
    if tracker_res:
        print(tracker_res['tracker_2024_cv'].to_string(index=False))

    return {
        'weighted_prevalence': prevalence,
        'wage_channels': wage_channels,
        'ames_by_wave': ames_wave,
        'decomposition': decomp,
        'heterogeneity': hetero,
        'robustness': robustness,
        'carded_ame': carded_ame,
        'tracker_2024': tracker_res,
    }
