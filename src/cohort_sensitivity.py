"""Sensitivity of prevalence, adjusted contrasts, and forward transfer to eligibility."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import train_test_split

from econometrics import debit_card_contrast, wage_recipient_contrast
from models import make_plain_logit, make_xgb_classifier, paired_weighted_intervals
from preprocessor import harmonize_findex_features, has_core_model_responses
from survey_inference import respondent_se


INTERNET_COHORT = 'Account, phone, and wave-specific internet'
PHONE_COHORT = 'Account and phone'
ACCOUNT_COHORT = 'Account only'
TARGET = 'no_digital_merchant_payment'


def _prevalence_sensitivity(df: pd.DataFrame, eligibility: dict[str, pd.Series]) -> pd.DataFrame:
    """Linearize overlapping domain ratios on the same full respondent sample."""
    y = df[TARGET].to_numpy()
    w = df['wgt'].to_numpy()
    waves = df['survey_wave'].to_numpy()
    early = waves == 2021
    late = waves == 2024
    gaps = {}
    rows = []

    def summarize(label, comparison, rate, influence, n=None, share=None):
        se = respondent_se(influence, waves)
        bound = norm.ppf(0.975) * se
        return {
            'Cohort': label, 'Comparison': comparison, 'N': n, 'Weighted_Eligibility_Share': share,
            'Estimate': rate, 'SE_Approx': se, 'CI_Low_Approx': rate - bound, 'CI_High_Approx': rate + bound,
        }

    for label, eligible in eligibility.items():
        rates, influences = [], []
        for year, wave in [(2021, early), (2024, late)]:
            domain = wave & eligible.to_numpy()
            domain_weights = w * domain
            denominator = domain_weights.sum()
            if denominator == 0:
                raise ValueError(f'Empty prevalence domain for {label} in {year}')
            rate = (domain_weights @ y) / denominator
            influence = domain_weights * (y - rate) / denominator
            share = denominator / w[wave].sum()
            rows.append(summarize(label, str(year), rate, influence, int(domain.sum()), share))
            rates.append(rate)
            influences.append(influence)
        gap, influence = rates[1] - rates[0], influences[1] - influences[0]
        gaps[label] = gap, influence
        rows.append(summarize(label, '2024 minus 2021', gap, influence))

    baseline_gap, baseline_influence = gaps[INTERNET_COHORT]
    for label in (PHONE_COHORT, ACCOUNT_COHORT):
        gap, influence = gaps[label]
        rows.append(summarize(label, 'Wave gap minus internet-cohort wave gap',
                              gap - baseline_gap, influence - baseline_influence))
    return pd.DataFrame(rows)


def _adjusted_sensitivity(cohorts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for label, cohort in cohorts.items():
        for wave, group in cohort.groupby('survey_wave'):
            rows.append({'Cohort': label, 'Survey_Wave': wave, 'Contrast': 'Debit card yes minus no',
                         **debit_card_contrast(group)})
            wage = wage_recipient_contrast(group, pooled=False)
            rows.append({'Cohort': label, 'Survey_Wave': wave, 'Contrast': 'Account wage minus cash-only wage',
                         'N': wage['N_Recipients'], 'Estimate': wage['Account_Minus_Cash'],
                         'CI_Low': wage['CI_Low_Approx'], 'CI_High': wage['CI_High_Approx']})
    return pd.DataFrame(rows)


def _forward_sensitivity(
    cohorts: dict[str, pd.DataFrame], primary_development_index: pd.Index,
    feature_cols: list[str], random_state: int = 42,
) -> pd.DataFrame:
    columns = [c for c in feature_cols if 'wave' not in c]
    primary = cohorts[INTERNET_COHORT]
    broadened = cohorts[PHONE_COHORT]
    train = primary.loc[primary_development_index]
    train = train.loc[train['survey_wave'].eq(2021)]
    added = broadened.loc[broadened['survey_wave'].eq(2021) & ~broadened.index.isin(primary.index)]
    added_train, _ = train_test_split(added, test_size=0.20, stratify=added[TARGET], random_state=random_state)
    training = {INTERNET_COHORT: train, PHONE_COHORT: pd.concat([train, added_train])}
    ref = 'Plain Linear Logit'
    rows = []
    for source, train in training.items():
        models = {
            ref: make_plain_logit(random_state=random_state),
            'Regularized XGBoost': make_xgb_classifier(random_state=random_state),
        }
        for model in models.values():
            model.fit(train[columns], train[TARGET], sample_weight=train['wgt'])
        for target, cohort in cohorts.items():
            test = cohort.loc[cohort['survey_wave'].eq(2024)]
            predictions = {name: model.predict_proba(test[columns])[:, 1] for name, model in models.items()}
            interval = paired_weighted_intervals(
                'Cohort sensitivity forward', test[TARGET].to_numpy(), test['wgt'].to_numpy(),
                test['survey_wave'].to_numpy(), predictions, ref, random_state=random_state,
            )
            rows.append(interval.assign(Training_Cohort=source, Evaluation_Cohort=target,
                                        Train_N=len(train), Test_N=len(test)))
    return pd.concat(rows, ignore_index=True)


def run_cohort_sensitivity(
    raw_df: pd.DataFrame, primary_development_index: pd.Index,
    feature_cols: list[str], output_dir: str = 'figures',
) -> dict[str, pd.DataFrame]:
    """Compare the primary eligibility rule with rules that omit the internet criterion."""
    df = harmonize_findex_features(raw_df)
    account = df['account'].eq(1)
    phone = account & df['mobileowner'].eq(1)
    masks = {
        INTERNET_COHORT: phone & df['internet'].eq(1),
        PHONE_COHORT: phone,
        ACCOUNT_COHORT: account,
    }
    eligible = has_core_model_responses(df)
    cohorts = {name: df.loc[masks[name] & eligible] for name in (INTERNET_COHORT, PHONE_COHORT)}
    outputs = {
        'prevalence': _prevalence_sensitivity(df, masks),
        'adjusted_contrasts': _adjusted_sensitivity(cohorts),
        'forward': _forward_sensitivity(cohorts, primary_development_index, feature_cols),
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(directory / f'cohort_sensitivity_{name}.csv', index=False)
    return outputs
