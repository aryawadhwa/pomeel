"""Audit financial response states and refit without potentially ambiguous flags."""

from pathlib import Path

import pandas as pd

from econometrics import CORE_GLM_FEATURES, debit_card_contrast
from models import make_plain_logit, make_xgb_classifier, paired_weighted_intervals


AMBIGUOUS_FLAGS = {
    'saved_formal', 'emergency_possible', 'emergency_not_difficult',
    'wage_cash', 'wage_bank', 'gov_cash', 'gov_bank', 'ag_cash',
    'cash_inflow_intensity', 'bank_inflow_intensity',
}


def emergency_response_states(raw):
    source = raw['fin24']
    difficulty = raw['fin24a']
    state = difficulty.map({1: 'Very difficult', 2: 'Somewhat difficult', 3: 'Not difficult',
                            4: 'Unknown', 5: 'Refused', 8: 'Unknown', 9: 'Refused'}).fillna('Missing')
    blank = difficulty.isna()
    state.loc[blank & source.eq(7)] = 'Routed out: cannot raise funds'
    state.loc[blank & source.isin([8, 9])] = 'Routed out: unknown or refused source'
    return state


def run_response_sensitivity(raw, model_cohort, development_index, feature_cols, output_dir='figures'):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    population = raw.assign(Response=emergency_response_states(raw))
    counts = population.groupby(['survey_wave', 'Response']).agg(N=('wgt', 'size'), Weight=('wgt', 'sum'))
    counts['Weighted_Share'] = counts.Weight / counts.groupby(level=0).Weight.transform('sum')
    counts.drop(columns='Weight').to_csv(output / 'emergency_response_states.csv')

    full = [c for c in feature_cols if 'wave' not in c]
    designs = {'Primary indicators': full, 'Omit ambiguous indicators': [c for c in full if c not in AMBIGUOUS_FLAGS]}
    train = model_cohort.loc[development_index]
    train = train.loc[train.survey_wave.eq(2021)]
    test = model_cohort.loc[model_cohort.survey_wave.eq(2024)]
    target = 'no_digital_merchant_payment'
    intervals = []
    for label, factory in [('Plain Linear Logit', make_plain_logit), ('Regularized XGBoost', make_xgb_classifier)]:
        predictions = {}
        for spec, columns in designs.items():
            fitted = factory().fit(train[columns], train[target], sample_weight=train.wgt)
            predictions[spec] = fitted.predict_proba(test[columns])[:, 1]
        scores = paired_weighted_intervals(
            label, test[target].to_numpy(), test.wgt.to_numpy(), test.survey_wave.to_numpy(),
            predictions, 'Primary indicators',
        )
        intervals.append(scores.assign(Train_N=len(train), Test_N=len(test)))
    pd.concat(intervals, ignore_index=True).rename(columns={'Evaluation': 'Estimator', 'Model': 'Specification'}).to_csv(
        output / 'response_coding_forward.csv', index=False,
    )

    # Use the original substantive wage-response sample for both adjusted fits.
    core = [c for c in CORE_GLM_FEATURES if c not in AMBIGUOUS_FLAGS]
    rows = []
    for wave, group in model_cohort.groupby('survey_wave'):
        group = group.loc[group.wage_channel_code.isin([1, 2, 3, 4])]
        for label, features in [('Primary indicators', CORE_GLM_FEATURES), ('Omit ambiguous indicators', core)]:
            rows.append({'Survey_Wave': wave, 'Specification': label, **debit_card_contrast(group, features)})
    pd.DataFrame(rows).to_csv(output / 'response_coding_card_contrast.csv', index=False)
