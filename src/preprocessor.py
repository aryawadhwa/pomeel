"""
Preprocessor module for isolating the 'Capable-but-Cash' cohort,
strictly leak-free feature engineering, survey weight handling,
and stratified train/test partitioning.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


WAGE_CHANNEL_LABELS = {
    1: 'Into an account',
    2: 'Cash only',
    3: 'Other method',
    4: 'No wages received',
    5: 'Unknown or refused',
}

# Subject names describe the survey items, including what the positive code measures.
TRACKER_ITEMS = {
    'con9': 'uses_smartphone',
    'con14': 'reads_text_messages',
    'con15': 'reads_latin_script_messages',
    'con16': 'ever_sent_text_message',
    'con18': 'has_phone_lock',
    'con19': 'changes_phone_pin_without_help',
    'con20': 'phone_use_rules',
    'con21': 'received_scam_text_or_call',
    'con24': 'used_internet_past_week',
    'con26': 'uses_internet_daily',
    'con27': 'buys_data_package',
}
TRACKER_SKILL_ROUTES = {'con15': 'con14', 'con16': 'con14', 'con19': 'con18'}


BASELINE_FEATURE_COLS: List[str] = [
    'age',
    'female',
    'educ',
    'inc_q',
    'is_urban',
    'wage_cash',
    'gov_cash',
    'emergency_possible',
    'wave_2024',
]

RAW_MAIN_EFFECTS_COLS: List[str] = [
    'age',
    'female',
    'educ',
    'inc_q',
    'is_urban',
    'emp_in',
    'wave_2024',
    'wage_cash',
    'wage_bank',
    'gov_cash',
    'gov_bank',
    'ag_cash',
    'has_debit_card',
    'saved_formal',
    'saved_any',
    'borrowed_any',
    'emergency_possible',
    'emergency_not_difficult',
]

ENHANCED_FEATURE_COLS: List[str] = [
    # Socio-demographics
    'age',
    'female',
    'educ',
    'inc_q',
    'is_urban',
    'emp_in',
    'wave_2024',
    # Cash-Out Loop & Income Inflows (upstream, strictly leak-free)
    'wage_cash',
    'wage_bank',
    'gov_cash',
    'gov_bank',
    'ag_cash',
    # Upstream Structural Financial Instruments & Resilience
    'has_debit_card',
    'saved_formal',
    'saved_any',
    'borrowed_any',
    'emergency_possible',
    'emergency_not_difficult',
    # Engineered Domain & Temporal Interactions
    'cash_inflow_intensity',
    'bank_inflow_intensity',
    'wave_x_urban',
    'wave_x_female',
    'educ_x_inc',
]

FEATURE_BLOCKS: Dict[str, List[str]] = {
    'Block 1: Socio-Demographics Only': [
        'age', 'female', 'educ', 'inc_q', 'is_urban', 'emp_in', 'wave_2024',
    ],
    'Block 2: + Income Rails (Cash-Out Loop)': [
        'age', 'female', 'educ', 'inc_q', 'is_urban', 'emp_in', 'wave_2024',
        'wage_cash', 'wage_bank', 'gov_cash', 'gov_bank', 'ag_cash',
        'cash_inflow_intensity', 'bank_inflow_intensity',
    ],
    'Block 3: + Financial Depth & Resilience (No Card)': [
        'age', 'female', 'educ', 'inc_q', 'is_urban', 'emp_in', 'wave_2024',
        'wage_cash', 'wage_bank', 'gov_cash', 'gov_bank', 'ag_cash',
        'cash_inflow_intensity', 'bank_inflow_intensity',
        'saved_formal', 'saved_any', 'borrowed_any',
        'emergency_possible', 'emergency_not_difficult',
    ],
    'Block 4: Full Model (+ Debit Card & Interactions)': list(ENHANCED_FEATURE_COLS),
}


def _coalesce_flag(df: pd.DataFrame, checks: list) -> pd.Series:
    """Evaluates a list of (column, condition_fn) pairs across waves cleanly."""
    mask = pd.Series(False, index=df.index)
    for col, fn in checks:
        if col in df.columns:
            mask = mask | fn(df[col]).fillna(False)
    return mask.astype(int)


def _coded_response(codes: pd.Series, valid: dict, item: str) -> pd.Series:
    codes = pd.to_numeric(codes, errors='raise')
    if not (codes.isna() | codes.isin(valid)).all():
        raise ValueError(f'Unexpected Findex response code for {item}')
    return codes.map(valid).fillna('missing')


def core_response_audit(raw_cohort: pd.DataFrame) -> pd.DataFrame:
    """Publish aggregate raw-code counts without conflating skips, blanks, or negatives."""
    rows = []
    columns = ('educ', 'fin2', 'fin17a', 'fin24', 'fin24a',
               'receive_wages', 'receive_transfers', 'receive_agriculture')
    for wave, group in raw_cohort.groupby('survey_wave'):
        for item in columns:
            counts = group.assign(Raw_Code=group[item].astype('Int64').astype('string').fillna('blank'))
            for code, subset in counts.groupby('Raw_Code', sort=True):
                rows.append((wave, item, code, len(subset), subset['wgt'].sum() / group['wgt'].sum()))
    return pd.DataFrame(rows, columns=['Survey_Wave', 'Item', 'Raw_Code', 'N', 'Weighted_Share'])


def has_core_model_responses(df: pd.DataFrame) -> pd.Series:
    """The main estimators require reported education and debit-card status."""
    return df[['educ', 'has_debit_card']].notna().all(axis=1)


def harmonize_findex_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Harmonizes raw World Bank Findex question codes (2021 & 2024) to strictly
    leak-free upstream predictors and domain interactions.

    EXCLUDED (to prevent simultaneous digital-payment target leakage):
    pay_utilities, anydigpayment, fin4, fin5, fin8, fin14a.
    """
    clean_df = pd.DataFrame(index=df.index)

    # Track survey wave (2021 vs 2024)
    if 'survey_wave' in df.columns:
        clean_df['survey_wave'] = df['survey_wave']
    elif 'year' in df.columns:
        clean_df['survey_wave'] = df['year']
    else:
        clean_df['survey_wave'] = 2021

    if 'wave_2024' in df.columns:
        clean_df['wave_2024'] = pd.to_numeric(df['wave_2024'], errors='coerce').fillna(0).astype(int)
    else:
        clean_df['wave_2024'] = (clean_df['survey_wave'] == 2024).astype(int)

    # Survey sampling weights
    if 'wgt' not in df.columns:
        raise ValueError('Missing required Findex survey weight: wgt')
    weights = pd.to_numeric(df['wgt'], errors='coerce')
    if not (np.isfinite(weights) & (weights > 0)).all():
        raise ValueError('Findex survey weights must be finite and positive')
    clean_df['wgt'] = weights

    # 1. Core Capability Indicators (Account + Mobile + Internet)
    clean_df['account'] = _coalesce_flag(df, [('account', lambda s: s == 1)])
    clean_df['mobileowner'] = _coalesce_flag(df, [('mobileowner', lambda s: s == 1), ('con1', lambda s: s == 1)])
    clean_df['internet'] = _coalesce_flag(
        df,
        [
            ('internet', lambda s: s == 1),
            ('internetaccess', lambda s: s == 1),
            ('internet_use', lambda s: s == 1),
        ],
    )

    # Released composite indicator covering online and in-store payments.
    if 'merchantpay_dig' not in df.columns:
        raise ValueError('Missing required Findex outcome column: merchantpay_dig')
    merchantpay = pd.to_numeric(df['merchantpay_dig'], errors='coerce')
    if not merchantpay.isin([0, 1]).all():
        raise ValueError('merchantpay_dig must contain only the released codes 0 and 1')
    clean_df['merchantpay_dig'] = merchantpay.astype(int)
    clean_df['no_digital_merchant_payment'] = 1 - clean_df['merchantpay_dig']

    # 3. Socio-Demographics (1=Female, 2=Urban in Findex)
    clean_df['female'] = _coalesce_flag(df, [('female', lambda s: s == 1)])
    clean_df['age'] = pd.to_numeric(df['age'], errors='coerce').fillna(35.0).clip(15, 90) if 'age' in df.columns else 35.0
    education = pd.to_numeric(df['educ'], errors='raise')
    clean_df['education_response'] = df['education_response'] if 'education_response' in df else _coded_response(
        education, {1: 'reported', 2: 'reported', 3: 'reported', 4: 'unknown', 5: 'refused'}, 'educ',
    )
    clean_df['educ'] = education.where(education.isin([1, 2, 3]))
    clean_df['inc_q'] = pd.to_numeric(df['inc_q'], errors='coerce').fillna(3).clip(1, 5).astype(int) if 'inc_q' in df.columns else 3

    if 'is_urban' in df.columns:
        clean_df['is_urban'] = pd.to_numeric(df['is_urban'], errors='coerce').fillna(0).astype(int)
    else:
        clean_df['is_urban'] = _coalesce_flag(
            df,
            [('urbanicity_f2f', lambda s: s == 2), ('urbanicity', lambda s: s == 2)],
        )

    clean_df['emp_in'] = _coalesce_flag(df, [('emp_in', lambda s: s == 1)])

    # 4. Income inflow channels
    wage_codes = df.get('receive_wages', df.get('wage_channel_code', pd.Series(np.nan, index=df.index)))
    wage_codes = pd.to_numeric(wage_codes, errors='raise')
    if not (wage_codes.isna() | wage_codes.isin(WAGE_CHANNEL_LABELS)).all():
        raise ValueError('Unexpected Findex wage payment channel code')
    clean_df['wage_channel_code'] = wage_codes.astype('Int64')
    clean_df['wage_cash'] = _coalesce_flag(df, [('wage_cash', lambda s: s == 1), ('receive_wages', lambda s: s == 2)])
    clean_df['wage_bank'] = _coalesce_flag(df, [('wage_bank', lambda s: s == 1), ('receive_wages', lambda s: s == 1)])
    clean_df['gov_cash'] = _coalesce_flag(df, [('gov_cash', lambda s: s == 1), ('receive_transfers', lambda s: s == 2)])
    clean_df['gov_bank'] = _coalesce_flag(df, [('gov_bank', lambda s: s == 1), ('receive_transfers', lambda s: s == 1)])
    clean_df['ag_cash'] = _coalesce_flag(df, [('ag_cash', lambda s: s == 1), ('receive_agriculture', lambda s: s == 2)])

    # 5. Upstream Structural Financial Instruments & Resilience
    if 'fin2' in df:
        card_response = _coded_response(df['fin2'], {1: 'yes', 2: 'no', 3: 'unknown', 4: 'refused'}, 'fin2')
    else:
        card_response = df['debit_card_response'] if 'debit_card_response' in df else _coded_response(
            df['has_debit_card'], {1: 'yes', 0: 'no'}, 'has_debit_card',
        )
    clean_df['debit_card_response'] = card_response
    clean_df['has_debit_card'] = card_response.map({'yes': 1, 'no': 0})
    clean_df['saved_formal'] = _coalesce_flag(df, [('saved_formal', lambda s: s == 1), ('fin17a', lambda s: s == 1)])
    clean_df['saved_any'] = _coalesce_flag(df, [('saved_any', lambda s: s == 1), ('saved', lambda s: s == 1)])
    clean_df['borrowed_any'] = _coalesce_flag(df, [('borrowed_any', lambda s: s == 1), ('borrowed', lambda s: s == 1)])
    clean_df['emergency_possible'] = _coalesce_flag(
        df,
        [('emergency_possible', lambda s: s == 1), ('fin24', lambda s: (s >= 1) & (s <= 6))],
    )
    clean_df['emergency_not_difficult'] = _coalesce_flag(
        df,
        [('emergency_not_difficult', lambda s: s == 1), ('fin24a', lambda s: s.isin([2, 3]))],
    )

    # 6. Engineered Behavioral & Temporal Interactions
    clean_df['cash_inflow_intensity'] = clean_df['wage_cash'] + clean_df['gov_cash'] + clean_df['ag_cash']
    clean_df['bank_inflow_intensity'] = clean_df['wage_bank'] + clean_df['gov_bank']
    clean_df['wave_x_urban'] = clean_df['wave_2024'] * clean_df['is_urban']
    clean_df['wave_x_female'] = clean_df['wave_2024'] * clean_df['female']
    clean_df['age_over_40'] = (clean_df['age'] >= 40).astype(int)
    clean_df['wave_x_age40'] = clean_df['wave_2024'] * clean_df['age_over_40']
    clean_df['educ_x_inc'] = clean_df['educ'] * clean_df['inc_q']

    return clean_df


def filter_capable_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """
    Selects respondents meeting the account, phone, and internet indicators.
    """
    df_clean = harmonize_findex_features(df)
    condition = (df_clean['account'] == 1) & (df_clean['mobileowner'] == 1) & (df_clean['internet'] == 1)
    return df_clean[condition].copy()


def tracker_response_states(raw_2024_cohort: pd.DataFrame) -> pd.DataFrame:
    """Keep explicit negatives, routed skips, unknowns, and missing answers distinct."""
    states = pd.DataFrame(index=raw_2024_cohort.index)
    for item, feature in TRACKER_ITEMS.items():
        codes = raw_2024_cohort[item]
        rules = {1: 'yes', 2: 'no', 8: 'unknown', 9: 'refused'}
        if item == 'con24':
            rules[3] = 'unlabeled'
        if item == 'con26':
            rules.update({3: 'no', 4: 'no', 7: 'no'})
        if not (codes.isna() | codes.isin(rules)).all():
            raise ValueError(f'Unexpected Findex response code for {item}')

        response = codes.map(rules).fillna('missing')
        if item in TRACKER_SKILL_ROUTES:
            parent = raw_2024_cohort[TRACKER_SKILL_ROUTES[item]]
            if (codes.notna() & ~parent.eq(1).fillna(False)).any():
                raise ValueError(f'Observed response outside the Findex route for {item}')
            response = response.mask(codes.isna() & parent.isin([2, 8, 9]), 'not_asked')
        if item in ('con26', 'con27'):
            response = response.mask(codes.isna() & raw_2024_cohort['internet_use'].ne(1), 'not_asked')
        states[feature] = response
    return states


def audit_2024_merchant_payment_outcomes(raw_capable_df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate the released composite and direct in-store response."""
    responses = raw_capable_df.loc[raw_capable_df['survey_wave'] == 2024].copy()
    if responses.empty:
        raise ValueError('The in-store outcome audit requires 2024 cohort records')

    in_store = responses['fin25e2']
    in_store_labels = {
        1: 'Yes',
        2: 'No',
        3: "Don't know",
        4: 'Refused',
    }
    if not (in_store.isna() | in_store.isin(in_store_labels)).all():
        raise ValueError('Unexpected fin25e2 response code in the 2024 cohort')
    responses['in_store_response'] = in_store.map(in_store_labels).fillna('Not asked / missing')
    response_order = [*in_store_labels.values(), 'Not asked / missing']
    outcome_cells = pd.MultiIndex.from_product(
        [[0, 1], response_order], names=['merchantpay_dig', 'in_store_response'],
    )
    audit = responses.groupby(['merchantpay_dig', 'in_store_response']).agg(
        unweighted_n=('wgt', 'size'), weight_sum=('wgt', 'sum'),
    ).reindex(outcome_cells, fill_value=0).reset_index()
    audit['weighted_share_of_cohort'] = audit['weight_sum'] / audit['weight_sum'].sum()
    return audit


def prepare_features_and_targets(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Keep the original stratified split and filter incomplete responses within it.

    Positions refer to the full capability cohort, including the excluded rows.
    The full predictors record missing values, while fit and evaluation matrices
    require reported education and debit-card status.
    """
    df = harmonize_findex_features(df)
    feature_cols = list(ENHANCED_FEATURE_COLS)

    X = df[feature_cols].copy()
    y = df['no_digital_merchant_payment'].values
    weights = df['wgt'].values if 'wgt' in df.columns else np.ones(len(df))

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    eligible = has_core_model_responses(df).to_numpy()
    train_idx, test_idx = train_idx[eligible[train_idx]], test_idx[eligible[test_idx]]

    return {
        'X_full': X.reset_index(drop=True),
        'y_full': y,
        'w_full': weights,
        'X_train': X.iloc[train_idx].reset_index(drop=True),
        'X_test': X.iloc[test_idx].reset_index(drop=True),
        'y_train': y[train_idx],
        'y_test': y[test_idx],
        'w_train': weights[train_idx],
        'w_test': weights[test_idx],
        'train_positions': train_idx,
        'test_positions': test_idx,
        'feature_names': feature_cols,
        'baseline_features': list(BASELINE_FEATURE_COLS),
        'raw_main_features': list(RAW_MAIN_EFFECTS_COLS),
        'feature_blocks': FEATURE_BLOCKS,
        'full_capable_df': df,
    }


if __name__ == '__main__':
    from data_loader import load_findex_data

    raw_df = load_findex_data()
    capable_df = filter_capable_cohort(raw_df)
    print(f"Total surveyed: {len(raw_df):,}")
    print(f"Capable segment: {len(capable_df):,} ({len(capable_df)/len(raw_df)*100:.2f}%)")
    data = prepare_features_and_targets(capable_df)
    print(f"Enhanced leak-free features ({len(data['feature_names'])}):", data['feature_names'])
