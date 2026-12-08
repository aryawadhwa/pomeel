"""
Master Execution Pipeline:
Orchestrates end-to-end authentic data loading, leak-free feature engineering,
Repeated Stratified K-Fold CV, hierarchical & cross-wave transfer benchmarks,
Platt calibration, paired bootstrap intervals, and subgroup performance audits,
TreeSHAP explainability + interaction discovery, and full econometric suite.
"""

import argparse
import os
import sys
import warnings

import pandas as pd

from cohort_sensitivity import run_cohort_sensitivity
from data_loader import load_findex_data
from response_sensitivity import run_response_sensitivity
from econometrics import run_full_econometric_suite
from explainability import (
    generate_econometric_figures,
    generate_forward_comparison_figure,
    generate_interactions_and_calibration_figure,
    run_shap_analysis,
)
from models import (
    compare_models,
    compute_calibration_curve_data,
    development_cv_folds,
    make_calibrated_stack,
    make_lgb_classifier,
    make_plain_logit,
    make_xgb_classifier,
    paired_weighted_intervals,
    positions_fingerprint,
    run_cross_wave_transfer,
    run_fairness_audit,
    run_hierarchical_ablation,
    run_repeated_cv_benchmark,
    simple_benchmark_specs,
    train_logistic_baseline,
    train_model_with_postprocessing,
)
from preprocessor import (
    audit_2024_merchant_payment_outcomes,
    core_response_audit,
    filter_capable_cohort,
    has_core_model_responses,
    prepare_features_and_targets,
)

warnings.filterwarnings('ignore')


def run_econometrics(raw_df, capable_df, raw_capable_2024, development_index, feature_names):
    print("\n[Step 9] Running Full Econometric & Behavioral Audit Suite...")
    model_cohort = capable_df.loc[has_core_model_responses(capable_df)]
    raw_model_2024 = raw_capable_2024.loc[raw_capable_2024.index.intersection(model_cohort.index)]
    run_full_econometric_suite(
        model_cohort, raw_model_2024, development_index, output_dir='figures',
        prevalence_cohort=capable_df,
    )
    generate_econometric_figures(model_cohort, raw_capable_2024, output_dir='figures')

    print("\n[Step 10] Checking sensitivity to the cross-wave eligibility rule...")
    run_cohort_sensitivity(raw_df, development_index, feature_names)
    run_response_sensitivity(
        raw_df.loc[capable_df.index], model_cohort, development_index, feature_names,
    )


def main(*, econometrics_only=False):
    print("=" * 80)
    print("DIGITAL MERCHANT PAYMENT PARTICIPATION IN INDIA")
    print("=" * 80)

    # 1. Load Data (Strictly authentic World Bank microdata)
    print("\n[Step 1] Loading official World Bank Global Findex (2021 & 2024) India microdata...")
    try:
        raw_df = load_findex_data()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
    if set(raw_df['survey_wave'].unique()) != {2021, 2024}:
        raise ValueError('The two-wave benchmark requires both the 2021 and 2024 Findex India files')

    print(f"Total surveyed respondents in official dataset: {len(raw_df):,}")

    # 2. Filter Cohort
    print("\n[Step 2] Isolating the 'Capable' cohort (Account=1, Mobile=1, Internet=1)...")
    capable_df = filter_capable_cohort(raw_df)
    raw_capable_2024 = raw_df.loc[capable_df.index[capable_df['survey_wave'].eq(2024)]]
    n_capable = len(capable_df)
    pct_capable = (n_capable / len(raw_df)) * 100
    print(f"Digitally capable sub-population size: {n_capable:,} ({pct_capable:.2f}% of total surveyed)")

    nonuser_count = int((capable_df['no_digital_merchant_payment'] == 1).sum())
    digital_user_count = int((capable_df['no_digital_merchant_payment'] == 0).sum())
    print(f"  - No recorded digital merchant payment: {nonuser_count:,} ({nonuser_count/n_capable*100:.2f}%)")
    print(f"  - Digital Adopters (Made digital merchant payment): {digital_user_count:,} ({digital_user_count/n_capable*100:.2f}%)")

    os.makedirs('data/processed', exist_ok=True)
    capable_df.to_csv('data/processed/capable_cohort.csv', index=False)
    print("Saved processed cohort to data/processed/capable_cohort.csv")

    # 3. Partition Data (Leak-Free Feature Set)
    print("\n[Step 3] Preparing predictors and the stratified development/holdout split...")
    data = prepare_features_and_targets(capable_df, test_size=0.20, random_state=42)
    print(f"Train samples: {len(data['X_train'])}, Test samples: {len(data['X_test'])}")
    print(f"Pooled predictor count: {len(data['feature_names'])} ({len(data['baseline_features'])} in the reduced set)")

    os.makedirs('figures', exist_ok=True)
    core_response_audit(raw_df.loc[capable_df.index]).to_csv('figures/core_response_codes.csv', index=False)
    if not raw_capable_2024.empty:
        outcome_audit = audit_2024_merchant_payment_outcomes(raw_capable_2024)
        outcome_audit.to_csv('figures/merchant_payment_outcome_audit_2024.csv', index=False)

    wave = capable_df['survey_wave'].to_numpy()
    wave_train, wave_test = wave[data['train_positions']], wave[data['test_positions']]
    if econometrics_only:
        run_econometrics(raw_df, capable_df, raw_capable_2024, capable_df.index[data['train_positions']], data['feature_names'])
        return

    folds = development_cv_folds(data['y_train'], wave_train)

    print("\n[Step 4] Running forward validation and the reverse-wave diagnostic...")
    transfer_df, forward_intervals, split_manifest = run_cross_wave_transfer(
        capable_df, data['train_positions'], data['feature_names'], random_state=42,
    )
    transfer_df.to_csv('figures/cross_wave_transfer.csv', index=False)
    split_manifest.loc[len(split_manifest)] = {
        'Evaluation': 'Pooled holdout', 'Train_N': len(data['train_positions']), 'Test_N': len(data['test_positions']),
        'Train_Positions_SHA256': positions_fingerprint(data['train_positions']),
        'Test_Positions_SHA256': positions_fingerprint(data['test_positions']),
    }
    split_manifest.to_csv('figures/evaluation_splits.csv', index=False)
    print(transfer_df.to_string(index=False))

    print("\n[Step 4b] Running shared 5x3 cross-validation on the development sample...")
    cv_df, cv_fold_scores = run_repeated_cv_benchmark(
        data['X_train'],
        data['y_train'],
        data['w_train'],
        data['baseline_features'],
        folds,
        random_state=42,
    )
    cv_df.to_csv('figures/cv_ablation_table.csv', index=False)
    cv_fold_scores.to_csv('figures/cv_fold_scores.csv', index=False)

    print("\n[Step 4c] Running hierarchical domain-block ablation on the same folds...")
    hier_df = run_hierarchical_ablation(
        data['X_train'],
        data['y_train'],
        data['w_train'],
        data['feature_blocks'],
        folds,
        random_state=42,
    )
    hier_df.to_csv('figures/hierarchical_ablation.csv', index=False)
    print(hier_df.to_string(index=False))

    # 5. Fit the frozen model specifications on the pooled development sample.
    print("\n[Step 5] Fitting the frozen pooled model specifications...")
    plain_res = train_model_with_postprocessing(
        make_plain_logit,
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test'],
        data['w_train'], data['w_test'],
    )
    logit_res = train_logistic_baseline(
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test'],
        data['w_train'], data['w_test'], waves_train=wave_train,
    )
    xgb_res = train_model_with_postprocessing(
        lambda: make_xgb_classifier(42),
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test'],
        data['w_train'], data['w_test'],
    )
    lgb_res = train_model_with_postprocessing(
        lambda: make_lgb_classifier(42),
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test'],
        data['w_train'], data['w_test'],
    )
    stack_res = train_model_with_postprocessing(
        lambda: make_calibrated_stack(42),
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test'],
        data['w_train'], data['w_test'],
    )

    # 6. Evaluate held-out models, including calibration and subgroup performance.
    print("\n[Step 6] Held-Out Test Set Evaluation (Survey-Weighted):")
    results_map = {
        **{
            name: train_model_with_postprocessing(
                factory, data['X_train'][cols], data['y_train'], data['X_test'][cols],
                data['y_test'], data['w_train'], data['w_test'],
            )
            for name, factory, cols in simple_benchmark_specs(data['feature_names'])
        },
        'Plain Linear Logit': plain_res,
        'Spline-Logit (Baseline+)': logit_res,
        'XGBoost (Reg+FE)': xgb_res,
        'LightGBM (Reg+FE)': lgb_res,
        'Stacked + Platt Cal': stack_res,
    }
    comp_df = compare_models(results_map)
    print(comp_df.to_string(index=False))
    comp_df.to_csv('figures/model_comparison_table.csv', index=False)
    logit_res['odds_ratios'].to_csv('figures/logit_odds_ratios.csv')

    holdout_intervals = paired_weighted_intervals(
        'Pooled holdout', data['y_test'], data['w_test'], wave_test,
        {k: v['y_pred_prob'] for k, v in results_map.items()},
        'Plain Linear Logit',
    )
    pd.concat([forward_intervals, holdout_intervals], ignore_index=True).to_csv(
        'figures/predictive_comparison_intervals.csv', index=False,
    )
    generate_forward_comparison_figure(output_dir='figures')

    cal_df = compute_calibration_curve_data(
        data['y_test'],
        {
            'Spline-Logit': logit_res['y_pred_prob'],
            'Regularized XGBoost': xgb_res['y_pred_prob'],
            'Stacked + Platt Cal': stack_res['y_pred_prob'],
        },
        data['w_test'],
    )
    cal_df.to_csv('figures/calibration_reliability.csv', index=False)

    fair_df = run_fairness_audit(data['X_test'], data['y_test'], data['w_test'], stack_res['y_pred_prob'])
    fair_df.to_csv('figures/fairness_audit.csv', index=False)

    # 7. TreeSHAP Explainability + Interaction Discovery
    print("\n[Step 7] Computing TreeSHAP Values, Interactions & Generating High-Res Visualizations...")
    shap_results = run_shap_analysis(
        xgb_res['model'],
        data['X_train'],
        data['X_test'],
        data['feature_names'],
        output_dir='figures',
    )
    generate_interactions_and_calibration_figure(output_dir='figures', comp_df=comp_df)

    print("\n[Step 8] Top pooled XGBoost predictor attributions (TreeSHAP):")
    print(shap_results['importance_df'][['Feature', 'Mean_Absolute_SHAP']].head(12).to_string(index=False))

    run_econometrics(raw_df, capable_df, raw_capable_2024, capable_df.index[data['train_positions']], data['feature_names'])

    print("\n" + "=" * 80)
    print("TWO-WAVE ANALYSIS COMPLETED SUCCESSFULLY")
    print("All CV tables, paired intervals, SHAP figures, and econometric CSVs exported to 'figures/'")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the India Findex analysis")
    parser.add_argument("--econometrics-only", action="store_true", help="Run descriptive, econometric, and sensitivity outputs")
    main(econometrics_only=parser.parse_args().econometrics_only)
