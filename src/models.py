"""
Predictive Modeling & Validation Module:
Implements:
1. Survey-Weighted Econometric Logistic Regression (GLM with Odds Ratios & CIs)
2. Non-Linear Spline + One-Hot Logistic Regression
3. Constrained, Regularized Gradient Boosted Trees (XGBoost & LightGBM)
4. Diverse 4-Family Stacking Ensemble (SplineLogit + XGB + LGBM + ExtraTrees)
5. Platt Sigmoid Calibration and Fixed Classification Thresholds
6. Repeated Stratified K-Fold CV (5x3 = 15 evaluations) preserving survey weights (wgt)
"""

from hashlib import sha256
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMClassifier
from sklearn import set_config
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from xgboost import XGBClassifier
from preprocessor import FEATURE_BLOCKS, RAW_MAIN_EFFECTS_COLS, has_core_model_responses
from survey_inference import weighted_logit_summary

set_config(enable_metadata_routing=True)


def make_plain_logit(C: float = 1.0, random_state: int = 42) -> Pipeline:
    """Standard linear Logistic Regression with scaling."""
    sc = StandardScaler().set_fit_request(sample_weight=False)
    lr = LogisticRegression(C=C, max_iter=1000, random_state=random_state).set_fit_request(sample_weight=True)
    return Pipeline([('sc', sc), ('clf', lr)])


def make_spline_logit(C: float = 0.3, random_state: int = 42) -> Pipeline:
    """Logistic Regression with B-splines on age and one-hot encoding on educ/inc_q."""
    sp = SplineTransformer(n_knots=4, degree=3).set_fit_request(sample_weight=False)
    ohe = OneHotEncoder(drop='first', handle_unknown='ignore')
    pre = ColumnTransformer(
        [
            ('age_sp', sp, ['age']),
            ('cat', ohe, ['educ', 'inc_q']),
        ],
        remainder='passthrough',
    )
    sc = StandardScaler().set_fit_request(sample_weight=False)
    lr = LogisticRegression(C=C, max_iter=1000, random_state=random_state).set_fit_request(sample_weight=True)
    return Pipeline([('pre', pre), ('sc', sc), ('clf', lr)])


def make_xgb_classifier(random_state: int = 42) -> XGBClassifier:
    """Constrained, regularized XGBoost calibrated for ~2,000-row survey data."""
    return XGBClassifier(
        n_estimators=200,
        max_depth=3,
        min_child_weight=12,
        learning_rate=0.03,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_alpha=0.5,
        reg_lambda=2.5,
        random_state=random_state,
        eval_metric='logloss',
        n_jobs=1,
    ).set_fit_request(sample_weight=True)


def make_lgb_classifier(random_state: int = 42) -> LGBMClassifier:
    """Constrained, regularized LightGBM classifier."""
    return LGBMClassifier(
        n_estimators=200,
        max_depth=3,
        num_leaves=7,
        min_child_samples=25,
        learning_rate=0.03,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_alpha=0.5,
        reg_lambda=2.5,
        random_state=random_state,
        verbose=-1,
        n_jobs=1,
    ).set_fit_request(sample_weight=True)


def make_extratrees_classifier(random_state: int = 42) -> ExtraTreesClassifier:
    """Regularized ExtraTrees for ensemble diversity."""
    return ExtraTreesClassifier(
        n_estimators=300,
        max_depth=7,
        min_samples_leaf=10,
        max_features=0.70,
        random_state=random_state,
        n_jobs=1,
    ).set_fit_request(sample_weight=True)


def make_stacked_ensemble(random_state: int = 42) -> StackingClassifier:
    """4-family StackingClassifier trained on out-of-fold predictions."""
    estimators = [
        ('logit', make_spline_logit(random_state=random_state)),
        ('xgb', make_xgb_classifier(random_state=random_state)),
        ('lgb', make_lgb_classifier(random_state=random_state)),
        ('et', make_extratrees_classifier(random_state=random_state)),
    ]
    meta = LogisticRegression(C=1.0, max_iter=1000).set_fit_request(sample_weight=True)
    return StackingClassifier(estimators=estimators, final_estimator=meta, cv=5, n_jobs=1)


def make_calibrated_stack(random_state: int = 42) -> CalibratedClassifierCV:
    """Platt Sigmoid calibration wrapped around the 4-family stack."""
    return CalibratedClassifierCV(
        make_stacked_ensemble(random_state=random_state),
        method='sigmoid',
        cv=3,
    ).set_fit_request(sample_weight=True)


def weighted_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    w: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Computes survey-weighted Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_w = float(np.sum(w))
    for i, (b0, b1) in enumerate(zip(bins[:-1], bins[1:])):
        m = (y_prob >= b0) & (y_prob <= b1 if i == n_bins - 1 else y_prob < b1)
        if np.any(m):
            bw = float(np.sum(w[m]))
            acc = float(np.average(y_true[m], weights=w[m]))
            conf = float(np.average(y_prob[m], weights=w[m]))
            ece += (bw / total_w) * abs(acc - conf)
    return float(ece)


def weighted_probability_scores(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    """Score probabilities with survey weights on a common scale."""
    return {
        'ROC_AUC': roc_auc_score(y, p, sample_weight=w),
        'Average_Precision': average_precision_score(y, p, sample_weight=w),
        'Brier_Score': brier_score_loss(y, p, sample_weight=w),
        'Weighted_ECE': weighted_ece(y, p, w),
    }


def compute_weighted_metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    """Report probability metrics and classification at the common 0.50 cutoff."""
    predicted = p >= 0.50
    return {
        **weighted_probability_scores(y, p, w),
        'F1_05': f1_score(y, predicted, sample_weight=w),
        'Balanced_Accuracy_05': balanced_accuracy_score(y, predicted, sample_weight=w),
    }


def train_logistic_baseline(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    w_train: np.ndarray = None,
    w_test: np.ndarray = None,
    waves_train: np.ndarray = None,
) -> Dict[str, Any]:
    """
    Fits a non-collinear survey-weighted GLM Binomial (Logit) baseline
    for Odds Ratios & 95% Confidence Intervals alongside Spline-Logit metrics.
    """
    # Drop exact algebraic sums (intensities & interaction duplicates) for well-conditioned GLM
    drop_for_glm = {'cash_inflow_intensity', 'bank_inflow_intensity', 'age_over_40', 'educ_x_inc'}
    glm_cols = [c for c in X_train.columns if c not in drop_for_glm]

    X_tr_glm = sm.add_constant(X_train[glm_cols])

    if waves_train is None:
        waves_train = X_train.get('wave_2024', pd.Series(0, index=X_train.index)).to_numpy()
    glm_res, coefficients = weighted_logit_summary(
        X_tr_glm, y_train, w_train if w_train is not None else np.ones(len(y_train)), waves_train,
    )
    odds_ratios = coefficients[['Coefficient', 'Std_Error', 'p_value']].assign(
        Odds_Ratio=np.exp(coefficients['Coefficient']),
        CI_lower=np.exp(coefficients['CI_Low']),
        CI_upper=np.exp(coefficients['CI_High']),
    )

    # Fit Spline + One-Hot Logistic Regression for predictive benchmark
    spline_logit = make_spline_logit()
    spline_logit.fit(X_train, y_train, sample_weight=w_train)
    y_pred_prob = spline_logit.predict_proba(X_test)[:, 1]
    metrics = compute_weighted_metrics(y_test, y_pred_prob, w_test)

    return {
        'model': spline_logit,
        'glm_model': glm_res,
        'odds_ratios': odds_ratios,
        'metrics': metrics,
        'y_pred_prob': y_pred_prob,
        'y_pred': (y_pred_prob >= 0.50).astype(int),
    }


def train_model_with_postprocessing(
    model_fn: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    w_train: np.ndarray,
    w_test: np.ndarray,
) -> Dict[str, Any]:
    """Fit a frozen model specification and score its held-out predictions."""
    clf = model_fn()
    clf.fit(X_train, y_train, sample_weight=w_train)

    y_pred_prob = clf.predict_proba(X_test)[:, 1]
    metrics = compute_weighted_metrics(y_test, y_pred_prob, w_test)
    return {
        'model': clf,
        'metrics': metrics,
        'y_pred_prob': y_pred_prob,
        'y_pred': (y_pred_prob >= 0.50).astype(int),
    }


def development_cv_folds(y: np.ndarray, waves: np.ndarray, random_state: int = 42):
    """Generate one fixed set of development folds shared by every comparison."""
    labels = 2 * waves + y
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=random_state)
    return list(splitter.split(y, labels))


def positions_fingerprint(positions: np.ndarray) -> str:
    return sha256(np.sort(positions).astype('<i8').tobytes()).hexdigest()


def simple_benchmark_specs(feature_cols: List[str]):
    """Define low-complexity comparators for the available feature set."""
    demographic_cols = FEATURE_BLOCKS['Block 1: Socio-Demographics Only']
    specs = [
        ('Prevalence only', lambda **_: DummyClassifier(strategy='prior'), ['age']),
        ('Debit card only', make_plain_logit, ['has_debit_card']),
        ('Demographics and debit card', make_plain_logit,
         [c for c in demographic_cols if c in feature_cols] + ['has_debit_card']),
        ('Additive spline logit', make_spline_logit, [c for c in RAW_MAIN_EFFECTS_COLS if c in feature_cols]),
    ]
    if 'wave_2024' in feature_cols:
        specs.insert(1, ('Survey wave only', make_plain_logit, ['wave_2024']))
    return specs


def score_development_folds(
    model_fn: Callable[[], Any], X: pd.DataFrame, y: np.ndarray, w: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    rows = []
    for number, (train, test) in enumerate(folds, start=1):
        model = model_fn().fit(X.iloc[train], y[train], sample_weight=w[train])
        prob = model.predict_proba(X.iloc[test])[:, 1]
        rows.append({
            'Fold': number,
            'Train_N': len(train),
            'Validation_N': len(test),
            'Validation_Positions_SHA256': positions_fingerprint(test),
            **compute_weighted_metrics(y[test], prob, w[test]),
        })
    return pd.DataFrame(rows)


def run_repeated_cv_benchmark(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    baseline_features: List[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score every candidate on the same development-only folds."""
    configs = [
        *[(name, factory, X[cols]) for name, factory, cols in simple_benchmark_specs(list(X))],
        ('Baseline XGBoost (9 Core Vars)', make_xgb_classifier, X[baseline_features]),
        ('Ablation XGBoost (No Debit Card)', make_xgb_classifier, X.drop(columns='has_debit_card')),
        ('Plain Linear Logit (Enhanced)', make_plain_logit, X),
        ('Spline + OneHot Logit (Enhanced)', make_spline_logit, X),
        ('Regularized XGBoost (Enhanced)', make_xgb_classifier, X),
        ('Regularized LightGBM (Enhanced)', make_lgb_classifier, X),
        ('Stacked Ensemble + Platt Cal', make_calibrated_stack, X),
    ]
    summaries = []
    fold_tables = []
    metric_cols = ('ROC_AUC', 'Average_Precision', 'Brier_Score', 'Weighted_ECE', 'F1_05', 'Balanced_Accuracy_05')
    for name, factory, design in configs:
        scores = score_development_folds(lambda: factory(random_state=random_state), design, y, w, folds)
        fold_tables.append(scores.assign(Model_Configuration=name))
        summaries.append({
            'Model_Configuration': name,
            'N_Folds': len(scores),
            **{f'{key}_Mean': float(scores[key].mean()) for key in metric_cols},
            'ROC_AUC_Std': float(scores['ROC_AUC'].std(ddof=0)),
        })
        print(f"  [CV] {name:34s} | AUC: {scores['ROC_AUC'].mean():.4f} | AP: {scores['Average_Precision'].mean():.4f}")
    return pd.DataFrame(summaries), pd.concat(fold_tables, ignore_index=True)


def run_hierarchical_ablation(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    feature_blocks: Dict[str, List[str]],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    random_state: int = 42,
) -> pd.DataFrame:
    """Score feature blocks on the same development folds as the model benchmark."""
    rows = []
    for block_name, cols in feature_blocks.items():
        for name, factory in [('Plain Logit', make_plain_logit), ('XGBoost', make_xgb_classifier)]:
            scores = score_development_folds(lambda: factory(random_state=random_state), X[cols], y, w, folds)
            rows.append({
                'Feature_Block': block_name,
                'Num_Features': len(cols),
                'Model': name,
                'N_Folds': len(scores),
                'ROC_AUC_Mean': scores['ROC_AUC'].mean(),
                'ROC_AUC_Std': scores['ROC_AUC'].std(ddof=0),
                'Average_Precision_Mean': scores['Average_Precision'].mean(),
                'Brier_Score_Mean': scores['Brier_Score'].mean(),
            })
    return pd.DataFrame(rows)


def paired_weighted_intervals(
    evaluation: str, y: np.ndarray, w: np.ndarray, waves: np.ndarray,
    predictions: Dict[str, np.ndarray], reference: str, n_draws: int = 1000, random_state: int = 42,
) -> pd.DataFrame:
    """Paired respondent bootstrap for fixed predictions, resampling within wave."""
    rng = np.random.default_rng(random_state)
    groups = [np.flatnonzero(waves == wave) for wave in np.unique(waves)]
    models = list(predictions)
    point = pd.DataFrame.from_dict(
        {name: weighted_probability_scores(y, p, w) for name, p in predictions.items()}, orient='index',
    )
    bootstrap = np.empty((n_draws, len(models), len(point.columns)))
    retained = 0
    for _ in range(n_draws):
        idx = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        if np.unique(y[idx]).size != 2:
            continue
        for j, name in enumerate(models):
            bootstrap[retained, j] = list(weighted_probability_scores(y[idx], predictions[name][idx], w[idx]).values())
        retained += 1
    if retained == 0:
        raise ValueError('No bootstrap draws included both outcome classes')

    ref = models.index(reference)
    rows = []
    for j, name in enumerate(models):
        for k, metric in enumerate(point.columns):
            values = bootstrap[:retained, j, k]
            lo, hi = np.quantile(values, [0.025, 0.975])
            diffs = values - bootstrap[:retained, ref, k]
            diff_lo, diff_hi = np.quantile(diffs, [0.025, 0.975])
            rows.append({
                'Evaluation': evaluation, 'Model': name, 'Reference': reference, 'Metric': metric,
                'Estimate': point.loc[name, metric], 'CI_Low': lo, 'CI_High': hi,
                'Difference_vs_Reference': point.loc[name, metric] - point.loc[reference, metric],
                'Difference_CI_Low': diff_lo, 'Difference_CI_High': diff_hi, 'Bootstrap_Draws': retained,
            })
    return pd.DataFrame(rows)


def run_cross_wave_transfer(
    capable_df: pd.DataFrame,
    development_positions: np.ndarray,
    feature_cols: List[str],
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit frozen specifications on development respondents from one source wave."""
    feature_cols = [c for c in feature_cols if 'wave' not in c]
    cohort = capable_df.reset_index(drop=True)
    retained = has_core_model_responses(cohort).to_numpy()
    development = cohort.iloc[development_positions[retained[development_positions]]]
    cohort = cohort.loc[retained]
    source_21 = development.loc[development['survey_wave'].eq(2021)]
    source_24 = development.loc[development['survey_wave'].eq(2024)]
    target = 'no_digital_merchant_payment'
    train_n = min(len(source_21), len(source_24))
    if len(source_21) > train_n:
        source_21, _ = train_test_split(source_21, train_size=train_n, stratify=source_21[target], random_state=random_state)
    if len(source_24) > train_n:
        source_24, _ = train_test_split(source_24, train_size=train_n, stratify=source_24[target], random_state=random_state)

    specs = [
        *simple_benchmark_specs(feature_cols),
        ('Plain Linear Logit', make_plain_logit, feature_cols),
        ('Spline + OneHot Logit', make_spline_logit, feature_cols),
        ('Regularized XGBoost', make_xgb_classifier, feature_cols),
        ('Regularized LightGBM', make_lgb_classifier, feature_cols),
        ('Stacked + Platt Cal', make_calibrated_stack, feature_cols),
    ]
    rows, split_rows, interval_tables = [], [], []
    for direction, train, test_wave, role in [
        ('Train 2021 -> Test 2024', source_21, 2024, 'Primary forward'),
        ('Train 2024 -> Test 2021', source_24, 2021, 'Reverse diagnostic'),
    ]:
        test = cohort.loc[cohort['survey_wave'].eq(test_wave)]
        split_rows.append({'Evaluation': role, 'Train_N': len(train), 'Test_N': len(test),
                           'Train_Positions_SHA256': positions_fingerprint(train.index.to_numpy()),
                           'Test_Positions_SHA256': positions_fingerprint(test.index.to_numpy())})
        y_tr, w_tr = train[target].to_numpy(), train['wgt'].to_numpy()
        y_te, w_te = test[target].to_numpy(), test['wgt'].to_numpy()
        predictions = {}
        for name, factory, cols in specs:
            model = factory(random_state=random_state)
            model.fit(train[cols], y_tr, sample_weight=w_tr)
            predictions[name] = model.predict_proba(test[cols])[:, 1]
            rows.append({'Transfer_Direction': direction, 'Evaluation_Role': role, 'Train_N': len(train),
                         'Test_N': len(test), 'Model': name, **weighted_probability_scores(y_te, predictions[name], w_te)})
        if role == 'Primary forward':
            interval_tables.append(paired_weighted_intervals(
                role, y_te, w_te, test['survey_wave'].to_numpy(), predictions, 'Plain Linear Logit', random_state=random_state,
            ))
    return pd.DataFrame(rows), pd.concat(interval_tables, ignore_index=True), pd.DataFrame(split_rows)


def compute_calibration_curve_data(
    y_test: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    w_test: np.ndarray,
    n_bins: int = 8,
) -> pd.DataFrame:
    """Computes survey-weighted reliability curve bins across models."""
    rows = []
    for m_name, probs in probs_dict.items():
        quantiles = np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1))
        quantiles[0], quantiles[-1] = 0.0, 1.0
        for i in range(n_bins):
            m = (probs >= quantiles[i]) & (probs <= quantiles[i + 1] if i == n_bins - 1 else probs < quantiles[i + 1])
            if np.any(m):
                rows.append({
                    'Model': m_name,
                    'Bin': i + 1,
                    'Mean_Predicted_Prob': float(np.average(probs[m], weights=w_test[m])),
                    'Observed_Cash_Rate': float(np.average(y_test[m], weights=w_test[m])),
                    'Bin_Weight': float(np.sum(w_test[m])),
                    'Count': int(np.sum(m)),
                })
    return pd.DataFrame(rows)


def run_fairness_audit(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    w_test: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Audits subgroup discrimination, calibration, and error parity on held-out test split."""
    strata = [
        ('Overall Test', np.ones(len(X_test), dtype=bool)),
        ('Female', (X_test['female'] == 1).values),
        ('Male', (X_test['female'] == 0).values),
        ('Urban', (X_test['is_urban'] == 1).values),
        ('Rural', (X_test['is_urban'] == 0).values),
        ('Age < 40', (X_test['age'] < 40).values),
        ('Age >= 40', (X_test['age'] >= 40).values),
    ]
    rows = []
    y_pred = (y_prob >= threshold).astype(int)
    for label, mask in strata:
        yt, yp, pr, wt = y_test[mask], y_prob[mask], y_pred[mask], w_test[mask]
        pos = yt == 1
        neg = yt == 0
        tpr = float(np.average(pr[pos] == 1, weights=wt[pos])) if np.any(pos) else np.nan
        fpr = float(np.average(pr[neg] == 1, weights=wt[neg])) if np.any(neg) else np.nan
        rows.append({
            'Subgroup': label,
            'N': int(mask.sum()),
            'Observed_Cash_Rate': float(np.average(yt, weights=wt)),
            'Predicted_Cash_Rate': float(np.average(yp, weights=wt)),
            'ROC_AUC': float(roc_auc_score(yt, yp, sample_weight=wt)),
            'Brier_Score': float(brier_score_loss(yt, yp, sample_weight=wt)),
            'Weighted_ECE': weighted_ece(yt, yp, wt),
            'TPR_Recall': tpr,
            'FPR': fpr,
        })
    return pd.DataFrame(rows)


def compare_models(results_dict: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Constructs a comparative held-out evaluation table across all trained models."""
    metrics = ['ROC_AUC', 'Average_Precision', 'F1_05', 'Balanced_Accuracy_05', 'Brier_Score', 'Weighted_ECE']
    metric_labels = [
        'ROC-AUC Score',
        'Average Precision',
        'F1-Score (Threshold = 0.50)',
        'Balanced Accuracy (Threshold = 0.50)',
        'Brier Score (lower is better)',
        'Weighted ECE (lower is better)',
    ]
    data = {'Metric': metric_labels}
    for model_name, res in results_dict.items():
        data[model_name] = [res['metrics'][m] for m in metrics]
    return pd.DataFrame(data)
