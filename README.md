# Digital Merchant Payment Participation in India

This study uses the World Bank Global Findex India releases for 2021 and 2024 to examine digital merchant payment participation among adults meeting the survey's account, phone, and internet criteria.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`paper/paper.tex`](paper/paper.tex) | Active IEEE manuscript |
| [`paper/references.bib`](paper/references.bib) | Manuscript bibliography |
| [`src/`](src/) | Data validation, preprocessing, modeling, econometrics, and figure generation |
| [`figures/`](figures/) | Generated aggregate results and manuscript figures |
| `data/raw/` and `data/processed/` | Local input files and derived respondent-level data, excluded from Git |

The old phase materials and drafts are available in Git history. Build the current manuscript from source.

## Reproduce the analysis

1. Obtain the official CSV files and place both in `data/raw/`.
   - 2021 survey, `micro_ind.csv`. [Global Findex India 2021](https://doi.org/10.48529/8xhf-w759)
   - 2024 survey, `Findex_Microdata_2025_updateIndia.csv`. [Global Findex India 2025 release](https://doi.org/10.48529/c9vy-pq51)
2. For the verified Windows x86-64 setup, use Python 3.11.9 and install the pinned dependencies in an isolated environment. From the repo root:

   ```sh
   python -m pip install -r requirements-windows-py311.lock
   python src/main.py
   ```

3. Compile `paper/paper.tex` with IEEEtran and BibTeX. For example, run `latexmk -pdf paper.tex` from `paper/`.

If the benchmark completes and the subsequent econometric stage is interrupted, run `python src/main.py --econometrics-only` in a fresh process to regenerate the econometric and sensitivity outputs.

The input SHA-256 values for the verified run are:

| File | SHA-256 |
| --- | --- |
| `micro_ind.csv` | `64661eb4bd6af4a8183735b607c57caeee13f590d028cbf15506d8101a1b9e08` |
| `Findex_Microdata_2025_updateIndia.csv` | `1ec3c0a6acb88253498257234f6a7f467488902a89d7525c812ead800143fb1d` |

## Measurement and evaluation

- The two-wave outcome is the complement of `merchantpay_dig`, which includes online and in-store digital merchant payments. The direct 2024 in-store question has a separate cross-tabulation. [2024 outcome audit](figures/merchant_payment_outcome_audit_2024.csv)
- The weighted prevalence and probability contrasts use final survey weights. The public files lack sampling clusters, strata, and replicate weights, so the reported intervals are approximate. Wage-channel models distinguish known receipt methods and no receipt. Routed connectivity items use their eligible respondents for the adjusted contrasts. [Prevalence](figures/weighted_merchant_payment_prevalence.csv) · [Wage contrasts](figures/wage_recipient_contrasts.csv) · [Tracker response audit](figures/tracker_2024_responses.csv)
- The primary predictive evaluation trains on 2021 development respondents and scores the full 2024 cohort. Pooled model and ablation comparisons share the same 15 development folds. The tracker comparison uses the 2024 portion of the development/holdout split, with identical folds and respondents for core and augmented models. Paired intervals resample evaluation respondents within their wave and keep predictions fixed. The evaluation is retrospective. [Split manifest](figures/evaluation_splits.csv) · [Transfer results](figures/cross_wave_transfer.csv) · [Predictive intervals](figures/predictive_comparison_intervals.csv) · [Tracker comparison](figures/tracker_2024_holdout_intervals.csv)

The split manifest hashes sorted zero-based cohort positions as little-endian 64-bit integers. Fold-score hashes use positions within the corresponding development dataset. [Pooled fold scores](figures/cv_fold_scores.csv) · [Tracker fold scores](figures/tracker_2024_fold_scores.csv)

The gap decomposition reports the observed difference, covariate composition, and model residual in percentage points for pooled and group-specific logit references. The results record the number of attempted and usable bootstrap draws. [Gap decomposition](figures/decomposition_results.csv)

Weighted logit coefficient intervals use respondent-level score linearization within each survey wave. Rescaling all weights by the same factor leaves the odds ratios, standard errors, and intervals unchanged. TreeSHAP summaries describe unweighted holdout attributions on the fitted model's log-odds scale. [Odds ratios](figures/logit_odds_ratios.csv) · [Age and covariate sensitivity](figures/robustness_age_and_endogeneity.csv)

The full cohort contributes to prevalence. Model fit and evaluation require reported education and a valid yes or no on debit-card possession. The five exclusions are all in 2021, and all 2024 pooled assignments are retained. The raw-code audit reports unweighted counts and weighted shares, including blank responses, by wave and item. [Core response codes](figures/core_response_codes.csv)

The eligibility sensitivity analysis compares prevalence using the primary, account-and-phone, and account-only rules. It also refits the card and wage contrasts and crosses the primary and account-and-phone training and evaluation cohorts for 2021-to-2024 transfer. The broader source sample retains the primary development rows and adds a stratified 80% of newly eligible 2021 respondents with valid model responses. [Prevalence](figures/cohort_sensitivity_prevalence.csv) · [Adjusted contrasts](figures/cohort_sensitivity_adjusted_contrasts.csv) · [Forward prediction](figures/cohort_sensitivity_forward.csv)
The financial response sensitivity audit records routed emergency-difficulty responses separately and compares the primary models with refits omitting emergency, formal-saving, and receipt-channel predictors. [Response states](figures/emergency_response_states.csv) · [Forward sensitivity](figures/response_coding_forward.csv) · [Adjusted card contrasts](figures/response_coding_card_contrast.csv)
