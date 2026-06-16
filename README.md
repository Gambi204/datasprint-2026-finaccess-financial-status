# DataSprint 2026 - FinAccess Financial Status Prediction

Team Name: **Provenance**

Team Members:
  - `Tait Benjamin Lepilal`
  - `Riungu Emmanuel Mugambi`
  - `Kimani Peter Njau`

## Executive Summary

This project predicts whether a Kenyan adult's financial situation has **Improved**, **Stayed the same**, or **Worsened** using the curated 2024 FinAccess Household Survey dataset. The strongest submission story is not just model performance: it is the answer to the guiding question.

**Core finding:** financial deterioration is driven by a combination of demographic life stage, county context, financial-health stress, food security, debt stress, shocks/defaults, and savings-channel patterns. Product access alone is not enough; resilience and emergency liquidity are the sharper intervention levers.

Final held-out test result:

| Model | Weighted F1 | Macro F1 | Accuracy |
| --- | ---: | ---: | ---: |
| Target-encoded random forest | 0.553 | 0.493 | 0.574 |
| Random forest balanced | 0.544 | 0.491 | 0.554 |
| Extra trees balanced | 0.537 | 0.481 | 0.548 |
| Hist gradient boosting | 0.535 | 0.491 | 0.528 |
| CatBoost categorical | 0.528 | 0.484 | 0.523 |
| Logistic regression balanced | 0.523 | 0.483 | 0.513 |
| Majority baseline | 0.363 | 0.230 | 0.526 |

## Repository Structure

```text
data/
  raw/finaccess2024_datasprint.xlsx
  processed/finaccess2024_model_ready.csv
docs/source_notes.md
notebooks/finaccess_financial_status_model.ipynb
outputs/
  figures/*.png
  tables/*.csv and *.json
  presentation/DataSprint2026_FinAccess_Financial_Status.pptx
src/
  run_analysis.py
  build_notebook.py
requirements.txt
```

`outputs/models/best_model.joblib` is generated locally but ignored in Git because it is larger than GitHub's normal file limit.

## Data

The dataset is the curated DataSprint file derived from the 2024 FinAccess Household Survey. The official FinAccess site lists the 2024 report, manual, questionnaire, and anonymised weighted datasets. The official methodology page states that FinAccess supports financial inclusion measurement, evidence-based policy decisions, and policy/industry understanding of Kenya's financial landscape. It also reports 20,871 interviewed households and an 84.6% response rate.

Dataset shape after cleaning and feature engineering:

- Rows: 20,871
- Original variables: 28
- Model-ready variables: 40
- Target distribution: Worsened 52.6%, Stayed the same 26.9%, Improved 20.5%

## Methodology

1. Cleaned string inconsistencies and converted numeric fields.
2. Filled missing `barriers_bank` values as `No barrier`, following the competition brief.
3. Engineered policy-relevant features:
   - `income_band`
   - `income_per_capita`
   - `any_savings`
   - `any_loan`
   - `loan_channel_mix`
   - `savings_channel_mix`
   - `shock_default_combo`
   - `financial_health_positive_count`
   - `financial_health_band`
   - `emergency_liquidity_gap`
4. Used an 80/20 stratified train/test split with `random_state=42`.
5. Compared six real candidate models against a majority-class baseline.
6. Selected the target-encoded random forest by held-out weighted F1.
7. Used held-out permutation importance to identify drivers.

Weighted F1 is the primary metric because the target is imbalanced and the competition brief warns against accuracy-only evaluation.

## Key Findings

![Target distribution](outputs/figures/01_target_distribution.png)

![Financial health worsened rate](outputs/figures/02_financial_health_worsened_rate.png)

![Income and shock worsened rate](outputs/figures/03_income_shock_worsened_rate.png)

![County hotspots](outputs/figures/04_county_worsened_hotspots.png)

![Priority segment heatmap](outputs/figures/05_priority_segment_heatmap.png)

Top model drivers by held-out permutation importance:

1. Age
2. County
3. Financial-health band
4. Marital status
5. Food security
6. Debt stress
7. Shock/default combination
8. Education level
9. Savings-channel mix
10. Rural/urban location type

## Recommendations

1. **Prioritise emergency liquidity.** People unable to raise KSh 13,000 within one month, or who find emergency funds difficult to access, are a high-priority intervention segment.
2. **Move beyond access toward resilience.** Product ownership is less actionable than whether households can absorb shocks, manage debt, and maintain food/non-food spending.
3. **Target county-specific stress patterns.** County remains a top predictor, so national programmes should include local targeting and monitoring.
4. **Pair credit with debt-stress safeguards.** Default and debt stress are deterioration signals; flexible repayment, refinancing pathways, and early warning systems matter.
5. **Use savings channels as stabilisers.** Formal/informal savings patterns should inform nudges, group-based savings support, and bank/SACCO partnerships.

## Reproduce the Analysis

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the full pipeline:

```powershell
.venv\Scripts\python.exe src\run_analysis.py
```

Regenerate the notebook:

```powershell
.venv\Scripts\python.exe src\build_notebook.py
```

## Deliverables

- Notebook: `notebooks/finaccess_financial_status_model.ipynb`
- Visualisations: `outputs/figures/*.png`
- Metrics/tables: `outputs/tables/*`
- Presentation: `outputs/presentation/DataSprint2026_FinAccess_Financial_Status.pptx`

## Sources

- Official FinAccess reports and datasets: https://finaccess.knbs.or.ke/reports-and-datasets
- Official FinAccess methodology: https://finaccess.knbs.or.ke/methodology
- Official FinAccess financial access definitions: https://finaccess.knbs.or.ke/access
- scikit-learn F1 score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
- scikit-learn train/test split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
- scikit-learn permutation importance: https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html
