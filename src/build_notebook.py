from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "finaccess_financial_status_model.ipynb"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "tables" / "run_summary.json"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    dataset = summary["dataset"]
    target = dataset["target_share"]
    best = summary["best_model"]
    weighted_f1 = summary["best_weighted_f1"]
    macro_f1 = summary["best_macro_f1"]
    accuracy = summary["best_accuracy"]

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}

    cells = [
        md(
            f"""
            # DataSprint 2026 - FinAccess Financial Status Prediction

            **Objective:** predict whether a Kenyan adult's financial situation has **Improved**, **Stayed the same**, or **Worsened** using the curated 2024 FinAccess Household Survey dataset.

            **Final model:** {best}

            **Held-out test performance:** weighted F1 = **{weighted_f1:.3f}**, macro F1 = **{macro_f1:.3f}**, accuracy = **{accuracy:.3f}**.

            The analysis follows the competition brief and Mission Control guidance: read the problem, understand the data, clean deliberately, split before modelling, evaluate with weighted F1, and translate model drivers into decisions.
            """
        ),
        md(
            """
            ## 1. Setup and end-to-end run

            Running the next cell regenerates all processed data, model metrics, tables, figures, and the saved local model artifact. The raw anonymised workbook is expected at `data/raw/finaccess2024_datasprint.xlsx`.
            """
        ),
        code(
            """
            from pathlib import Path
            import json
            import pandas as pd

            ROOT = Path.cwd()
            if ROOT.name == "notebooks":
                ROOT = ROOT.parent

            import sys
            sys.path.append(str(ROOT / "src"))

            from run_analysis import main as run_pipeline

            # Uncomment to rerun the complete pipeline from the notebook.
            # run_pipeline()

            summary = json.loads((ROOT / "outputs" / "tables" / "run_summary.json").read_text())
            metrics = pd.read_csv(ROOT / "outputs" / "tables" / "model_comparison.csv")
            report = pd.read_csv(ROOT / "outputs" / "tables" / "classification_report.csv")
            importance = pd.read_csv(ROOT / "outputs" / "tables" / "permutation_importance.csv")
            """
        ),
        md(
            f"""
            ## 2. Dataset overview

            The curated file contains **{dataset["rows"]:,} respondents** and 28 original variables before feature engineering. The target is imbalanced:

            - Worsened: **{target["Worsened"]:.1f}%**
            - Stayed the same: **{target["Stayed the same"]:.1f}%**
            - Improved: **{target["Improved"]:.1f}%**

            `barriers_bank` missingness is treated as meaningful and imputed as `No barrier`, following the participant brief. Numeric income fields are already present in the curated file and are used to create income-band and income-per-capita features.

            ![Target distribution](../outputs/figures/01_target_distribution.png)
            """
        ),
        code(
            """
            summary["dataset"]["target_counts"], summary["dataset"]["numeric_summary"]
            """
        ),
        md(
            """
            ## 3. EDA findings

            Financial deterioration is not only an income story. The clearest separation appears in financial-health indicators: food security, non-food spending, debt stress, emergency liquidity, and ease of raising emergency funds.

            ![Financial health worsened rate](../outputs/figures/02_financial_health_worsened_rate.png)

            Shocks raise deterioration rates across every income band. This is the strongest policy story because it shows that resilience tools matter even outside the lowest income segment.

            ![Income and shock worsened rate](../outputs/figures/03_income_shock_worsened_rate.png)
            """
        ),
        md(
            """
            Geographic targeting matters too. County remains one of the most important predictors after permutation testing, so a national solution should still include county-level prioritisation.

            ![County hotspots](../outputs/figures/04_county_worsened_hotspots.png)

            The highest-priority segment combines weak financial-health signals with a liquidity gap.

            ![Priority segment heatmap](../outputs/figures/05_priority_segment_heatmap.png)
            """
        ),
        md(
            """
            ## 4. Modelling approach

            The pipeline uses:

            - Train/test split: 80/20, stratified by `financial_status`, random state 42.
            - Metric: weighted F1, because the target is imbalanced and the brief explicitly warns against accuracy-only evaluation.
            - Preprocessing: median imputation for numeric variables; categorical imputation; one-hot encoding for linear/tree baselines; target encoding for the final random forest.
            - Candidate models: majority baseline, balanced logistic regression, balanced random forest, extra trees, histogram gradient boosting, CatBoost, and target-encoded random forest.

            ![Model comparison](../outputs/figures/06_model_comparison_weighted_f1.png)
            """
        ),
        code(
            """
            metrics
            """
        ),
        md(
            """
            ## 5. Model performance

            The best model materially improves over the majority baseline. The model is strongest at identifying `Worsened`, which aligns with the challenge's guiding question about financial deterioration. `Stayed the same` remains the hardest class, which is expected because it is a middle category between improvement and decline.

            ![Confusion matrix](../outputs/figures/07_confusion_matrix.png)
            """
        ),
        code(
            """
            report
            """
        ),
        md(
            """
            ## 6. Key drivers

            Permutation importance was computed on the held-out test set. The strongest drivers are age, county, financial-health band, marital status, food security, debt stress, education, savings-channel mix, and shock/default combinations.

            ![Feature importance](../outputs/figures/08_feature_importance.png)
            """
        ),
        code(
            """
            importance.head(15)
            """
        ),
        md(
            """
            ## 7. Recommendations

            1. Prioritise emergency-liquidity products for people who cannot raise KSh 13,000 within a month or find emergency funds difficult to access.
            2. Pair credit access with debt-stress monitoring. Deterioration is linked to debt stress and default combinations, not just whether someone has used a loan.
            3. Use county-level targeting for interventions instead of assuming one national pattern.
            4. Protect shock-exposed households with savings nudges, flexible repayment, insurance, and short-term income-smoothing support.
            5. Treat financial health as the north-star outcome: food security, non-food spending control, debt comfort, and emergency access are more actionable than product ownership alone.

            The model is best used as a triage and insight tool, not as an automated eligibility gate. It should support human policy decisions and be monitored for fairness across county, gender, disability, and rural/urban groups.
            """
        ),
        md(
            """
            ## Reproducibility notes

            - Raw data: `data/raw/finaccess2024_datasprint.xlsx`
            - Pipeline: `src/run_analysis.py`
            - Processed data: `data/processed/finaccess2024_model_ready.csv`
            - Figures: `outputs/figures/*.png`
            - Metrics and reports: `outputs/tables/*.csv` and `outputs/tables/*.json`
            - Local model artifact: `outputs/models/best_model.joblib` (ignored in Git because it is too large for GitHub)
            """
        ),
    ]

    nb.cells = cells
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
