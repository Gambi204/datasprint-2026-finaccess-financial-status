# Source Notes

## Competition documents

- `DataSprint2026_Problem_Statement_SDC.pdf`: defines the challenge as a multiclass classification task predicting `financial_status` as `Improved`, `Stayed the same`, or `Worsened`; states the guiding question on financial deterioration drivers; requires notebook, at least five visualisations, weighted F1 evaluation, interpretation, and a 7-slide deck.
- `DataSprint2026_Participant_Brief_SDC.pdf`: gives the expected workflow, target distribution, missing-value treatment for `barriers_bank`, and required slide structure.
- `Data_Science_Mission_Control.pdf`: reinforces the CRISP-DM-style workflow: problem understanding, EDA, cleaning, train/test split, simple baselines, weighted F1/confusion matrix, documentation, and visual storytelling.

## External research used

- Official FinAccess reports and data page: https://finaccess.knbs.or.ke/reports-and-datasets
  - Confirms the 2024 FinAccess report, manual, questionnaire, and anonymised weighted datasets are official source materials.
- Official FinAccess methodology page: https://finaccess.knbs.or.ke/methodology
  - States that FinAccess surveys support financial inclusion measurement, evidence-based policy and strategy, and inter-country comparisons.
  - Confirms the 2024 survey used 50 study domains, selected 28,275 households, interviewed 20,871 households, and achieved an 84.6% response rate.
- Official FinAccess access definitions: https://finaccess.knbs.or.ke/access
  - Defines formal, informal, and excluded financial access categories used to interpret product-use fields.
- scikit-learn F1 score documentation: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
  - Used to justify weighted F1 as a precision/recall harmonic mean for imbalanced multiclass evaluation.
- scikit-learn train/test split documentation: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
  - Used for the 80/20 stratified split with reproducible random state.
- scikit-learn permutation importance documentation: https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html
  - Used to explain model-driver ranking on held-out data.

## Modelling choices traced to sources

- Primary metric: weighted F1, from the participant brief and problem statement.
- Split: stratified 80/20 train/test split, from the Mission Control guidance and scikit-learn split API.
- Missing value rule: fill missing `barriers_bank` as `No barrier`, from the participant brief and problem statement.
- Interpretation: held-out permutation importance, because it measures the score decrease after shuffling one feature while keeping the fitted model fixed.
- Recommendation framing: translate model drivers into actions for policymakers, banks, NGOs, and development partners, matching the guiding question.
