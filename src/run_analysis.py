from __future__ import annotations

import json
import os
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "tmp" / "matplotlib"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    HAS_CATBOOST = False


DATA_PATH = PROJECT_ROOT / "data" / "raw" / "finaccess2024_datasprint.xlsx"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "finaccess2024_model_ready.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

TARGET = "financial_status"
CLASS_ORDER = ["Worsened", "Stayed the same", "Improved"]
RANDOM_STATE = 42

PALETTE = {
    "Worsened": "#C94C4C",
    "Stayed the same": "#64748B",
    "Improved": "#2F9C67",
    "navy": "#18324A",
    "teal": "#2A9D8F",
    "gold": "#E9A93A",
    "coral": "#D86F45",
    "light": "#F4F1EA",
    "grid": "#D9DEE3",
}


def clean_text(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().strip('"').strip("'").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_excel(path, sheet_name="finaccess2024_datasprint")
    df.columns = [clean_text(col) for col in df.columns]
    return df


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    object_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        df[col] = df[col].map(clean_text)

    for col in ["monthly_income", "household_size", "prodsum1"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["barriers_bank"] = df["barriers_bank"].replace({"": np.nan}).fillna("No barrier")
    df["barriers_mobile_money"] = (
        df["barriers_mobile_money"]
        .replace({"": np.nan, "0": "No barrier", 0: "No barrier"})
        .fillna("No barrier")
    )

    df["income_band"] = pd.cut(
        df["monthly_income"],
        bins=[-np.inf, 5000, 10000, 20000, 50000, np.inf],
        labels=["<=5k", "5k-10k", "10k-20k", "20k-50k", ">50k"],
        ordered=True,
    ).astype(str)

    df["household_size_band"] = pd.cut(
        df["household_size"],
        bins=[0, 2, 5, 8, np.inf],
        labels=["1-2", "3-5", "6-8", "9+"],
        ordered=True,
    ).astype(str)

    df["income_per_capita"] = df["monthly_income"] / df["household_size"].replace(0, np.nan)
    df["log_monthly_income"] = np.log1p(df["monthly_income"].clip(lower=0))

    usage_cols = ["Savings_formal", "Savings_informal", "Loan_formal", "Loan_informal"]
    for col in usage_cols:
        df[col] = df[col].fillna("Non-usage")

    df["any_savings"] = np.where(
        (df["Savings_formal"] == "Usage") | (df["Savings_informal"] == "Usage"),
        "Has savings",
        "No savings",
    )
    df["any_loan"] = np.where(
        (df["Loan_formal"] == "Usage") | (df["Loan_informal"] == "Usage"),
        "Has loan",
        "No loan",
    )
    df["loan_channel_mix"] = np.select(
        [
            (df["Loan_formal"] == "Usage") & (df["Loan_informal"] == "Usage"),
            df["Loan_formal"] == "Usage",
            df["Loan_informal"] == "Usage",
        ],
        ["Formal and informal", "Formal only", "Informal only"],
        default="No loan",
    )
    df["savings_channel_mix"] = np.select(
        [
            (df["Savings_formal"] == "Usage") & (df["Savings_informal"] == "Usage"),
            df["Savings_formal"] == "Usage",
            df["Savings_informal"] == "Usage",
        ],
        ["Formal and informal", "Formal only", "Informal only"],
        default="No savings",
    )
    df["shock_default_combo"] = (
        "Shock: " + df["experienced_shock"].fillna("Unknown") + " | Default: " + df["defaulted"].fillna("Unknown")
    )

    favorable = {
        "nfhi_11": "Yes",
        "nfhi_12": "Yes",
        "nfhi_13": "Yes",
        "accessto_13k_1month": "Yes",
        "not_difficult": "Yes",
    }
    df["financial_health_positive_count"] = 0
    for col, good_value in favorable.items():
        df["financial_health_positive_count"] += (df[col] == good_value).astype(int)

    df["financial_health_band"] = pd.cut(
        df["financial_health_positive_count"],
        bins=[-0.1, 1, 3, 5],
        labels=["Fragile", "Stretched", "Resilient"],
        include_lowest=True,
    ).astype(str)

    df["emergency_liquidity_gap"] = np.where(
        (df["accessto_13k_1month"] == "No") | (df["not_difficult"] == "No"),
        "Liquidity constrained",
        "Emergency-ready",
    )

    df = df[df[TARGET].isin(CLASS_ORDER)].copy()
    string_cols = [col for col in df.columns if col != TARGET and str(df[col].dtype) in {"object", "string", "category"}]
    for col in string_cols:
        df[col] = df[col].fillna("Missing").astype(str)
    return df


def summarize_dataset(df: pd.DataFrame) -> dict:
    missing = df.isna().mean().sort_values(ascending=False)
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target_counts": df[TARGET].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int).to_dict(),
        "target_share": (df[TARGET].value_counts(normalize=True).reindex(CLASS_ORDER).fillna(0) * 100).round(2).to_dict(),
        "missing_share_pct": (missing * 100).round(2).head(15).to_dict(),
        "numeric_summary": df[["monthly_income", "household_size", "prodsum1", "income_per_capita"]]
        .describe(percentiles=[0.25, 0.5, 0.75, 0.9])
        .round(2)
        .to_dict(),
    }
    return summary


def save_table(df: pd.DataFrame, name: str) -> Path:
    path = TABLE_DIR / name
    df.to_csv(path, index=False)
    return path


def set_plot_theme() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": PALETTE["grid"],
            "grid.color": PALETTE["grid"],
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.family": "DejaVu Sans",
        }
    )


def save_current_figure(name: str) -> Path:
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()
    return path


def target_distribution_chart(df: pd.DataFrame) -> Path:
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    shares = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(CLASS_ORDER, shares, color=[PALETTE[c] for c in CLASS_ORDER], width=0.62)
    ax.set_title("Target distribution: over half report financial deterioration")
    ax.set_ylabel("Share of respondents (%)")
    ax.set_ylim(0, max(shares) + 12)
    ax.set_xlabel("")
    for bar, count, share in zip(bars, counts, shares):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{share:.1f}%\n(n={count:,})",
            ha="center",
            va="bottom",
            fontsize=10,
            color=PALETTE["navy"],
        )
    return save_current_figure("01_target_distribution.png")


def worsened_rate(series: pd.Series) -> float:
    return (series == "Worsened").mean() * 100


def financial_health_chart(df: pd.DataFrame) -> Path:
    indicators = {
        "Food secure": "nfhi_11",
        "Managed non-food spending": "nfhi_12",
        "No debt stress": "nfhi_13",
        "Can raise KSh 13k": "accessto_13k_1month",
        "Emergency funds not difficult": "not_difficult",
    }
    rows = []
    for label, col in indicators.items():
        for value in ["Yes", "No"]:
            subset = df[df[col] == value]
            rows.append(
                {
                    "Indicator": label,
                    "Response": value,
                    "Worsened rate": worsened_rate(subset[TARGET]),
                    "n": len(subset),
                }
            )
    plot_df = pd.DataFrame(rows)
    save_table(plot_df, "financial_health_worsened_rates.csv")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=plot_df,
        y="Indicator",
        x="Worsened rate",
        hue="Response",
        palette={"Yes": PALETTE["teal"], "No": PALETTE["coral"]},
        ax=ax,
    )
    ax.set_title("Financial health gaps separate Worsened from the rest")
    ax.set_xlabel("Respondents reporting Worsened (%)")
    ax.set_ylabel("")
    ax.legend(title="Response", loc="lower right")
    ax.set_xlim(0, min(100, plot_df["Worsened rate"].max() + 12))
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    return save_current_figure("02_financial_health_worsened_rate.png")


def income_shock_chart(df: pd.DataFrame) -> Path:
    order = ["<=5k", "5k-10k", "10k-20k", "20k-50k", ">50k"]
    plot_df = (
        df.groupby(["income_band", "experienced_shock"], observed=False)[TARGET]
        .apply(worsened_rate)
        .reset_index(name="Worsened rate")
    )
    plot_df["income_band"] = pd.Categorical(plot_df["income_band"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("income_band")
    save_table(plot_df, "income_shock_worsened_rates.csv")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.lineplot(
        data=plot_df,
        x="income_band",
        y="Worsened rate",
        hue="experienced_shock",
        marker="o",
        linewidth=2.8,
        palette={"Yes": PALETTE["coral"], "No": PALETTE["teal"]},
        ax=ax,
    )
    ax.set_title("Shocks matter at every income band")
    ax.set_xlabel("Monthly income band (KSh)")
    ax.set_ylabel("Respondents reporting Worsened (%)")
    ax.legend(title="Experienced shock")
    ax.set_ylim(0, min(100, plot_df["Worsened rate"].max() + 12))
    return save_current_figure("03_income_shock_worsened_rate.png")


def county_hotspot_chart(df: pd.DataFrame) -> Path:
    county = (
        df.groupby("county")[TARGET]
        .agg(total="size", worsened=lambda s: (s == "Worsened").sum())
        .reset_index()
    )
    county["Worsened rate"] = county["worsened"] / county["total"] * 100
    county = county.sort_values("Worsened rate", ascending=False)
    save_table(county, "county_worsened_rates.csv")
    top = county.head(15).sort_values("Worsened rate")

    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = [PALETTE["coral"] if v >= county["Worsened rate"].median() else PALETTE["teal"] for v in top["Worsened rate"]]
    bars = ax.barh(top["county"], top["Worsened rate"], color=colors)
    ax.set_title("County hotspots: highest rates of financial deterioration")
    ax.set_xlabel("Respondents reporting Worsened (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, min(100, top["Worsened rate"].max() + 10))
    for bar, n in zip(bars, top["total"]):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"n={n:,}", va="center", fontsize=9)
    return save_current_figure("04_county_worsened_hotspots.png")


def segment_risk_chart(df: pd.DataFrame) -> Path:
    plot_df = (
        df.groupby(["financial_health_band", "emergency_liquidity_gap"], observed=False)[TARGET]
        .apply(worsened_rate)
        .reset_index(name="Worsened rate")
    )
    count_df = (
        df.groupby(["financial_health_band", "emergency_liquidity_gap"], observed=False)
        .size()
        .reset_index(name="n")
    )
    plot_df = plot_df.merge(count_df, on=["financial_health_band", "emergency_liquidity_gap"], how="left")
    order = ["Fragile", "Stretched", "Resilient"]
    plot_df["financial_health_band"] = pd.Categorical(plot_df["financial_health_band"], categories=order, ordered=True)
    save_table(plot_df, "segment_worsened_rates.csv")

    pivot = plot_df.pivot(index="financial_health_band", columns="emergency_liquidity_gap", values="Worsened rate").reindex(order)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap=sns.blend_palette(["#E8F4EF", PALETTE["gold"], PALETTE["coral"]], as_cmap=True),
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "Worsened (%)"},
        ax=ax,
    )
    ax.set_title("Priority segments combine health stress and liquidity gaps")
    ax.set_xlabel("")
    ax.set_ylabel("Financial health band")
    return save_current_figure("05_priority_segment_heatmap.png")


def build_preprocessor(df: pd.DataFrame, scale_numeric: bool = False) -> tuple[ColumnTransformer, list[str], list[str]]:
    feature_cols = [col for col in df.columns if col != TARGET]
    X = df[feature_cols]
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=10)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, numeric_features, categorical_features


def build_target_encoder_preprocessor(df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    feature_cols = [col for col in df.columns if col != TARGET]
    X = df[feature_cols]
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("target_encoder", TargetEncoder(target_type="multiclass", smooth="auto", cv=5)),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, numeric_features, categorical_features


def evaluate_models(df: pd.DataFrame) -> tuple[pd.DataFrame, Pipeline, pd.DataFrame, pd.DataFrame, np.ndarray, pd.Series, pd.Series]:
    X = df.drop(columns=[TARGET])
    y = pd.Categorical(df[TARGET], categories=CLASS_ORDER, ordered=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        pd.Series(y, name=TARGET),
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor_linear, _, _ = build_preprocessor(df, scale_numeric=True)
    preprocessor_tree, numeric_features, categorical_features = build_preprocessor(df, scale_numeric=False)
    preprocessor_target_encoded, _, _ = build_target_encoder_preprocessor(df)

    models: dict[str, Pipeline] = {
        "Majority baseline": Pipeline(
            [
                ("preprocess", preprocessor_tree),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic regression balanced": Pipeline(
            [
                ("preprocess", preprocessor_linear),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2500,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "Target-encoded random forest": Pipeline(
            [
                ("preprocess", preprocessor_target_encoded),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=650,
                        random_state=RANDOM_STATE,
                        min_samples_leaf=3,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random forest balanced": Pipeline(
            [
                ("preprocess", preprocessor_tree),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=450,
                        random_state=RANDOM_STATE,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra trees balanced": Pipeline(
            [
                ("preprocess", preprocessor_tree),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=600,
                        random_state=RANDOM_STATE,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Hist gradient boosting": Pipeline(
            [
                ("preprocess", preprocessor_tree),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        random_state=RANDOM_STATE,
                        learning_rate=0.06,
                        max_iter=500,
                        max_leaf_nodes=31,
                        l2_regularization=0.05,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
    }

    rows = []
    reports = {}
    fitted_models: dict[str, Pipeline] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rows.append(
            {
                "model": name,
                "weighted_f1": f1_score(y_test, preds, average="weighted"),
                "macro_f1": f1_score(y_test, preds, average="macro"),
                "accuracy": accuracy_score(y_test, preds),
            }
        )
        reports[name] = classification_report(y_test, preds, output_dict=True, zero_division=0)
        fitted_models[name] = model

    if HAS_CATBOOST:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.18,
            random_state=RANDOM_STATE,
            stratify=y_train,
        )
        cat_model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="TotalF1:average=Weighted",
            iterations=1600,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=7,
            random_seed=RANDOM_STATE,
            auto_class_weights="Balanced",
            early_stopping_rounds=120,
            allow_writing_files=False,
            verbose=False,
        )
        cat_model.fit(
            X_fit,
            y_fit,
            cat_features=categorical_features,
            eval_set=(X_val, y_val),
            use_best_model=True,
        )
        preds = cat_model.predict(X_test).ravel()
        name = "CatBoost categorical"
        rows.append(
            {
                "model": name,
                "weighted_f1": f1_score(y_test, preds, average="weighted"),
                "macro_f1": f1_score(y_test, preds, average="macro"),
                "accuracy": accuracy_score(y_test, preds),
            }
        )
        reports[name] = classification_report(y_test, preds, output_dict=True, zero_division=0)
        fitted_models[name] = cat_model

    metrics = pd.DataFrame(rows).sort_values("weighted_f1", ascending=False)
    best_name = metrics.iloc[0]["model"]
    best_model = fitted_models[best_name]
    best_preds = best_model.predict(X_test)

    report_df = pd.DataFrame(reports[best_name]).T.reset_index().rename(columns={"index": "class_or_average"})
    cm = confusion_matrix(y_test, best_preds, labels=CLASS_ORDER)

    metrics.to_csv(TABLE_DIR / "model_comparison.csv", index=False)
    report_df.to_csv(TABLE_DIR / "classification_report.csv", index=False)

    with open(TABLE_DIR / "model_reports.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)

    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    return metrics, best_model, report_df, pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER), cm, y_test, pd.Series(best_preds)


def model_comparison_chart(metrics: pd.DataFrame) -> Path:
    plot_df = metrics.sort_values("weighted_f1")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(plot_df["model"], plot_df["weighted_f1"], color=PALETTE["navy"])
    ax.set_title("Model comparison on held-out test set")
    ax.set_xlabel("Weighted F1")
    ax.set_ylabel("")
    ax.set_xlim(0, min(1, plot_df["weighted_f1"].max() + 0.08))
    for bar, value in zip(bars, plot_df["weighted_f1"]):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=10)
    return save_current_figure("06_model_comparison_weighted_f1.png")


def confusion_matrix_chart(cm: np.ndarray) -> Path:
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    labels = np.array([[f"{count:,}\n{pct:.1f}%" for count, pct in zip(row_counts, row_pcts)] for row_counts, row_pcts in zip(cm, cm_pct)])
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    sns.heatmap(
        cm_pct,
        annot=labels,
        fmt="",
        cmap=sns.blend_palette(["#F4F1EA", PALETTE["teal"], PALETTE["navy"]], as_cmap=True),
        xticklabels=CLASS_ORDER,
        yticklabels=CLASS_ORDER,
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "Row share (%)"},
        ax=ax,
    )
    ax.set_title("Confusion matrix: best model")
    ax.set_xlabel("Predicted status")
    ax.set_ylabel("Actual status")
    return save_current_figure("07_confusion_matrix.png")


def feature_importance(best_model: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[TARGET])
    y = pd.Series(pd.Categorical(df[TARGET], categories=CLASS_ORDER), name=TARGET)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scorer = make_scorer(f1_score, average="weighted")
    result = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring=scorer,
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importances = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importances.to_csv(TABLE_DIR / "permutation_importance.csv", index=False)
    return importances


def feature_importance_chart(importances: pd.DataFrame) -> Path:
    top = importances.head(14).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 6.4))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=PALETTE["teal"])
    ax.set_title("Top drivers by test-set permutation importance")
    ax.set_xlabel("Weighted F1 decrease when feature is permuted")
    ax.set_ylabel("")
    return save_current_figure("08_feature_importance.png")


def write_run_summary(summary: dict, metrics: pd.DataFrame, report_df: pd.DataFrame, importances: pd.DataFrame) -> None:
    best_model = metrics.iloc[0]["model"]
    payload = {
        "dataset": summary,
        "best_model": best_model,
        "best_weighted_f1": float(metrics.iloc[0]["weighted_f1"]),
        "best_macro_f1": float(metrics.iloc[0]["macro_f1"]),
        "best_accuracy": float(metrics.iloc[0]["accuracy"]),
        "top_features": importances.head(12).to_dict(orient="records"),
        "classification_report": report_df.to_dict(orient="records"),
    }
    with open(TABLE_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    set_plot_theme()
    raw = load_raw_data()
    df = clean_and_engineer(raw)
    df.to_csv(PROCESSED_PATH, index=False)

    summary = summarize_dataset(df)
    with open(TABLE_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    target_distribution_chart(df)
    financial_health_chart(df)
    income_shock_chart(df)
    county_hotspot_chart(df)
    segment_risk_chart(df)

    metrics, best_model, report_df, cm_df, cm, _, _ = evaluate_models(df)
    cm_df.to_csv(TABLE_DIR / "confusion_matrix.csv")
    model_comparison_chart(metrics)
    confusion_matrix_chart(cm)

    importances = feature_importance(best_model, df)
    feature_importance_chart(importances)
    write_run_summary(summary, metrics, report_df, importances)

    print(json.dumps({
        "rows": summary["rows"],
        "target_share": summary["target_share"],
        "best_model": metrics.iloc[0]["model"],
        "best_weighted_f1": round(float(metrics.iloc[0]["weighted_f1"]), 4),
        "figures": len(list(FIG_DIR.glob("*.png"))),
    }, indent=2))


if __name__ == "__main__":
    main()
