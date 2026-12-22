"""Data loading, cleaning, feature engineering, and model training utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Education Level",
    "Job Title",
    "Years of Experience",
]
TARGET_COLUMN = "Salary"

EDUCATION_ORDER = {
    "high school": 0,
    "associate's": 0.5,
    "associates": 0.5,
    "bachelor's": 1,
    "bachelors": 1,
    "master's": 2,
    "masters": 2,
    "phd": 3,
    "doctorate": 3,
}

SENIORITY_LABELS = [
    (-1, "Junior / Entry"),
    (0, "Mid-Level"),
    (1, "Senior / Lead"),
    (2, "Principal / Staff"),
    (3, "Director / Head"),
    (4, "Executive / VP / C-Suite"),
]


def _classify_role_category(title: str) -> str:
    t = title.lower()
    if any(k in t for k in ("ceo", "cto", "cdo", "cfo", "coo", "chief", "vp ", "vp of", "vice president")):
        return "Executive"
    if any(k in t for k in ("data", "scientist", "research", "analytics", "bi ", "business intelligence")):
        return "Data & Science"
    if any(k in t for k in ("help desk", "it support", "technical support", "customer", "support", "receptionist", "clerk")):
        return "Support & IT Helpdesk"
    if any(k in t for k in ("software", "developer", "engineer", "web ", "network", "it manager", "it consultant", "it project", "quality assurance", "qa ", "architect")):
        return "Engineering & IT"
    if any(k in t for k in ("product", "ux", "ui", "designer", "graphic", "creative")):
        return "Product & Design"
    if any(k in t for k in ("marketing", "social media", "content", "copywriter", "digital content", "advertising", "public relations", "pr ", "event coordinator")):
        return "Marketing & Content"
    if any(k in t for k in ("sales", "account executive", "account manager", "business development")):
        return "Sales & BizDev"
    if any(k in t for k in ("financial", "finance", "accountant", "accounting")):
        return "Finance & Accounting"
    if any(k in t for k in ("hr ", "human resources", "human capital", "recruiter", "training")):
        return "HR & People"
    if any(k in t for k in ("operations", "supply chain", "project ", "office manager", "administrative")):
        return "Operations & Project"
    if any(k in t for k in ("consultant", "strategy", "advisor", "business analyst")):
        return "Consulting & Strategy"
    return "Other"


def _parse_job_signals(title: str) -> dict[str, Any]:
    raw = str(title or "").strip()
    t = re.sub(r"[^a-z0-9\s]", " ", raw.lower())
    t = re.sub(r"\s+", " ", t).strip()
    tokens = set(t.split())

    is_junior = int(bool(tokens & {"junior", "jr", "entry", "intern", "clerk", "assistant", "rep", "representative", "associate"}))
    is_senior = int(bool(tokens & {"senior", "sr", "lead"}))
    is_principal = int(bool(tokens & {"principal", "staff", "architect"}))
    is_manager = int(bool(tokens & {"manager", "mgr"}))
    is_director = int(bool(tokens & {"director", "head"}))
    is_executive = int(bool(tokens & {"ceo", "cto", "cdo", "cfo", "coo", "chief", "vp", "president"}))

    # Avoid double-counting "Junior Manager" or "Senior Director" ambiguously
    if is_executive:
        seniority = 4
    elif is_director:
        seniority = 3
    elif is_principal:
        seniority = 2
    elif is_senior:
        seniority = 1
    elif is_junior:
        seniority = -1
    else:
        seniority = 0

    return {
        "seniority_level": seniority,
        "is_junior": is_junior,
        "is_senior": is_senior,
        "is_principal": is_principal,
        "is_manager": is_manager,
        "is_director": is_director,
        "is_executive": is_executive,
        "role_category": _classify_role_category(raw),
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic engineered features from raw feature columns."""
    out = pd.DataFrame(index=df.index)
    out["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    out["Years of Experience"] = pd.to_numeric(df["Years of Experience"], errors="coerce")
    out["exp_to_age_ratio"] = np.where(
        out["Age"] > 0,
        out["Years of Experience"] / out["Age"],
        0.0,
    )
    out["Gender"] = df["Gender"].astype(str).str.strip()

    edu_raw = df["Education Level"].astype(str).str.strip()
    out["Education Level"] = edu_raw
    out["edu_ordinal"] = (
        edu_raw.str.lower()
        .map(EDUCATION_ORDER)
        .fillna(1.0)
        .astype(float)
    )

    titles = df["Job Title"].astype(str).str.strip()
    out["Job Title"] = titles

    signals = pd.DataFrame(
        [_parse_job_signals(title) for title in titles],
        index=df.index,
    )
    for col in signals.columns:
        out[col] = signals[col]

    return out


def detect_salary_outliers(df: pd.DataFrame, min_valid_salary: float = 5000.0) -> pd.Series:
    """Flag implausible low salary typos (e.g., $350 instead of $35,000)."""
    return df[TARGET_COLUMN] < min_valid_salary


def load_and_clean_data(
    source: str | Path | BinaryIO,
    *,
    remove_outliers: bool = True,
    remove_duplicates: bool = True,
    outlier_min_salary: float = 5000.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV data, clean missing/corrupted rows, and return a data quality report."""
    raw_df = pd.read_csv(source, encoding="utf-8-sig")
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_cols)}")

    df = raw_df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    raw_rows = len(df)

    # Drop completely empty rows
    all_empty_mask = df.isna().all(axis=1)
    blank_rows = int(all_empty_mask.sum())
    df = df.loc[~all_empty_mask].copy()

    # Strip text columns
    for col in ["Gender", "Education Level", "Job Title"]:
        df[col] = df[col].astype("string").str.strip()
        df.loc[df[col] == "", col] = pd.NA

    # Coerce numeric columns
    for col in ["Age", "Years of Experience", TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    invalid_mask = df.isna().any(axis=1)
    invalid_rows = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].copy()

    # Convert string columns back to plain Python object strings for sklearn compatibility
    for col in ["Gender", "Education Level", "Job Title"]:
        df[col] = df[col].astype(str)

    # Detect outliers before optional removal
    outlier_mask = detect_salary_outliers(df, min_valid_salary=outlier_min_salary)
    outlier_df = df.loc[outlier_mask].copy()
    outliers_removed = 0
    if remove_outliers and not outlier_df.empty:
        outliers_removed = int(outlier_mask.sum())
        df = df.loc[~outlier_mask].copy()

    # Detect duplicates before optional removal
    dup_mask = df.duplicated(keep="first")
    duplicates_found = int(dup_mask.sum())
    duplicates_removed = 0
    if remove_duplicates and duplicates_found > 0:
        duplicates_removed = duplicates_found
        df = df.loc[~dup_mask].copy()

    df = df.reset_index(drop=True)

    report = {
        "raw_rows": raw_rows,
        "blank_rows_removed": blank_rows,
        "invalid_rows_removed": invalid_rows,
        "outliers_found": len(outlier_df),
        "outliers_removed": outliers_removed,
        "outlier_df": outlier_df.reset_index(drop=True),
        "duplicates_found": duplicates_found,
        "duplicates_removed": duplicates_removed,
        "clean_rows": len(df),
        "unique_job_titles": int(df["Job Title"].nunique()),
    }
    return df, report


def _build_preprocessor(include_job_title_ohe: bool = True) -> ColumnTransformer:
    numeric_cols = [
        "Age",
        "Years of Experience",
        "exp_to_age_ratio",
        "edu_ordinal",
        "seniority_level",
        "is_junior",
        "is_senior",
        "is_principal",
        "is_manager",
        "is_director",
        "is_executive",
    ]
    categorical_cols = ["Gender", "role_category"]
    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", StandardScaler(), numeric_cols),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ),
    ]
    if include_job_title_ohe:
        transformers.append(
            (
                "title",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=2,
                    sparse_output=False,
                ),
                ["Job Title"],
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_candidate_models() -> dict[str, Any]:
    return {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=42,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=1,
        ),
        "Ridge Regression": Ridge(alpha=3.0),
    }


@dataclass
class TrainingResult:
    metrics_df: pd.DataFrame
    best_model_name: str
    models: dict[str, Pipeline]
    oof_predictions: dict[str, np.ndarray]
    feature_df: pd.DataFrame
    target: np.ndarray
    feature_names: dict[str, list[str]]
    residual_std: dict[str, float]


def train_and_evaluate(df: pd.DataFrame, n_splits: int = 5) -> TrainingResult:
    """Train all candidate models using K-fold cross-validation and fit final models."""
    X_raw = df[FEATURE_COLUMNS].copy()
    X_eng = engineer_features(X_raw)
    y = df[TARGET_COLUMN].to_numpy(dtype=float)

    effective_splits = max(2, min(n_splits, len(df) // 5))
    cv = KFold(n_splits=effective_splits, shuffle=True, random_state=42)

    rows = []
    fitted_models: dict[str, Pipeline] = {}
    oof_preds: dict[str, np.ndarray] = {}
    feature_names: dict[str, list[str]] = {}
    residual_std: dict[str, float] = {}

    for name, estimator in get_candidate_models().items():
        pipe = Pipeline(
            [
                ("preprocess", _build_preprocessor(include_job_title_ohe=True)),
                ("model", estimator),
            ]
        )
        preds = cross_val_predict(pipe, X_eng, y, cv=cv, n_jobs=None)
        mae = mean_absolute_error(y, preds)
        rmse = float(np.sqrt(mean_squared_error(y, preds)))
        r2 = r2_score(y, preds)

        pipe.fit(X_eng, y)
        fitted_models[name] = pipe
        oof_preds[name] = preds
        residual_std[name] = float(np.std(y - preds))
        feature_names[name] = list(pipe.named_steps["preprocess"].get_feature_names_out())

        rows.append(
            {
                "Model": name,
                "R²": round(float(r2), 4),
                "MAE ($)": round(float(mae), 0),
                "RMSE ($)": round(float(rmse), 0),
                "CV Folds": effective_splits,
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values(
        by=["R²", "MAE ($)"],
        ascending=[False, True],
    ).reset_index(drop=True)
    best_model_name = str(metrics_df.loc[0, "Model"])

    return TrainingResult(
        metrics_df=metrics_df,
        best_model_name=best_model_name,
        models=fitted_models,
        oof_predictions=oof_preds,
        feature_df=X_eng,
        target=y,
        feature_names=feature_names,
        residual_std=residual_std,
    )


def predict_with_interval(
    result: TrainingResult,
    model_name: str,
    input_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (point_prediction, low_estimate, high_estimate) for input rows."""
    X_eng = engineer_features(input_df[FEATURE_COLUMNS])
    pipe = result.models[model_name]
    preds = np.clip(pipe.predict(X_eng), 0.0, None)

    estimator = pipe.named_steps["model"]
    sigma = result.residual_std[model_name]

    if hasattr(estimator, "estimators_") and model_name in ("Random Forest", "Extra Trees"):
        X_trans = pipe.named_steps["preprocess"].transform(X_eng)
        tree_preds = np.vstack([t.predict(X_trans) for t in estimator.estimators_])
        low = np.clip(np.percentile(tree_preds, 15, axis=0), 0.0, None)
        high = np.clip(np.percentile(tree_preds, 85, axis=0), 0.0, None)
    else:
        low = np.clip(preds - sigma, 0.0, None)
        high = np.clip(preds + sigma, 0.0, None)

    return preds, low, high


def get_feature_importance(result: TrainingResult, model_name: str, top_n: int = 12) -> pd.DataFrame:
    """Extract readable top feature importances or coefficients for the selected model."""
    pipe = result.models[model_name]
    estimator = pipe.named_steps["model"]
    raw_names = result.feature_names[model_name]

    def _pretty(n: str) -> str:
        for prefix in ("num__", "cat__", "title__"):
            if n.startswith(prefix):
                n = n[len(prefix):]
        return n.replace("_", " ").replace("role category", "Role:").replace("Job Title", "Title:").strip()

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        label = "Importance"
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_)
        label = "Abs. Coefficient"
    else:
        return pd.DataFrame(columns=["Feature", "Score"])

    df_imp = (
        pd.DataFrame({"Feature": [_pretty(n) for n in raw_names], label: values})
        .sort_values(by=label, ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return df_imp


def find_similar_profiles(
    clean_df: pd.DataFrame,
    age: float,
    gender: str,
    education: str,
    job_title: str,
    years_exp: float,
    top_k: int = 6,
) -> pd.DataFrame:
    """Return the closest records in the dataset to contextualize a prediction."""
    cand = engineer_features(clean_df[FEATURE_COLUMNS])
    query = engineer_features(
        pd.DataFrame(
            [
                {
                    "Age": age,
                    "Gender": gender,
                    "Education Level": education,
                    "Job Title": job_title,
                    "Years of Experience": years_exp,
                }
            ]
        )
    ).iloc[0]

    dist = (
        ((cand["Years of Experience"] - query["Years of Experience"]) / 3.0) ** 2
        + ((cand["Age"] - query["Age"]) / 6.0) ** 2
        + (cand["edu_ordinal"] - query["edu_ordinal"]).abs() * 1.2
        + (cand["seniority_level"] - query["seniority_level"]).abs() * 1.5
        + (cand["role_category"] != query["role_category"]).astype(float) * 1.8
        + (cand["Job Title"].str.lower() != str(job_title).strip().lower()).astype(float) * 0.8
    )

    out = clean_df.copy()
    out["Distance"] = dist
    return (
        out.sort_values("Distance")
        .head(top_k)
        .drop(columns=["Distance"])
        .reset_index(drop=True)
    )
