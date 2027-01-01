"""Reusable data, modeling, and reporting steps for the churn project."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ID_NAMES = {"customerid", "customer_id", "customerkey", "accountid", "account_id"}
TARGET_VALUES = {
    "yes": 1,
    "y": 1,
    "true": 1,
    "1": 1,
    "churn": 1,
    "no": 0,
    "n": 0,
    "false": 0,
    "0": 0,
    "stay": 0,
    "retained": 0,
}


def _normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def load_and_clean(data_path: Path, target: str) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """Load a CSV, normalize its target, and separate identifiers from features."""
    if not data_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {data_path}")
    frame = pd.read_csv(data_path)
    if frame.empty:
        raise ValueError("Input CSV has no customer rows.")

    normalized = {_normalized_name(column): column for column in frame.columns}
    target_key = _normalized_name(target)
    if target_key not in normalized:
        raise ValueError(f"Target column {target!r} was not found. Available columns: {list(frame.columns)}")
    target_column = normalized[target_key]
    frame = frame.rename(columns={column: str(column).strip() for column in frame.columns})
    target_column = str(target_column).strip()

    y_raw = frame.pop(target_column)
    y_text = y_raw.astype("string").str.strip().str.lower()
    y = y_text.map(TARGET_VALUES)
    if y.isna().any():
        unknown = sorted(y_text[y.isna()].dropna().unique().tolist())
        raise ValueError(f"Target must contain binary Yes/No, True/False, or 1/0 values. Unrecognized: {unknown}")
    y = y.astype(int)
    if y.nunique() != 2:
        raise ValueError("Target must contain both churn classes (0 and 1).")

    id_columns = [column for column in frame.columns if _normalized_name(column) in ID_NAMES]
    customer_ids = frame[id_columns[0]].copy() if id_columns else None
    frame = frame.drop(columns=id_columns)

    for column in frame.select_dtypes(include=["object", "string"]).columns:
        frame[column] = frame[column].astype("string").str.strip().replace({"": pd.NA})

    # Telecom exports often store TotalCharges as text and use blanks for new accounts.
    for column in frame.columns:
        if _normalized_name(column) in {"tenure", "monthlycharges", "totalcharges", "seniorcitizen"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    tenure_columns = [column for column in frame.columns if _normalized_name(column) == "tenure"]
    if tenure_columns:
        tenure_column = tenure_columns[0]
        frame["tenure_group"] = pd.cut(
            frame[tenure_column],
            bins=[-np.inf, 6, 12, 24, 48, np.inf],
            labels=["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49+ months"],
        ).astype("string")

    # Remove completely empty and constant columns; they add no predictive signal.
    frame = frame.dropna(axis=1, how="all")
    frame = frame.loc[:, frame.nunique(dropna=False) > 1]
    if frame.shape[1] == 0:
        raise ValueError("No usable predictor columns remain after cleanup.")
    return frame, y, customer_ids


def _build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_steps = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_steps = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric_steps, numeric), ("categorical", categorical_steps, categorical)],
        remainder="drop",
    )


def _metric_row(name: str, y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (probability >= threshold).astype(int)
    return {
        "model": name,
        "average_precision": average_precision_score(y_true, probability),
        "roc_auc": roc_auc_score(y_true, probability),
        "precision_at_threshold": precision_score(y_true, predicted, zero_division=0),
        "recall_at_threshold": recall_score(y_true, predicted, zero_division=0),
        "f1_at_threshold": f1_score(y_true, predicted, zero_division=0),
        "threshold": threshold,
    }


def _segment_customers(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Create capacity-oriented percentile segments, preserving rank order."""
    order = np.argsort(-probabilities, kind="stable")
    count = len(probabilities)
    rank = np.empty(count, dtype=float)
    rank[order] = np.arange(count) / max(count, 1)
    segments = np.select(
        [rank < 0.10, rank < 0.25, rank < 0.50],
        ["Critical", "High", "Medium"],
        default="Low",
    )
    return segments, rank


def _action(segment: str) -> str:
    return {
        "Critical": "Personal outreach; confirm issue and offer a tailored save option",
        "High": "Proactive check-in; review service friction and contract fit",
        "Medium": "Send a relevant value message; monitor next engagement signal",
        "Low": "Continue standard lifecycle communications",
    }[segment]


def _save_plots(
    models: dict[str, Pipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    probabilities: dict[str, np.ndarray],
    selected_name: str,
    threshold: float,
    segments: np.ndarray,
    scores: np.ndarray,
    output_dir: Path,
) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, probability in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, probability)
        ap_precision, ap_recall, _ = precision_recall_curve(y_test, probability)
        auc = roc_auc_score(y_test, probability)
        ap = average_precision_score(y_test, probability)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
        axes[1].plot(ap_recall, ap_precision, label=f"{name} (AP {ap:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision recall curve", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.legend(frameon=False)
        axis.grid(alpha=0.2)
    fig.suptitle("Holdout model comparison", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    selected_prediction = (probabilities[selected_name] >= threshold).astype(int)
    cm = confusion_matrix(y_test, selected_prediction, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(5.4, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"]).plot(
        ax=axis, colorbar=False, cmap="Blues", values_format="d"
    )
    axis.set_title(f"{selected_name}: holdout at threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    segment_order = ["Critical", "High", "Medium", "Low"]
    score_frame = pd.DataFrame({"segment": segments, "score": scores})
    grouped = score_frame.groupby("segment", observed=False)["score"]
    counts = score_frame["segment"].value_counts().reindex(segment_order, fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.6]})
    colors = ["#b42318", "#e87b24", "#e5b93f", "#318a78"]
    axes[0].bar(segment_order, counts.values, color=colors)
    axes[0].set(title="Customers by queue", ylabel="Customers")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].boxplot(
        [grouped.get_group(segment).values if segment in grouped.groups else [] for segment in segment_order],
        labels=segment_order,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#dce8f5", "edgecolor": "#376b9a"},
        medianprops={"color": "#b42318", "linewidth": 2},
    )
    axes[1].set(title="Predicted churn score by queue", ylabel="Model score", ylim=(0, 1))
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("Retention prioritization", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "risk_segments.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(
    data_path: Path,
    target: str = "Churn",
    output_dir: Path = Path("outputs"),
    threshold: float = 0.50,
    test_size: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Train, evaluate, score, and export a churn retention workflow."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.1 and 0.4.")

    x, y, customer_ids = load_and_clean(Path(data_path), target)
    class_counts = y.value_counts()
    if class_counts.min() < 2:
        raise ValueError("Each churn class needs at least two rows for a stratified train/test split.")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )

    numeric = x_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in x_train.columns if column not in numeric]
    if not numeric and not categorical:
        raise ValueError("No supported feature columns were detected.")

    estimators = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
    }
    models: dict[str, Pipeline] = {}
    probabilities: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    for name, estimator in estimators.items():
        model = Pipeline(
            [("preprocess", _build_preprocessor(numeric, categorical)), ("classifier", estimator)]
        )
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_test)[:, 1]
        models[name] = model
        probabilities[name] = probability
        metric_rows.append(_metric_row(name, y_test, probability, threshold))

    metrics = pd.DataFrame(metric_rows).sort_values("average_precision", ascending=False)
    selected_name = str(metrics.iloc[0]["model"])
    selected_model = models[selected_name]
    all_scores = selected_model.predict_proba(x)[:, 1]
    segments, rank = _segment_customers(all_scores)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False, float_format="%.5f")

    scored = pd.read_csv(data_path)
    if customer_ids is not None:
        # Keep identifiers from the original CSV, even when its column name has spaces.
        id_name = next(column for column in scored.columns if _normalized_name(column) in ID_NAMES)
        identifiers = customer_ids.reset_index(drop=True)
    else:
        id_name = "customer_id"
        identifiers = pd.Series([f"row_{index + 1:05d}" for index in range(len(x))])
    if len(scored) != len(all_scores):
        raise RuntimeError("Scored row count differs from the original input.")
    scored[id_name] = identifiers.values
    scored["churn_risk_score"] = all_scores
    scored["risk_percentile"] = 1 - rank
    scored["risk_segment"] = segments
    scored["recommended_action"] = [_action(segment) for segment in segments]
    scored.to_csv(output_dir / "scored_customers.csv", index=False, float_format="%.5f")
    queue = scored.sort_values("churn_risk_score", ascending=False).copy()
    queue.to_csv(output_dir / "retention_queue.csv", index=False, float_format="%.5f")

    _save_plots(models, x_test, y_test, probabilities, selected_name, threshold, segments, all_scores, output_dir)
    selected_metrics = metrics.loc[metrics["model"] == selected_name].iloc[0].to_dict()
    segment_counts = pd.Series(segments).value_counts().reindex(
        ["Critical", "High", "Medium", "Low"], fill_value=0
    )
    summary = {
        "source_file": Path(data_path).name,
        "customers_scored": int(len(x)),
        "features_used": int(x.shape[1]),
        "churn_rate": float(y.mean()),
        "selected_model": selected_name,
        "test_size": test_size,
        "threshold": threshold,
        "holdout_metrics": {key: float(value) for key, value in selected_metrics.items() if key != "model"},
        "segment_counts": {str(key): int(value) for key, value in segment_counts.items()},
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_lines = [
        "# Churn pipeline run summary",
        "",
        f"- Input: `{summary['source_file']}`",
        f"- Customers scored: {summary['customers_scored']:,}",
        f"- Features used: {summary['features_used']}",
        f"- Churn rate in input: {summary['churn_rate']:.1%}",
        f"- Selected model by holdout average precision: **{selected_name}**",
        f"- Holdout average precision: {selected_metrics['average_precision']:.3f}",
        f"- Holdout ROC AUC: {selected_metrics['roc_auc']:.3f}",
        f"- Precision / recall / F1 at {threshold:.2f}: {selected_metrics['precision_at_threshold']:.3f} / {selected_metrics['recall_at_threshold']:.3f} / {selected_metrics['f1_at_threshold']:.3f}",
        "",
        "## Retention queue",
        "",
    ]
    report_lines.extend(f"- {segment}: {count:,}" for segment, count in segment_counts.items())
    report_lines += [
        "",
        "Scores are model rankings, not causal explanations or calibrated probabilities. Validate on representative data before using them for customer outreach.",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Selected model: {selected_name}")
    print(f"Holdout average precision: {selected_metrics['average_precision']:.3f}")
    print(f"Artifacts written to: {output_dir.resolve()}")
    return summary
