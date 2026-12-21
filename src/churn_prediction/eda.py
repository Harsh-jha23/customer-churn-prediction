"""Exploratory data analysis summaries and figures for the Telco churn dataset."""

from __future__ import annotations

import textwrap
from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy import stats

from .config import (
    EDA_FIGURES_DIR,
    TARGET_COLUMN,
    TARGET_NEGATIVE_LABEL,
    TARGET_POSITIVE_LABEL,
)

NUMERIC_COLUMNS = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_COLUMNS = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)
KEY_CATEGORICAL_COLUMNS = (
    "Contract",
    "InternetService",
    "PaymentMethod",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling",
)
EXPECTED_FIGURE_FILES = (
    "01_target_imbalance.png",
    "02_numeric_distributions_by_churn.png",
    "03_numeric_boxplots_by_churn.png",
    "04_categorical_churn_rates.png",
    "05_tenure_and_risk_segments.png",
    "06_contract_internet_heatmap.png",
    "07_associations_and_correlations.png",
)
TENURE_BIN_EDGES = (-1, 6, 12, 24, 48, 72)
TENURE_BIN_LABELS = ("0-6", "7-12", "13-24", "25-48", "49-72")

PALETTE = {TARGET_NEGATIVE_LABEL: "#4C78A8", TARGET_POSITIVE_LABEL: "#E45756"}
OVERALL_COLOR = "#6B7280"
ABOVE_AVERAGE_COLOR = "#E45756"
BELOW_AVERAGE_COLOR = "#4C78A8"
NUMERIC_ACCENT = "#F58518"

sns.set_theme(style="whitegrid", context="notebook")


def churn_rate(df: pd.DataFrame) -> float:
    """Return the churn rate in percent for a frame or subset."""
    if df.empty:
        return float("nan")
    return float(df[TARGET_COLUMN].eq(TARGET_POSITIVE_LABEL).mean() * 100)


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return counts and percentages for the binary churn target."""
    labels = [TARGET_NEGATIVE_LABEL, TARGET_POSITIVE_LABEL]
    counts = df[TARGET_COLUMN].value_counts().reindex(labels, fill_value=0)
    summary = pd.DataFrame({"count": counts.astype(int)})
    total = int(summary["count"].sum())
    summary["percent"] = (
        (summary["count"] / total * 100).round(2) if total else np.nan
    )
    return summary


def numeric_summary(
    df: pd.DataFrame, columns: Iterable[str] = NUMERIC_COLUMNS
) -> pd.DataFrame:
    """Summarize numeric features across all rows and count outliers."""
    columns = list(columns)
    rows = []
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        std = values.std()
        if pd.notna(std) and std > 0:
            z_scores = (values - values.mean()) / std
        else:
            z_scores = pd.Series(0.0, index=values.index)
        rows.append(
            {
                "count": int(values.count()),
                "missing": int(values.isna().sum()),
                "min": values.min(),
                "q1": q1,
                "median": values.median(),
                "mean": values.mean(),
                "q3": q3,
                "max": values.max(),
                "std": std,
                "skew": values.skew(),
                "iqr_lower": lower_fence,
                "iqr_upper": upper_fence,
                "iqr_outliers": int(
                    ((values < lower_fence) | (values > upper_fence)).sum()
                ),
                "zscore_outliers": int((z_scores.abs() > 3).sum()),
                "max_abs_z": float(z_scores.abs().max()) if len(z_scores) else np.nan,
            }
        )
    return pd.DataFrame(rows, index=columns)


def categorical_churn_summary(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return counts, churners, and churn rate for each level of a column."""
    summary = df.groupby(column, observed=True)[TARGET_COLUMN].agg(
        count="size",
        churners=lambda values: int(values.eq(TARGET_POSITIVE_LABEL).sum()),
    )
    summary["churn_rate_pct"] = (
        summary["churners"] / summary["count"] * 100
    ).round(2)
    return summary.sort_values("churn_rate_pct", ascending=False)


def tenure_bucket_churn_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize churn by tenure buckets measured in months."""
    buckets = pd.cut(df["tenure"], bins=TENURE_BIN_EDGES, labels=TENURE_BIN_LABELS)
    summary = df.groupby(buckets, observed=False)[TARGET_COLUMN].agg(
        count="size",
        churners=lambda values: int(values.eq(TARGET_POSITIVE_LABEL).sum()),
    )
    summary["churn_rate_pct"] = (
        summary["churners"] / summary["count"] * 100
    ).round(2)
    summary.index.name = "tenure_bucket"
    return summary


def _risk_segment_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return boolean masks for the notable risk segments."""
    month_to_month = df["Contract"].eq("Month-to-month")
    fiber = df["InternetService"].eq("Fiber optic")
    echeck = df["PaymentMethod"].eq("Electronic check")
    return {
        "Month-to-month": month_to_month,
        "Fiber optic": fiber,
        "Electronic check": echeck,
        "Month-to-month + Fiber optic": month_to_month & fiber,
        "Month-to-month + Fiber optic + Electronic check": (
            month_to_month & fiber & echeck
        ),
        "Month-to-month + Fiber optic + Electronic check + tenure <= 12": (
            month_to_month & fiber & echeck & df["tenure"].le(12)
        ),
        "Two year + No internet": df["Contract"].eq("Two year")
        & df["InternetService"].eq("No"),
    }


def risk_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize customer counts and churn rates for notable risk segments."""
    total = len(df)
    rows = []
    for name, mask in _risk_segment_masks(df).items():
        segment = df.loc[mask]
        rows.append(
            {
                "segment": name,
                "count": len(segment),
                "share_pct": round(len(segment) / total * 100, 2) if total else 0.0,
                "churners": int(segment[TARGET_COLUMN].eq(TARGET_POSITIVE_LABEL).sum()),
                "churn_rate_pct": (
                    round(churn_rate(segment), 2) if len(segment) else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows).set_index("segment")


def numeric_churn_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compare numeric feature distributions between churned and retained customers."""
    rows = []
    for column in NUMERIC_COLUMNS:
        churned = df.loc[df[TARGET_COLUMN].eq(TARGET_POSITIVE_LABEL), column]
        retained = df.loc[df[TARGET_COLUMN].eq(TARGET_NEGATIVE_LABEL), column]
        u_stat, p_value = stats.mannwhitneyu(churned, retained, alternative="two-sided")
        rank_biserial = 2 * u_stat / (len(churned) * len(retained)) - 1
        rows.append(
            {
                "feature": column,
                "no_mean": retained.mean(),
                "yes_mean": churned.mean(),
                "no_median": retained.median(),
                "yes_median": churned.median(),
                "mannwhitney_p": float(p_value),
                "rank_biserial_r": float(rank_biserial),
            }
        )
    return pd.DataFrame(rows).set_index("feature")


def feature_association_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Rank each feature's univariate association with churn.

    Categorical features use Cramer's V from a chi-square test; numeric
    features use the absolute rank-biserial correlation from a two-sided
    Mann-Whitney U test. Both effect sizes are on a 0-1 scale.
    """
    rows = []
    for column in CATEGORICAL_COLUMNS:
        table = pd.crosstab(df[column], df[TARGET_COLUMN])
        chi2, p_value, _, _ = stats.chi2_contingency(table)
        n = int(table.to_numpy().sum())
        min_dim = min(table.shape) - 1
        strength = np.sqrt(chi2 / (n * min_dim)) if n and min_dim > 0 else 0.0
        rows.append(
            {
                "feature": column,
                "kind": "categorical",
                "metric": "Cramer's V",
                "strength": float(strength),
                "p_value": float(p_value),
            }
        )
    numeric = numeric_churn_summary(df)
    for feature, row in numeric.iterrows():
        rows.append(
            {
                "feature": feature,
                "kind": "numeric",
                "metric": "|rank-biserial r|",
                "strength": abs(float(row["rank_biserial_r"])),
                "p_value": float(row["mannwhitney_p"]),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("strength", ascending=False)
        .reset_index(drop=True)
    )


def numeric_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return correlations among numeric features and a binary churn flag."""
    matrix = df[list(NUMERIC_COLUMNS)].copy()
    matrix["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    matrix["Churn (Yes=1)"] = df[TARGET_COLUMN].eq(TARGET_POSITIVE_LABEL).astype(int)
    return matrix.corr(numeric_only=True)


def _wrap_label(label: object, width: int = 18) -> str:
    return textwrap.fill(str(label), width=width)


def _format_median(column: str, value: float) -> str:
    if column == "tenure" and float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.1f}"


def plot_target_imbalance(df: pd.DataFrame) -> plt.Figure:
    """Plot target class balance with counts and percentages."""
    summary = target_summary(df)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [PALETTE[label] for label in summary.index]
    bars = ax.bar(summary.index, summary["count"], color=colors, width=0.55)
    total = int(summary["count"].sum())
    for bar, (_, row) in zip(bars, summary.iterrows(), strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{int(row['count']):,}\n({row['percent']:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    negative = summary.loc[TARGET_NEGATIVE_LABEL, "count"]
    positive = summary.loc[TARGET_POSITIVE_LABEL, "count"]
    ratio = negative / positive if positive else float("nan")
    ax.set_ylim(0, summary["count"].max() * 1.22)
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of customers")
    ax.set_title(
        f"Churn class balance (n = {total:,}; {ratio:.2f} non-churners per churner)"
    )
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_numeric_distributions_by_churn(df: pd.DataFrame) -> plt.Figure:
    """Plot numeric feature distributions split by churn status."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for index, (column, ax) in enumerate(zip(NUMERIC_COLUMNS, axes, strict=True)):
        sns.histplot(
            data=df,
            x=column,
            hue=TARGET_COLUMN,
            hue_order=[TARGET_NEGATIVE_LABEL, TARGET_POSITIVE_LABEL],
            palette=PALETTE,
            stat="density",
            common_norm=False,
            bins=30,
            element="step",
            fill=True,
            alpha=0.35,
            ax=ax,
            legend=index == 0,
        )
        ax.set_title(f"{column} by churn")
        ax.set_xlabel(column)
        ax.set_ylabel("Density" if index == 0 else "")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Numeric feature distributions by churn status", y=1.02, fontsize=14)
    fig.tight_layout()
    return fig


def plot_numeric_boxplots_by_churn(df: pd.DataFrame) -> plt.Figure:
    """Plot numeric feature boxplots split by churn status."""
    order = [TARGET_NEGATIVE_LABEL, TARGET_POSITIVE_LABEL]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for column, ax in zip(NUMERIC_COLUMNS, axes, strict=True):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=column,
            order=order,
            hue=TARGET_COLUMN,
            hue_order=order,
            palette=PALETTE,
            legend=False,
            width=0.5,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markersize": 5,
            },
            ax=ax,
        )
        medians = df.groupby(TARGET_COLUMN)[column].median()
        max_value = float(df[column].max())
        for position, label in enumerate(order):
            value = medians.get(label, float("nan"))
            ax.text(
                position,
                max_value * 1.04,
                f"median={_format_median(column, value)}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylim(bottom=0, top=max(max_value * 1.16, 1.0))
        ax.set_title(f"{column} by churn")
        ax.set_xlabel("Churn")
        ax.set_ylabel(column)
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        "Numeric features by churn (box spans Q1-Q3; diamond = mean; "
        "dots = groupwise outliers)",
        y=1.03,
        fontsize=14,
    )
    fig.tight_layout()
    return fig


def plot_categorical_churn_rates(df: pd.DataFrame) -> plt.Figure:
    """Plot churn rates for six high-signal categorical features."""
    overall = churn_rate(df)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for column, ax in zip(KEY_CATEGORICAL_COLUMNS, axes.flat, strict=True):
        summary = categorical_churn_summary(df, column)
        colors = [
            ABOVE_AVERAGE_COLOR if rate >= overall else BELOW_AVERAGE_COLOR
            for rate in summary["churn_rate_pct"]
        ]
        bars = ax.bar(
            [_wrap_label(label, width=16) for label in summary.index],
            summary["churn_rate_pct"],
            color=colors,
            width=0.65,
        )
        for bar, (_, row) in zip(bars, summary.iterrows(), strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{row['churn_rate_pct']:.1f}%\n(n={int(row['count']):,})",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.axhline(overall, color=OVERALL_COLOR, linestyle="--", linewidth=1.2)
        ax.set_ylim(0, max(70.0, summary["churn_rate_pct"].max() * 1.28))
        ax.set_title(column)
        ax.set_ylabel("Churn rate (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        f"Churn rate by key categorical features (dashed line = overall {overall:.1f}%)",
        fontsize=15,
        y=1.0,
    )
    fig.tight_layout()
    return fig


def plot_tenure_and_risk_segments(df: pd.DataFrame) -> plt.Figure:
    """Plot churn by tenure bucket and for selected high- and low-risk segments."""
    overall = churn_rate(df)
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(16, 5.8),
        gridspec_kw={"width_ratios": [1, 1.45]},
    )

    tenure_summary = tenure_bucket_churn_summary(df)
    bars = ax_left.bar(
        tenure_summary.index.astype(str),
        tenure_summary["churn_rate_pct"],
        color=ABOVE_AVERAGE_COLOR,
        width=0.65,
    )
    for bar, (_, row) in zip(bars, tenure_summary.iterrows(), strict=True):
        ax_left.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{row['churn_rate_pct']:.1f}%\n(n={int(row['count']):,})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax_left.axhline(overall, color=OVERALL_COLOR, linestyle="--", linewidth=1.2)
    ax_left.set_ylim(0, max(tenure_summary["churn_rate_pct"].max() * 1.25, 65))
    ax_left.set_xlabel("Tenure bucket (months)")
    ax_left.set_ylabel("Churn rate (%)")
    ax_left.set_title("Churn rate decreases with tenure")
    ax_left.grid(axis="x", visible=False)

    segment_summary = risk_segment_summary(df).sort_values("churn_rate_pct")
    colors = [
        ABOVE_AVERAGE_COLOR if rate >= overall else BELOW_AVERAGE_COLOR
        for rate in segment_summary["churn_rate_pct"]
    ]
    ax_right.barh(
        [_wrap_label(label, width=44) for label in segment_summary.index],
        segment_summary["churn_rate_pct"],
        color=colors,
    )
    for position, (_, row) in enumerate(segment_summary.iterrows()):
        ax_right.text(
            row["churn_rate_pct"] + 1.0,
            position,
            f"{row['churn_rate_pct']:.1f}%  (n={int(row['count']):,})",
            va="center",
            ha="left",
            fontsize=9,
        )
    ax_right.axvline(overall, color=OVERALL_COLOR, linestyle="--", linewidth=1.2)
    max_rate = segment_summary["churn_rate_pct"].max()
    ax_right.set_xlim(0, min(100, max(max_rate * 1.55, 45)))
    ax_right.set_xlabel("Churn rate (%)")
    ax_right.set_title("High- and low-risk customer segments")
    ax_right.grid(axis="y", visible=False)

    fig.suptitle(f"Dashed line = overall churn rate ({overall:.1f}%)", y=1.0)
    fig.tight_layout()
    return fig


def plot_contract_internet_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Plot churn rate and customer counts by contract and internet service."""
    contracts = ["Month-to-month", "One year", "Two year"]
    services = ["Fiber optic", "DSL", "No"]
    rates = df.pivot_table(
        index="Contract",
        columns="InternetService",
        values=TARGET_COLUMN,
        aggfunc=lambda values: values.eq(TARGET_POSITIVE_LABEL).mean() * 100,
    ).reindex(index=contracts, columns=services)
    counts = (
        df.pivot_table(
            index="Contract",
            columns="InternetService",
            values=TARGET_COLUMN,
            aggfunc="size",
        )
        .reindex(index=contracts, columns=services)
        .fillna(0)
        .astype(int)
    )
    annotations = pd.DataFrame("", index=contracts, columns=services)
    for contract in contracts:
        for service in services:
            rate = rates.loc[contract, service]
            count = counts.loc[contract, service]
            annotations.loc[contract, service] = (
                f"{rate:.1f}%\n(n={count:,})" if pd.notna(rate) else "no customers"
            )

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    sns.heatmap(
        rates.astype(float),
        annot=annotations.to_numpy(),
        fmt="",
        cmap="YlOrRd",
        vmin=0,
        vmax=float(np.nanmax(rates.to_numpy())),
        linewidths=0.8,
        linecolor="white",
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        cbar_kws={"label": "Churn rate (%)"},
        ax=ax,
    )
    ax.set_title("Churn rate (%) by contract and internet service")
    ax.set_xlabel("Internet service")
    ax.set_ylabel("Contract")
    fig.tight_layout()
    return fig


def plot_associations_and_correlations(df: pd.DataFrame) -> plt.Figure:
    """Plot univariate association strength and numeric feature correlations."""
    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(16, 6.6),
        gridspec_kw={"width_ratios": [1.1, 1]},
    )

    associations = feature_association_summary(df).sort_values("strength")
    kind_colors = {"categorical": BELOW_AVERAGE_COLOR, "numeric": NUMERIC_ACCENT}
    colors = [kind_colors[kind] for kind in associations["kind"]]
    ax_left.barh(associations["feature"], associations["strength"], color=colors)
    for position, (_, row) in enumerate(associations.iterrows()):
        ax_left.text(
            row["strength"] + 0.008,
            position,
            f"{row['strength']:.2f}",
            va="center",
            ha="left",
            fontsize=8,
        )
    max_strength = associations["strength"].max()
    ax_left.set_xlim(0, max(max_strength * 1.18, 0.55))
    ax_left.set_xlabel("Association strength with churn (0 = none, 1 = strong)")
    ax_left.set_title("Univariate association with churn")
    ax_left.grid(axis="y", visible=False)
    handles = [
        Patch(facecolor=kind_colors["categorical"], label="Categorical: Cramer's V"),
        Patch(facecolor=kind_colors["numeric"], label="Numeric: |rank-biserial r|"),
    ]
    ax_left.legend(handles=handles, loc="lower right", frameon=True, fontsize=9)

    correlation = numeric_correlation_matrix(df)
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Pearson correlation", "shrink": 0.85},
        ax=ax_right,
    )
    ax_right.set_title("Numeric feature correlations")
    fig.suptitle(
        "What relates to churn? Effect sizes and numeric correlations",
        fontsize=15,
        y=1.02,
    )
    fig.tight_layout()
    return fig


def generate_eda_figures(
    df: pd.DataFrame, output_dir: str | Path = EDA_FIGURES_DIR
) -> list[Path]:
    """Create and save all EDA figures, returning their file paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plotters = (
        ("01_target_imbalance.png", plot_target_imbalance),
        (
            "02_numeric_distributions_by_churn.png",
            plot_numeric_distributions_by_churn,
        ),
        ("03_numeric_boxplots_by_churn.png", plot_numeric_boxplots_by_churn),
        ("04_categorical_churn_rates.png", plot_categorical_churn_rates),
        ("05_tenure_and_risk_segments.png", plot_tenure_and_risk_segments),
        ("06_contract_internet_heatmap.png", plot_contract_internet_heatmap),
        (
            "07_associations_and_correlations.png",
            plot_associations_and_correlations,
        ),
    )
    paths: list[Path] = []
    for filename, plotter in plotters:
        fig = plotter(df)
        path = out_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    """Regenerate all EDA figures from the raw dataset."""
    from .data import clean_telco_churn, load_raw_data

    df = clean_telco_churn(load_raw_data())
    for path in generate_eda_figures(df):
        print(path)


if __name__ == "__main__":
    main()
