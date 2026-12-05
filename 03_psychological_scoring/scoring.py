#!/usr/bin/env python3
"""
==============================================================
MODULE 3: Psychological Assessment Scoring & Analysis
PhD Chapter 1 - Handwriting-Based Personality Identification
==============================================================

PURPOSE:
  Loads raw survey responses and computes:
    • BFI-44 scores (Big Five: E, A, C, N, O)
    • MBTI type codes
    • Inter-rater reliability (Cronbach's alpha per dimension)
    • Descriptive statistics + visualisations
    • Correlation matrix between Big Five traits
    • Dataset balance report (class distribution)

HOW TO RUN:
  # After collecting survey data:
  python 03_psychological_scoring/scoring.py

  # Specify custom CSV:
  python 03_psychological_scoring/scoring.py --csv data/surveys/participants.csv

OUTPUTS:
  data/surveys/scored_dataset.csv     — enriched dataset with labels
  data/surveys/stats_report.txt       — descriptive statistics
  data/surveys/figures/               — visualisation PNGs
"""

import sys
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
except ImportError:
    print("[ERROR] pip install matplotlib seaborn")
    sys.exit(1)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
SURVEY_DIR  = BASE_DIR / "data" / "surveys"
FIGURES_DIR = SURVEY_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ─── BFI Scoring Constants ────────────────────────────────────────────────────
BFI_ITEMS = [
    (1,"E",False),(2,"A",True),(3,"C",False),(4,"N",False),(5,"O",False),
    (6,"E",True),(7,"A",False),(8,"C",True),(9,"N",True),(10,"O",False),
    (11,"E",False),(12,"A",True),(13,"C",False),(14,"N",False),(15,"O",False),
    (16,"E",False),(17,"A",False),(18,"C",True),(19,"N",False),(20,"O",False),
    (21,"E",True),(22,"A",False),(23,"C",True),(24,"N",True),(25,"O",False),
    (26,"E",False),(27,"A",True),(28,"C",False),(29,"N",False),(30,"O",False),
    (31,"E",True),(32,"A",False),(33,"C",False),(34,"N",True),(35,"O",True),
    (36,"E",False),(37,"A",True),(38,"C",False),(39,"N",False),(40,"O",False),
    (41,"O",True),(42,"A",False),(43,"C",True),(44,"O",False),
]
BFI_DIM_ITEMS = {}
for (num, dim, rev) in BFI_ITEMS:
    BFI_DIM_ITEMS.setdefault(dim, []).append((num, rev))

BFI_LABELS = {
    "E": "Extraversion",
    "A": "Agreeableness",
    "C": "Conscientiousness",
    "N": "Neuroticism",
    "O": "Openness",
}

MBTI_DICHOTOMIES = [("E","I"), ("S","N"), ("T","F"), ("J","P")]


# ══════════════════════════════════════════════════════════════════════════════
# 1 — RE-SCORE FROM RAW ITEM RESPONSES
# ══════════════════════════════════════════════════════════════════════════════

def rescore_bfi_from_raw(raw_json_str: str) -> dict:
    """
    raw_json_str: JSON string like '{"1": 4, "2": 2, ...}'
    Returns {BFI_E, BFI_A, BFI_C, BFI_N, BFI_O} with item-level scores.
    """
    raw = {int(k): int(v) for k, v in json.loads(raw_json_str).items()}
    dim_scores = {d: [] for d in "EACNO"}
    for num, dim, reverse in BFI_ITEMS:
        val = raw.get(num)
        if val is None:
            continue
        s = (6 - val) if reverse else val
        dim_scores[dim].append(s)
    result = {}
    for dim, scores in dim_scores.items():
        if scores:
            result[f"BFI_{dim}"]     = round(np.mean(scores), 4)
            result[f"BFI_{dim}_pct"] = round((np.mean(scores) - 1) / 4 * 100, 1)
    return result


def rescore_mbti_from_raw(raw_json_str: str) -> dict:
    raw = {int(k): v for k, v in json.loads(raw_json_str).items()}
    MBTI_ITEMS_LOCAL = [
        (1,"EI","I"),(2,"EI","I"),(3,"EI","E"),(4,"EI","E"),
        (5,"SN","N"),(6,"SN","N"),(7,"SN","S"),(8,"SN","N"),
        (9,"TF","F"),(10,"TF","F"),(11,"TF","T"),(12,"TF","T"),
        (13,"JP","P"),(14,"JP","P"),(15,"JP","J"),(16,"JP","J"),
    ]
    counts = {p: 0 for p in "EISTNJFPJ"}
    counts = {"E":0,"I":0,"S":0,"N":0,"T":0,"F":0,"J":0,"P":0}
    for (item_id, dim, second_pole) in MBTI_ITEMS_LOCAL:
        answer = raw.get(item_id)
        if answer is None:
            continue
        first_pole = dim[0]
        s_pole     = dim[1]
        if answer == "Disagree":
            counts[first_pole] += 1
        else:
            counts[s_pole] += 1
    result = {}
    mbti_type = ""
    for a, b in MBTI_DICHOTOMIES:
        dominant = a if counts[a] >= counts[b] else b
        result[f"MBTI_{a}{b}"] = dominant
        result[f"MBTI_{a}_count"] = counts[a]
        result[f"MBTI_{b}_count"] = counts[b]
        mbti_type += dominant
    result["MBTI_type"] = mbti_type
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 2 — RELIABILITY: CRONBACH'S ALPHA
# ══════════════════════════════════════════════════════════════════════════════

def cronbach_alpha(item_scores: np.ndarray) -> float:
    """
    item_scores: shape (n_participants, n_items)
    Returns Cronbach's alpha (internal consistency).
    Acceptable: α > 0.70 | Good: α > 0.80 | Excellent: α > 0.90
    """
    n_items = item_scores.shape[1]
    if n_items < 2:
        return np.nan
    item_vars   = np.var(item_scores, axis=0, ddof=1)
    total_var   = np.var(np.sum(item_scores, axis=1), ddof=1)
    if total_var == 0:
        return np.nan
    alpha = (n_items / (n_items - 1)) * (1 - np.sum(item_vars) / total_var)
    return round(float(alpha), 4)


def compute_reliability(df_raw: pd.DataFrame) -> dict:
    """Compute Cronbach's alpha for each BFI dimension."""
    results = {}
    for dim, items in BFI_DIM_ITEMS.items():
        item_cols = []
        for num, reverse in items:
            col = f"bfi_{num}"
            if col not in df_raw.columns:
                continue
            vals = df_raw[col].values.astype(float)
            if reverse:
                vals = 6 - vals
            item_cols.append(vals)
        if len(item_cols) >= 2:
            matrix = np.column_stack(item_cols)
            alpha  = cronbach_alpha(matrix)
        else:
            alpha = np.nan
        results[BFI_LABELS[dim]] = alpha
    return results


# ══════════════════════════════════════════════════════════════════════════════
# 3 — PERSONALITY LABEL CREATION
# ══════════════════════════════════════════════════════════════════════════════

def create_binary_labels(df: pd.DataFrame,
                          threshold_pct: float = 50.0) -> pd.DataFrame:
    """
    Create binary High/Low labels for each Big Five dimension
    based on sample median (more balanced than fixed midpoint).
    """
    for dim in "EACNO":
        col = f"BFI_{dim}_pct"
        if col in df.columns:
            median_val = df[col].median()
            df[f"label_{dim}_bin"] = (df[col] >= median_val).astype(int)
            df[f"label_{dim}_HL"]  = df[f"label_{dim}_bin"].map(
                {1: f"High_{BFI_LABELS[dim][0]}", 0: f"Low_{BFI_LABELS[dim][0]}"})
    return df


def create_tertile_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Create Low/Medium/High (3-class) labels per BFI dimension."""
    for dim in "EACNO":
        col = f"BFI_{dim}_pct"
        if col in df.columns:
            df[f"label_{dim}_3class"] = pd.qcut(
                df[col], q=3, labels=["Low", "Medium", "High"])
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4 — DESCRIPTIVE STATISTICS
# ══════════════════════════════════════════════════════════════════════════════

def descriptive_stats(df: pd.DataFrame) -> str:
    """Return a formatted statistics report string."""
    lines = ["=" * 60,
             "  DESCRIPTIVE STATISTICS — Big Five Inventory",
             f"  n = {len(df)} participants",
             "=" * 60, ""]
    for dim in "EACNO":
        col = f"BFI_{dim}_pct"
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        lines += [
            f"  {BFI_LABELS[dim]} ({dim})",
            f"    Mean ± SD : {vals.mean():.1f} ± {vals.std():.1f}",
            f"    Median    : {vals.median():.1f}",
            f"    Range     : {vals.min():.1f} – {vals.max():.1f}",
            f"    Skewness  : {vals.skew():.3f}",
            "",
        ]
    if "MBTI_type" in df.columns:
        lines += ["─" * 60, "  MBTI Type Distribution", "─" * 60]
        for mtype, count in df["MBTI_type"].value_counts().head(10).items():
            pct = count / len(df) * 100
            lines.append(f"    {mtype}: {count:3d} ({pct:.1f}%)")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# 5 — VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "figure.dpi":       150,
    "font.family":      "sans-serif",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})
PALETTE = ["#1a3a5c", "#2980b9", "#27ae60", "#e74c3c", "#f39c12"]
DIM_COLORS = dict(zip("EACNO", PALETTE))


def plot_bfi_distributions(df: pd.DataFrame):
    """Violin + box plots for each BFI dimension."""
    fig, axes = plt.subplots(1, 5, figsize=(18, 5))
    fig.suptitle("Big Five Trait Score Distributions", fontsize=14,
                 fontweight="bold")
    for ax, dim in zip(axes, "EACNO"):
        col = f"BFI_{dim}_pct"
        if col not in df.columns:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue
        vals = df[col].dropna()
        parts = ax.violinplot(vals, positions=[0], showmedians=True,
                               showextrema=True)
        for pc in parts["bodies"]:
            pc.set_facecolor(DIM_COLORS[dim])
            pc.set_alpha(0.7)
        ax.set_xticks([])
        ax.set_ylabel("Score (%)")
        ax.set_title(f"{BFI_LABELS[dim]}\n({dim})", fontweight="bold")
        ax.set_ylim(-5, 105)
        ax.axhline(50, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_bfi_distributions.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 01_bfi_distributions.png")


def plot_correlation_matrix(df: pd.DataFrame):
    """Pearson correlation heatmap of the Big Five."""
    cols  = [f"BFI_{d}_pct" for d in "EACNO" if f"BFI_{d}_pct" in df.columns]
    if len(cols) < 2:
        return
    corr  = df[cols].corr()
    corr.index   = [BFI_LABELS[c[4]] for c in corr.index]
    corr.columns = [BFI_LABELS[c[4]] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(7, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, ax=ax,
                linewidths=0.5, square=True, mask=False)
    ax.set_title("Big Five Inter-trait Correlation Matrix\n(Pearson r)",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_bfi_correlation.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 02_bfi_correlation.png")


def plot_mbti_distribution(df: pd.DataFrame):
    """Bar chart of MBTI type frequencies."""
    if "MBTI_type" not in df.columns:
        return
    counts = df["MBTI_type"].value_counts()
    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(counts.index, counts.values, color="#1a3a5c", alpha=0.8)
    ax.set_xlabel("MBTI Type", fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_title("MBTI Type Distribution in Dataset", fontweight="bold")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                str(val), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_mbti_distribution.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 03_mbti_distribution.png")


def plot_class_balance(df: pd.DataFrame):
    """Show binary label balance per BFI dimension."""
    dims = [d for d in "EACNO" if f"label_{d}_HL" in df.columns]
    if not dims:
        return
    fig, axes = plt.subplots(1, len(dims), figsize=(4 * len(dims), 4))
    if len(dims) == 1:
        axes = [axes]
    for ax, dim in zip(axes, dims):
        col    = f"label_{dim}_HL"
        counts = df[col].value_counts()
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%",
               colors=[DIM_COLORS[dim], "#bdc3c7"],
               startangle=90, wedgeprops=dict(edgecolor="white"))
        ax.set_title(f"{BFI_LABELS[dim]}", fontweight="bold")
    fig.suptitle("Binary Label Balance (High/Low per trait)",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_class_balance.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 04_class_balance.png")


def plot_demographic_summary(df: pd.DataFrame):
    """Gender and age distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    # Age
    if "age" in df.columns:
        axes[0].hist(pd.to_numeric(df["age"], errors="coerce").dropna(),
                     bins=15, color="#1a3a5c", alpha=0.8, edgecolor="white")
        axes[0].set_xlabel("Age"); axes[0].set_ylabel("Count")
        axes[0].set_title("Age Distribution", fontweight="bold")
    # Gender
    if "gender" in df.columns:
        counts = df["gender"].value_counts()
        axes[1].bar(counts.index, counts.values,
                    color=PALETTE[:len(counts)], alpha=0.85)
        axes[1].set_xlabel("Gender"); axes[1].set_ylabel("Count")
        axes[1].set_title("Gender Distribution", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_demographics.png", bbox_inches="tight")
    plt.close()
    print("  ✓ Saved: 05_demographics.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main(csv_path: Path):
    print("\n" + "="*60)
    print("  Psychological Scoring & Analysis")
    print("="*60)

    if not csv_path.exists():
        print(f"[ERROR] CSV not found: {csv_path}")
        print("  → Run the survey system first: python 01_survey_system/survey_app.py")
        # --- DEMO MODE: generate synthetic data ---
        print("\n  [DEMO] Generating synthetic dataset (n=50) for testing…\n")
        df = generate_synthetic_dataset(n=50)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    # Normalise column names coming from the Google Sheet
    df = df.rename(columns={"Participant_ID": "participant_id", "Age": "age",
                            "Gender": "gender", "MBTI_Type": "MBTI_type"})
    for d in "EACNO":                      # avoid clash with GAS 'Label_X' cols
        df = df.drop(columns=[f"Label_{d}"], errors="ignore")

    print(f"  Loaded {len(df)} participants from {csv_path.name}\n")

    # Create labels
    df = create_binary_labels(df)
    df = create_tertile_labels(df)

    # Reliability
    print("\n  Cronbach's Alpha (internal consistency):")
    print("  " + "─"*40)
    raw_item_cols_exist = any(f"bfi_{i}" in df.columns for i in range(1, 45))
    if raw_item_cols_exist:
        alphas = compute_reliability(df)
        for dim_name, alpha in alphas.items():
            interp = ("Excellent" if alpha > .90 else "Good" if alpha > .80
                      else "Acceptable" if alpha > .70 else "Questionable")
            print(f"    {dim_name:<20} α = {alpha:.3f}  ({interp})")
    else:
        print("    (Raw item columns not available — skipping)")

    # Statistics report
    stats_text = descriptive_stats(df)
    print("\n" + stats_text)
    report_path = SURVEY_DIR / "stats_report.txt"
    report_path.write_text(stats_text)

    # Save scored dataset
    scored_path = SURVEY_DIR / "scored_dataset.csv"
    df.to_csv(scored_path, index=False)
    print(f"\n  ✓ Scored dataset saved → {scored_path}")

    # Visualisations
    print("\n  Generating visualisations…")
    plot_bfi_distributions(df)
    plot_correlation_matrix(df)
    plot_mbti_distribution(df)
    plot_class_balance(df)
    plot_demographic_summary(df)
    print(f"\n  ✓ All figures saved → {FIGURES_DIR}")
    print("\n" + "="*60 + "\n")


# ─── Synthetic Dataset Generator (for testing without real participants) ──────

def generate_synthetic_dataset(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Generate a plausible synthetic dataset for pipeline testing."""
    rng = np.random.default_rng(seed)
    genders = rng.choice(["Male","Female","Non-binary"], n, p=[.45,.50,.05])
    ages    = rng.integers(18, 40, n)
    records = []
    mbti_types = ["INTJ","INTP","ENTJ","ENTP","INFJ","INFP","ENFJ","ENFP",
                  "ISTJ","ISFJ","ESTJ","ESFJ","ISTP","ISFP","ESTP","ESFP"]
    for i in range(n):
        pid = f"SYN{i+1:04d}"
        bfi = {f"BFI_{d}":     round(float(rng.uniform(1.5, 4.8)), 3)
               for d in "EACNO"}
        bfi_pct = {f"BFI_{d}_pct": round((bfi[f"BFI_{d}"] - 1) / 4 * 100, 1)
                   for d in "EACNO"}
        rec = {
            "participant_id":  pid,
            "timestamp":       datetime.now().isoformat(),
            "age":             int(ages[i]),
            "gender":          genders[i],
            "education":       rng.choice(["Undergraduate (pursuing)",
                                           "Postgraduate (pursuing)",
                                           "Postgraduate (completed)"]),
            "mother_tongue":   rng.choice(["Bengali","Hindi","English","Other"]),
            "handedness":      rng.choice(["Right","Left"], p=[.9,.1]),
            "years_edu":       int(rng.integers(12, 20)),
            "MBTI_type":       rng.choice(mbti_types),
            "handwriting_file": f"{pid}.jpg",
            **bfi, **bfi_pct
        }
        records.append(rec)
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BFI + MBTI Scoring and Analysis")
    parser.add_argument("--csv", default=str(SURVEY_DIR / "scored_dataset.csv"),
                        help="Path to participants CSV")
    args = parser.parse_args()
    main(Path(args.csv))
