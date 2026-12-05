#!/usr/bin/env python3
"""
==============================================================
MODULE 1: Survey Data Manager
PhD Chapter 1 - Handwriting-Based Personality Identification
==============================================================

The survey itself is hosted on Google Apps Script (see gas_survey/).
This script handles everything AFTER data collection:
  1. Downloads responses from your Google Sheet to local CSV
  2. Re-scores BFI-44 and MBTI from the raw item responses
  3. Computes Cronbach's alpha per BFI dimension
  4. Prints a dataset summary

SETUP (once):
  Copy config.example.json to config.json (in the project root)
  and paste your Google Sheet ID into it. config.json is
  git-ignored, so your Sheet ID never goes to GitHub.
  (Alternative: set the environment variable GOOGLE_SHEET_ID.)

RUN:
  python 01_survey_system/survey_app.py
  python 01_survey_system/survey_app.py --download-only
  python 01_survey_system/survey_app.py --score-only

OUTPUTS (all git-ignored):
  data/surveys/raw_responses.csv
  data/surveys/scored_dataset.csv
  data/surveys/reliability.txt
"""

import os
import sys
import json
import argparse
import warnings
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import numpy as np
    import pandas as pd
except ImportError:
    print("[ERROR] Run:  pip install numpy pandas")
    sys.exit(1)

BASE_DIR        = Path(__file__).resolve().parent.parent
SURVEY_DIR      = BASE_DIR / "data" / "surveys"
SURVEY_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH     = BASE_DIR / "config.json"

RAW_CSV         = SURVEY_DIR / "raw_responses.csv"
SCORED_CSV      = SURVEY_DIR / "scored_dataset.csv"
RELIABILITY_TXT = SURVEY_DIR / "reliability.txt"


# ══════════════════════════════════════════════════════════════
# CONFIGURATION (kept out of the code so it is safe on GitHub)
# ══════════════════════════════════════════════════════════════

def load_config() -> dict:
    """Read Sheet ID + tab names from env var or config.json."""
    cfg = {"sheet_id": "", "responses_tab": "Responses", "scores_tab": "Scores"}
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    if os.environ.get("GOOGLE_SHEET_ID"):
        cfg["sheet_id"] = os.environ["GOOGLE_SHEET_ID"]
    return cfg


def sheet_url(sheet_id: str, tab: str) -> str:
    return (f"https://docs.google.com/spreadsheets/d/{sheet_id}"
            f"/gviz/tq?tqx=out:csv&sheet={urllib.parse.quote(tab)}")


# ─── Scoring keys ─────────────────────────────────────────────
BFI_KEY = [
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
BFI_DIM_NAMES = {"E": "Extraversion", "A": "Agreeableness",
                 "C": "Conscientiousness", "N": "Neuroticism", "O": "Openness"}

# (item, dichotomy) — "Disagree" -> first pole, "Agree" -> second pole
MBTI_KEY = [
    (1,"EI"),(2,"EI"),(3,"EI"),(4,"EI"),
    (5,"SN"),(6,"SN"),(7,"SN"),(8,"SN"),
    (9,"TF"),(10,"TF"),(11,"TF"),(12,"TF"),
    (13,"JP"),(14,"JP"),(15,"JP"),(16,"JP"),
]


# ══════════════════════════════════════════════════════════════
# 1 — DOWNLOAD
# ══════════════════════════════════════════════════════════════

def download_sheet(url: str, out_path: Path, label: str) -> bool:
    print(f"  Downloading {label}…", end=" ", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read().decode("utf-8")
        out_path.write_text(content, encoding="utf-8")
        print(f"✓ ({max(content.count(chr(10)), 0)} rows → {out_path.name})")
        return True
    except urllib.error.URLError as e:
        print(f"\n  [ERROR] {e}")
        print("  Make sure the Sheet is shared as 'Anyone with the link: Viewer'.")
        return False


def download_all() -> bool:
    print("\n── Step 1: Download from Google Sheets ──────────────────")
    cfg = load_config()
    if not cfg["sheet_id"] or "YOUR_" in cfg["sheet_id"]:
        print("  [SKIP] No Sheet ID configured.")
        print("  Copy config.example.json -> config.json and fill in sheet_id,")
        print("  or set the GOOGLE_SHEET_ID environment variable.")
        return False
    ok1 = download_sheet(sheet_url(cfg["sheet_id"], cfg["responses_tab"]),
                         RAW_CSV, "Responses tab")
    ok2 = download_sheet(sheet_url(cfg["sheet_id"], cfg["scores_tab"]),
                         SCORED_CSV, "Scores tab")
    return ok1 or ok2


# ══════════════════════════════════════════════════════════════
# 2 — SCORING
# ══════════════════════════════════════════════════════════════

def score_bfi_row(row: pd.Series) -> dict:
    vals = {d: [] for d in "EACNO"}
    for num, dim, rev in BFI_KEY:
        col = f"BFI_{num}"
        if col not in row.index:
            continue
        raw = pd.to_numeric(row[col], errors="coerce")
        if pd.isna(raw):
            continue
        vals[dim].append((6 - int(raw)) if rev else int(raw))
    out = {}
    for d, v in vals.items():
        if v:
            m = float(np.mean(v))
            out[f"BFI_{d}"]     = round(m, 4)
            out[f"BFI_{d}_pct"] = round((m - 1) / 4 * 100, 1)
            out[f"Label_{d}"]   = "High" if m >= 3.0 else "Low"
            out[f"Label_{d}_3"] = "High" if m >= 3.67 else "Low" if m < 2.33 else "Medium"
    return out


def score_mbti_row(row: pd.Series) -> dict:
    counts = {p: 0 for p in "EISNTFJP"}
    for num, dim in MBTI_KEY:
        col = f"MBTI_{num}"
        if col not in row.index:
            continue
        ans = str(row[col]).strip()
        if ans not in ("Agree", "Disagree"):
            continue
        counts[dim[0] if ans == "Disagree" else dim[1]] += 1
    out, mtype = {}, ""
    for a, b in [("E","I"), ("S","N"), ("T","F"), ("J","P")]:
        dom = a if counts[a] >= counts[b] else b
        out[f"MBTI_{a}{b}"] = dom
        mtype += dom
    out["MBTI_Type"] = mtype
    return out


def rescore_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── Step 2: Scoring BFI-44 and MBTI ─────────────────────")
    has_bfi  = any(f"BFI_{i}"  in df.columns for i in range(1, 45))
    has_mbti = any(f"MBTI_{i}" in df.columns for i in range(1, 17))
    if not (has_bfi or has_mbti):
        print("  No raw item columns found — using the Scores tab as-is.")
        return df
    rows = []
    for _, row in df.iterrows():
        rec = dict(row)
        if has_bfi:  rec.update(score_bfi_row(row))
        if has_mbti: rec.update(score_mbti_row(row))
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(SCORED_CSV, index=False)
    print(f"  ✓ Scored {len(out)} participants → {SCORED_CSV.name}")
    return out


# ══════════════════════════════════════════════════════════════
# 3 — RELIABILITY
# ══════════════════════════════════════════════════════════════

def cronbach_alpha(m: np.ndarray) -> float:
    n = m.shape[1]
    if n < 2:
        return float("nan")
    tv = np.var(m.sum(axis=1), ddof=1)
    if tv == 0:
        return float("nan")
    return round(float(n / (n - 1) * (1 - np.var(m, axis=0, ddof=1).sum() / tv)), 4)


def reliability_report(df: pd.DataFrame) -> str:
    if not any(f"BFI_{i}" in df.columns for i in range(1, 45)):
        return "  Raw BFI columns not present — skipping reliability."
    items = {d: [] for d in "EACNO"}
    for num, dim, rev in BFI_KEY:
        col = f"BFI_{num}"
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce").values.astype(float)
            items[dim].append(6 - v if rev else v)
    lines = ["=" * 55, "  Cronbach's Alpha (BFI-44)", f"  n = {len(df)}", "=" * 55]
    for d in "EACNO":
        if len(items[d]) < 2:
            a = float("nan")
        else:
            mat = np.column_stack(items[d])
            ok  = ~np.isnan(mat).any(axis=1)
            a   = cronbach_alpha(mat[ok]) if ok.sum() > 1 else float("nan")
        interp = ("N/A" if np.isnan(a) else "Excellent" if a >= .9 else
                  "Good" if a >= .8 else "Acceptable" if a >= .7 else
                  "Questionable" if a >= .6 else "Poor")
        lines.append(f"  {BFI_DIM_NAMES[d]:<20} "
                     f"{'N/A' if np.isnan(a) else f'{a:.3f}':>6}  {interp}")
    lines.append("  Target: alpha >= 0.70")
    report = "\n".join(lines)
    RELIABILITY_TXT.write_text(report)
    return report


# ══════════════════════════════════════════════════════════════
# 4 — SUMMARY
# ══════════════════════════════════════════════════════════════

def print_summary(df: pd.DataFrame):
    print("\n── Dataset Summary ──────────────────────────────────────")
    print(f"  Total participants: {len(df)}")
    for col in ("Gender", "Education", "Handedness"):
        if col in df.columns:
            print(f"\n  {col}:")
            for v, n in df[col].value_counts().items():
                print(f"    {str(v):<32} {n:>4} ({n/len(df)*100:.1f}%)")
    if any(f"BFI_{d}_pct" in df.columns for d in "EACNO"):
        print(f"\n  {'Trait':<20} {'Mean':>6} {'SD':>6}")
        for d in "EACNO":
            c = f"BFI_{d}_pct"
            if c in df.columns:
                v = pd.to_numeric(df[c], errors="coerce").dropna()
                print(f"  {BFI_DIM_NAMES[d]:<20} {v.mean():>6.1f} {v.std():>6.1f}")
    if "MBTI_Type" in df.columns:
        print("\n  MBTI (top 8):")
        for t, n in df["MBTI_Type"].value_counts().head(8).items():
            print(f"    {t}  {n:>4}")
    print()


def main():
    ap = argparse.ArgumentParser(description="Survey Data Manager")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--score-only",    action="store_true")
    args = ap.parse_args()

    print("\n" + "=" * 55 + "\n  PhD Survey Data Manager — Chapter 1\n" + "=" * 55)
    if not args.score_only:
        download_all()
    if args.download_only:
        return

    src = RAW_CSV if RAW_CSV.exists() else SCORED_CSV
    if not src.exists():
        print("\n  [ERROR] No data found. Configure config.json and re-run.\n")
        sys.exit(1)
    df = pd.read_csv(src)
    print(f"\n  Loaded {len(df)} rows from {src.name}")
    df = rescore_from_raw(df)
    print("\n── Step 3: Reliability ──────────────────────────────────")
    print(reliability_report(df))
    print_summary(df)
    print("  ✓ Done.\n")


if __name__ == "__main__":
    main()
