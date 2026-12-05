#!/usr/bin/env python3
"""
==============================================================
MASTER RUNNER — PhD Chapter 1 Pipeline
Handwriting-Based Personality Trait Identification
==============================================================

Run this to verify your environment and run any module.
Usage:
  python run.py --check          # Check all dependencies
  python run.py --survey         # Start survey web app
  python run.py --preprocess     # Run preprocessing (demo)
  python run.py --score          # Run scoring + analysis
  python run.py --annotate       # Launch annotation GUI
  python run.py --all            # Run full pipeline demo
"""

import sys
import subprocess
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODULES = {
    "survey":     BASE_DIR / "01_survey_system" / "survey_app.py",
    "preprocess": BASE_DIR / "02_preprocessing"  / "preprocess.py",
    "score":      BASE_DIR / "03_psychological_scoring" / "scoring.py",
    "annotate":   BASE_DIR / "04_annotation_tool" / "annotator.py",
}

REQUIRED_PACKAGES = [
    ("numpy",       "numpy"),
    ("pandas",      "pandas"),
    ("cv2",         "opencv-python"),
    ("PIL",         "Pillow"),
    ("skimage",     "scikit-image"),
    ("matplotlib",  "matplotlib"),
    ("seaborn",     "seaborn"),
]

def check_dependencies():
    print("\n" + "="*58)
    print("  Dependency Check")
    print("="*58)
    all_ok = True
    for import_name, pip_name in REQUIRED_PACKAGES:
        try:
            __import__(import_name)
            print(f"  ✅  {pip_name:<25} OK")
        except ImportError:
            print(f"  ❌  {pip_name:<25} MISSING — run: pip install {pip_name}")
            all_ok = False
    print("="*58)
    if all_ok:
        print("  All dependencies satisfied!\n")
    else:
        print("\n  Fix missing packages, then re-run --check\n")
    return all_ok


def run_module(key: str, extra_args: list = None):
    script = MODULES[key]
    cmd = [sys.executable, str(script)] + (extra_args or [])
    print(f"\n  ▶ Running: {script.name}")
    print(f"    CMD: {' '.join(cmd)}\n")
    subprocess.run(cmd)


def main():
    parser = argparse.ArgumentParser(description="PhD Chapter 1 Master Runner")
    parser.add_argument("--check",      action="store_true")
    parser.add_argument("--survey",     action="store_true")
    parser.add_argument("--preprocess", action="store_true")
    parser.add_argument("--score",      action="store_true")
    parser.add_argument("--annotate",   action="store_true")
    parser.add_argument("--all",        action="store_true")
    args = parser.parse_args()

    print("""
╔══════════════════════════════════════════════════════╗
║   PhD Chapter 1 — Handwriting Personality Analysis   ║
║   Deep Learning-Based Personality Trait Identification║
╚══════════════════════════════════════════════════════╝""")

    if args.check or args.all:
        check_dependencies()

    if args.survey:
        run_module("survey")

    if args.preprocess or args.all:
        # Run demo on any available image; if none, skip
        raw_dir = BASE_DIR / "data" / "raw_images"
        if raw_dir.exists() and any(raw_dir.iterdir()):
            run_module("preprocess", ["--input", str(raw_dir), "--batch"])
        else:
            print("\n  [INFO] No images in data/raw_images/ — skipping preprocessing.")
            print("         Place handwriting images there and run:")
            print(f"         python 02_preprocessing/preprocess.py --input data/raw_images/ --batch\n")

    if args.score or args.all:
        run_module("score")

    if args.annotate:
        run_module("annotate")

    if not any(vars(args).values()):
        parser.print_help()


if __name__ == "__main__":
    main()
