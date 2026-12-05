#!/usr/bin/env python3
"""
==============================================================
MODULE 2: Handwriting Image Preprocessing Pipeline
PhD Chapter 1 - Handwriting-Based Personality Identification
==============================================================

PURPOSE:
  Converts raw scanned/photographed handwriting images into
  clean, standardised, analysis-ready representations.

HOW TO RUN:
  # Process a single image:
  python 02_preprocessing/preprocess.py --input data/raw_images/P001.jpg

  # Process entire folder:
  python 02_preprocessing/preprocess.py --input data/raw_images/ --batch

  # With custom settings:
  python 02_preprocessing/preprocess.py --input data/raw_images/ --batch --dpi 300

OUTPUTS (per image, in data/processed/<participant_id>/):
  01_gray.png         — grayscale conversion
  02_denoised.png     — noise removed
  03_binarised.png    — Otsu/adaptive threshold (black-on-white)
  04_deskewed.png     — rotation corrected
  05_lines/           — individual text line crops
  06_words/           — individual word crops
  metadata.json       — all computed metrics
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np
from pathlib import Path
from datetime import datetime

# Suppress minor warnings
warnings.filterwarnings("ignore")

try:
    import cv2
    from PIL import Image, ImageEnhance
    from skimage import morphology, filters, measure
    from skimage.transform import rotate
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
except ImportError as e:
    print(f"\n[ERROR] Missing dependency: {e}")
    print("Run: pip install opencv-python Pillow scikit-image matplotlib\n")
    sys.exit(1)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load & Standardise
# ══════════════════════════════════════════════════════════════════════════════

def load_image(path: Path) -> np.ndarray:
    """Load image via OpenCV (handles most formats robustly)."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def standardise_resolution(img: np.ndarray, target_dpi: int = 300,
                            assume_dpi: int = 72) -> np.ndarray:
    """
    Upsample low-res images to approximate target_dpi.
    Most phone photos are fine; scanned docs may need upscaling.
    """
    h, w = img.shape[:2]
    scale = target_dpi / assume_dpi
    if scale > 1.5:   # only upscale if significantly under-resolution
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        print(f"    [Resize] {w}×{h} → {new_w}×{new_h}")
    return img


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Grayscale + Denoising
# ══════════════════════════════════════════════════════════════════════════════

def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def denoise(gray: np.ndarray, method: str = "nlmeans") -> np.ndarray:
    """
    Remove scanner noise, JPEG artifacts, etc.
    method: 'nlmeans' (best quality) | 'gaussian' (faster) | 'bilateral'
    """
    if method == "nlmeans":
        # h=10 strength; templateWindowSize=7; searchWindowSize=21
        return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7,
                                        searchWindowSize=21)
    elif method == "bilateral":
        return cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    else:
        return cv2.GaussianBlur(gray, (3, 3), 0)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Binarisation
# ══════════════════════════════════════════════════════════════════════════════

def binarise(gray: np.ndarray, method: str = "sauvola") -> np.ndarray:
    """
    Convert grayscale to binary (black ink on white paper).
    method: 'otsu'    — global threshold (good for uniform lighting)
            'adaptive'— local threshold (handles shadows)
            'sauvola' — best for handwriting (locally adaptive + robust)
    """
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, blockSize=35, C=10)
    elif method == "sauvola":
        # Sauvola via skimage — best for handwriting
        from skimage.filters import threshold_sauvola
        from skimage import img_as_ubyte
        thresh = threshold_sauvola(gray, window_size=25, k=0.2)
        binary_bool = gray > thresh
        binary = img_as_ubyte(binary_bool)
    else:
        raise ValueError(f"Unknown binarisation method: {method}")
    # Ensure ink is black (0) and background is white (255)
    if np.mean(binary) < 128:   # image is mostly black → invert
        binary = cv2.bitwise_not(binary)
    return binary


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Deskewing
# ══════════════════════════════════════════════════════════════════════════════

def estimate_skew_angle(binary: np.ndarray) -> float:
    """
    Estimate page tilt using Hough line transform on edge image.
    Returns angle in degrees (positive = clockwise tilt).
    """
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180,
                             threshold=100, minLineLength=100, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 != x1:
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -45 < angle < 45:   # filter near-horizontal lines only
                angles.append(angle)
    if not angles:
        return 0.0
    return float(np.median(angles))


def deskew(img: np.ndarray, binary: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotate both original-gray and binary by detected skew angle."""
    angle = estimate_skew_angle(binary)
    if abs(angle) < 0.5:   # negligible skew
        return img, 0.0
    h, w = img.shape[:2]
    centre = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)
    rotated_img    = cv2.warpAffine(img,    M, (w, h),
                                    flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REPLICATE)
    rotated_binary = cv2.warpAffine(binary, M, (w, h),
                                    flags=cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=255)
    print(f"    [Deskew] Corrected {angle:.2f}°")
    return rotated_binary, angle


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Line & Word Segmentation
# ══════════════════════════════════════════════════════════════════════════════

def segment_lines(binary: np.ndarray, min_height: int = 20,
                  margin: int = 5) -> list[np.ndarray]:
    """
    Segment individual text lines using horizontal projection profile.
    Returns list of line image crops (binary).
    """
    # Ink pixels are black (0); project onto horizontal axis
    ink_mask    = (binary < 128).astype(np.uint8)
    h_profile   = np.sum(ink_mask, axis=1)  # row-wise ink count

    # Smooth profile slightly
    kernel      = np.ones(5) / 5
    h_smooth    = np.convolve(h_profile, kernel, mode="same")

    # Find text line boundaries (where profile transitions 0↔>0)
    in_text     = h_smooth > 2
    boundaries  = np.diff(in_text.astype(int))
    starts      = np.where(boundaries == 1)[0]
    ends        = np.where(boundaries == -1)[0]

    # Handle edge cases
    if len(starts) == 0:
        return [binary]
    if ends[0] < starts[0]:
        ends = ends[1:]
    min_len = min(len(starts), len(ends))
    starts, ends = starts[:min_len], ends[:min_len]

    lines = []
    for s, e in zip(starts, ends):
        if (e - s) < min_height:
            continue
        s_pad = max(0, s - margin)
        e_pad = min(binary.shape[0], e + margin)
        lines.append(binary[s_pad:e_pad, :])

    print(f"    [Segment] Found {len(lines)} text lines")
    return lines


def segment_words(line_img: np.ndarray, min_width: int = 10,
                  gap_threshold: int = 15) -> list[np.ndarray]:
    """
    Segment individual words from a line image using vertical projection.
    """
    ink_mask   = (line_img < 128).astype(np.uint8)
    v_profile  = np.sum(ink_mask, axis=0)
    in_text    = v_profile > 0
    boundaries = np.diff(in_text.astype(int))
    starts     = np.where(boundaries == 1)[0]
    ends       = np.where(boundaries == -1)[0]

    if len(starts) == 0:
        return []
    if ends[0] < starts[0]:
        ends = ends[1:]
    min_len = min(len(starts), len(ends))
    starts, ends = starts[:min_len], ends[:min_len]

    # Merge segments separated by small gaps (intra-word gaps)
    merged_starts, merged_ends = [starts[0]], []
    for i in range(1, len(starts)):
        if starts[i] - ends[i-1] < gap_threshold:
            pass   # merge with previous
        else:
            merged_ends.append(ends[i-1])
            merged_starts.append(starts[i])
    if len(ends) > 0:
        merged_ends.append(ends[-1])

    words = []
    for s, e in zip(merged_starts, merged_ends):
        if (e - s) >= min_width:
            words.append(line_img[:, s:e])
    return words


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Feature / Metadata Extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_basic_metrics(binary: np.ndarray, lines: list,
                           skew_angle: float) -> dict:
    """
    Extract basic graphological metrics from the binary image.
    These form the feature set for Chapter 2 ML models.
    """
    h, w        = binary.shape
    ink_pixels  = np.sum(binary < 128)
    total_pixels = h * w
    ink_density  = ink_pixels / total_pixels

    line_heights = [ln.shape[0] for ln in lines] if lines else [0]
    line_widths  = [ln.shape[1] for ln in lines] if lines else [0]

    # Ink stroke width estimation (skeleton width)
    from skimage.morphology import skeletonize
    from skimage import img_as_bool
    ink_bool  = img_as_bool(255 - binary)
    if ink_bool.any():
        skeleton  = skeletonize(ink_bool)
        skel_pix  = np.sum(skeleton)
        avg_stroke_width = ink_pixels / skel_pix if skel_pix > 0 else 0
    else:
        avg_stroke_width = 0

    metrics = {
        "image_height_px":        h,
        "image_width_px":         w,
        "ink_density":            round(ink_density, 4),
        "skew_angle_degrees":     round(skew_angle, 3),
        "num_lines":              len(lines),
        "mean_line_height_px":    round(float(np.mean(line_heights)), 2),
        "std_line_height_px":     round(float(np.std(line_heights)),  2),
        "mean_line_width_px":     round(float(np.mean(line_widths)),  2),
        "avg_stroke_width_px":    round(avg_stroke_width, 3),
        "line_spacing_regularity":round(float(np.std(line_heights)), 3),
    }
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Quality Report Visualisation
# ══════════════════════════════════════════════════════════════════════════════

def save_pipeline_report(stages: dict, out_dir: Path, pid: str):
    """Save a multi-panel PNG showing each preprocessing stage."""
    n = len(stages)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 6))
    fig.suptitle(f"Preprocessing Pipeline — Participant {pid}", fontsize=14,
                 fontweight="bold", y=1.02)
    for ax, (title, img) in zip(axes, stages.items()):
        cmap = "gray" if len(img.shape) == 2 else None
        ax.imshow(img if cmap else cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                  cmap=cmap, aspect="auto")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    report_path = out_dir / "pipeline_report.png"
    plt.savefig(report_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"    [Report] Saved → {report_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def process_image(image_path: Path, target_dpi: int = 300,
                  binarise_method: str = "sauvola",
                  denoise_method:  str = "nlmeans",
                  save_report:     bool = True) -> dict:
    """
    Full preprocessing pipeline for a single handwriting image.
    Returns metadata dict.
    """
    pid     = image_path.stem
    out_dir = PROCESSED_DIR / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    lines_dir = out_dir / "05_lines"
    words_dir = out_dir / "06_words"
    lines_dir.mkdir(exist_ok=True)
    words_dir.mkdir(exist_ok=True)

    print(f"\n{'─'*55}")
    print(f"  Processing: {image_path.name}  (ID: {pid})")
    print(f"{'─'*55}")

    stages = {}   # for report

    # 1 — Load
    img_bgr = load_image(image_path)
    img_bgr = standardise_resolution(img_bgr, target_dpi)
    stages["Original"] = img_bgr

    # 2 — Grayscale
    gray = to_grayscale(img_bgr)
    cv2.imwrite(str(out_dir / "01_gray.png"), gray)
    stages["Grayscale"] = gray
    print(f"    [Step 1] Grayscale OK")

    # 3 — Denoise
    denoised = denoise(gray, method=denoise_method)
    cv2.imwrite(str(out_dir / "02_denoised.png"), denoised)
    stages["Denoised"] = denoised
    print(f"    [Step 2] Denoised ({denoise_method}) OK")

    # 4 — Binarise
    binary = binarise(denoised, method=binarise_method)
    cv2.imwrite(str(out_dir / "03_binarised.png"), binary)
    stages["Binarised"] = binary
    print(f"    [Step 3] Binarised ({binarise_method}) OK")

    # 5 — Deskew
    deskewed, skew_angle = deskew(denoised, binary)
    binary_deskewed = binarise(deskewed, method=binarise_method)
    cv2.imwrite(str(out_dir / "04_deskewed.png"), binary_deskewed)
    stages["Deskewed"] = binary_deskewed
    print(f"    [Step 4] Deskewed OK")

    # 6 — Line segmentation
    lines = segment_lines(binary_deskewed)
    for i, line in enumerate(lines):
        cv2.imwrite(str(lines_dir / f"line_{i:03d}.png"), line)

    # 7 — Word segmentation (from first 5 lines to keep output manageable)
    for i, line in enumerate(lines[:5]):
        words = segment_words(line)
        for j, word in enumerate(words):
            cv2.imwrite(str(words_dir / f"line{i:03d}_word{j:03d}.png"), word)
    print(f"    [Step 5] Segmentation OK")

    # 8 — Metrics
    metrics = extract_basic_metrics(binary_deskewed, lines, skew_angle)
    metrics.update({
        "participant_id":     pid,
        "source_file":        image_path.name,
        "processed_at":       datetime.now().isoformat(),
        "binarise_method":    binarise_method,
        "denoise_method":     denoise_method,
        "num_word_crops":     len(list(words_dir.glob("*.png"))),
    })
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metrics, indent=2))
    print(f"    [Step 6] Metrics saved → {meta_path}")

    # 9 — Report
    if save_report:
        save_pipeline_report(stages, out_dir, pid)

    print(f"  ✓ Done — output: {out_dir}")
    return metrics


def batch_process(input_dir: Path, **kwargs) -> list[dict]:
    """Process all supported images in a directory."""
    files = [f for f in sorted(input_dir.iterdir())
             if f.suffix.lower() in SUPPORTED_EXTS]
    if not files:
        print(f"[WARNING] No supported images found in {input_dir}")
        return []
    print(f"\nFound {len(files)} images to process.")
    all_metrics = []
    for f in files:
        try:
            m = process_image(f, **kwargs)
            all_metrics.append(m)
        except Exception as e:
            print(f"  [ERROR] {f.name}: {e}")
    # Save combined summary
    import pandas as pd
    summary_path = PROCESSED_DIR / "preprocessing_summary.csv"
    pd.DataFrame(all_metrics).to_csv(summary_path, index=False)
    print(f"\n✓ Batch complete. Summary → {summary_path}")
    return all_metrics


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Handwriting Image Preprocessing Pipeline")
    parser.add_argument("--input",   required=True,
                        help="Path to image file or folder")
    parser.add_argument("--batch",   action="store_true",
                        help="Process all images in folder")
    parser.add_argument("--dpi",     type=int, default=300,
                        help="Target DPI (default: 300)")
    parser.add_argument("--binarise",default="sauvola",
                        choices=["otsu", "adaptive", "sauvola"],
                        help="Binarisation method (default: sauvola)")
    parser.add_argument("--denoise", default="nlmeans",
                        choices=["nlmeans", "gaussian", "bilateral"],
                        help="Denoising method (default: nlmeans)")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip saving the pipeline report PNG")
    args = parser.parse_args()

    input_path  = Path(args.input)
    kwargs      = dict(target_dpi=args.dpi,
                       binarise_method=args.binarise,
                       denoise_method=args.denoise,
                       save_report=not args.no_report)

    if args.batch or input_path.is_dir():
        batch_process(input_path, **kwargs)
    elif input_path.is_file():
        process_image(input_path, **kwargs)
    else:
        print(f"[ERROR] Path not found: {input_path}")
        sys.exit(1)
