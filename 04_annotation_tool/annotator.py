#!/usr/bin/env python3
"""
==============================================================
MODULE 4: Annotation Protocol & Labelling Tool
PhD Chapter 1 - Handwriting-Based Personality Identification
==============================================================

PURPOSE:
  GUI tool for expert annotators to label handwriting images
  with graphological features (slant, pressure, size, spacing,
  letter form, baseline, margins, rhythm, connection style).
  Annotations are saved to JSON + CSV for ML training.

HOW TO RUN:
  python 04_annotation_tool/annotator.py

  # Or specify an image folder:
  python 04_annotation_tool/annotator.py --images data/processed/

OUTPUTS:
  data/annotations/annotations.json     — all annotations
  data/annotations/annotations.csv      — tabular format (ML-ready)
  data/annotations/annotation_log.txt   — audit trail
"""

import os
import sys
import json
import csv
import argparse
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
from datetime import datetime

try:
    from PIL import Image, ImageTk
    import numpy as np
except ImportError:
    print("[ERROR] pip install Pillow numpy")
    sys.exit(1)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent.parent
ANNOT_DIR    = BASE_DIR / "data" / "annotations"
ANNOT_DIR.mkdir(parents=True, exist_ok=True)
ANNOT_JSON   = ANNOT_DIR / "annotations.json"
ANNOT_CSV    = ANNOT_DIR / "annotations.csv"
ANNOT_LOG    = ANNOT_DIR / "annotation_log.txt"


# ══════════════════════════════════════════════════════════════════════════════
# ANNOTATION SCHEMA
# ══════════════════════════════════════════════════════════════════════════════

ANNOTATION_SCHEMA = {
    # ─ Macro-level Features ──────────────────────────────────────────────────
    "slant": {
        "label": "Letter Slant",
        "type":  "radio",
        "options": ["Far Left (<-30°)", "Left (-15 to -30°)",
                    "Vertical (±15°)", "Right (15–30°)", "Far Right (>30°)"],
        "help": "Dominant angle of upstrokes relative to baseline",
    },
    "baseline": {
        "label": "Baseline",
        "type":  "radio",
        "options": ["Straight", "Rising", "Descending",
                    "Wavy", "Convex", "Concave"],
        "help": "Path of the writing baseline across the page",
    },
    "letter_size": {
        "label": "Letter Size",
        "type":  "radio",
        "options": ["Very Small (<2mm)", "Small (2–3mm)",
                    "Medium (3–5mm)", "Large (5–8mm)", "Very Large (>8mm)"],
        "help": "Height of middle-zone letters (a, e, m, n, o, r, s, u, v, w, x)",
    },
    "word_spacing": {
        "label": "Word Spacing",
        "type":  "radio",
        "options": ["Cramped", "Narrow", "Average", "Wide", "Very Wide"],
        "help": "Space between consecutive words relative to letter width",
    },
    "line_spacing": {
        "label": "Line Spacing",
        "type":  "radio",
        "options": ["Tangled", "Narrow", "Average", "Wide", "Very Wide"],
        "help": "Vertical space between writing lines",
    },
    "pressure": {
        "label": "Pen Pressure",
        "type":  "radio",
        "options": ["Very Light", "Light", "Medium", "Heavy", "Very Heavy"],
        "help": "Perceived ink density / stroke thickness",
    },
    "connection_style": {
        "label": "Connection Style",
        "type":  "radio",
        "options": ["Disconnected (Printed)", "Partially Connected",
                    "Fully Connected (Cursive)", "Mixed"],
        "help": "Degree of letter connection within words",
    },
    "margins_left": {
        "label": "Left Margin",
        "type":  "radio",
        "options": ["None", "Narrow", "Medium", "Wide", "Widening", "Narrowing"],
        "help": "Width and consistency of the left margin",
    },
    "margins_top": {
        "label": "Top Margin",
        "type":  "radio",
        "options": ["None", "Narrow", "Medium", "Wide"],
        "help": "Space at the top of the page before writing begins",
    },
    # ─ Letter-level Features ─────────────────────────────────────────────────
    "upper_zone": {
        "label": "Upper Zone (b, d, f, h, k, l, t)",
        "type":  "radio",
        "options": ["Very Short", "Short", "Normal", "Tall", "Very Tall"],
        "help": "Relative height of ascending strokes",
    },
    "lower_zone": {
        "label": "Lower Zone (g, j, p, q, y)",
        "type":  "radio",
        "options": ["Very Short", "Short", "Normal", "Long", "Very Long"],
        "help": "Relative depth of descending strokes",
    },
    "regularity": {
        "label": "Overall Regularity",
        "type":  "radio",
        "options": ["Very Irregular", "Irregular", "Moderate",
                    "Regular", "Very Regular"],
        "help": "Consistency of letter size, slant, and spacing",
    },
    "legibility": {
        "label": "Legibility",
        "type":  "radio",
        "options": ["Illegible", "Difficult", "Moderate",
                    "Easy", "Very Easy"],
        "help": "Overall readability of the handwriting",
    },
    # ─ Qualitative ───────────────────────────────────────────────────────────
    "overall_impression": {
        "label": "Overall Impression",
        "type":  "radio",
        "options": ["Very Childlike", "Childlike", "Average",
                    "Mature", "Very Mature"],
        "help": "Holistic maturity/sophistication of the handwriting",
    },
    "annotator_notes": {
        "label": "Annotator Notes",
        "type":  "text",
        "help":  "Any additional observations (optional)",
    },
    "annotation_confidence": {
        "label": "Annotation Confidence",
        "type":  "slider",
        "min":   1, "max": 5,
        "help":  "Your confidence in this annotation (1=Low, 5=High)",
    },
}

CSV_COLUMNS = (
    ["image_id", "image_path", "annotator_id", "annotation_timestamp"]
    + list(ANNOTATION_SCHEMA.keys())
)


# ══════════════════════════════════════════════════════════════════════════════
# DATA I/O
# ══════════════════════════════════════════════════════════════════════════════

def load_annotations() -> dict:
    if ANNOT_JSON.exists():
        return json.loads(ANNOT_JSON.read_text())
    return {}


def save_annotation(image_id: str, image_path: str,
                    annotator_id: str, data: dict):
    """Save a single annotation to JSON and CSV."""
    record = {
        "image_id":              image_id,
        "image_path":            image_path,
        "annotator_id":          annotator_id,
        "annotation_timestamp":  datetime.now().isoformat(),
        **data,
    }
    # JSON
    all_annot = load_annotations()
    all_annot[image_id] = record
    ANNOT_JSON.write_text(json.dumps(all_annot, indent=2))
    # CSV
    file_exists = ANNOT_CSV.exists()
    with open(ANNOT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)
    # Log
    with open(ANNOT_LOG, "a") as f:
        f.write(f"{datetime.now().isoformat()} | {annotator_id} | {image_id}\n")


def export_ml_ready_csv():
    """Export a flattened, one-hot-encoded CSV suitable for ML."""
    all_annot = load_annotations()
    if not all_annot:
        return
    rows = []
    for image_id, rec in all_annot.items():
        row = {"image_id": image_id,
               "annotator_id": rec.get("annotator_id",""),
               "annotation_confidence": rec.get("annotation_confidence", "")}
        for key, schema in ANNOTATION_SCHEMA.items():
            if schema["type"] == "radio":
                val = rec.get(key, "")
                row[key] = val
                # One-hot encode
                for opt in schema["options"]:
                    safe_opt = opt.replace(" ","_").replace("(","").replace(")","")
                    row[f"{key}__{safe_opt}"] = int(val == opt)
            else:
                row[key] = rec.get(key, "")
        rows.append(row)
    import pandas as pd
    out_path = ANNOT_DIR / "annotations_ml_ready.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# GUI APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

class AnnotatorApp(tk.Tk):
    CANVAS_W = 600
    CANVAS_H = 500

    def __init__(self, images_dir: Path):
        super().__init__()
        self.title("Handwriting Annotation Tool — PhD Chapter 1")
        self.configure(bg="#f0f2f5")
        self.resizable(True, True)

        self.images_dir   = images_dir
        self.image_list   = self._collect_images()
        self.current_idx  = 0
        self.annotations  = load_annotations()
        self.widgets      = {}   # schema_key → tk Variable
        self.annotator_id = tk.StringVar(value="Annotator_1")

        self._build_ui()
        if self.image_list:
            self._load_image(0)
        else:
            messagebox.showwarning("No Images",
                f"No images found in:\n{images_dir}\n\n"
                "Place your handwriting images there and restart.")

    # ─── Image Collection ──────────────────────────────────────────────────

    def _collect_images(self) -> list[Path]:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        files = []
        if self.images_dir.is_dir():
            for f in sorted(self.images_dir.rglob("*")):
                if f.suffix.lower() in exts and "pipeline_report" not in f.name:
                    files.append(f)
        return files

    # ─── UI Construction ────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header bar ────────────────────────────────────────────────────
        header = tk.Frame(self, bg="#1a3a5c", pady=8)
        header.pack(fill="x")
        tk.Label(header, text="✍  Handwriting Annotation Tool",
                 bg="#1a3a5c", fg="white",
                 font=("Helvetica", 14, "bold")).pack(side="left", padx=15)
        tk.Label(header, text="Annotator ID:", bg="#1a3a5c",
                 fg="#aacce8", font=("Helvetica", 10)).pack(side="right",
                                                              padx=(0,5))
        tk.Entry(header, textvariable=self.annotator_id, width=18,
                 font=("Helvetica", 10)).pack(side="right", padx=(0,10))

        # ── Main layout: left = image, right = form ────────────────────────
        main = tk.Frame(self, bg="#f0f2f5")
        main.pack(fill="both", expand=True, padx=10, pady=8)

        # Left panel — image viewer
        left = tk.Frame(main, bg="#f0f2f5")
        left.pack(side="left", fill="y")
        self._build_image_panel(left)

        # Right panel — annotation form
        right_outer = tk.Frame(main, bg="#f0f2f5")
        right_outer.pack(side="left", fill="both", expand=True, padx=(10,0))
        self._build_form_panel(right_outer)

        # ── Footer — navigation ────────────────────────────────────────────
        footer = tk.Frame(self, bg="#e8ecf0", pady=8)
        footer.pack(fill="x")
        tk.Button(footer, text="◀  Previous", command=self._prev,
                  bg="#2c3e50", fg="white", font=("Helvetica", 10, "bold"),
                  relief="flat", padx=12).pack(side="left", padx=10)
        self.progress_label = tk.Label(footer, text="", bg="#e8ecf0",
                                        font=("Helvetica", 10))
        self.progress_label.pack(side="left", expand=True)
        tk.Button(footer, text="Export ML CSV", command=self._export,
                  bg="#27ae60", fg="white", font=("Helvetica", 10, "bold"),
                  relief="flat", padx=12).pack(side="right", padx=5)
        tk.Button(footer, text="Save & Next  ▶", command=self._save_and_next,
                  bg="#1a3a5c", fg="white", font=("Helvetica", 11, "bold"),
                  relief="flat", padx=16).pack(side="right", padx=10)

    def _build_image_panel(self, parent):
        frame = tk.LabelFrame(parent, text=" Sample Image ",
                              bg="#f0f2f5", font=("Helvetica",10,"bold"),
                              padx=5, pady=5)
        frame.pack(fill="y", pady=(0,5))
        self.canvas = tk.Canvas(frame, width=self.CANVAS_W,
                                height=self.CANVAS_H,
                                bg="#2c3e50", cursor="crosshair")
        self.canvas.pack()
        # Image info below canvas
        self.img_info = tk.Label(parent, text="", bg="#f0f2f5",
                                  font=("Helvetica", 9), fg="#555",
                                  wraplength=self.CANVAS_W)
        self.img_info.pack()
        # Zoom controls
        zoom_f = tk.Frame(parent, bg="#f0f2f5")
        zoom_f.pack(pady=4)
        self.zoom = 1.0
        tk.Button(zoom_f, text="Zoom +", command=self._zoom_in,
                  bg="#2c3e50", fg="white", relief="flat",
                  font=("Helvetica",9)).pack(side="left", padx=3)
        tk.Button(zoom_f, text="Zoom −", command=self._zoom_out,
                  bg="#2c3e50", fg="white", relief="flat",
                  font=("Helvetica",9)).pack(side="left", padx=3)
        tk.Button(zoom_f, text="Reset", command=self._zoom_reset,
                  bg="#777", fg="white", relief="flat",
                  font=("Helvetica",9)).pack(side="left", padx=3)

    def _build_form_panel(self, parent):
        frame = tk.LabelFrame(parent, text=" Graphological Annotation ",
                              bg="#f0f2f5", font=("Helvetica",10,"bold"),
                              padx=8, pady=5)
        frame.pack(fill="both", expand=True)

        # Scrollable canvas
        scroll_canvas = tk.Canvas(frame, bg="#f0f2f5",
                                   highlightthickness=0)
        scrollbar = ttk.Scrollbar(frame, orient="vertical",
                                   command=scroll_canvas.yview)
        self.form_frame = tk.Frame(scroll_canvas, bg="#f0f2f5")

        self.form_frame.bind("<Configure>", lambda e:
            scroll_canvas.configure(
                scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.create_window((0,0), window=self.form_frame,
                                     anchor="nw")
        scroll_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        scroll_canvas.pack(side="left", fill="both", expand=True)

        # Bind mousewheel
        scroll_canvas.bind_all("<MouseWheel>", lambda e:
            scroll_canvas.yview_scroll(-1*(e.delta//120), "units"))

        self._populate_form()

    def _populate_form(self):
        ROW_BG = ["#ffffff", "#f4f6f9"]
        for i, (key, schema) in enumerate(ANNOTATION_SCHEMA.items()):
            bg = ROW_BG[i % 2]
            block = tk.Frame(self.form_frame, bg=bg, pady=6, padx=8,
                              relief="flat", bd=0)
            block.pack(fill="x", pady=2, padx=2)

            # Label + help
            tk.Label(block, text=schema["label"],
                     font=("Helvetica", 10, "bold"),
                     bg=bg, fg="#1a3a5c").pack(anchor="w")
            tk.Label(block, text=schema.get("help",""),
                     font=("Helvetica", 8), bg=bg,
                     fg="#777", wraplength=520).pack(anchor="w")

            if schema["type"] == "radio":
                var = tk.StringVar(value="")
                self.widgets[key] = var
                opts_frame = tk.Frame(block, bg=bg)
                opts_frame.pack(anchor="w", pady=2)
                for opt in schema["options"]:
                    tk.Radiobutton(opts_frame, text=opt, variable=var,
                                   value=opt, bg=bg,
                                   font=("Helvetica", 9),
                                   activebackground=bg).pack(
                                       side="left", padx=4)

            elif schema["type"] == "text":
                var = tk.StringVar()
                self.widgets[key] = var
                tk.Entry(block, textvariable=var, width=55,
                         font=("Helvetica", 9)).pack(anchor="w", pady=2)

            elif schema["type"] == "slider":
                var = tk.IntVar(value=3)
                self.widgets[key] = var
                sl_frame = tk.Frame(block, bg=bg)
                sl_frame.pack(anchor="w")
                tk.Scale(sl_frame, from_=schema["min"], to=schema["max"],
                         orient="horizontal", variable=var,
                         length=200, bg=bg,
                         font=("Helvetica",9)).pack(side="left")
                tk.Label(sl_frame,
                         text=f"({schema['min']}=Low, {schema['max']}=High)",
                         font=("Helvetica",8), bg=bg, fg="#777").pack(
                             side="left", padx=5)

            # Annotated indicator
            block.annotated_var = var   # keep reference

        tk.Frame(self.form_frame, height=20, bg="#f0f2f5").pack()

    # ─── Image Loading ──────────────────────────────────────────────────────

    def _load_image(self, idx: int):
        if not self.image_list:
            return
        self.current_idx = idx % len(self.image_list)
        path = self.image_list[self.current_idx]
        img_id = path.stem

        # Load & fit to canvas
        try:
            pil_img = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Image Error", str(e))
            return
        self._pil_original = pil_img
        self.zoom = 1.0
        self._render_image()

        # Update info
        w, h = pil_img.size
        self.img_info.config(text=f"{path.name}  |  {w}×{h}px  |  "
                                   f"{path.stat().st_size // 1024} KB")
        self.progress_label.config(
            text=f"Image {self.current_idx+1} / {len(self.image_list)}   "
                 f"|   Annotated: {len(self.annotations)}")

        # Pre-fill with existing annotation if available
        self._clear_form()
        if img_id in self.annotations:
            existing = self.annotations[img_id]
            for key, var in self.widgets.items():
                val = existing.get(key)
                if val is not None:
                    try:
                        if isinstance(var, tk.IntVar):
                            var.set(int(val))
                        else:
                            var.set(str(val))
                    except Exception:
                        pass

    def _render_image(self):
        pil_img = self._pil_original
        w, h    = pil_img.size
        new_w   = int(w * self.zoom)
        new_h   = int(h * self.zoom)
        # Fit within canvas bounds
        scale   = min(self.CANVAS_W / new_w, self.CANVAS_H / new_h, 1.0)
        disp_w  = max(1, int(new_w * scale))
        disp_h  = max(1, int(new_h * scale))
        resized = pil_img.resize((disp_w, disp_h), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(self.CANVAS_W//2, self.CANVAS_H//2,
                                  anchor="center", image=self._tk_img)

    def _zoom_in(self):
        self.zoom = min(self.zoom * 1.3, 5.0)
        self._render_image()

    def _zoom_out(self):
        self.zoom = max(self.zoom / 1.3, 0.1)
        self._render_image()

    def _zoom_reset(self):
        self.zoom = 1.0
        self._render_image()

    # ─── Form Helpers ───────────────────────────────────────────────────────

    def _clear_form(self):
        for key, var in self.widgets.items():
            schema = ANNOTATION_SCHEMA[key]
            if schema["type"] == "radio":
                var.set("")
            elif schema["type"] == "text":
                var.set("")
            elif schema["type"] == "slider":
                var.set(3)

    def _collect_form(self) -> dict:
        data = {}
        for key, var in self.widgets.items():
            data[key] = var.get()
        return data

    def _validate_form(self) -> bool:
        """Ensure all required radio fields are filled."""
        missing = []
        for key, schema in ANNOTATION_SCHEMA.items():
            if schema["type"] == "radio" and key != "annotator_notes":
                val = self.widgets[key].get()
                if not val:
                    missing.append(schema["label"])
        if missing:
            messagebox.showwarning(
                "Incomplete Annotation",
                "Please select a value for:\n\n" +
                "\n".join(f"  • {m}" for m in missing))
            return False
        return True

    # ─── Actions ────────────────────────────────────────────────────────────

    def _save_and_next(self):
        if not self.image_list:
            return
        if not self._validate_form():
            return
        path   = self.image_list[self.current_idx]
        img_id = path.stem
        data   = self._collect_form()
        save_annotation(img_id, str(path),
                        self.annotator_id.get(), data)
        self.annotations = load_annotations()
        messagebox.showinfo("Saved",
                            f"Annotation saved for: {path.name}\n"
                            f"Total annotated: {len(self.annotations)}")
        self._next()

    def _prev(self):
        if self.image_list:
            self._load_image(self.current_idx - 1)

    def _next(self):
        if self.image_list:
            next_idx = self.current_idx + 1
            if next_idx >= len(self.image_list):
                messagebox.showinfo("Complete",
                                    "All images have been annotated!\n"
                                    "Use 'Export ML CSV' to save the dataset.")
            else:
                self._load_image(next_idx)

    def _export(self):
        out = export_ml_ready_csv()
        if out:
            messagebox.showinfo("Exported",
                                f"ML-ready CSV exported to:\n{out}")
        else:
            messagebox.showwarning("No Data",
                                   "No annotations to export yet.")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Handwriting Annotation Tool")
    parser.add_argument(
        "--images",
        default=str(BASE_DIR / "data" / "processed"),
        help="Folder containing handwriting images")
    args = parser.parse_args()

    images_path = Path(args.images)
    print(f"\n  Starting Annotation Tool")
    print(f"  Images folder : {images_path}")
    print(f"  Annotations   : {ANNOT_DIR}\n")

    app = AnnotatorApp(images_path)
    app.mainloop()
