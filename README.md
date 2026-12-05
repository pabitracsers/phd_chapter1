# Handwriting-Based Personality Trait Identification — Chapter 1 Toolkit

Code for data collection and dataset construction: *Framework and Challenges of Handwritten
Document-Based Personality Trait Identification Using Deep Learning*.

```
 Participants ──► Survey page on GitHub Pages ──POST──► Apps Script API ──► Google Sheet
 (BFI-44 + MBTI)      (docs/index.html)                (gas_survey/Code.gs)       │
                                                                                  ▼  download CSV
 Handwriting photos ──► data/raw_images/                                  ┌──────────────┐
                              │                                           │ Local Python │ (VS Code)
                              ▼                                           └──────────────┘
          01 survey_app.py  → score BFI/MBTI, Cronbach's α
          02 preprocess.py  → denoise, binarise, deskew, segment
          03 scoring.py     → statistics + figures
          04 annotator.py   → graphological annotation GUI
```

## ⚠️ Read first: privacy when using GitHub

This repo is meant to hold **code only**. Participant responses, handwriting images and
annotations are personal research data and must **not** be pushed to a public repository
(check your ethics approval). The included `.gitignore` already excludes:
`data/raw_images/`, `data/processed/`, `data/surveys/`, `data/annotations/`, `config.json`.
Your Google Sheet ID lives in `config.json` (ignored) and the admin password lives in
Apps Script *Script Properties*, so neither appears in the code.
Tip: the Sheet is readable by anyone who has its link, so treat the Sheet ID as private.

## Repository layout

```
.
├── 01_survey_system/survey_app.py        download + score survey data
├── 02_preprocessing/preprocess.py        image preprocessing pipeline
├── 03_psychological_scoring/scoring.py   statistics + figures
├── 04_annotation_tool/annotator.py       Tkinter annotation GUI
├── docs/index.html                       survey page (served by GitHub Pages)
├── gas_survey/                           Google Apps Script API
│   ├── Code.gs   GAS_DEPLOY_GUIDE.md
├── data/                                 (contents git-ignored)
├── config.example.json                   copy to config.json
├── run.py   requirements.txt   LICENSE   .gitignore
└── .github/workflows/ci.yml              syntax check on every push
```

---

## Part A — Put the project on GitHub

1. Create an empty repository on https://github.com/new (do **not** add a README/license there).
2. Open the project folder in VS Code, open the terminal and run:

```bash
git init
git add .
git status            # confirm NO csv / jpg / config.json files are listed
git commit -m "Initial commit: Chapter 1 toolkit"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

3. Edit `LICENSE` and replace `<Your Name>`.
4. Later changes: `git add . && git commit -m "message" && git push`.
5. Cloning on another machine: `git clone <url>`, then follow Part C.

> If you want the repo private, choose **Private** when creating it. Even so, keep data out of it.

## Part B — Deploy the survey (GitHub Pages + Google Sheet)

Follow `gas_survey/GAS_DEPLOY_GUIDE.md`. In short:

1. Create the Sheet, paste `gas_survey/Code.gs` into Extensions → Apps Script, set the
   `ADMIN_PASSWORD` Script Property, and deploy as a Web app (*Execute as Me, access Anyone*).
2. Paste the Web app URL into `API_URL` in `docs/index.html` and push to GitHub.
3. Repo → Settings → Pages → Deploy from branch → `main` → `/docs`.
4. Share `https://<username>.github.io/<repo>/` with participants. Answers land in your Sheet.

Notes: GitHub Pages (free) needs a public repo; the Web app URL is public by design.
The API validates every submission (44 BFI answers 1–5, 16 MBTI answers, age, field lengths)
and uses a lock so simultaneous submissions don't collide.

## Part C — Run the Python pipeline locally (VS Code)

### C0. One-time setup
```bash
python --version                    # needs 3.10+
python -m venv phd_env
phd_env\Scripts\activate            # Windows
source phd_env/bin/activate         # Mac / Linux
pip install -r requirements.txt
python run.py --check               # all items should show ✅
```
Linux only, for the annotation GUI: `sudo apt install python3-tk`.

### C1. Connect to your Google Sheet
```bash
cp config.example.json config.json      # Windows: copy config.example.json config.json
```
Open `config.json` and paste your Sheet ID (from `GAS_DEPLOY_GUIDE.md`, step 8).
Alternative: `export GOOGLE_SHEET_ID=<id>`.

### C2. Step 1 — download and score survey data
```bash
python 01_survey_system/survey_app.py
python 01_survey_system/survey_app.py --download-only   # optional
python 01_survey_system/survey_app.py --score-only      # re-score existing CSV
```
Outputs in `data/surveys/`: `raw_responses.csv`, `scored_dataset.csv`
(BFI means, % scores, High/Low and 3-class labels, MBTI type), `reliability.txt` (Cronbach's α).

### C3. Step 2 — preprocess handwriting images
Rename each participant's photo to their Participant ID (e.g. `P3K9FX.jpg`) and place it in `data/raw_images/`.
```bash
python 02_preprocessing/preprocess.py --input data/raw_images/ --batch
python 02_preprocessing/preprocess.py --input data/raw_images/P3K9FX.jpg     # single image
# options: --binarise sauvola|otsu|adaptive   --denoise nlmeans|gaussian|bilateral   --dpi 300
```
Outputs per participant in `data/processed/<ID>/`: grayscale, denoised, binarised and
deskewed images, `05_lines/`, `06_words/`, `metadata.json`, `pipeline_report.png`;
plus `data/processed/preprocessing_summary.csv` in batch mode.

### C4. Step 3 — statistics and figures
```bash
python 03_psychological_scoring/scoring.py
```
Creates `stats_report.txt` and five figures in `data/surveys/figures/`.
With no real data yet it generates 50 synthetic participants so you can test everything.

### C5. Step 4 — annotate images
```bash
python 04_annotation_tool/annotator.py --images data/processed/
```
Set your Annotator ID, fill the graphological fields, click **Save & Next**, then
**Export ML CSV**. Outputs in `data/annotations/`: `annotations.json/.csv`,
`annotations_ml_ready.csv`, `annotation_log.txt`.
For inter-rater agreement, have a second annotator use a different Annotator ID.

### Shortcut runner
```bash
python run.py --check | --survey | --preprocess | --score | --annotate
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `No Sheet ID configured` | Create `config.json` from `config.example.json` (step C1) |
| Download error / HTTP 400 or 403 | Share the Sheet as *Anyone with the link: Viewer*; check the tab names `Responses` / `Scores` |
| Survey submit fails / "API_URL is not configured" | Paste your `/exec` URL in `docs/index.html`; deploy as *Execute as Me, access Anyone*; redeploy a **new version** after editing `Code.gs` |
| Admin page says "Incorrect password" | Add the `ADMIN_PASSWORD` Script Property (guide, step 5) |
| `ModuleNotFoundError` | Activate `phd_env`, then `pip install -r requirements.txt` |
| Annotation window won't open | Needs a desktop display; on Linux install `python3-tk` |
| Accidentally committed data | Remove it from history (e.g. `git filter-repo`) and rotate/rebuild the Sheet link; deleting the file in a new commit is not enough |

## Dataset targets
≥100 participants (ideally 200+) · ≥2 independent annotators · Cohen's κ ≥ 0.70 · Cronbach's α ≥ 0.70 per BFI trait.

## License
MIT — see `LICENSE`.
