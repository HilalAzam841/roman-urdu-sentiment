# Jazbaat: sentiment analysis for Roman Urdu

Roman Urdu (Urdu written in Latin script, e.g. *"yaar ye phone bohat zabardast hai"*) is how tens of millions of Pakistanis write online, yet it has no standard spelling and little NLP tooling. This project compares a strong classical baseline against fine-tuned multilingual transformers on three-class sentiment (Negative / Neutral / Positive), tests whether spelling normalization helps, and ships a web app that shows the prediction, its confidence, and which words drove it.

## Results

Test set: 2,922 sentences, identical for every model. Transformers: 3 seeds each, mean ± std.

| Model | Seeds | Accuracy | Macro-F1 | F1 Neg | F1 Neu | F1 Pos | ECE ↓ |
|---|---|---|---|---|---|---|---|
| **TF-IDF (word 1–2 + char 2–5) + LR** | 1 | **66.77** | **66.37** | **63.1** | 69.2 | **66.8** | **0.070** |
| MuRIL base | 3 | 66.22 ± 1.34 | 65.59 ± 1.38 | 62.2 | **70.2** | 64.4 | 0.081 |
| XLM-R base | 3 | 64.11 ± 0.68 | 63.62 ± 0.63 | 59.6 | 67.1 | 64.2 | 0.120 |
| mBERT base (cased) | 3 | 63.72 ± 0.53 | 63.20 ± 0.65 | 58.6 | 66.8 | 64.2 | 0.136 |

**Significance vs. the baseline** (paired bootstrap 95% CI of the macro-F1 difference, 2,000 resamples, plus McNemar's test), per run:

| Model | Significantly worse | Not significantly different | Significantly better |
|---|---|---|---|
| mBERT | 3 / 3 (Δ −2.6 to −4.1) | 0 | 0 |
| XLM-R (incl. tuned learning rates) | 5 / 5 (Δ −2.1 to −3.6) | 0 | 0 |
| MuRIL | 1 / 3 (seed 43: Δ −2.45) | 2 / 3 (seed 42: +0.92, CI [−0.84, +2.67]; seed 44: −0.81, CI [−2.49, +0.93]) | 0 |

**Findings**

1. A tuned character n-gram baseline is the strongest model on average.
2. General multilingual transformers (mBERT, XLM-R) are significantly worse in every run, and tuning XLM-R's learning rate does not close the gap.
3. MuRIL, whose pretraining includes transliterated (Latin-script) Indic text, closes most of the gap and reaches baseline level in 2 of 3 seeds, but never beats it significantly and is less stable across seeds. This supports script mismatch as a key reason the general models underperform.
4. Calibration follows the same order: MuRIL (ECE 0.081) is nearly as well calibrated as the baseline (0.070), while XLM-R and mBERT are overconfident.

**Learning-rate check (XLM-R, seed 42, selected on validation macro-F1):**

| Learning rate | Epochs | Val F1 | Test F1 | ECE |
|---|---|---|---|---|
| 1e-5 | 8 | 64.14 | 63.93 | 0.123 |
| 2e-5 | 5 | 64.68 | 63.87 | 0.120 |
| 3e-5 | 8 | **65.72** | 64.17 | 0.216 |

3e-5 is best on validation but still significantly below the baseline on test (Δ −2.20, CI [−4.07, −0.31]), and the longer training makes the model markedly more overconfident (ECE 0.216).

Hardware: XLM-R/mBERT runs partly on a free Colab T4, MuRIL and remaining runs on an RTX 4060 (8 GB), same code and settings. GPU training is not bit-for-bit deterministic, so a repeated seed can differ by a few tenths of a point; this is why results are reported over seeds.

**Normalization ablation (baseline, test macro-F1):**

| Normalization | Word n-grams | Char n-grams | Word + char |
|---|---|---|---|
| none (lowercase only) | 62.94 | 65.66 | 65.99 |
| basic (URLs, numbers, elongation) | 63.16 | 65.64 | 65.45 |
| full (+ spelling-variant dictionary) | **63.87** | **66.00** | **66.37** |

Early finding: the spelling dictionary helps word features by about 0.9 points, but character n-grams already absorb most spelling variation. These differences are small, so confirm them with `src/compare.py`'s significance tests before claiming them.

## Quick start

**Windows, web app only (no GPU needed):**

```
py -m venv .venv
.venv\Scripts\activate
pip install fastapi uvicorn scikit-learn pandas joblib scipy tabulate
uvicorn app.server:app --reload
```

Then open http://127.0.0.1:8000. Or just double-click `dist/jazbaat.html`, which needs nothing installed.

**Full pipeline:**

```bash
pip install -r requirements.txt     # torch/transformers only needed for fine-tuning
python src/data.py                  # clean data + fixed splits (already included)
python src/baseline.py              # train baseline, write results/ and models/
python src/baseline.py --ablation   # normalization × feature ablation
python src/export_web.py --check    # export baseline for the browser
uvicorn app.server:app --reload     # open http://127.0.0.1:8000
```

Transformers need a GPU: open `notebooks/colab_finetune.ipynb` in Google Colab (free T4) and follow its cells. Runs are saved to Google Drive and skipped if already finished, so you can resume across sessions. Copy the downloaded `results/` and `models/transformer/` back into this folder and the web app will offer a model switch automatically.

## Training on your own GPU (Windows, NVIDIA)

Tested setup target: an 8 GB card such as the RTX 4060. Each run takes roughly 15–25 minutes.

1. Update your NVIDIA driver (GeForce Experience or nvidia.com).
2. Create the environment in the project folder:

```
py -m venv .venv
.venv\Scripts\activate
```

3. Install PyTorch **with CUDA**. Go to https://pytorch.org/get-started/locally, choose Stable / Windows / Pip / Python / the newest CUDA version, and run the command it shows. A plain `pip install torch` gives the CPU-only build on Windows.
4. Install the rest: `pip install -r requirements.txt`
5. Check the GPU is visible: `python -c "import torch; print(torch.cuda.get_device_name(0))"`
6. Copy your finished Colab results (Google Drive → `ru_results`) into `results\` so they are skipped.
7. Run: `python src/run_experiments.py` (add `--dry_run` first to see what will run).
8. When done: `python src/compare.py`

If you see `CUDA out of memory`, close other GPU-heavy apps and re-run with `--batch 16`. Smaller batches change results slightly, so if you use 16, mention it in the paper (or rerun all transformers with 16 for consistency).

To use a transformer in the web app: `python src/finetune.py --model xlm-roberta-base --seed 42 --save`

## Project layout

```
data/raw/roman_urdu_uci.csv   UCI Roman Urdu Data Set (20,229 rows, CC BY 4.0)
data/splits/                  cleaned train/val/test (70/15/15, stratified, seed 42) + stats.json
src/preprocess.py             Roman Urdu normalizer (3 levels; spelling-variant dictionary)
src/data.py                   cleaning + splitting
src/baseline.py               TF-IDF + logistic regression, C tuned on val, ablation
src/finetune.py               Hugging Face fine-tuning, class-weighted loss, early stopping
src/run_experiments.py        runs every experiment on a local GPU, resumable
src/metrics.py                shared evaluation (every model writes the same files)
src/compare.py                mean ± std over seeds, paired bootstrap CIs, McNemar, ECE, error dump
src/export_web.py             exports the baseline to JSON (verified identical to sklearn)
app/server.py                 FastAPI: /api/predict with word-level explanations
app/static/index.html         web page; baseline runs in the browser, transformer via the server
app/build_standalone.py       single-file HTML version for static hosting (e.g. GitHub Pages)
notebooks/colab_finetune.ipynb  GPU experiments
paper/outline.md              workshop paper plan
```

## Data cleaning decisions

From 20,229 raw rows: fixed the "Neative" label typo, removed 140 empty or unlabelled rows, dropped 106 rows whose identical text appeared with conflicting labels, and removed 504 exact duplicates, leaving 19,479 (Neutral 8,434 / Positive 5,811 / Negative 5,234). Duplicates are removed *before* splitting so no test sentence also appears in training. Check for this leak before comparing your numbers with published ones.

## How the explanations work

For each word, the app removes it, re-runs the model, and reports how much the probability of the predicted class changes. This "leave-one-out" method is model-agnostic, so the baseline and transformer are explained the same way.

## Limitations

The UCI labels are noisy (identical sentences with conflicting labels are one visible symptom), which caps achievable accuracy for every model. The data comes mostly from one source and period, so performance on other domains such as product reviews or political tweets is untested. The model does not handle sarcasm reliably, and mixed reviews often get low-confidence predictions, which the UI shows rather than hides.

## Dataset

UCI Machine Learning Repository, "Roman Urdu Data Set" (donated by Zareen Sharf). Cite it as listed on its UCI page.
