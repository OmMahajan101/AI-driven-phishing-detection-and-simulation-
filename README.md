# AI-Driven Phishing Detection & Campaign Simulation Framework

A college project that asks a simple question: **can an email filter be fast *and* accurate, without calling the internet for every message?**

Most phishing filters inspect an email by looking up the sender's domain online (DNS, WHOIS, SSL certificate, redirects). That works, but each lookup can take seconds, which is far too slow for a busy mail gateway. This project builds two filters side by side and compares them:

- **Model 1 (heavy)** checks everything: 47 numeric features, 5,000 words of text, and live DNS / WHOIS / SSL / HTTP lookups.
- **Model 2 (optimized)** uses only 12 numeric features and 100 words of text, all computed in memory. No network calls at all.

What we saw when we tested them on our own machine:

- **Accuracy:** both land around 98–99% on a random 80/20 split of our data. Model 1 was slightly ahead (by less than one percentage point).
- **Speed:** for an email with a link, Model 1 took a few seconds because of the internet lookups, while Model 2 took a few milliseconds. For an email without a link the gap is much smaller (roughly 17 ms vs 5 ms).
- **Size:** Model 2's file is about a fifth of the size of Model 1's.

These are rough numbers from a single laptop, not a proper benchmark. Timings change from run to run (and the lookup time depends on your internet and on whether the domain still exists), so treat them as "about this much", not exact values. The raw figures from our runs are in `models/baseline_metrics.json` and `models/optimized_v2_metrics.json`; the small differences between runs are normal, so don't be surprised if you get slightly different numbers when you retrain.

## How it works

```
GoPhish campaign ──► Local SMTP trap (127.0.0.1:1025) ──► FastAPI backend ──► Model 1 + Model 2
                                                                  │
                                                  SQLite database + SHAP explanation
                                                                  │
                                                       Web dashboard (port 8765)
```

1. **GoPhish** sends simulated phishing emails (for example a fake bank alert).
2. A **local SMTP trap** catches them on your own machine, so nothing is ever sent to the internet.
3. The **backend** runs the email through both models and records the verdict and the time each model took.
4. **SHAP** explains the optimized model's decision in plain terms (which features pushed the email towards "phishing" or "safe").
5. The **dashboard** shows the emails, the verdicts, and a speed comparison between the two models.

### How the 12 features were chosen

We started with 35 in-memory features and ranked them with two methods:

- **Mutual Information**: how much a feature tells us about the label.
- **SHAP**: how much a feature actually moves the trained model's prediction.

The two rankings were combined and the top 12 kept. All the slow network features were dropped. A small 100-word TF-IDF vocabulary was then added, which brought accuracy from about 85.5% (numbers only) up to 98.4%. The full ranking is in `models/feature_ranking.csv`.

## Project structure

```
backend/
  api/            FastAPI app (main.py) and SQLite storage (db.py)
  core/           Feature extraction, network lookups, training, inference
  services/       Safe local SMTP trap
frontend/         Single-page dashboard (index.html, served by the backend)
models/           Trained models, TF-IDF vectorizers and metrics
requirements.txt  Python dependencies
start_soc.bat     One-click launcher for Windows
```

Key files in `backend/core/`:

- `feature_extractor.py` – builds the numeric features and TF-IDF from the datasets
- `network_features.py` – real DNS / WHOIS / SSL / HTTP lookups with a per-domain cache
- `train_baseline.py` – trains and benchmarks Model 1
- `optimize_pruning.py` – ranks features (Mutual Information + SHAP) and picks the top 12
- `train_optimized_v2.py` – trains and benchmarks Model 2
- `inference.py` – runs both models on one email and produces the SHAP explanation

## Getting started

**Requirements:** Python 3.12 and Windows (the launcher is a `.bat` file; the Python code itself is not Windows-specific).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The trained models are already included in `models/`, so you can run the app straight away.

### Run everything

```bash
start_soc.bat
```

This starts the SMTP trap and the backend, then opens the dashboard at <http://127.0.0.1:8765>.
Interactive API docs are at <http://127.0.0.1:8765/docs>.

Or start the two parts yourself:

```bash
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8765
python backend/services/safe_smtp_trap.py
```

> Port 8765 is used because port 8000 is blocked on some Windows setups.

### Optional: connect GoPhish

1. Download [GoPhish](https://getgophish.com/) and unzip it anywhere.
2. Create a file named `local_config.bat` next to `start_soc.bat` containing:
   ```bat
   set "GOPHISH_DIR=C:\path\to\your\gophish-folder"
   ```
   This file is git-ignored, so your local paths stay private.
3. In GoPhish, set the sending profile to `127.0.0.1:1025` (no authentication).
4. Run `start_soc.bat` and launch a campaign from the dashboard.

The GoPhish admin panel runs at <http://127.0.0.1:3333> (plain `http`, not `https`). GoPhish prints its generated admin password only the first time it starts, so save it then.

## Datasets

The raw datasets are not stored in this repository (they are large, and the email corpora contain real people's addresses). To retrain from scratch, download them and place them in the project root:

| File | Columns | Source |
|---|---|---|
| `email_text.csv` | `label`, `text` | Public phishing/legitimate email dataset (Kaggle) |
| `Nazario_5.csv` | `sender`, `receiver`, `date`, `subject`, `body`, `label`, `urls` | Nazario phishing corpus + Enron legitimate emails |

Labels: `0` = safe, `1` = phishing. After merging and removing duplicates there are about 56,700 emails.

### Retrain the models

```bash
python backend/core/feature_extractor.py   # features + live network lookups (takes several minutes)
python backend/core/train_baseline.py      # Model 1
python backend/core/optimize_pruning.py    # feature ranking and top-12 selection
python backend/core/train_optimized_v2.py  # Model 2
```

## Limitations (please read)

We would rather be upfront about these:

- **Cross-dataset accuracy is much lower.** Both models score about 98–99% on a random split of the combined data, but when trained on one dataset and tested on the other, accuracy drops to roughly 56–64%. The models partly learn the *style* of each dataset, not just phishing. More varied training data is the main thing that would help.
- **Most training emails contain no link.** Only about 1,000 emails had a URL, so the URL and network features have limited influence on what the models learn.
- **The speed comparison depends on the network.** The ~5-second figure for Model 1 includes timeouts on dead domains. Against healthy domains it would be faster, though still far slower than Model 2.
- **This is a research prototype, not a production mail filter.** It runs locally, uses a small SQLite database, and has no authentication.

## Safety

This project is for education and authorized testing only. The SMTP trap listens on `127.0.0.1` only, so simulated phishing emails never leave your machine. Do not use GoPhish or this code against people who have not agreed to take part.

## Tech stack

Python, scikit-learn (Random Forest), SHAP, pandas, NumPy, SciPy, FastAPI, SQLite, aiosmtpd, dnspython, python-whois, GoPhish, and a React-based dashboard.

## Author

Om Mahajan – Computer Science & Engineering, Project-1.
