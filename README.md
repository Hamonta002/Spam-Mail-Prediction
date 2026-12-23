# SmartMail AI — Intelligent Spam and Phishing Detection

An upgraded, reliable NLP application that detects **spam, phishing emails, and dangerous links**, provides **calibrated probabilities**, explains **suspicious indicators & model feature contributions**, and safely abstains with **"Uncertain — Manual Review"** on gibberish, ultra-short messages, non-English scripts, and borderline inputs.

Originally built as a tutorial SMS spam notebook (`98.92%` naive accuracy), **SmartMail AI v2.0** audits the original weaknesses, trains and evaluates on **7 real email corpora (40,000+ emails)**, calibrates LinearSVC outputs via Platt/sigmoid scaling, compares classical NLP baselines against a fine-tuned **Hugging Face Transformer (`MiniLM-L6-H384`)**, exposes a **FastAPI REST API**, and delivers a polished multipage **Streamlit** interface.

---

## Live Demo

- **Streamlit App:** [Spam Mail Detector](https://spam-mail-prediction-o4z2fdkpev5nh6fel3ky7t.streamlit.app/) *(redeploy `app.py` to launch the upgraded SmartMail AI v2.0 interface)*
- **Prediction API:** `uvicorn api.main:app --reload --port 8000` (interactive OpenAPI docs at `/docs`)

---

## What Changed Across All 8 Stages

| Stage | Implementation | Artifact / Module |
| --- | --- | --- |
| 1 | Audited legacy `advanced_spam_classifier.joblib` and `mail_data.csv` weaknesses (leakage, SMS-vs-email gap, intercept bug, version mismatch) | [`scripts/audit_legacy.py`](scripts/audit_legacy.py), [`artifacts/audit.json`](artifacts/audit.json) |
| 2 | Cleaned, validated, and normalized email text (HTML stripping, zero-width char removal, Cyrillic/Greek homoglyph normalization, de-leeting, dot/spaced word decoding, sentinel tokens) | [`src/smartmail/preprocessing.py`](src/smartmail/preprocessing.py) |
| 3 | Trained deduplicated TF-IDF + Logistic Regression benchmarks on both SMS and real email data | [`scripts/train_and_eval.py`](scripts/train_and_eval.py) |
| 4 | Compared Logistic Regression, MultinomialNB, ComplementNB, LinearSVC, Multi-Signal (word + char + URL/obfuscation meta-features), and fine-tuned Hugging Face Transformer (`nreimers/MiniLM-L6-H384-uncased`) | [`scripts/train_and_eval.py`](scripts/train_and_eval.py), [`scripts/benchmark_transformer.py`](scripts/benchmark_transformer.py) |
| 5 | Built statistical gibberish & OOD detector (smoothed English character bigram LM, repeated-char check on raw text, keyboard-mash ratio, non-Latin script detection, short-message & zero-feature guard) | [`src/smartmail/ood.py`](src/smartmail/ood.py) |
| 6 | Calibrated `LinearSVC` with held-out validation Platt/sigmoid vs isotonic scaling (measured Brier, Log-loss, ECE, reliability diagram, selective abstention curve) | [`scripts/train_and_eval.py`](scripts/train_and_eval.py), [`artifacts/smartmail_model.joblib`](artifacts/smartmail_model.joblib) |
| 7 | Built safe static phishing URL analyzer (IP hosts, brand spoofing/typosquatting, suspicious TLDs, shorteners, Punycode, `@` trick, open redirects, executable extensions, HTML `<a href>` mismatch, defanged display) + FastAPI service | [`src/smartmail/url_analyzer.py`](src/smartmail/url_analyzer.py), [`src/smartmail/explain.py`](src/smartmail/explain.py), [`api/main.py`](api/main.py) |
| 8 | Built multipage Streamlit 1.63 UI (`Analyze email`, `Batch scanner`, `Model lab & benchmarks`) with custom light/dark theme | [`app.py`](app.py), [`app_pages/`](app_pages/), [`.streamlit/config.toml`](.streamlit/config.toml) |

---

## Stage 1 — Legacy Model Audit Findings

Auditing the original repository (`mail_data.csv` + `advanced_spam_classifier.joblib`) revealed why `98.92%` SMS accuracy does **not** translate to a reliable email phishing detector:

- **SMS ≠ real email:** `mail_data.csv` is the SMS Spam Collection (`5,572` rows; median length **61 chars**; only **1.94%** contain URLs) vs real emails (median length **763 chars**).
- **Train/test duplicate leakage:** `416` normalized duplicates existed; the original naive 80/20 split leaked **135 of 1,115 test rows (12.1%)** from training.
- **Severe domain shift:** When evaluated directly on `20,304` real emails (`seven-phishing-email-datasets/test.parquet`), the legacy model collapsed from `98.92%` accuracy down to **`56.98%` accuracy (`F1 = 0.4916`, `PR-AUC = 0.5362`, `FPR = 32.42%`)**.
- **Zero-feature intercept bias:** The legacy `LinearSVC` intercept (`+0.877`) caused gibberish, whitespace, symbols, and leetspeak spam (`Fr3e m0n3y...`) to default confidently to **Ham**.
- **Missing safeguards:** Inverted labels (`spam=0, ham=1`), no probability calibration, no `"uncertain"` abstention state, no URL phishing checks, no explanations, and a scikit-learn `1.6.1 → 1.9.1` serialization warning.
- **Legacy stress tests:** Passed only **18 / 37 (48.6%)**.

---

## Datasets & Leak-Free Splits

1. **Initial Benchmark — SMS Spam Collection (`mail_data.csv`):** Deduplicated to `4,124` train / `1,032` test messages (`12.4%` spam), zero conflicting duplicates.
2. **Real Multi-Corpus Email Benchmark — [`puyang2025/seven-phishing-email-datasets`](https://huggingface.co/datasets/puyang2025/seven-phishing-email-datasets):**
   - Aggregates **7 public email corpora:** `Assassin`, `CEAS-08`, `Enron`, `Ling`, `TREC-05`, `TREC-06`, `TREC-07`.
   - Labels standardized to **`0 = legitimate (ham)`**, **`1 = spam / phishing`**.
   - Deduplicated within each split and removed **26 exact overlapping emails** from `test.parquet`:
     - **Train:** `16,208` emails
     - **Calibration Validation:** `4,053` emails (strictly held out for Platt/Isotonic calibration & tuning)
     - **Held-Out Test:** `20,258` emails (strictly untouched until final evaluation)

Reproduce the download with:

```bash
python scripts/download_data.py
```

---

## Evaluation Results (Measured, Leak-Free)

### Real Multi-Corpus Email Benchmark (`n = 20,258` held-out emails)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SmartMail Multi-Signal + LinearSVC (`C=0.5`, Sigmoid cal.)** | **0.9780** | **0.9779** | **0.9779** | **0.9972** | **0.9976** | **1.91%** | **0.0156** | **0.0017** |
| Multi-Signal + LogisticRegression (`C=8.0`) | 0.9773 | 0.9769 | 0.9771 | 0.9970 | 0.9974 | 1.96% | 0.0171 | 0.0133 |
| Word+Char TF-IDF + LinearSVC | 0.9775 | 0.9756 | 0.9766 | 0.9967 | 0.9973 | 1.94% | 0.0680 | 0.2168 |
| Word+Char TF-IDF + LogisticRegression | 0.9762 | 0.9743 | 0.9752 | 0.9964 | 0.9970 | 2.05% | 0.0192 | 0.0230 |
| Word TF-IDF + LinearSVC | 0.9716 | 0.9729 | 0.9723 | 0.9957 | 0.9964 | 2.46% | 0.0737 | 0.2227 |
| Word TF-IDF + LogisticRegression | 0.9707 | 0.9689 | 0.9698 | 0.9953 | 0.9960 | 2.53% | 0.0247 | 0.0400 |
| Word TF-IDF + ComplementNB | 0.9739 | 0.9343 | 0.9537 | 0.9894 | 0.9916 | 2.16% | 0.0342 | 0.0272 |
| Word TF-IDF + MultinomialNB | 0.9755 | 0.9294 | 0.9519 | 0.9894 | 0.9916 | 2.02% | 0.0356 | 0.0318 |
| Transformer (`nreimers/MiniLM-L6-H384-uncased`)* | 0.9605 | 0.9170 | 0.9383 | 0.9775 | 0.9834 | 3.26% | 0.0451 | 0.0302 |
| SMS-trained Word+Char LinearSVC → Real Email (domain shift) | 0.4779 | 0.5579 | 0.5148 | 0.5103 | 0.5268 | 52.77% | — | — |

*\*Transformer note: Partial CPU fine-tuning (top 2 encoder layers + head, `3,200` stratified train emails, `max_length=128`, `2` epochs, `663.6s` training time, `24.4 ms/email` inference) evaluated on `2,000` held-out test emails. The calibrated Multi-Signal LinearSVC was selected for production because it achieves stronger F1/PR-AUC/FPR/calibration on full-length emails (up to 50k chars) in a `1.56 MB` CPU-friendly bundle (`~0.012 ms/email` vectorized inference) with exact linear feature-contribution explanations. Full GPU fine-tuning on all 16k emails at `max_length=512` is a strong future experiment.*

5-fold CV F1 of the winning `Multi-Signal + LinearSVC`: **`0.9761 ± 0.0024`**.  
Held-out test confusion matrix (`0 = Legitimate`, `1 = Spam/Phishing`, threshold `0.50`): `[[10649, 207], [208, 9194]]`.

### Confidence Calibration (Validation → Test)

| Method | Brier Score | Log Loss | ECE (10-bin) | F1 |
| --- | ---: | ---: | ---: | ---: |
| Uncalibrated (`sigmoid(margin)`) | 0.0665 | 0.2821 | 0.2148 | 0.9777 |
| **Platt / Sigmoid (Selected)** | **0.0156** | **0.0579** | **0.0017** | **0.9779** |
| Isotonic | 0.0158 | 0.0602 | 0.0040 | 0.9777 |

With the balanced abstention band **`[0.35, 0.65]`**, SmartMail AI achieves **`98.69%` coverage**, **`98.42%` selective F1**, **`98.53%` selective accuracy**, and **`1.38%` selective FPR** (`266` borderline emails deferred to manual review).

### Unseen Email Format (Leave-One-Corpus-Out)

| Held-Out Corpus | Test Rows | Precision | Recall | F1 | PR-AUC | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Assassin` | 614 | 0.7710 | 0.8967 | 0.8291 | 0.9127 | 11.40% |
| `Ling` | 291 | 0.7547 | 0.9302 | 0.8333 | 0.9600 | 5.24% |

### Out-of-Distribution (OOD) Rejection Performance

- **OOD Rejection Rate:** **`95.70%`** (`178 / 186`) — `100%` on keyboard mashes (`40/40`), random consonants (`40/40`), symbols/numbers (`30/30`), short messages (`30/30`), non-English scripts (`12/12`), and placeholder text (`4/4`); `73.3%` on repeated-character noise (`22/30`).
- **OOD AUROC:** **`0.9731`**
- **In-Distribution False OOD Rate (`n = 1,000` real emails):** **`0.90%`** (`99.1%` accepted)

### Special-Requirement Stress Tests (`data/stress_tests.json`)

| Category | Passed | Total | Pass Rate |
| --- | ---: | ---: | ---: |
| Legitimate emails | 6 | 6 | 100% |
| Gibberish & random strings | 7 | 7 | 100% |
| Short messages | 5 | 5 | 100% |
| Phishing links (IP, spoof, TLD, `@`, href mismatch) | 6 | 6 | 100% |
| Obfuscated spam (leet, dots, spaces, zero-width, homoglyphs) | 5 | 5 | 100% |
| Non-English scripts | 3 | 3 | 100% |
| Unseen email formats (modern transactional templates) | 3 | 5 | 60% |
| **Total SmartMail AI v2.0** | **35** | **37** | **94.6%** |
| *Legacy baseline (`advanced_spam_classifier.joblib`)* | *18* | *37* | *48.6%* |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

*(Optional Transformer benchmark dependencies: `pip install -r requirements-transformer.txt`)*

### 2. Run the Streamlit app

```bash
streamlit run app.py
```

### 3. Run the FastAPI prediction service

```bash
uvicorn api.main:app --reload --port 8000
```

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"subject": "URGENT: Verify account", "text": "Login at http://paypa1-secure-login.xyz/verify", "profile": "balanced"}'
```

### 4. Reproduce training, audit, and tests

```bash
python scripts/download_data.py
python scripts/audit_legacy.py
python scripts/train_and_eval.py
# Optional Stage 4 Transformer comparison:
python scripts/benchmark_transformer.py --model-name nreimers/MiniLM-L6-H384-uncased
# Run automated test suite (core modules, FastAPI, Streamlit AppTest):
pytest -v
```

---

## Repository Structure

```text
Spam-Mail-Prediction/
├── app.py                               # Streamlit multipage entrypoint
├── app_pages/                           # Analyze email, Batch scanner, Model lab
├── api/main.py                          # FastAPI REST prediction service
├── .streamlit/config.toml               # Cohesive light/dark theme config
├── src/smartmail/
│   ├── preprocessing.py                 # Cleaning, validation, homoglyph/leet decoding
│   ├── url_analyzer.py                  # Safe static URL extraction & risk scoring
│   ├── ood.py                           # Character bigram LM & gibberish/OOD detector
│   ├── features.py                      # Engineered email/URL/obfuscation meta-features
│   ├── explain.py                       # Indicators & exact linear feature contributions
│   ├── predictor.py                     # Unified calibrated predictor & abstention policy
│   └── samples.py                       # Curated UI example emails
├── scripts/
│   ├── download_data.py                 # HF dataset downloader
│   ├── audit_legacy.py                  # Stage 1 baseline audit
│   ├── train_and_eval.py                # Stages 2–6 training, calibration, evaluation
│   └── benchmark_transformer.py         # Optional Stage 4 Hugging Face Transformer benchmark
├── artifacts/
│   ├── smartmail_model.joblib           # Production calibrated model bundle (1.56 MB)
│   ├── metrics.json                     # Verified benchmark metrics & stress tests
│   └── audit.json                       # Stage 1 audit output
├── data/stress_tests.json               # 37-case edge-case evaluation suite
├── tests/                               # Pytest suite (core, API, Streamlit AppTest)
├── SmartMail_AI_Pipeline.ipynb          # Reproducible overview notebook
├── Spam_Mail_Prediction_using_Machine_Learning.ipynb  # Original baseline notebook
├── requirements.txt                     # Lightweight deploy deps (Streamlit + FastAPI)
└── requirements-transformer.txt         # Optional torch/transformers benchmark deps
```

---

## Author

**Hamonta** — Machine Learning & NLP Portfolio Project (upgraded from the original tutorial baseline following [Siddhardhan](https://www.youtube.com/watch?v=rxkGItX5gGE)).
