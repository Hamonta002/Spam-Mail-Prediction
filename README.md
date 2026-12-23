# SmartMail AI — Intelligent Spam and Phishing Detection

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://spam-mail-prediction-o4z2fdkpev5nh6fel3ky7t.streamlit.app/)
[![FastAPI on Render](https://img.shields.io/badge/FastAPI-Render%20API-46E3B7?logo=render&logoColor=black)](https://smartmail-ai-api.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

SmartMail AI classifies emails and messages as **Spam / Phishing**, **Legitimate**, or **Uncertain**, combining a calibrated multi-signal NLP classifier with static phishing URL inspection, Gmail `.eml`/`.mbox` header verification, gibberish/out-of-distribution (OOD) abstention, and human-readable explanations.

---

## Live Links

| Service | URL |
| --- | --- |
| **Streamlit Web App** | [spam-mail-prediction-o4z2fdkpev5nh6fel3ky7t.streamlit.app](https://spam-mail-prediction-o4z2fdkpev5nh6fel3ky7t.streamlit.app/) |
| **FastAPI REST API** | [smartmail-ai-api.onrender.com](https://smartmail-ai-api.onrender.com/) |
| **Interactive API Docs (Swagger)** | [smartmail-ai-api.onrender.com/docs](https://smartmail-ai-api.onrender.com/docs) |
| **API Health Check** | [smartmail-ai-api.onrender.com/health](https://smartmail-ai-api.onrender.com/health) |

---

## Features

- **Three-way calibrated decisions:** Outputs `spam`, `legitimate`, or `uncertain` with Platt/sigmoid-calibrated probabilities (`ECE = 0.0017`) and configurable threshold profiles (`low_fp`, `balanced`, `strict`).
- **Real Gmail export analysis (`.eml`, `.mbox`, raw source):** Parses exported Google Gmail messages (`Download message`, `Show original`, Google Takeout `.mbox`) in memory to verify `SPF`, `DKIM`, and `DMARC` results, detect `From` / `Reply-To` / `Return-Path` mismatches and display-name brand spoofing, inspect multipart HTML links, and flag risky or double-extension attachment metadata without executing attachments.
- **Obfuscation-aware preprocessing:** Strips HTML/scripts and zero-width Unicode characters, normalizes mixed-script homoglyphs (Cyrillic/Greek lookalikes), decodes leetspeak (`fr3e` -> `free`, `c1ick` -> `click`), collapses separator/spaced-out obfuscations (`f.r.e.e`, `c l i c k`), and sentinelizes structured entities (`__URL__`, `__EMAIL__`, `__MONEY__`, `__PHONE__`, `__NUM__`).
- **Static phishing link analysis:** Extracts and defangs URLs (`hxxp`, `[.]`) offline and scores raw IP hosts, brand impersonation/typosquatting, suspicious TLDs, URL shorteners, Punycode/homographs, `@` authority tricks, non-standard ports, open redirects, risky file extensions, and HTML `<a href>` display-text mismatches.
- **Gibberish & OOD detection:** Uses a smoothed English character bigram language model, raw-text repetition checks, keyboard-mash ratios, non-Latin script detection, vocabulary coverage, and matched word-feature counts to abstain rather than force predictions on invalid or unseen inputs.
- **Explainability:** Produces prioritized risk indicators plus exact linear model feature contributions ($w_i \cdot x_i$) pushing toward spam or legitimate.
- **Web UI & REST API:** Ships a multipage Streamlit application (`Analyze email`, `Batch scanner`, `Model lab & benchmarks`) and a Dockerized FastAPI service with interactive OpenAPI documentation at `/docs`.

---

## Legacy Baseline Audit

An audit of the initial SMS-based prototype (`mail_data.csv` + `advanced_spam_classifier.joblib`) identified the following limitations:

| Issue | Measured Finding |
| --- | --- |
| Domain mismatch | `mail_data.csv` is SMS data (median **61 chars**, **1.94%** contain URLs) vs real emails (median **805 chars** including subject, p95 **5,332 chars**). |
| Train/test leakage | **416** normalized duplicate messages; the original 80/20 split leaked **135 / 1,115 (12.1%)** test rows. |
| Cross-domain collapse | Evaluated on `20,304` real emails, the legacy model dropped from `98.92%` SMS accuracy to **`56.98%` accuracy** (`F1 = 0.4916`, `PR-AUC = 0.5362`, `FPR = 32.42%`). |
| Zero-feature bias | Positive `LinearSVC` intercept (`+0.8767`) caused empty strings, symbols, gibberish, and leetspeak spam to default to **Ham**. |
| Missing safeguards | Inverted class encoding (`spam = 0, ham = 1`), uncalibrated margins, no abstention state, no URL checks, and no explanations. |
| Stress-test pass rate | **18 / 37 (48.6%)**. |

---

## Datasets & Evaluation Protocol

All evaluations use standardized positive-class labels (`0 = legitimate`, `1 = spam/phishing`), whitespace/case deduplication, and zero exact overlap between splits.

1. **SMS Spam Collection (`mail_data.csv`):** Deduplicated to **4,124** train / **1,032** test messages (`12.4%` spam).
2. **Real Multi-Corpus Email Dataset (`puyang2025/seven-phishing-email-datasets`):** Combines 7 public email corpora (`Assassin`, `CEAS-08`, `Enron`, `Ling`, `TREC-05`, `TREC-06`, `TREC-07`). After deduplication and removing **26** exact overlaps from `test.parquet`:
   - **Train:** `16,208` emails (`46.40%` spam/phishing)
   - **Validation (calibration & tuning):** `4,053` emails (`46.39%` spam/phishing)
   - **Held-out Test:** `20,258` emails (`46.41%` spam/phishing)

---

## Benchmark Results

### Real Multi-Corpus Email Benchmark (`n = 20,258`)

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
| SMS-trained Word+Char LinearSVC -> Real Email | 0.4779 | 0.5579 | 0.5148 | 0.5103 | 0.5268 | 52.77% | — | — |

*\*Partial CPU fine-tune (top 2 encoder layers + classification head, `3,200` stratified training emails, `max_length=128`, `2` epochs, `663.6s` training, `24.4 ms/email` inference) evaluated on `2,000` held-out test emails. The calibrated Multi-Signal LinearSVC was selected for deployment due to higher full-document accuracy, better calibration, exact linear explainability, and a `1.56 MB` CPU footprint.*

- **5-fold CV F1 (`Multi-Signal + LinearSVC`):** `0.9761 ± 0.0024`
- **Confusion Matrix (`0 = Legitimate`, `1 = Spam/Phishing`, threshold `0.50`):** `[[10649, 207], [208, 9194]]`

### Probability Calibration (`val` -> `test`)

| Method | Brier | Log Loss | ECE (10-bin) | F1 |
| --- | ---: | ---: | ---: | ---: |
| Uncalibrated (`sigmoid(margin)`) | 0.0665 | 0.2821 | 0.2148 | 0.9777 |
| **Platt / Sigmoid** | **0.0156** | **0.0579** | **0.0017** | **0.9779** |
| Isotonic | 0.0158 | 0.0602 | 0.0040 | 0.9777 |

With the balanced abstention band **`[0.35, 0.65]`**: **98.69%** coverage, **98.42%** selective F1, **98.53%** selective accuracy, and **1.38%** selective FPR (`266` emails deferred to manual review).

### Deduplicated SMS Benchmark (`n = 1,032`)

| Model | Precision | Recall | F1 | PR-AUC | FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word+Char TF-IDF + LinearSVC | 0.9832 | 0.9141 | 0.9474 | 0.9822 | 0.22% |
| Word TF-IDF + LinearSVC (baseline) | 0.9746 | 0.8984 | 0.9350 | 0.9757 | 0.33% |
| Word+Char TF-IDF + LogisticRegression | 0.9912 | 0.8750 | 0.9295 | 0.9790 | 0.11% |
| Word TF-IDF + MultinomialNB | 1.0000 | 0.8516 | 0.9198 | 0.9752 | 0.00% |
| Word TF-IDF + LogisticRegression | 0.9735 | 0.8594 | 0.9129 | 0.9781 | 0.33% |
| Word TF-IDF + ComplementNB | 0.8414 | 0.9531 | 0.8938 | 0.9752 | 2.54% |

### Unseen Email Formats (Leave-One-Corpus-Out)

| Held-Out Corpus | Test Rows | Precision | Recall | F1 | PR-AUC | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Assassin` | 614 | 0.7710 | 0.8967 | 0.8291 | 0.9127 | 11.40% |
| `Ling` | 291 | 0.7547 | 0.9302 | 0.8333 | 0.9600 | 5.24% |

### OOD Rejection & Stress-Test Suite

- **OOD rejection rate:** **95.70% (`178 / 186`)** — `100%` on keyboard mashes (`40/40`), random consonants (`40/40`), symbols/numbers (`30/30`), short messages (`30/30`), non-English scripts (`12/12`), and placeholder text (`4/4`); `73.3%` on repeated-character noise (`22/30`).
- **OOD AUROC:** **0.9731** · **In-distribution false OOD rate (`n = 1,000`):** **0.90%**.
- **Curated stress tests (`data/stress_tests.json`):**

| Category | Passed | Total | Pass Rate |
| --- | ---: | ---: | ---: |
| Legitimate emails | 6 | 6 | 100% |
| Gibberish & random strings | 7 | 7 | 100% |
| Short messages | 5 | 5 | 100% |
| Phishing links | 6 | 6 | 100% |
| Obfuscated spam | 5 | 5 | 100% |
| Non-English scripts | 3 | 3 | 100% |
| Unseen email formats | 3 | 5 | 60% |
| **SmartMail AI v2.0 total** | **35** | **37** | **94.6%** |
| Legacy baseline total | 18 | 37 | 48.6% |

---

## Usage

### Installation

```bash
pip install -r requirements.txt
```

Optional dependencies for running the Transformer benchmark:

```bash
pip install -r requirements-transformer.txt
```

### Streamlit Web Application

```bash
streamlit run app.py
```

#### Optional: Direct Gmail OAuth 2.0 Connection

To enable the **Connect Gmail** tab (read-only `gmail.readonly` scope, ephemeral in-memory access tokens), copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (or paste into Streamlit Community Cloud -> **Settings -> Secrets**):

```toml
[gmail]
client_id = "YOUR_GOOGLE_CLIENT_ID.apps.googleusercontent.com"
client_secret = "YOUR_GOOGLE_CLIENT_SECRET"
redirect_uri = "https://spam-mail-prediction-o4z2fdkpev5nh6fel3ky7t.streamlit.app"
```

### FastAPI Service

```bash
uvicorn api.main:app --reload --port 8000
```

| Endpoint | Description |
| --- | --- |
| `GET /` | Service overview and endpoint index |
| `GET /health` | Liveness, model metadata, calibration method, threshold profiles |
| `GET /model-info` | Evaluation metrics, OOD stats, and stress-test summary |
| `POST /predict` | Single-message prediction with indicators, URL findings, and feature contributions |
| `POST /predict/eml` | Upload a Gmail `.eml` or raw RFC 5322 `.txt` email (headers, SPF/DKIM/DMARC, attachments, HTML links) |
| `POST /predict/batch` | Batch prediction for up to 100 messages |
| `GET /docs` | Interactive OpenAPI / Swagger UI |

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"subject": "URGENT: Verify account", "text": "Login at http://paypa1-secure-login.xyz/verify", "profile": "balanced"}'
```

### Docker (Hugging Face Spaces compatible, port `7860`)

```bash
docker build -t smartmail-ai-api .
docker run -p 7860:7860 smartmail-ai-api
```

### Reproducing Training, Evaluation, and Tests

```bash
python scripts/download_data.py
python scripts/audit_legacy.py
python scripts/train_and_eval.py
python scripts/benchmark_transformer.py --model-name nreimers/MiniLM-L6-H384-uncased
pytest -v
```

---

## Project Structure

```text
Spam-Mail-Prediction/
├── app.py                        # Streamlit multipage entrypoint
├── app_pages/                    # Analyze email, Batch scanner, Model lab
├── api/main.py                   # FastAPI REST prediction service
├── Dockerfile                    # Container build for FastAPI (port 7860 / $PORT)
├── render.yaml                   # Render Docker web service blueprint
├── .streamlit/config.toml        # Light and dark theme configuration
├── src/smartmail/
│   ├── preprocessing.py          # Cleaning, validation, homoglyph & leet decoding
│   ├── email_parser.py           # Gmail .eml / .mbox / RFC 5322 header & attachment parser
│   ├── gmail_client.py           # Read-only Google OAuth 2.0 & Gmail REST API client
│   ├── url_analyzer.py           # Static phishing URL extraction & risk scoring
│   ├── ood.py                    # Character bigram LM & gibberish/OOD detector
│   ├── features.py               # Engineered email/URL/obfuscation meta-features
│   ├── explain.py                # Indicators & linear feature contributions
│   ├── predictor.py              # Calibrated inference & abstention policy
│   └── samples.py                # Curated UI test cases
├── scripts/
│   ├── download_data.py          # Hugging Face dataset downloader
│   ├── audit_legacy.py           # Stage 1 baseline audit
│   ├── train_and_eval.py         # Training, calibration, OOD & evaluation pipeline
│   └── benchmark_transformer.py  # Transformer fine-tuning benchmark
├── artifacts/
│   ├── smartmail_model.joblib    # Serialized production pipeline (1.56 MB)
│   ├── metrics.json              # Full evaluation metrics
│   └── audit.json                # Legacy model audit results
├── data/stress_tests.json        # 37-case robustness evaluation suite
├── tests/                        # Unit, API, and Streamlit AppTest suite
├── SmartMail_AI_Pipeline.ipynb   # Reproducible pipeline summary notebook
├── Spam_Mail_Prediction_using_Machine_Learning.ipynb  # Original baseline notebook
├── requirements.txt              # Full Streamlit + FastAPI dependencies
├── requirements-api.txt          # Minimal FastAPI Docker dependencies
└── requirements-transformer.txt  # Optional PyTorch/Transformers dependencies
```

---

## Author

**Hamonta** — [GitHub](https://github.com/Hamonta002/Spam-Mail-Prediction)

Initial baseline adapted from [Siddhardhan's Spam Mail Prediction tutorial](https://www.youtube.com/watch?v=rxkGItX5gGE).
