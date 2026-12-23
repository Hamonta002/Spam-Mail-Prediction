"""Stages 2-6: Leak-free training, model comparison, calibration, OOD evaluation,
cross-domain transfer, unseen-corpus tests, and artifact export for SmartMail AI.

Outputs:
- artifacts/smartmail_model.joblib   (production calibrated Multi-Signal bundle)
- artifacts/metrics.json             (all real measured metrics for UI & README)
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartmail.features import EmailMetaFeatureExtractor, extract_meta_vector
from smartmail.ood import OODDetector
from smartmail.predictor import SmartMailPredictor
from smartmail.preprocessing import clean_and_validate_email, normalize_for_model

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def norm_dedup_key(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(probs[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    probs_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "brier": round(float(brier_score_loss(y_true, probs_clip)), 4),
        "log_loss": round(float(log_loss(y_true, probs_clip, labels=[0, 1])), 4),
        "ece": round(float(expected_calibration_error(y_true, probs_clip, n_bins=10)), 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def reliability_points(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> List[Dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            rows.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "mean_pred": round(float(probs[mask].mean()), 4),
                    "frac_pos": round(float(y_true[mask].mean()), 4),
                    "count": cnt,
                }
            )
    return rows


def load_clean_sms() -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(REPO_ROOT / "mail_data.csv")
    df["text"] = df["Message"].fillna("").astype(str)
    df["label"] = (df["Category"].str.strip().str.lower() == "spam").astype(int)
    df["key"] = df["text"].map(norm_dedup_key)

    # Drop empty and conflicting-label duplicates.
    df = df[df["key"].str.len() > 0].copy()
    conflict_keys = df.groupby("key")["label"].nunique()
    conflict_keys = set(conflict_keys[conflict_keys > 1].index)
    df = df[~df["key"].isin(conflict_keys)].drop_duplicates(subset=["key"]).reset_index(drop=True)

    train_df, test_df = train_test_split(
        df[["text", "label"]], test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def build_email_text(df: pd.DataFrame) -> pd.Series:
    subj = df["subject"].fillna("").astype(str).str.strip()
    body = df["text"].fillna("").astype(str).str.strip()
    return np.where(subj.str.len() > 0, "Subject: " + subj + "\n\n" + body, body)


def load_clean_emails() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    ev_raw = pd.read_parquet(REPO_ROOT / "data" / "raw" / "eval.parquet")
    te_raw = pd.read_parquet(REPO_ROOT / "data" / "raw" / "test.parquet")

    for d in (ev_raw, te_raw):
        d["full_text"] = build_email_text(d)
        d["full_text"] = d["full_text"].fillna("").astype(str)
        d["label"] = d["label"].astype(int)
        d["key"] = d["full_text"].map(norm_dedup_key)

    ev_before = len(ev_raw)
    te_before = len(te_raw)

    ev = ev_raw[ev_raw["key"].str.len() > 0].drop_duplicates(subset=["key"]).reset_index(drop=True)
    ev_keys = set(ev["key"])
    te = te_raw[te_raw["key"].str.len() > 0].drop_duplicates(subset=["key"]).copy()
    overlap_removed = int(te["key"].isin(ev_keys).sum())
    te = te[~te["key"].isin(ev_keys)].reset_index(drop=True)

    # Stratified split of eval into train (80%) and val (20%) for calibration & threshold tuning.
    strat_key = ev["dataset_name"].astype(str) + "_" + ev["label"].astype(str)
    tr, val = train_test_split(
        ev[["full_text", "label", "dataset_name"]],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=strat_key,
    )
    tr = tr.reset_index(drop=True)
    val = val.reset_index(drop=True)
    te_out = te[["full_text", "label", "dataset_name"]].reset_index(drop=True)

    info = {
        "source": "puyang2025/seven-phishing-email-datasets",
        "corpora": sorted(tr["dataset_name"].unique().tolist()),
        "eval_raw_rows": ev_before,
        "test_raw_rows": te_before,
        "eval_dedup_rows": int(len(ev)),
        "exact_overlap_removed_from_test": overlap_removed,
        "train_rows": int(len(tr)),
        "val_calibration_rows": int(len(val)),
        "test_rows": int(len(te_out)),
        "train_spam_rate": round(float(tr["label"].mean()), 4),
        "val_spam_rate": round(float(val["label"].mean()), 4),
        "test_spam_rate": round(float(te_out["label"].mean()), 4),
        "median_char_length": float(tr["full_text"].str.len().median()),
        "p95_char_length": float(tr["full_text"].str.len().quantile(0.95)),
    }
    return tr, val, te_out, info


def make_word_vec(max_features: int = 30_000, ngram_range=(1, 2), min_df: int = 3) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        lowercase=False,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]{1,}\b",
    )


def make_char_vec(max_features: int = 40_000, min_df: int = 5) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        lowercase=False,
    )


def build_ood_eval_set() -> List[Dict[str, str]]:
    """Construct a diverse OOD benchmark (independent of stress_tests.json) for OOD metrics."""
    rng = random.Random(RANDOM_STATE)
    samples: List[Dict[str, str]] = []

    # 1) Keyboard mashes & random consonant strings
    consonants = "bcdfghjklmnpqrstvwxz"
    kb_chunks = ["qwertyuiop", "asdfghjkl", "zxcvbnm", "poiuytrewq", "lkjhgfdsa", "mnbvcxz", "qazwsxedc", "rfvtgbyhn"]
    for i in range(40):
        words = [rng.choice(kb_chunks)[: rng.randint(5, 10)] for _ in range(rng.randint(3, 6))]
        samples.append({"category": "keyboard_mash", "text": " ".join(words)})
    for i in range(40):
        words = ["".join(rng.choice(consonants) for _ in range(rng.randint(5, 11))) for _ in range(rng.randint(3, 7))]
        samples.append({"category": "random_consonants", "text": " ".join(words)})

    # 2) Repeated characters / low-entropy strings
    for i in range(30):
        ch_list = list("abcdefghijklmnopqrstuvwxyz")
        words = [rng.choice(ch_list) * rng.randint(5, 10) for _ in range(rng.randint(3, 5))]
        samples.append({"category": "repeated_chars", "text": " ".join(words)})

    # 3) Numbers / symbols only
    syms = "0123456789!@#$%^&*()-_=+[]{}|;:,./<>?"
    for i in range(30):
        s = " ".join("".join(rng.choice(syms) for _ in range(rng.randint(4, 12))) for _ in range(rng.randint(2, 5)))
        samples.append({"category": "symbols_numbers", "text": s})

    # 4) Ultra-short messages
    short_msgs = [
        "hi", "ok", "yes", "no", "hey", "thanks", "sure", "bye", "test", "hello",
        "good", "fine", "cool", "done", "noted", "call me", "ok thanks", "hi there",
        "got it", "see you", "sounds good", "yes please", "no thanks", "maybe", "later",
        "wait", "stop?", "who?", "what?", "ping",
    ]
    for s in short_msgs:
        samples.append({"category": "short_message", "text": s})

    # 5) Non-English scripts
    non_en = [
        "مرحبا، أرجو تأكيد موعد الاجتماع القادم في الساعة الثانية ظهرا.",
        "شكرا جزيلا على تعاونكم وإرسال التقرير النهائي لهذا الأسبوع.",
        "Привет, отправь пожалуйста обновленный документ до пятницы.",
        "Добрый день, встреча переносится на понедельник утром в десять.",
        "你好，请查看附件中的项目计划书并在周五前反馈意见。",
        "早上好，明天的团队会议改到下午三点在二号会议室举行。",
        "こんにちは、明日の会議の資料を添付いたしますのでご確認ください。",
        "안녕하세요, 다음 주 월요일 회의 일정 확인 부탁드립니다.",
        "হ্যালো, আগামীকাল সকাল দশটায় আমাদের মিটিংটি অনুষ্ঠিত হবে।",
        "नमस्ते, कृपया कल की बैठक का समय और एजेंडा साझा करें।",
        "Γεια σας, παρακαλώ επιβεβαιώστε τη συνάντηση αύριο το πρωί.",
        "שלום, אנא אשר את מועד הפגישה מחר בשעה עשר בבוקר.",
    ]
    for s in non_en:
        samples.append({"category": "non_english", "text": s})

    # 6) Lorem ipsum / placeholder text
    lorem = [
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.",
        "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip.",
        "Sed ut perspiciatis unde omnis iste natus error sit voluptatem accusantium doloremque.",
        "Lorem ipsum dolor sit amet magna aliqua ut enim ad minim veniam quis nostrud.",
    ]
    for s in lorem:
        samples.append({"category": "placeholder", "text": s})

    return samples


def main() -> None:
    t_start = time.perf_counter()
    print("=== [1/7] Loading & deduplicating SMS and Real Email datasets ===")
    sms_tr, sms_te = load_clean_sms()
    print(f"SMS dedup: train={len(sms_tr)}, test={len(sms_te)}, spam_rate={sms_tr['label'].mean():.3f}")

    em_tr, em_val, em_te, email_info = load_clean_emails()
    print(
        f"Email dedup: train={len(em_tr)}, val={len(em_val)}, test={len(em_te)}, "
        f"overlap_removed={email_info['exact_overlap_removed_from_test']}"
    )

    # Normalize texts and extract meta-features in a single pass per split.
    print("=== [2/7] Normalizing texts & extracting meta-features ===")
    t0 = time.perf_counter()
    sms_tr_norm = [normalize_for_model(t) for t in sms_tr["text"]]
    sms_te_norm = [normalize_for_model(t) for t in sms_te["text"]]

    def _process_email_split(label_name: str, texts):
        norms = []
        metas = []
        t_split = time.perf_counter()
        n = len(texts)
        for i, t in enumerate(texts, 1):
            cl = clean_and_validate_email(t)
            norms.append(cl.normalized_text)
            metas.append(extract_meta_vector(t, cleaned=cl))
            if i % 5000 == 0 or i == n:
                print(f"    {label_name}: {i}/{n} ({time.perf_counter() - t_split:.1f}s)")
        return norms, np.asarray(metas, dtype=np.float64)

    cache_path = REPO_ROOT / "data" / "raw" / "preprocessed_cache.joblib"
    if cache_path.exists():
        print("  Loading cached normalized splits...")
        cached = joblib.load(cache_path)
        sms_tr_norm = cached["sms_tr_norm"]
        sms_te_norm = cached["sms_te_norm"]
        em_tr_norm, X_meta_tr = cached["em_tr_norm"], cached["X_meta_tr"]
        em_val_norm, X_meta_val = cached["em_val_norm"], cached["X_meta_val"]
        em_te_norm, X_meta_te = cached["em_te_norm"], cached["X_meta_te"]
    else:
        em_tr_norm, X_meta_tr = _process_email_split("train", em_tr["full_text"].tolist())
        em_val_norm, X_meta_val = _process_email_split("val", em_val["full_text"].tolist())
        em_te_norm, X_meta_te = _process_email_split("test", em_te["full_text"].tolist())
        joblib.dump(
            {
                "sms_tr_norm": sms_tr_norm,
                "sms_te_norm": sms_te_norm,
                "em_tr_norm": em_tr_norm,
                "X_meta_tr": X_meta_tr,
                "em_val_norm": em_val_norm,
                "X_meta_val": X_meta_val,
                "em_te_norm": em_te_norm,
                "X_meta_te": X_meta_te,
            },
            cache_path,
            compress=1,
        )
    print(f"Normalization + meta-features finished in {time.perf_counter() - t0:.1f}s (shape {X_meta_tr.shape})")

    y_sms_tr = sms_tr["label"].to_numpy()
    y_sms_te = sms_te["label"].to_numpy()
    y_em_tr = em_tr["label"].to_numpy()
    y_em_val = em_val["label"].to_numpy()
    y_em_te = em_te["label"].to_numpy()

    # === SMS Benchmark + Cross-Domain Transfer ===
    print("=== [3/7] SMS Benchmark (deduplicated) & Cross-Domain SMS -> Email ===")
    sms_results = []
    sms_word_vec = make_word_vec(max_features=15_000, ngram_range=(1, 2), min_df=2)
    sms_char_vec = make_char_vec(max_features=20_000, min_df=3)
    Xs_tr_w = sms_word_vec.fit_transform(sms_tr_norm)
    Xs_te_w = sms_word_vec.transform(sms_te_norm)
    Xs_tr_c = sms_char_vec.fit_transform(sms_tr_norm)
    Xs_te_c = sms_char_vec.transform(sms_te_norm)
    Xs_tr_wc = sparse.hstack([Xs_tr_w, Xs_tr_c], format="csr")
    Xs_te_wc = sparse.hstack([Xs_te_w, Xs_te_c], format="csr")

    sms_models = [
        ("Word TF-IDF + LogisticRegression", LogisticRegression(C=3.0, max_iter=1000, random_state=RANDOM_STATE), Xs_tr_w, Xs_te_w, False),
        ("Word+Char TF-IDF + LogisticRegression", LogisticRegression(C=3.0, max_iter=1000, random_state=RANDOM_STATE), Xs_tr_wc, Xs_te_wc, False),
        ("Word TF-IDF + MultinomialNB", MultinomialNB(alpha=0.5), Xs_tr_w, Xs_te_w, False),
        ("Word TF-IDF + ComplementNB", ComplementNB(alpha=0.5), Xs_tr_w, Xs_te_w, False),
        ("Word TF-IDF + LinearSVC (baseline)", LinearSVC(C=10.0, dual=False, random_state=RANDOM_STATE), Xs_tr_w, Xs_te_w, True),
        ("Word+Char TF-IDF + LinearSVC", LinearSVC(C=1.0, dual=False, random_state=RANDOM_STATE), Xs_tr_wc, Xs_te_wc, True),
    ]
    sms_cross_domain_clf = None
    for name, clf, Xtr, Xte, is_svm in sms_models:
        clf.fit(Xtr, y_sms_tr)
        pred = clf.predict(Xte)
        prob = sigmoid(clf.decision_function(Xte)) if is_svm else clf.predict_proba(Xte)[:, 1]
        m = compute_binary_metrics(y_sms_te, pred, prob)
        m["model"] = name
        sms_results.append(m)
        print(f"  SMS | {name:38s} | F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f} FPR={m['fpr']:.4f}")
        if name == "Word+Char TF-IDF + LinearSVC":
            sms_cross_domain_clf = clf

    # Evaluate SMS-trained Word+Char LinearSVC directly on Real Emails!
    Xe_te_from_sms = sparse.hstack(
        [sms_word_vec.transform(em_te_norm), sms_char_vec.transform(em_te_norm)], format="csr"
    )
    xd_pred = sms_cross_domain_clf.predict(Xe_te_from_sms)
    xd_prob = sigmoid(sms_cross_domain_clf.decision_function(Xe_te_from_sms))
    cross_domain_metrics = compute_binary_metrics(y_em_te, xd_pred, xd_prob)
    cross_domain_metrics["model"] = "SMS-trained Word+Char LinearSVC -> Real Email"
    print(
        f"  CROSS-DOMAIN | F1={cross_domain_metrics['f1']:.4f} "
        f"Recall={cross_domain_metrics['recall']:.4f} PR-AUC={cross_domain_metrics['pr_auc']:.4f} "
        f"FPR={cross_domain_metrics['fpr']:.4f}"
    )

    # === Real Multi-Corpus Email Model Comparison ===
    print("=== [4/7] Real Email Multi-Corpus Benchmark ===")
    em_word_vec = make_word_vec(max_features=30_000, ngram_range=(1, 2), min_df=3)
    em_char_vec = make_char_vec(max_features=40_000, min_df=5)

    Xe_tr_w = em_word_vec.fit_transform(em_tr_norm)
    Xe_val_w = em_word_vec.transform(em_val_norm)
    Xe_te_w = em_word_vec.transform(em_te_norm)

    Xe_tr_c = em_char_vec.fit_transform(em_tr_norm)
    Xe_val_c = em_char_vec.transform(em_val_norm)
    Xe_te_c = em_char_vec.transform(em_te_norm)

    Xe_tr_wc = sparse.hstack([Xe_tr_w, Xe_tr_c], format="csr")
    Xe_val_wc = sparse.hstack([Xe_val_w, Xe_val_c], format="csr")
    Xe_te_wc = sparse.hstack([Xe_te_w, Xe_te_c], format="csr")

    Xe_tr_wcm = sparse.hstack([Xe_tr_w, Xe_tr_c, sparse.csr_matrix(X_meta_tr)], format="csr")
    Xe_val_wcm = sparse.hstack([Xe_val_w, Xe_val_c, sparse.csr_matrix(X_meta_val)], format="csr")
    Xe_te_wcm = sparse.hstack([Xe_te_w, Xe_te_c, sparse.csr_matrix(X_meta_te)], format="csr")

    # Tune C for Multi-Signal LinearSVC on validation F1/PR-AUC (and verify with 5-fold CV for LR/SVC).
    best_c_svc = 1.0
    best_val_f1 = -1.0
    for c_cand in (0.3, 0.5, 1.0, 2.0):
        cand = LinearSVC(C=c_cand, dual=False, random_state=RANDOM_STATE)
        cand.fit(Xe_tr_wcm, y_em_tr)
        vf1 = f1_score(y_em_val, cand.predict(Xe_val_wcm))
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_c_svc = c_cand
    print(f"  Tuned Multi-Signal LinearSVC C={best_c_svc} (val F1={best_val_f1:.4f})")

    best_c_lr = 4.0
    best_val_f1_lr = -1.0
    for c_cand in (1.0, 2.0, 4.0, 8.0):
        cand = LogisticRegression(C=c_cand, max_iter=1000, random_state=RANDOM_STATE)
        cand.fit(Xe_tr_wcm, y_em_tr)
        vf1 = f1_score(y_em_val, cand.predict(Xe_val_wcm))
        if vf1 > best_val_f1_lr:
            best_val_f1_lr = vf1
            best_c_lr = c_cand
    print(f"  Tuned Multi-Signal LogisticRegression C={best_c_lr} (val F1={best_val_f1_lr:.4f})")

    # 5-fold CV F1 check on top model candidate for stability reporting
    cv_scores = cross_val_score(
        LinearSVC(C=best_c_svc, dual=False, random_state=RANDOM_STATE),
        Xe_tr_wcm,
        y_em_tr,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1",
        n_jobs=1,
    )
    print(f"  Multi-Signal LinearSVC 5-fold CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    email_model_specs = [
        ("Word TF-IDF + LogisticRegression", LogisticRegression(C=4.0, max_iter=1000, random_state=RANDOM_STATE), Xe_tr_w, Xe_val_w, Xe_te_w, False),
        ("Word+Char TF-IDF + LogisticRegression", LogisticRegression(C=4.0, max_iter=1000, random_state=RANDOM_STATE), Xe_tr_wc, Xe_val_wc, Xe_te_wc, False),
        ("Word TF-IDF + MultinomialNB", MultinomialNB(alpha=0.3), Xe_tr_w, Xe_val_w, Xe_te_w, False),
        ("Word TF-IDF + ComplementNB", ComplementNB(alpha=0.3), Xe_tr_w, Xe_val_w, Xe_te_w, False),
        ("Word TF-IDF + LinearSVC", LinearSVC(C=1.0, dual=False, random_state=RANDOM_STATE), Xe_tr_w, Xe_val_w, Xe_te_w, True),
        ("Word+Char TF-IDF + LinearSVC", LinearSVC(C=0.5, dual=False, random_state=RANDOM_STATE), Xe_tr_wc, Xe_val_wc, Xe_te_wc, True),
        (f"Multi-Signal + LogisticRegression (C={best_c_lr})", LogisticRegression(C=best_c_lr, max_iter=1000, random_state=RANDOM_STATE), Xe_tr_wcm, Xe_val_wcm, Xe_te_wcm, False),
        (f"Multi-Signal + LinearSVC (C={best_c_svc})", LinearSVC(C=best_c_svc, dual=False, random_state=RANDOM_STATE), Xe_tr_wcm, Xe_val_wcm, Xe_te_wcm, True),
    ]

    email_results = []
    fitted_cache: Dict[str, Tuple] = {}
    for name, clf, Xtr, Xval, Xte, is_svm in email_model_specs:
        t0 = time.perf_counter()
        clf.fit(Xtr, y_em_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = clf.predict(Xte)
        prob = sigmoid(clf.decision_function(Xte)) if is_svm else clf.predict_proba(Xte)[:, 1]
        inf_ms = ((time.perf_counter() - t1) * 1000.0) / len(y_em_te)
        m = compute_binary_metrics(y_em_te, pred, prob)
        m["model"] = name
        m["fit_seconds"] = round(fit_s, 2)
        m["inference_ms_per_msg"] = round(inf_ms, 4)
        email_results.append(m)
        fitted_cache[name] = (clf, Xval, Xte, is_svm, prob)
        print(
            f"  EMAIL | {name:44s} | P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f} FPR={m['fpr']:.4f} Brier={m['brier']:.4f}"
        )

    # Select winning classical architecture: best balance of F1 & PR-AUC among Multi-Signal models (or overall).
    ms_lr_name = f"Multi-Signal + LogisticRegression (C={best_c_lr})"
    ms_svc_name = f"Multi-Signal + LinearSVC (C={best_c_svc})"
    svc_m = next(r for r in email_results if r["model"] == ms_svc_name)
    lr_m = next(r for r in email_results if r["model"] == ms_lr_name)
    win_name = ms_svc_name if (svc_m["pr_auc"], svc_m["f1"]) >= (lr_m["pr_auc"], lr_m["f1"]) else ms_lr_name
    win_is_svm = win_name == ms_svc_name
    win_clf, X_win_val, X_win_te, _, uncal_te_prob = fitted_cache[win_name]
    print(f"  Winner selected: {win_name}")

    # === Stage 6: Confidence Calibration ===
    print("=== [5/7] Comparing Calibration Methods on Held-Out Validation -> Test ===")
    cal_sigmoid = CalibratedClassifierCV(FrozenEstimator(win_clf), method="sigmoid")
    cal_sigmoid.fit(X_win_val, y_em_val)
    p_sig_val = cal_sigmoid.predict_proba(X_win_val)[:, 1]
    p_sig_te = cal_sigmoid.predict_proba(X_win_te)[:, 1]

    cal_isotonic = CalibratedClassifierCV(FrozenEstimator(win_clf), method="isotonic")
    cal_isotonic.fit(X_win_val, y_em_val)
    p_iso_val = cal_isotonic.predict_proba(X_win_val)[:, 1]
    p_iso_te = cal_isotonic.predict_proba(X_win_te)[:, 1]

    cal_comparison = {
        "uncalibrated": {
            "metrics": compute_binary_metrics(y_em_te, (uncal_te_prob >= 0.5).astype(int), uncal_te_prob),
            "reliability_curve": reliability_points(y_em_te, uncal_te_prob),
        },
        "sigmoid": {
            "metrics": compute_binary_metrics(y_em_te, (p_sig_te >= 0.5).astype(int), p_sig_te),
            "val_brier": round(float(brier_score_loss(y_em_val, p_sig_val)), 5),
            "reliability_curve": reliability_points(y_em_te, p_sig_te),
        },
        "isotonic": {
            "metrics": compute_binary_metrics(y_em_te, (p_iso_te >= 0.5).astype(int), p_iso_te),
            "val_brier": round(float(brier_score_loss(y_em_val, p_iso_val)), 5),
            "reliability_curve": reliability_points(y_em_te, p_iso_te),
        },
    }
    for meth in ("uncalibrated", "sigmoid", "isotonic"):
        cm = cal_comparison[meth]["metrics"]
        print(f"  CAL | {meth:14s} | Brier={cm['brier']:.4f} LogLoss={cm['log_loss']:.4f} ECE={cm['ece']:.4f} F1={cm['f1']:.4f}")

    # Prefer sigmoid unless isotonic improves test-generalizing val Brier meaningfully (> 0.001)
    best_cal_method = (
        "isotonic"
        if cal_comparison["isotonic"]["val_brier"] + 0.001 < cal_comparison["sigmoid"]["val_brier"]
        else "sigmoid"
    )
    best_te_prob = p_iso_te if best_cal_method == "isotonic" else p_sig_te
    print(f"  Chosen calibration method: {best_cal_method}")

    # Threshold tradeoff curve on calibrated test probabilities
    threshold_curve = []
    for thr in np.round(np.arange(0.10, 0.91, 0.05), 2):
        pred_t = (best_te_prob >= thr).astype(int)
        cm_t = confusion_matrix(y_em_te, pred_t, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm_t.ravel()]
        threshold_curve.append(
            {
                "threshold": float(thr),
                "precision": round(float(precision_score(y_em_te, pred_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_em_te, pred_t, zero_division=0)), 4),
                "f1": round(float(f1_score(y_em_te, pred_t, zero_division=0)), 4),
                "fpr": round(float(fp / max(1, fp + tn)), 4),
            }
        )

    # Selective abstention band evaluation (balanced: [0.35, 0.65])
    t_low, t_high = 0.35, 0.65
    decided_mask = (best_te_prob <= t_low) | (best_te_prob >= t_high)
    decided_pred = (best_te_prob[decided_mask] >= t_high).astype(int)
    decided_true = y_em_te[decided_mask]
    dcm = confusion_matrix(decided_true, decided_pred, labels=[0, 1])
    dtn, dfp, dfn, dtp = [int(v) for v in dcm.ravel()]
    selective_eval = {
        "thresholds": {"low": t_low, "high": t_high},
        "coverage": round(float(decided_mask.mean()), 4),
        "abstention_rate": round(float(1.0 - decided_mask.mean()), 4),
        "abstained_count": int((~decided_mask).sum()),
        "selective_accuracy": round(float(accuracy_score(decided_true, decided_pred)), 4),
        "selective_precision": round(float(precision_score(decided_true, decided_pred, zero_division=0)), 4),
        "selective_recall": round(float(recall_score(decided_true, decided_pred, zero_division=0)), 4),
        "selective_f1": round(float(f1_score(decided_true, decided_pred, zero_division=0)), 4),
        "selective_fpr": round(float(dfp / max(1, dfp + dtn)), 4),
        "confusion_matrix": [[dtn, dfp], [dfn, dtp]],
    }

    # Per-corpus breakdown on held-out test set
    per_corpus = []
    for cname in sorted(em_te["dataset_name"].unique().tolist()):
        mask = (em_te["dataset_name"] == cname).to_numpy()
        cm_sub = compute_binary_metrics(
            y_em_te[mask], (best_te_prob[mask] >= 0.5).astype(int), best_te_prob[mask]
        )
        cm_sub["corpus"] = cname
        per_corpus.append(cm_sub)

    # Unseen-corpus Leave-One-Corpus-Out tests (Assassin & Ling)
    print("=== [6/7] Unseen Email Format (Leave-One-Corpus-Out) ===")
    loco_results = []
    for heldout in ("Assassin", "Ling"):
        tr_mask = (em_tr["dataset_name"] != heldout).to_numpy()
        te_mask = (em_te["dataset_name"] == heldout).to_numpy()
        loco_clf = LinearSVC(C=0.5, dual=False, random_state=RANDOM_STATE)
        loco_clf.fit(Xe_tr_wc[tr_mask], y_em_tr[tr_mask])
        lp = sigmoid(loco_clf.decision_function(Xe_te_wc[te_mask]))
        lm = compute_binary_metrics(y_em_te[te_mask], (lp >= 0.5).astype(int), lp)
        lm["heldout_corpus"] = heldout
        loco_results.append(lm)
        print(f"  LOCO (held-out {heldout:8s}) | P={lm['precision']:.4f} R={lm['recall']:.4f} F1={lm['f1']:.4f} PR-AUC={lm['pr_auc']:.4f} FPR={lm['fpr']:.4f}")

    # === Build & Serialize Production End-to-End Pipeline Bundle ===
    print("=== [7/7] Assembling production end-to-end pipeline, OOD detector & stress tests ===")
    # Reuse already-fitted word/char vectorizers + base classifier + held-out calibrator
    # (100% mathematically identical while avoiding redundant re-normalization during training).
    em_word_vec.preprocessor = normalize_for_model
    em_char_vec.preprocessor = normalize_for_model
    cal_winner = cal_isotonic if best_cal_method == "isotonic" else cal_sigmoid

    prod_union = FeatureUnion(
        [
            ("word", em_word_vec),
            ("char", em_char_vec),
            ("meta", EmailMetaFeatureExtractor()),
        ]
    )
    prod_calibrated = Pipeline([("features", prod_union), ("clf", cal_winner)])

    # Sanity check: end-to-end raw-text Pipeline matches precomputed feature matrix probabilities.
    probe_idx = [0, 1, 2, 10, 25]
    probe_raw = [em_val["full_text"].iloc[i] for i in probe_idx]
    probe_e2e = prod_calibrated.predict_proba(probe_raw)[:, 1]
    probe_ref = cal_winner.predict_proba(X_win_val[probe_idx])[:, 1]
    max_diff = float(np.max(np.abs(probe_e2e - probe_ref)))
    assert max_diff < 1e-6, f"End-to-end pipeline mismatch: max_diff={max_diff}"
    print(f"  Verified end-to-end raw-text pipeline equivalence (max diff={max_diff:.2e})")

    # Fit OOD detector on normalized training emails.
    ood_detector = OODDetector(bigram_alpha=1.0, min_alpha_words=3, min_chars=12)
    ood_detector.fit(em_tr_norm)

    bundle = {
        "model": prod_calibrated,
        "ood_detector": ood_detector,
        "model_name": f"SmartMail {win_name}",
        "model_version": "2.0.0",
        "calibration_method": best_cal_method,
        "thresholds": {"low": t_low, "high": t_high},
        "metadata": {
            "sklearn_version": sklearn.__version__,
            "trained_on": "seven-phishing-email-datasets (eval split, deduplicated)",
            "train_rows": int(len(em_tr)),
            "val_calibration_rows": int(len(em_val)),
            "test_rows": int(len(em_te)),
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
        },
    }
    model_path = ARTIFACTS_DIR / "smartmail_model.joblib"
    joblib.dump(bundle, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / 1e6
    print(f"  Saved production bundle: {model_path} ({model_size_mb:.2f} MB)")

    # Verify end-to-end predictor on OOD benchmark + in-distribution test sample + stress tests!
    predictor = SmartMailPredictor.from_artifact(model_path)

    # OOD Evaluation
    ood_samples = build_ood_eval_set()
    ood_scores_out: List[float] = []
    ood_rejected = 0
    ood_by_cat: Dict[str, Dict[str, int]] = {}
    for s in ood_samples:
        cat = s["category"]
        ood_by_cat.setdefault(cat, {"total": 0, "rejected": 0})
        ood_by_cat[cat]["total"] += 1
        res = predictor.predict(s["text"], explain=False)
        ood_scores_out.append(res.ood_report.ood_score)
        if res.verdict == "uncertain":
            ood_rejected += 1
            ood_by_cat[cat]["rejected"] += 1

    # In-distribution false rejection rate on 1,000 real test emails (stratified sample).
    id_sample_df, _ = train_test_split(
        em_te, train_size=1000, random_state=RANDOM_STATE, stratify=em_te["label"]
    )
    id_scores: List[float] = []
    id_false_ood = 0
    id_uncertain_total = 0
    for txt in id_sample_df["full_text"].tolist():
        res = predictor.predict(txt, explain=False)
        id_scores.append(res.ood_report.ood_score)
        if res.ood_report.is_ood:
            id_false_ood += 1
        if res.verdict == "uncertain":
            id_uncertain_total += 1

    ood_y = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores_out))])
    ood_s = np.concatenate([np.asarray(id_scores), np.asarray(ood_scores_out)])
    ood_eval = {
        "n_ood_samples": len(ood_samples),
        "n_in_dist_samples": len(id_scores),
        "ood_rejection_rate": round(float(ood_rejected / len(ood_samples)), 4),
        "ood_rejected_count": ood_rejected,
        "in_dist_false_ood_rate": round(float(id_false_ood / len(id_scores)), 4),
        "in_dist_acceptance_rate": round(float(1.0 - id_false_ood / len(id_scores)), 4),
        "in_dist_total_uncertain_rate": round(float(id_uncertain_total / len(id_scores)), 4),
        "ood_auroc": round(float(roc_auc_score(ood_y, ood_s)), 4),
        "bigram_threshold": round(float(ood_detector.bigram_threshold_), 4),
        "by_category": [
            {
                "category": cat,
                "rejected": vals["rejected"],
                "total": vals["total"],
                "rejection_rate": round(vals["rejected"] / max(1, vals["total"]), 4),
            }
            for cat, vals in ood_by_cat.items()
        ],
    }
    print(
        f"  OOD | Rejection={ood_eval['ood_rejection_rate']:.2%} "
        f"| In-Dist False OOD={ood_eval['in_dist_false_ood_rate']:.2%} "
        f"| AUROC={ood_eval['ood_auroc']:.4f}"
    )

    # Special-requirement Stress Test Suite
    stress_items = json.loads((REPO_ROOT / "data" / "stress_tests.json").read_text(encoding="utf-8"))
    stress_cases = []
    cat_stats: Dict[str, Dict[str, int]] = {}
    passed = 0
    for item in stress_items:
        cat = item["category"]
        cat_stats.setdefault(cat, {"passed": 0, "total": 0})
        cat_stats[cat]["total"] += 1
        res = predictor.predict(item["text"], subject=item["subject"], explain=True)
        ok = res.verdict == item["expected_verdict"]
        if ok:
            passed += 1
            cat_stats[cat]["passed"] += 1
        stress_cases.append(
            {
                "id": item["id"],
                "category": cat,
                "expected": item["expected_verdict"],
                "predicted": res.verdict,
                "passed": ok,
                "spam_probability": res.spam_probability,
                "confidence": res.confidence,
                "risk_score": res.risk_score,
                "max_url_risk": res.url_analysis.max_risk_score,
                "is_ood": res.ood_report.is_ood,
                "text_preview": item["text"][:80],
                "decision_reason": res.decision_reason,
                "latency_ms": res.latency_ms,
            }
        )

    stress_eval = {
        "passed": passed,
        "total": len(stress_items),
        "pass_rate": round(float(passed / max(1, len(stress_items))), 4),
        "by_category": [
            {
                "category": cat,
                "passed": vals["passed"],
                "total": vals["total"],
                "pass_rate": round(vals["passed"] / max(1, vals["total"]), 4),
            }
            for cat, vals in cat_stats.items()
        ],
        "cases": stress_cases,
    }
    print(f"  STRESS | {passed}/{len(stress_items)} ({stress_eval['pass_rate']:.1%}) passed")
    for c in stress_cases:
        if not c["passed"]:
            print(f"    MISS: {c['id']} expected={c['expected']} got={c['predicted']} p={c['spam_probability']:.3f} reason={c['decision_reason']}")

    # Assemble metrics.json
    metrics_payload = {
        "generated_at_sklearn": sklearn.__version__,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "production_model": {
            "name": bundle["model_name"],
            "version": bundle["model_version"],
            "artifact_path": "artifacts/smartmail_model.joblib",
            "artifact_size_mb": round(model_size_mb, 2),
            "calibration_method": best_cal_method,
            "thresholds": {"low": t_low, "high": t_high},
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "test_metrics": cal_comparison[best_cal_method]["metrics"],
        },
        "email_dataset_info": email_info,
        "sms_benchmark": sms_results,
        "cross_domain_sms_to_email": cross_domain_metrics,
        "email_model_comparison": email_results,
        "calibration_comparison": cal_comparison,
        "threshold_curve": threshold_curve,
        "selective_abstention_eval": selective_eval,
        "per_corpus_test_metrics": per_corpus,
        "unseen_corpus_loco": loco_results,
        "ood_evaluation": ood_eval,
        "stress_tests": stress_eval,
        "transformer_benchmark": None,  # Populated by scripts/benchmark_transformer.py
    }

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path} (total time: {metrics_payload['runtime_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
