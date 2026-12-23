"""Stage 1: Audit the existing SMS dataset (mail_data.csv) and legacy LinearSVC model.

Saves structured audit results to artifacts/audit.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(REPO_ROOT / "mail_data.csv")
    df["Message"] = df["Message"].fillna("").astype(str)
    df["norm_key"] = df["Message"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True)

    # Dataset stats
    total_rows = int(len(df))
    counts = df["Category"].value_counts().to_dict()
    exact_dups = int(df.duplicated(subset=["Category", "Message"]).sum())
    norm_dups = int(df.duplicated(subset=["norm_key"]).sum())
    conflicting = int((df.groupby("norm_key")["Category"].nunique() > 1).sum())
    lengths = df["Message"].str.len()
    url_count = int(df["Message"].str.contains(r"https?://|www\.", case=False, regex=True).sum())

    # Check leakage in the original naive 80/20 split (random_state=3, stratify=y)
    y_orig = (df["Category"] == "ham").astype(int)  # original repo used spam=0, ham=1
    x_tr, x_te, y_tr, y_te = train_test_split(
        df["Message"], y_orig, test_size=0.2, random_state=3, stratify=y_orig
    )
    tr_norm = set(x_tr.str.strip().str.lower().str.replace(r"\s+", " ", regex=True))
    te_norm = x_te.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    leaked_test_rows = int(te_norm.isin(tr_norm).sum())

    # Inspect legacy model
    legacy_path = REPO_ROOT / "advanced_spam_classifier.joblib"
    legacy_model = joblib.load(legacy_path)
    intercept = float(legacy_model.named_steps["clf"].intercept_[0])
    tfidf = legacy_model.named_steps["tfidf"]

    # Evaluate legacy model with standardized positive class = Spam (1)
    y_te_spam = (y_te == 0).astype(int)
    pred_orig = legacy_model.predict(x_te)
    pred_spam = (pred_orig == 0).astype(int)
    raw_score_ham = legacy_model.decision_function(x_te)
    raw_score_spam = -raw_score_ham

    cm = confusion_matrix(y_te_spam, pred_spam)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    # Also measure real-email cross-domain performance if parquet exists
    email_eval = None
    test_pq = REPO_ROOT / "data" / "raw" / "test.parquet"
    if test_pq.exists():
        edf = pd.read_parquet(test_pq)
        e_text = (edf["subject"].fillna("").astype(str) + " " + edf["text"].fillna("").astype(str)).str.strip()
        e_y = edf["label"].astype(int).to_numpy()
        e_pred = (legacy_model.predict(e_text) == 0).astype(int)
        e_score = -legacy_model.decision_function(e_text)
        ecm = confusion_matrix(e_y, e_pred)
        etn, efp, efn, etp = [int(v) for v in ecm.ravel()]
        email_eval = {
            "dataset": "seven-phishing-email-datasets/test.parquet",
            "n_samples": int(len(edf)),
            "accuracy": round(float(accuracy_score(e_y, e_pred)), 4),
            "precision": round(float(precision_score(e_y, e_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(e_y, e_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(e_y, e_pred, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(e_y, e_score)), 4),
            "fpr": round(float(efp / max(1, efp + etn)), 4),
            "confusion_matrix": [[etn, efp], [efn, etp]],
        }

    # Stress-test the legacy model on our curated edge cases
    stress_items = json.loads((REPO_ROOT / "data" / "stress_tests.json").read_text(encoding="utf-8"))
    probes = []
    passed = 0
    for item in stress_items:
        txt = f"{item['subject']} {item['text']}".strip()
        p_orig = int(legacy_model.predict([txt])[0])
        score_ham = float(legacy_model.decision_function([txt])[0])
        matched = int(tfidf.transform([txt]).nnz)
        verdict = "legitimate" if p_orig == 1 else "spam"
        ok = verdict == item["expected_verdict"]
        if ok:
            passed += 1
        probes.append(
            {
                "id": item["id"],
                "category": item["category"],
                "text_preview": item["text"][:80],
                "expected": item["expected_verdict"],
                "predicted": verdict,
                "raw_margin_ham": round(score_ham, 4),
                "matched_tfidf_terms": matched,
                "passed": ok,
            }
        )

    audit = {
        "sklearn_runtime_version": sklearn.__version__,
        "legacy_artifact": {
            "path": "advanced_spam_classifier.joblib",
            "pipeline_steps": str(legacy_model),
            "serialized_sklearn_version": "1.6.1",
            "label_convention": "inverted (spam=0, ham=1)",
            "has_probability_calibration": False,
            "has_ood_or_abstention": False,
            "has_url_analysis": False,
            "has_explainability": False,
            "linear_intercept_ham": round(intercept, 4),
            "zero_feature_default_verdict": "legitimate (ham)" if intercept > 0 else "spam",
        },
        "sms_dataset": {
            "path": "mail_data.csv",
            "total_rows": total_rows,
            "class_counts": counts,
            "spam_rate": round(float(counts.get("spam", 0) / total_rows), 4),
            "exact_duplicates": exact_dups,
            "normalized_duplicates": norm_dups,
            "conflicting_labels": conflicting,
            "leaked_test_rows_in_naive_split": leaked_test_rows,
            "leaked_test_fraction": round(float(leaked_test_rows / len(x_te)), 4),
            "char_length_min": int(lengths.min()),
            "char_length_median": float(lengths.median()),
            "char_length_p95": float(lengths.quantile(0.95)),
            "char_length_max": int(lengths.max()),
            "messages_with_urls": url_count,
            "url_fraction": round(float(url_count / total_rows), 4),
        },
        "legacy_sms_eval_naive_split": {
            "n_test": int(len(x_te)),
            "accuracy": round(float(accuracy_score(y_te_spam, pred_spam)), 4),
            "precision": round(float(precision_score(y_te_spam, pred_spam)), 4),
            "recall": round(float(recall_score(y_te_spam, pred_spam)), 4),
            "f1": round(float(f1_score(y_te_spam, pred_spam)), 4),
            "pr_auc": round(float(average_precision_score(y_te_spam, raw_score_spam)), 4),
            "fpr": round(float(fp / max(1, fp + tn)), 4),
            "confusion_matrix": [[tn, fp], [fn, tp]],
        },
        "legacy_cross_domain_email_eval": email_eval,
        "legacy_stress_test": {
            "passed": passed,
            "total": len(stress_items),
            "pass_rate": round(passed / max(1, len(stress_items)), 4),
            "cases": probes,
        },
        "key_weaknesses": [
            "SMS-only training data (median 61 chars, 2.0% URLs) fails to generalize to real emails (median 763 chars).",
            f"{norm_dups} duplicate messages ({norm_dups/total_rows:.1%}); naive split leaks {leaked_test_rows} of {len(x_te)} test rows ({leaked_test_rows/len(x_te):.1%}).",
            f"Positive LinearSVC intercept (+{intercept:.3f}) causes zero-feature inputs (gibberish, whitespace, symbols, leetspeak) to be predicted as Ham.",
            "No probability calibration, no 'uncertain' abstention state, and inverted class encoding (spam=0, ham=1).",
            "No Unicode/homoglyph/leetspeak normalization, no phishing URL analyzer, and no prediction explanations.",
            f"Serialized with scikit-learn 1.6.1 and loaded in {sklearn.__version__}, triggering InconsistentVersionWarning.",
        ],
    }

    out_path = ARTIFACTS_DIR / "audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved audit to {out_path}")
    print(f"Legacy naive SMS split: F1={audit['legacy_sms_eval_naive_split']['f1']:.4f}, "
          f"Recall={audit['legacy_sms_eval_naive_split']['recall']:.4f}, "
          f"Leaked={leaked_test_rows}/{len(x_te)}")
    if email_eval:
        print(f"Legacy SMS->Real Email: Acc={email_eval['accuracy']:.4f}, "
              f"Prec={email_eval['precision']:.4f}, Rec={email_eval['recall']:.4f}, "
              f"F1={email_eval['f1']:.4f}, PR-AUC={email_eval['pr_auc']:.4f}, FPR={email_eval['fpr']:.4f}")
    print(f"Legacy stress tests: {passed}/{len(stress_items)} passed")


if __name__ == "__main__":
    main()
