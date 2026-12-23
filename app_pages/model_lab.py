"""Model lab, calibration, OOD performance, stress-test audit, and API docs."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import load_audit, load_metrics

st.title("Model lab & benchmarks", icon=":material/analytics:")
st.caption(
    "Leak-free evaluation across SMS data, seven real email corpora, cross-domain transfer, "
    "unseen email formats, confidence calibration, OOD rejection, and curated stress tests."
)

metrics = load_metrics()
audit = load_audit()

if metrics is None:
    st.error("Benchmark results (`artifacts/metrics.json`) not found. Run `python scripts/train_and_eval.py`.")
    st.stop()

prod = metrics["production_model"]
tm = prod["test_metrics"]
ood = metrics["ood_evaluation"]
sel = metrics["selective_abstention_eval"]
st_eval = metrics["stress_tests"]

# Top KPI summary row.
with st.container(horizontal=True):
    st.metric("Real email F1", f"{tm['f1']:.4f}", border=True)
    st.metric("PR-AUC", f"{tm['pr_auc']:.4f}", border=True)
    st.metric("False positive rate", f"{tm['fpr']:.2%}", border=True)
    st.metric("Calibrated Brier", f"{tm['brier']:.4f}", border=True)
    st.metric("OOD rejection", f"{ood['ood_rejection_rate']:.1%}", border=True)
    st.metric("Stress tests", f"{st_eval['passed']}/{st_eval['total']}", border=True)

tab_compare, tab_cal, tab_audit, tab_ood, tab_api = st.tabs(
    [
        "Model comparison",
        "Calibration & thresholds",
        "Legacy audit & domain shift",
        "OOD & stress tests",
        "FastAPI docs",
    ]
)

with tab_compare:
    st.subheader("Real multi-corpus email benchmark", icon=":material/leaderboard:")
    em_info = metrics["email_dataset_info"]
    st.caption(
        f"Source: `{em_info['source']}` · Train: {em_info['train_rows']:,} · "
        f"Calibration val: {em_info['val_calibration_rows']:,} · Held-out test: {em_info['test_rows']:,} "
        f"({em_info['exact_overlap_removed_from_test']} exact overlaps removed)."
    )

    rows = list(metrics["email_model_comparison"])
    # Include cross-domain SMS->Email row and Transformer benchmark (if run).
    xd = dict(metrics["cross_domain_sms_to_email"])
    rows.append(xd)
    tb = metrics.get("transformer_benchmark")
    if tb:
        rows.append(tb["metrics"])

    cdf = pd.DataFrame(rows)
    show_cols = ["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "fpr", "brier", "ece"]
    show_cols = [c for c in show_cols if c in cdf.columns]
    st.dataframe(
        cdf[show_cols].sort_values("f1", ascending=False),
        hide_index=True,
        column_config={
            "model": st.column_config.TextColumn("Model", width="large"),
            "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "f1": st.column_config.NumberColumn("F1", format="%.4f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "fpr": st.column_config.NumberColumn("FPR", format="percent"),
            "brier": st.column_config.NumberColumn("Brier", format="%.4f"),
            "ece": st.column_config.NumberColumn("ECE", format="%.4f"),
        },
    )

    # Bar chart comparing F1 & PR-AUC.
    melt_df = cdf[["model", "f1", "pr_auc"]].melt(id_vars="model", var_name="Metric", value_name="Score")
    chart = (
        alt.Chart(melt_df)
        .mark_bar()
        .encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            y=alt.Y("model:N", sort="-x", title=None),
            color=alt.Color("Metric:N", legend=alt.Legend(orient="bottom")),
            yOffset="Metric:N",
            tooltip=["model:N", "Metric:N", "Score:Q"],
        )
        .properties(height=max(260, 32 * len(cdf)))
    )
    st.altair_chart(chart)

    if tb:
        with st.container(border=True):
            st.markdown(f"**Transformer benchmark note** — `{tb['model_name']}`")
            st.caption(
                f"Fine-tuned on {tb['train_rows']:,} stratified emails for {tb['epochs']} epoch(s) "
                f"({tb['device']}, max_length={tb['max_length']}, train time {tb['train_seconds']:.0f}s) "
                f"and evaluated on the same held-out test set ({tb['metrics']['n_samples']:,} emails). "
                f"Inference latency: `{tb['inference_ms_per_msg']:.2f} ms/email`."
            )

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.subheader("Per-corpus performance (held-out test)")
        pc_df = pd.DataFrame(metrics["per_corpus_test_metrics"])
        st.dataframe(
            pc_df[["corpus", "n_samples", "precision", "recall", "f1", "pr_auc", "fpr"]],
            hide_index=True,
            column_config={
                "corpus": "Corpus",
                "n_samples": "Test rows",
                "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                "fpr": st.column_config.NumberColumn("FPR", format="percent"),
            },
        )
    with col_c2:
        st.subheader("Unseen email format (leave-one-corpus-out)")
        loco_df = pd.DataFrame(metrics["unseen_corpus_loco"])
        st.dataframe(
            loco_df[["heldout_corpus", "n_samples", "precision", "recall", "f1", "pr_auc", "fpr"]],
            hide_index=True,
            column_config={
                "heldout_corpus": "Held-out corpus",
                "n_samples": "Test rows",
                "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                "fpr": st.column_config.NumberColumn("FPR", format="percent"),
            },
        )
        st.caption("Each corpus was completely excluded from training to measure generalization to unseen email formats.")

    st.subheader("Initial SMS benchmark (deduplicated)")
    sms_df = pd.DataFrame(metrics["sms_benchmark"])
    st.dataframe(
        sms_df[["model", "precision", "recall", "f1", "pr_auc", "fpr"]],
        hide_index=True,
        column_config={
            "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "f1": st.column_config.NumberColumn("F1", format="%.4f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "fpr": st.column_config.NumberColumn("FPR", format="percent"),
        },
    )

with tab_cal:
    st.subheader("Probability calibration comparison", icon=":material/tune:")
    cal = metrics["calibration_comparison"]
    cal_rows = [
        {"Method": k.capitalize(), **v["metrics"]}
        for k, v in cal.items()
    ]
    st.dataframe(
        pd.DataFrame(cal_rows)[["Method", "brier", "log_loss", "ece", "f1", "pr_auc", "fpr"]],
        hide_index=True,
        column_config={
            "brier": st.column_config.NumberColumn("Brier score", format="%.4f"),
            "log_loss": st.column_config.NumberColumn("Log loss", format="%.4f"),
            "ece": st.column_config.NumberColumn("ECE (10-bin)", format="%.4f"),
            "f1": st.column_config.NumberColumn("F1", format="%.4f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "fpr": st.column_config.NumberColumn("FPR", format="percent"),
        },
    )

    col_rel, col_cm = st.columns(2)
    with col_rel:
        st.markdown("**Reliability diagram (predicted vs actual spam rate)**")
        rel_rows = []
        for meth in ("uncalibrated", "sigmoid", "isotonic"):
            for pt in cal[meth]["reliability_curve"]:
                rel_rows.append({"Method": meth.capitalize(), **pt})
        rel_df = pd.DataFrame(rel_rows)
        diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
        diag = alt.Chart(diag_df).mark_line(strokeDash=[5, 5], color="#94A3B8").encode(x="x:Q", y="y:Q")
        curves = (
            alt.Chart(rel_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("mean_pred:Q", title="Mean predicted probability", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("frac_pos:Q", title="Observed spam fraction", scale=alt.Scale(domain=[0, 1])),
                color="Method:N",
                tooltip=["Method:N", "bin:N", "mean_pred:Q", "frac_pos:Q", "count:Q"],
            )
        )
        st.altair_chart((diag + curves).properties(height=300))

    with col_cm:
        st.markdown("**Held-out test confusion matrix (threshold 0.50)**")
        cm = tm["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "Legitimate", "Predicted": "Legitimate", "Count": cm[0][0]},
                {"Actual": "Legitimate", "Predicted": "Spam / Phishing", "Count": cm[0][1]},
                {"Actual": "Spam / Phishing", "Predicted": "Legitimate", "Count": cm[1][0]},
                {"Actual": "Spam / Phishing", "Predicted": "Spam / Phishing", "Count": cm[1][1]},
            ]
        )
        heat = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted label"),
                y=alt.Y("Actual:N", title="Actual label"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["Actual:N", "Predicted:N", "Count:Q"],
            )
            .properties(height=240)
        )
        labels = heat.mark_text(fontSize=16, fontWeight="bold").encode(
            text="Count:Q",
            color=alt.condition(alt.datum.Count > (cm[0][0] + cm[1][1]) / 3, alt.value("white"), alt.value("#0F172A")),
        )
        st.altair_chart(heat + labels)
        st.caption(
            f"Selective abstention band `{sel['thresholds']['low']:.2f}–{sel['thresholds']['high']:.2f}`: "
            f"**{sel['coverage']:.1%}** coverage, **{sel['selective_f1']:.4f}** selective F1, "
            f"**{sel['selective_fpr']:.2%}** selective FPR ({sel['abstained_count']} uncertain emails deferred)."
        )

    st.subheader("Decision threshold tradeoff")
    tc_df = pd.DataFrame(metrics["threshold_curve"])
    tc_melt = tc_df.melt(id_vars="threshold", var_name="Metric", value_name="Value")
    tc_chart = (
        alt.Chart(tc_melt)
        .mark_line(point=True)
        .encode(
            x=alt.X("threshold:Q", title="Spam probability threshold"),
            y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title="Score / rate"),
            color="Metric:N",
            tooltip=["threshold:Q", "Metric:N", "Value:Q"],
        )
        .properties(height=260)
    )
    st.altair_chart(tc_chart)

with tab_audit:
    st.subheader("Stage 1 audit: legacy SMS model weaknesses", icon=":material/fact_check:")
    if audit:
        with st.container(horizontal=True):
            st.metric("SMS duplicate rows", str(audit["sms_dataset"]["normalized_duplicates"]), border=True)
            st.metric(
                "Leaked test rows (naive split)",
                f"{audit['sms_dataset']['leaked_test_rows_in_naive_split']} / {audit['legacy_sms_eval_naive_split']['n_test']}",
                border=True,
            )
            st.metric(
                "Legacy SMS median length",
                f"{audit['sms_dataset']['char_length_median']:.0f} chars",
                border=True,
            )
            st.metric(
                "Real email median length",
                f"{metrics['email_dataset_info']['median_char_length']:.0f} chars",
                border=True,
            )

        st.markdown("**Documented weaknesses found in the original repository**")
        for wk in audit["key_weaknesses"]:
            st.write(f"- {wk}")

        if audit.get("legacy_cross_domain_email_eval"):
            lxd = audit["legacy_cross_domain_email_eval"]
            comp_df = pd.DataFrame(
                [
                    {
                        "Evaluation": "Legacy SMS-only on naive SMS split",
                        "Precision": audit["legacy_sms_eval_naive_split"]["precision"],
                        "Recall": audit["legacy_sms_eval_naive_split"]["recall"],
                        "F1": audit["legacy_sms_eval_naive_split"]["f1"],
                        "PR-AUC": audit["legacy_sms_eval_naive_split"]["pr_auc"],
                        "FPR": audit["legacy_sms_eval_naive_split"]["fpr"],
                    },
                    {
                        "Evaluation": "Legacy SMS-only on real emails (domain shift)",
                        "Precision": lxd["precision"],
                        "Recall": lxd["recall"],
                        "F1": lxd["f1"],
                        "PR-AUC": lxd["pr_auc"],
                        "FPR": lxd["fpr"],
                    },
                    {
                        "Evaluation": f"{prod['name']} on real emails",
                        "Precision": tm["precision"],
                        "Recall": tm["recall"],
                        "F1": tm["f1"],
                        "PR-AUC": tm["pr_auc"],
                        "FPR": tm["fpr"],
                    },
                ]
            )
            st.dataframe(
                comp_df,
                hide_index=True,
                column_config={
                    "Precision": st.column_config.NumberColumn(format="%.4f"),
                    "Recall": st.column_config.NumberColumn(format="%.4f"),
                    "F1": st.column_config.NumberColumn(format="%.4f"),
                    "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "FPR": st.column_config.NumberColumn(format="percent"),
                },
            )
    else:
        st.info("Run `python scripts/audit_legacy.py` to populate Stage 1 audit findings.")

with tab_ood:
    st.subheader("Out-of-distribution & gibberish rejection", icon=":material/shield:")
    with st.container(horizontal=True):
        st.metric("OOD rejection rate", f"{ood['ood_rejection_rate']:.1%}", border=True)
        st.metric("OOD AUROC", f"{ood['ood_auroc']:.4f}", border=True)
        st.metric("In-dist false OOD rate", f"{ood['in_dist_false_ood_rate']:.2%}", border=True)
        st.metric("Learned bigram cutoff", f"{ood['bigram_threshold']:.2f}", border=True)

    st.dataframe(
        pd.DataFrame(ood["by_category"]),
        hide_index=True,
        column_config={
            "category": "OOD category",
            "rejected": "Abstained",
            "total": "Total",
            "rejection_rate": st.column_config.NumberColumn("Rejection rate", format="percent"),
        },
    )

    st.subheader("Curated stress-test suite", icon=":material/checklist:")
    st.caption(
        f"SmartMail AI passed **{st_eval['passed']} / {st_eval['total']} ({st_eval['pass_rate']:.1%})** "
        f"vs legacy baseline **{audit['legacy_stress_test']['passed']} / {audit['legacy_stress_test']['total']}**."
        if audit
        else f"SmartMail AI passed **{st_eval['passed']} / {st_eval['total']} ({st_eval['pass_rate']:.1%})**."
    )
    st.dataframe(
        pd.DataFrame(st_eval["by_category"]),
        hide_index=True,
        column_config={
            "category": "Category",
            "passed": "Passed",
            "total": "Total",
            "pass_rate": st.column_config.NumberColumn("Pass rate", format="percent"),
        },
    )
    with st.expander("Inspect all individual stress-test cases"):
        st.dataframe(
            pd.DataFrame(st_eval["cases"])[
                ["id", "category", "expected", "predicted", "passed", "spam_probability", "risk_score", "max_url_risk", "is_ood", "decision_reason"]
            ],
            hide_index=True,
            column_config={
                "spam_probability": st.column_config.NumberColumn("Spam prob.", format="percent"),
                "passed": st.column_config.CheckboxColumn("Pass"),
                "is_ood": st.column_config.CheckboxColumn("OOD"),
            },
        )

with tab_api:
    st.subheader("Prediction REST API (FastAPI)", icon=":material/api:")
    st.write("Start the FastAPI service alongside Streamlit:")
    st.code("uvicorn api.main:app --reload --port 8000", language="bash")
    st.markdown("**Available endpoints**")
    st.table(
        {
            "GET /health": "Service liveness, model version, calibration method, threshold profiles",
            "GET /model-info": "Benchmark metrics, OOD rejection stats, and stress-test summary",
            "POST /predict": "Classify one message with calibrated probability, indicators, and URL risk analysis",
            "POST /predict/eml": "Upload and analyze a Gmail .eml or raw RFC 5322 .txt email (headers, SPF/DKIM/DMARC, attachments, HTML links)",
            "POST /predict/batch": "Classify up to 100 messages in a single request",
            "GET /docs": "Interactive OpenAPI / Swagger UI",
        },
        border="horizontal",
        width="content",
    )
    st.markdown("**Example `curl` request**")
    st.code(
        'curl -X POST "http://127.0.0.1:8000/predict" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        '  -d \'{"subject": "Urgent alert", "text": "Verify at http://paypa1-secure.xyz/login", "profile": "balanced"}\'',
        language="bash",
    )
