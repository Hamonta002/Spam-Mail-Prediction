"""Batch email scanner supporting pasted blocks or CSV uploads."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages.shared import load_predictor
from smartmail.email_parser import parse_eml_bytes, parse_mbox_bytes

st.title("Batch email scanner", icon=":material/stacks:")
st.caption(
    "Scan multiple emails or messages at once by uploading Gmail exports (`.eml` / Google Takeout `.mbox`), "
    "uploading a CSV file, or pasting messages separated by `---`."
)

predictor = load_predictor()
if predictor is None:
    st.error("Model artifact not found. Run `python scripts/train_and_eval.py` first.")
    st.stop()

with st.container(border=True):
    mode = st.segmented_control(
        "Input mode",
        options=["paste", "csv", "gmail"],
        format_func=lambda m: {
            "paste": "Paste messages",
            "csv": "Upload CSV",
            "gmail": "Upload Gmail (.eml / .mbox)",
        }[m],
        default="paste",
        key="batch_mode",
    ) or "paste"

    profile = st.segmented_control(
        "Decision sensitivity",
        options=["low_fp", "balanced", "strict"],
        format_func=lambda v: {
            "low_fp": "Low false positive",
            "balanced": "Balanced",
            "strict": "Strict security",
        }[v],
        default="balanced",
        key="batch_profile",
    ) or "balanced"

    messages: list[dict[str, str]] = []
    parsed_emails = []
    if mode == "paste":
        raw_batch = st.text_area(
            "Messages (separate each message with a line containing only ---)",
            height=200,
            value=(
                "Hi team, please review the updated project schedule before tomorrow's meeting.\n"
                "---\n"
                "URGENT: Verify your PayPal account now at http://paypa1-secure.xyz/login\n"
                "---\n"
                "asdfghjkl qwertyuiop zxcvbnm\n"
                "---\n"
                "ok"
            ),
        )
        blocks = [b.strip() for b in raw_batch.split("\n---\n") if b.strip()]
        messages = [{"subject": "", "text": b} for b in blocks[:200]]
    elif mode == "csv":
        uploaded = st.file_uploader("Upload CSV (must contain a `Message` or `text` column)", type=["csv"])
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            text_col = next(
                (c for c in df_in.columns if c.lower() in {"message", "text", "body", "email"}),
                None,
            )
            subj_col = next((c for c in df_in.columns if c.lower() == "subject"), None)
            if text_col is None:
                st.error(f"Could not find a text column. Available columns: {list(df_in.columns)}")
            else:
                max_rows = st.number_input("Maximum rows to scan", min_value=1, max_value=500, value=min(100, len(df_in)))
                subset = df_in.head(int(max_rows))
                messages = [
                    {
                        "subject": str(row[subj_col]) if subj_col and pd.notna(row[subj_col]) else "",
                        "text": str(row[text_col]) if pd.notna(row[text_col]) else "",
                    }
                    for _, row in subset.iterrows()
                ]
                st.caption(f"Loaded {len(messages)} message(s) from `{uploaded.name}`.")
    else:
        st.caption(
            "Upload one or more `.eml` files from **Gmail -> ⋮ -> Download message**, "
            "or a `.mbox` archive exported from **Google Takeout**."
        )
        max_mbox = st.number_input("Maximum emails to read from .mbox archive", min_value=1, max_value=500, value=100)
        gmail_files = st.file_uploader(
            "Upload Gmail .eml or .mbox file(s)",
            type=["eml", "mbox", "txt"],
            accept_multiple_files=True,
            key="batch_gmail_uploader",
        )
        if gmail_files:
            for gf in gmail_files:
                data = gf.getvalue()
                if gf.name.lower().endswith(".mbox"):
                    try:
                        parsed_emails.extend(parse_mbox_bytes(data, filename=gf.name, max_messages=int(max_mbox)))
                    except ValueError as exc:
                        st.error(str(exc))
                else:
                    parsed_emails.append(parse_eml_bytes(data, filename=gf.name))
            st.caption(f"Loaded {len(parsed_emails)} real email(s) for scanning.")

    scan_btn = st.button("Run batch scan", type="primary", icon=":material/play_arrow:")

if scan_btn and (messages or parsed_emails):
    rows = []
    progress = st.progress(0.0, text="Scanning messages...")
    if parsed_emails:
        total = len(parsed_emails)
        for i, pe in enumerate(parsed_emails, start=1):
            res = predictor.predict_parsed_email(pe, profile=profile, explain=False)
            auth = pe.auth_results
            auth_str = " / ".join(f"{k.upper()}:{v}" for k, v in auth.items()) if auth else "—"
            risky_atts = sum(1 for a in pe.attachments if a.is_risky)
            rows.append(
                {
                    "Source": pe.filename,
                    "From": pe.from_email or pe.from_header or "—",
                    "Auth": auth_str,
                    "Verdict": res.verdict.capitalize(),
                    "Spam probability": res.spam_probability,
                    "Confidence": res.confidence,
                    "Risk score": res.risk_score,
                    "URLs": res.url_analysis.url_count,
                    "High-risk URLs": res.url_analysis.high_risk_count,
                    "Risky attachments": risky_atts,
                    "OOD": res.ood_report.is_ood,
                    "Message preview": (pe.subject + " " + pe.analysis_text).strip()[:110],
                    "Reason": res.decision_reason,
                }
            )
            if i % max(1, total // 20) == 0 or i == total:
                progress.progress(i / total, text=f"Scanned {i}/{total} emails...")
    else:
        total = len(messages)
        for i, msg in enumerate(messages, start=1):
            res = predictor.predict(text=msg["text"], subject=msg["subject"], profile=profile, explain=False)
            rows.append(
                {
                    "Verdict": res.verdict.capitalize(),
                    "Spam probability": res.spam_probability,
                    "Confidence": res.confidence,
                    "Risk score": res.risk_score,
                    "URLs": res.url_analysis.url_count,
                    "High-risk URLs": res.url_analysis.high_risk_count,
                    "OOD": res.ood_report.is_ood,
                    "Message preview": (msg["subject"] + " " + msg["text"]).strip()[:110],
                    "Reason": res.decision_reason,
                }
            )
            if i % max(1, total // 20) == 0 or i == total:
                progress.progress(i / total, text=f"Scanned {i}/{total} messages...")
    progress.empty()

    out_df = pd.DataFrame(rows)
    st.session_state["batch_results_df"] = out_df

if "batch_results_df" in st.session_state:
    out_df = st.session_state["batch_results_df"]
    with st.container(horizontal=True):
        st.metric("Total scanned", str(len(out_df)), border=True)
        st.metric("Spam / phishing", str(int((out_df["Verdict"] == "Spam").sum())), border=True)
        st.metric("Legitimate", str(int((out_df["Verdict"] == "Legitimate").sum())), border=True)
        st.metric("Uncertain", str(int((out_df["Verdict"] == "Uncertain").sum())), border=True)
        st.metric("High-risk URLs", str(int((out_df["High-risk URLs"] > 0).sum())), border=True)

    with st.container(border=True):
        st.dataframe(
            out_df,
            hide_index=True,
            column_config={
                "Spam probability": st.column_config.NumberColumn("Spam prob.", format="percent"),
                "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
                "Risk score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
                "OOD": st.column_config.CheckboxColumn("OOD"),
            },
        )
        st.download_button(
            "Download CSV report",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="smartmail_batch_report.csv",
            mime="text/csv",
            icon=":material/download:",
        )
