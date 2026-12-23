"""Primary SmartMail AI email analyzer page."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import load_predictor
from smartmail.email_parser import (
    looks_like_raw_email,
    parse_eml_bytes,
    parse_raw_email_text,
)
from smartmail.samples import EXAMPLE_MESSAGES

st.title("SmartMail AI email analyzer", icon=":material/mark_email_read:")
st.caption(
    "Paste an email or message to receive a calibrated spam, legitimate, or uncertain verdict, "
    "suspicious indicator breakdown, and static phishing link inspection."
)

predictor = load_predictor()
if predictor is None:
    st.error(
        "Trained model artifact (`artifacts/smartmail_model.joblib`) not found. "
        "Run `python scripts/train_and_eval.py` first.",
        icon=":material/error:",
    )
    st.stop()

# Session state defaults.
if "email_subject" not in st.session_state:
    st.session_state.email_subject = ""
if "email_body" not in st.session_state:
    st.session_state.email_body = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def _apply_example(ex_id: str) -> None:
    for ex in EXAMPLE_MESSAGES:
        if ex["id"] == ex_id:
            st.session_state.email_subject = ex["subject"]
            st.session_state.email_body = ex["body"]
            st.session_state.last_result = predictor.predict(
                text=ex["body"],
                subject=ex["subject"],
                profile=st.session_state.get("sensitivity_profile", "balanced"),
                explain=True,
            )
            break


def _clear_inputs() -> None:
    st.session_state.email_subject = ""
    st.session_state.email_body = ""
    st.session_state.last_result = None


# Quick example picker.
with st.container(border=True):
    st.markdown("**Try a curated test case**")
    with st.container(horizontal=True):
        for ex in EXAMPLE_MESSAGES:
            st.button(
                ex["label"],
                key=f"ex_{ex['id']}",
                on_click=_apply_example,
                args=(ex["id"],),
                type="tertiary",
            )

# Main input card.
with st.container(border=True):
    mode_col, prof_col = st.columns([1.4, 1.3], vertical_alignment="bottom")
    with mode_col:
        input_mode = st.segmented_control(
            "Input source",
            options=["paste", "gmail_file"],
            format_func=lambda v: "Paste message" if v == "paste" else "Upload Gmail (.eml / .txt)",
            default="paste",
            key="analyze_input_mode",
        ) or "paste"
    with prof_col:
        profile = st.segmented_control(
            "Decision sensitivity",
            options=["low_fp", "balanced", "strict"],
            format_func=lambda v: {
                "low_fp": "Low false positive",
                "balanced": "Balanced",
                "strict": "Strict security",
            }[v],
            default="balanced",
            key="sensitivity_profile",
        ) or "balanced"

    uploaded_eml = None
    subject = ""
    body = ""
    if input_mode == "paste":
        subject = st.text_input(
            "Subject (optional)",
            key="email_subject",
            placeholder="e.g., URGENT: Your account requires verification",
        )
        body = st.text_area(
            "Email body, message, or raw Gmail 'Show original' text",
            height=190,
            key="email_body",
            placeholder="Paste plain text, HTML, or raw RFC 5322 email source (with headers) here...",
        )
        analyze_label = "Analyze message"
    else:
        st.caption(
            "Export from Google Gmail: open the email -> click **⋮ (More)** -> **Download message** (`.eml`) "
            "or **Show original** -> **Download original**. Parsed strictly in memory; attachments are never saved or executed."
        )
        uploaded_eml = st.file_uploader(
            "Upload exported Gmail file (.eml or .txt)",
            type=["eml", "txt", "msg"],
            key="gmail_eml_uploader",
        )
        analyze_label = "Analyze uploaded email"

    with st.container(horizontal=True):
        analyze_clicked = st.button(
            analyze_label,
            type="primary",
            icon=":material/search_check:",
        )
        st.button(
            "Clear",
            icon=":material/delete_sweep:",
            on_click=_clear_inputs,
        )

if analyze_clicked:
    if input_mode == "gmail_file":
        if uploaded_eml is None:
            st.warning("Please upload a `.eml` or `.txt` file exported from Gmail first.", icon=":material/warning:")
        else:
            raw_bytes = uploaded_eml.getvalue()
            if len(raw_bytes) > 10 * 1024 * 1024:
                st.error("File exceeds the 10 MB upload limit.", icon=":material/error:")
            else:
                parsed = parse_eml_bytes(raw_bytes, filename=uploaded_eml.name)
                st.session_state.last_result = predictor.predict_parsed_email(
                    parsed, profile=profile, explain=True
                )
    elif looks_like_raw_email(body):
        parsed = parse_raw_email_text(body, filename="pasted_original.eml")
        st.session_state.last_result = predictor.predict_parsed_email(
            parsed, profile=profile, explain=True
        )
    else:
        st.session_state.last_result = predictor.predict(
            text=body,
            subject=subject,
            profile=profile,
            explain=True,
        )

result = st.session_state.last_result
if result is None:
    st.info(
        "Paste an email above and click **Analyze message**, or select any curated test case "
        "to inspect spam, phishing links, obfuscation, short messages, gibberish, and legitimate mail.",
        icon=":material/info:",
    )
    st.stop()

# Verdict header card.
verdict_style = {
    "spam": ("error", ":material/gpp_bad:", "red", "Spam / phishing"),
    "legitimate": ("success", ":material/verified_user:", "green", "Legitimate"),
    "uncertain": ("warning", ":material/help:", "orange", "Uncertain — manual review"),
}
alert_fn_name, icon, badge_color, verdict_label = verdict_style[result.verdict]

with st.container(border=True):
    top_left, top_right = st.columns([2.2, 1.0], vertical_alignment="center")
    with top_left:
        st.badge(verdict_label, icon=icon, color=badge_color)
        st.subheader(result.label_display)
        st.write(result.decision_reason)
    with top_right:
        st.caption(
            f"Model: **{result.model_name}**  \n"
            f"Calibration: `{result.calibration_method}`  \n"
            f"Thresholds: `{result.thresholds['low']:.0%}` / `{result.thresholds['high']:.0%}`  \n"
            f"Latency: `{result.latency_ms:.1f} ms`"
        )

    with st.container(horizontal=True):
        st.metric(
            "Spam probability (calibrated)",
            f"{result.spam_probability:.1%}",
            border=True,
        )
        st.metric(
            "Confidence",
            f"{result.confidence:.1%}",
            border=True,
        )
        st.metric(
            "Risk score",
            f"{result.risk_score} / 100",
            border=True,
        )
        st.metric(
            "Links found",
            str(result.url_analysis.url_count),
            delta=(
                f"{result.url_analysis.high_risk_count} high-risk"
                if result.url_analysis.high_risk_count > 0
                else "No high-risk links"
            ),
            delta_color="inverse" if result.url_analysis.high_risk_count > 0 else "off",
            border=True,
        )

    st.caption("Calibrated spam / phishing probability scale")
    st.progress(result.spam_probability)

    if result.warnings:
        for w in result.warnings:
            st.caption(f":material/cleaning_services: {w}")

# Indicators + feature contributions side by side.
col_ind, col_feat = st.columns([1.05, 1.0], gap="medium")

with col_ind:
    with st.container(border=True, height="stretch"):
        st.subheader("Suspicious indicators & explanations", icon=":material/warning:")
        if not result.indicators:
            st.success(
                "No suspicious phishing, obfuscation, urgency, or link-risk indicators detected.",
                icon=":material/check_circle:",
            )
        else:
            sev_color = {
                "critical": "red",
                "high": "orange",
                "medium": "yellow",
                "low": "blue",
                "info": "gray",
            }
            for ind in result.indicators:
                with st.container(border=True):
                    head_l, head_r = st.columns([3, 1], vertical_alignment="center")
                    with head_l:
                        st.markdown(f"**{ind.title}**")
                    with head_r:
                        st.badge(ind.severity.capitalize(), color=sev_color.get(ind.severity, "gray"))
                    st.caption(ind.detail)
                    if ind.evidence:
                        st.caption("Evidence: " + ", ".join(f"`{ev}`" for ev in ind.evidence))

with col_feat:
    with st.container(border=True, height="stretch"):
        st.subheader("Model feature contributions", icon=":material/bar_chart:")
        st.caption("Exact linear contributions pushing toward spam (positive) or legitimate (negative).")
        if not result.top_features:
            st.caption("No matched linear features to plot for this input.")
        else:
            fdf = pd.DataFrame([fc.to_dict() for fc in result.top_features])
            chart = (
                alt.Chart(fdf)
                .mark_bar()
                .encode(
                    x=alt.X("contribution:Q", title="Contribution (spam → positive)"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    color=alt.Color(
                        "direction:N",
                        scale=alt.Scale(
                            domain=["spam", "legitimate"],
                            range=["#C62828", "#15803D"],
                        ),
                        legend=alt.Legend(title="Direction", orient="bottom"),
                    ),
                    tooltip=["feature:N", "source:N", "direction:N", "contribution:Q"],
                )
                .properties(height=max(240, 26 * len(fdf)))
            )
            st.altair_chart(chart)

# Email header & authentication section (only shown for .eml / raw RFC 5322 inputs).
if result.email_headers:
    hdr = result.email_headers
    with st.container(border=True):
        st.subheader("Email headers, authentication & attachments", icon=":material/mail_lock:")
        auth = hdr.get("auth_results") or {}
        if auth:
            with st.container(horizontal=True):
                for mech in ("spf", "dkim", "dmarc"):
                    val = auth.get(mech, "missing")
                    color = "green" if val == "pass" else ("red" if val in {"fail", "permerror"} else ("orange" if val == "softfail" else "gray"))
                    st.badge(f"{mech.upper()}: {val}", color=color)
        else:
            st.caption("No `Authentication-Results` or `Received-SPF` headers present in this file.")

        st.table(
            {
                "File": hdr.get("filename") or "—",
                "From": hdr.get("from") or "—",
                "To": hdr.get("to") or "—",
                "Subject": hdr.get("subject") or "—",
                "Date": hdr.get("date") or "—",
                "Reply-To": hdr.get("reply_to") or "—",
                "Return-Path": hdr.get("return_path") or "—",
                "Header risk score": f"{hdr.get('header_risk_score', 0)} / 100",
            },
            border="horizontal",
            width="content",
        )
        atts = hdr.get("attachments") or []
        if atts:
            st.markdown("**Attachment metadata (never opened or executed)**")
            adf = pd.DataFrame(
                [
                    {
                        "Filename": a["filename"],
                        "Type": a["content_type"],
                        "Size (bytes)": a["size_bytes"],
                        "Risky": a["is_risky"],
                        "Severity": a["severity"].capitalize(),
                        "Reason": a["risk_reason"] or "Standard attachment type.",
                    }
                    for a in atts
                ]
            )
            st.dataframe(
                adf,
                hide_index=True,
                column_config={
                    "Risky": st.column_config.CheckboxColumn("Risky"),
                },
            )

# URL / Phishing link analysis section.
with st.container(border=True):
    st.subheader("Link & phishing URL inspection", icon=":material/link:")
    if result.url_analysis.url_count == 0:
        st.caption("No URLs detected in this message.")
    else:
        st.caption(
            "Links are **defanged** (`hxxp`, `[.]`) for safety and analyzed purely statically — no network requests are made."
        )
        url_rows = [
            {
                "Defanged URL": f.defanged,
                "Domain": f.registrable_domain,
                "Risk level": f.risk_level.capitalize(),
                "Risk score": f.risk_score,
                "Mismatch": f.display_text_mismatch,
                "Findings": "; ".join(f.reasons) if f.reasons else "No suspicious link signals.",
            }
            for f in result.url_analysis.findings
        ]
        udf = pd.DataFrame(url_rows)
        st.dataframe(
            udf,
            hide_index=True,
            column_config={
                "Defanged URL": st.column_config.TextColumn("Defanged URL", width="large"),
                "Risk score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%d"),
                "Mismatch": st.column_config.CheckboxColumn("Href mismatch"),
                "Findings": st.column_config.TextColumn("Reasons", width="large"),
            },
        )

# Expandable diagnostics & API response.
with st.expander("Input quality & out-of-distribution (OOD) diagnostics", icon=":material/science:"):
    ood = result.ood_report
    with st.container(horizontal=True):
        st.metric("OOD score", f"{ood.ood_score:.2f}", border=True)
        st.metric("English bigram log-prob", f"{ood.avg_bigram_logp:.2f}", border=True)
        st.metric("Vocabulary coverage", f"{ood.vocab_coverage:.0%}", border=True)
        st.metric("Matched word features", str(ood.tfidf_known_terms), border=True)
    st.table(
        {
            "Alpha word count": str(ood.alpha_word_count),
            "Character count": str(ood.char_count),
            "Vowel ratio": f"{ood.vowel_ratio:.0%}",
            "Max consonant run": str(ood.max_consonant_run),
            "Keyboard-mash ratio": f"{ood.keyboard_mash_ratio:.0%}",
            "Non-Latin script ratio": f"{ood.non_latin_ratio:.0%}",
            "Flags": ", ".join(ood.flags) if ood.flags else "none",
        },
        border="horizontal",
        width="content",
    )
    if result.normalized_preview:
        st.caption("Normalized model input preview (sentinels & obfuscation decoding applied):")
        st.code(result.normalized_preview, language="text")

with st.expander("FastAPI-compatible JSON payload", icon=":material/code:"):
    st.json(result.to_dict())
