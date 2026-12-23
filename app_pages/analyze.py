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
from smartmail.gmail_client import (
    GmailClientError,
    build_authorization_url,
    create_signed_state,
    exchange_code_for_token,
    fetch_raw_message_bytes,
    get_profile_email,
    list_messages,
    load_gmail_oauth_config,
    revoke_token,
    verify_signed_state,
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
st.session_state.setdefault("email_subject", "")
st.session_state.setdefault("email_body", "")
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("gmail_access_token", None)
st.session_state.setdefault("gmail_user_email", "")
st.session_state.setdefault("gmail_messages", [])
st.session_state.setdefault("gmail_last_query", None)
st.session_state.setdefault("gmail_oauth_notice", None)

gmail_cfg = load_gmail_oauth_config(st.secrets if hasattr(st, "secrets") else None)

# Handle Google OAuth 2.0 redirect callback (?code=...&state=...) BEFORE rendering widgets.
_qp_keys = ("code", "state", "scope", "error", "error_description", "authuser", "prompt", "hd")
if "code" in st.query_params or "error" in st.query_params:
    oauth_err = st.query_params.get("error")
    oauth_code = st.query_params.get("code")
    oauth_state = st.query_params.get("state", "")
    # Clear sensitive redirect params immediately so reloads cannot replay a spent auth code.
    for _k in _qp_keys:
        if _k in st.query_params:
            del st.query_params[_k]

    if oauth_err:
        st.session_state["gmail_oauth_notice"] = ("error", f"Google sign-in was cancelled or denied (`{oauth_err}`).")
        st.session_state["analyze_input_mode"] = "gmail_oauth"
    elif gmail_cfg is None:
        st.session_state["gmail_oauth_notice"] = ("error", "Gmail OAuth credentials are not configured in Streamlit secrets.")
        st.session_state["analyze_input_mode"] = "gmail_oauth"
    elif not verify_signed_state(str(oauth_state), gmail_cfg.client_secret):
        st.session_state["gmail_oauth_notice"] = ("error", "OAuth security state check failed or expired. Please try connecting again.")
        st.session_state["analyze_input_mode"] = "gmail_oauth"
    elif oauth_code:
        try:
            tok = exchange_code_for_token(gmail_cfg, str(oauth_code))
            access_token = str(tok["access_token"])
            user_email = get_profile_email(access_token)
            st.session_state["gmail_access_token"] = access_token
            st.session_state["gmail_user_email"] = user_email
            st.session_state["gmail_messages"] = list_messages(access_token, query="in:inbox", max_results=20)
            st.session_state["gmail_last_query"] = "in:inbox"
            st.session_state["gmail_oauth_notice"] = ("success", f"Connected to **{user_email}** (read-only session).")
            st.session_state["analyze_input_mode"] = "gmail_oauth"
        except GmailClientError as exc:
            st.session_state["gmail_oauth_notice"] = ("error", str(exc))
            st.session_state["analyze_input_mode"] = "gmail_oauth"

if st.session_state.get("gmail_oauth_notice"):
    lvl, msg = st.session_state.pop("gmail_oauth_notice")
    if lvl == "success":
        st.success(msg, icon=":material/check_circle:")
    else:
        st.error(msg, icon=":material/error:")


def _disconnect_gmail() -> None:
    tok = st.session_state.get("gmail_access_token")
    if tok:
        revoke_token(tok)
    st.session_state["gmail_access_token"] = None
    st.session_state["gmail_user_email"] = ""
    st.session_state["gmail_messages"] = []
    st.session_state["gmail_last_query"] = None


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
    mode_col, prof_col = st.columns([1.65, 1.15], vertical_alignment="bottom")
    with mode_col:
        input_mode = st.segmented_control(
            "Input source",
            options=["paste", "gmail_file", "gmail_oauth"],
            format_func=lambda v: {
                "paste": "Paste message",
                "gmail_file": "Upload .eml / .txt",
                "gmail_oauth": "Connect Gmail",
            }[v],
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
    selected_gmail_id = None
    selected_gmail_label = ""
    subject = ""
    body = ""
    analyze_clicked = False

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
        with st.container(horizontal=True):
            analyze_clicked = st.button(
                "Analyze message",
                type="primary",
                icon=":material/search_check:",
            )
            st.button(
                "Clear",
                icon=":material/delete_sweep:",
                on_click=_clear_inputs,
            )

    elif input_mode == "gmail_file":
        st.caption(
            "Export from Google Gmail: open the email -> click **⋮ (More)** -> **Download message** (`.eml`) "
            "or **Show original** -> **Download original**. Parsed strictly in memory; attachments are never saved or executed."
        )
        uploaded_eml = st.file_uploader(
            "Upload exported Gmail file (.eml or .txt)",
            type=["eml", "txt", "msg"],
            key="gmail_eml_uploader",
        )
        with st.container(horizontal=True):
            analyze_clicked = st.button(
                "Analyze uploaded email",
                type="primary",
                icon=":material/search_check:",
            )
            st.button(
                "Clear",
                icon=":material/delete_sweep:",
                on_click=_clear_inputs,
            )

    else:
        access_token = st.session_state.get("gmail_access_token")
        if gmail_cfg is None:
            st.info(
                "Direct Gmail sign-in requires Google OAuth 2.0 credentials configured in Streamlit Secrets (`[gmail]`).",
                icon=":material/key:",
            )
            with st.expander("How to enable Connect Gmail (free Testing mode for up to 100 test users)"):
                st.markdown(
                    "1. Open [Google Cloud Console](https://console.cloud.google.com/) and enable the **Gmail API**.\n"
                    "2. Under **OAuth consent screen**, choose **External**, keep status in **Testing**, and add your Gmail address under **Test users**.\n"
                    "3. Under **Credentials -> Create credentials -> OAuth client ID**, choose **Web application** and add your app URL as an **Authorized redirect URI**.\n"
                    "4. Add the following to `.streamlit/secrets.toml` (local) or **Streamlit Cloud -> App Settings -> Secrets**:"
                )
                st.code(
                    '[gmail]\n'
                    'client_id = "YOUR_CLIENT_ID.apps.googleusercontent.com"\n'
                    'client_secret = "YOUR_CLIENT_SECRET"\n'
                    'redirect_uri = "https://spam-mail-prediction-o4z2fdkpev5nh6fel3ky7t.streamlit.app"',
                    language="toml",
                )
        elif not access_token:
            state = create_signed_state(gmail_cfg.client_secret)
            auth_url = build_authorization_url(gmail_cfg, state)
            st.caption(
                "Sign in with Google using **read-only** Gmail access (`gmail.readonly`). "
                "Your access token stays only in memory for this session and is never stored on disk."
            )
            st.link_button(
                "Connect Gmail (read-only)",
                url=auth_url,
                type="primary",
                icon=":material/mail:",
            )
        else:
            head_l, head_r = st.columns([2.5, 1], vertical_alignment="center")
            with head_l:
                st.badge(
                    f"Connected: {st.session_state.get('gmail_user_email') or 'Gmail'}",
                    icon=":material/verified:",
                    color="green",
                )
            with head_r:
                st.button(
                    "Disconnect Gmail",
                    icon=":material/logout:",
                    on_click=_disconnect_gmail,
                )

            f_col, q_col, n_col, b_col = st.columns([1.2, 1.8, 0.7, 0.8], vertical_alignment="bottom")
            with f_col:
                folder = st.selectbox(
                    "Folder",
                    options=["in:inbox", "in:spam", "in:anywhere"],
                    format_func=lambda q: {"in:inbox": "Inbox", "in:spam": "Spam", "in:anywhere": "All mail"}[q],
                    key="gmail_folder",
                )
            with q_col:
                custom_q = st.text_input(
                    "Filter (optional Gmail search)",
                    placeholder="e.g., subject:invoice OR newer_than:7d",
                    key="gmail_custom_query",
                )
            with n_col:
                max_n = st.number_input("Count", min_value=5, max_value=50, value=20, key="gmail_max_results")
            with b_col:
                refresh_clicked = st.button("Load mail", icon=":material/refresh:")

            effective_query = f"{folder} {custom_q.strip()}".strip() if custom_q.strip() else folder
            if refresh_clicked or st.session_state.get("gmail_last_query") != effective_query:
                try:
                    with st.spinner("Loading recent Gmail messages..."):
                        st.session_state["gmail_messages"] = list_messages(
                            access_token, query=effective_query, max_results=int(max_n)
                        )
                        st.session_state["gmail_last_query"] = effective_query
                except GmailClientError as exc:
                    st.error(str(exc), icon=":material/error:")
                    if "expired" in str(exc).lower():
                        _disconnect_gmail()

            msgs = st.session_state.get("gmail_messages") or []
            if not msgs:
                st.caption("No matching messages found in this folder.")
            else:
                mdf = pd.DataFrame(
                    [
                        {
                            "Subject": m.subject,
                            "From": m.sender,
                            "Date": m.date,
                            "Snippet": m.snippet[:120],
                        }
                        for m in msgs
                    ]
                )
                sel_event = st.dataframe(
                    mdf,
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="gmail_inbox_table",
                )
                sel_rows = sel_event.selection.rows if sel_event and sel_event.selection else []
                if sel_rows:
                    chosen = msgs[sel_rows[0]]
                    selected_gmail_id = chosen.message_id
                    selected_gmail_label = f"{chosen.subject} ({chosen.sender})"
                    st.caption(f"Selected: **{selected_gmail_label}**")
                else:
                    st.caption("Click any row in the table above to select an email.")

                with st.container(horizontal=True):
                    analyze_clicked = st.button(
                        "Analyze selected email",
                        type="primary",
                        icon=":material/search_check:",
                        disabled=selected_gmail_id is None,
                    )
                    st.button(
                        "Clear result",
                        icon=":material/delete_sweep:",
                        on_click=_clear_inputs,
                    )

if analyze_clicked:
    if input_mode == "gmail_oauth":
        access_token = st.session_state.get("gmail_access_token")
        if not access_token or not selected_gmail_id:
            st.warning("Select an email from your Gmail list first.", icon=":material/warning:")
        else:
            try:
                with st.spinner("Fetching raw email & scanning headers, links, and attachments..."):
                    raw_bytes = fetch_raw_message_bytes(access_token, selected_gmail_id)
                parsed = parse_eml_bytes(raw_bytes, filename=f"gmail_{selected_gmail_id}.eml")
                st.session_state.last_result = predictor.predict_parsed_email(
                    parsed, profile=profile, explain=True
                )
            except GmailClientError as exc:
                st.error(str(exc), icon=":material/error:")
    elif input_mode == "gmail_file":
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
