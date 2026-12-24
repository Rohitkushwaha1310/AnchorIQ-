"""
AnchorIQ — Autonomous Data Analysis & Predictive Machine Learning Platform
Streamlit Frontend — Editorial Minimalist Interface
"""

import io
import json
import os
import time
import uuid
import numpy as np
import pandas as pd
import requests
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

_env_path = Path(__file__).resolve().parent / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)
else:
    load_dotenv()


def _get_config(key: str, default: str = "") -> str:
    """Retrieve config from environment variables or Streamlit secrets."""
    val = os.getenv(key)
    if (not val or not str(val).strip()) and hasattr(st, "secrets"):
        try:
            val = st.secrets.get(key)
        except Exception:
            pass
    return str(val or default).strip()


API_URL = _get_config("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = _get_config("SUPABASE_URL", "").rstrip("/")
if SUPABASE_URL and not (SUPABASE_URL.startswith("http://") or SUPABASE_URL.startswith("https://")):
    SUPABASE_URL = f"https://{SUPABASE_URL}"
SUPABASE_ANON_KEY = _get_config("SUPABASE_ANON_KEY", "")
try:
    ANALYZE_TIMEOUT = int(_get_config("ANALYZE_TIMEOUT", "900"))
except (ValueError, TypeError):
    ANALYZE_TIMEOUT = 900

from services.inspection import inspect_dataset

from ui.style import (
    ACCENT,
    ACCENT_SOFT,
    BORDER,
    CAUTION,
    NEUTRAL_CHIP,
    PAGE_BG,
    PRIMARY_TEXT,
    SECONDARY_TEXT,
    SIDEBAR_BG,
    SIDEBAR_MUTED,
    SIDEBAR_TEXT,
    SURFACE,
    WARNING,
    WARNING_SOFT,
    inject_custom_css,
    render_empty_state,
    render_header,
    render_reliability_card,
    render_sidebar_header,
)


def _safe_streamlit_call(func, *args, **kwargs):
    """Drop use_container_width for older Streamlit versions that do not support it."""
    try:
        return func(*args, **kwargs)
    except TypeError:
        safe_kwargs = {k: v for k, v in kwargs.items() if k != "use_container_width"}
        return func(*args, **safe_kwargs)


def safe_image(path, **kwargs):
    return _safe_streamlit_call(st.image, path, **kwargs)


def safe_dataframe(*args, **kwargs):
    return _safe_streamlit_call(st.dataframe, *args, **kwargs)


def safe_bar_chart(*args, **kwargs):
    return _safe_streamlit_call(st.bar_chart, *args, **kwargs)


def safe_button(*args, **kwargs):
    return _safe_streamlit_call(st.button, *args, **kwargs)


st.set_page_config(
    page_title="AnchorIQ — Autonomous Data Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


_STAGE_PROGRESS = {
    "queued": (15, "Queued for analysis on server..."),
    "reading": (20, "Validating and reading dataset..."),
    "cleaning": (30, "Cleaning dataset and resolving missing values..."),
    "modeling": (50, "Training & cross-validating all 8 models + Ensemble..."),
    "explaining": (70, "Computing SHAP model explanations..."),
    "charts": (82, "Generating & uploading EDA and SHAP charts..."),
    "insights": (90, "Synthesizing executive business insights..."),
    "saving": (96, "Uploading model artifacts & saving run..."),
    "done": (100, "Analysis finalized successfully."),
}


def _run_record_to_result(run_data: dict, analysis_type: str) -> dict:
    """Convert a GET /runs/{run_id} payload into the session result dictionary expected by all UI tabs."""
    mc = run_data.get("model_card") or {}
    chart_urls = mc.get("chart_urls") or mc.get("chart_paths") or [
        c.get("cloudinary_url") for c in run_data.get("charts", []) if c.get("cloudinary_url")
    ]
    insights_text = mc.get("insights")
    if not insights_text and run_data.get("insights"):
        insights_text = run_data["insights"][0].get("text", "")
    res = {
        "session_id": mc.get("session_id"),
        "run_id": run_data.get("id"),
        "filename": run_data.get("filename"),
        "analysis_type": analysis_type,
        "inspection": mc.get("inspection") or {},
        "cleaning": mc.get("cleaning") or {},
        "chart_paths": chart_urls,
        "chart_urls": chart_urls,
        "model_results": mc.get("model_results") or {},
        "insights": insights_text or "",
        "warnings": mc.get("warnings") or [],
        "status": mc.get("status", "Analysis completed successfully!"),
        "engine_used": "FastAPI Backend (Cloud REST API)",
    }
    if mc.get("notice"):
        res["notice"] = mc["notice"]
    return res


def api_request(method: str, endpoint: str, **kwargs) -> requests.Response:
    """Send an authenticated request to the AnchorIQ backend with the Supabase Bearer token.
    Automatically handles 401 session expirations and server connection failures.
    """
    token = st.session_state.get("auth_token")
    headers = kwargs.pop("headers", {}) or {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{API_URL}{endpoint}"
    try:
        resp = requests.request(method, url, headers=headers, **kwargs)
        if resp.status_code == 401:
            st.session_state.clear()
            st.session_state["auth_error"] = "Your session expired. Please sign in again."
            st.rerun()
        return resp
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "The analysis server is not reachable. Please try again in a minute "
            "(a free server may need up to a minute to wake up)."
        )


if "auth_token" not in st.session_state or not st.session_state["auth_token"]:
    st.markdown("<div style='height: 48px;'></div>", unsafe_allow_html=True)
    col_l, col_auth, col_r = st.columns([1, 1.4, 1])
    with col_auth:
        st.markdown(f"<h2 style='color:{PRIMARY_TEXT}; font-weight:600;'>⚓ AnchorIQ</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:{SECONDARY_TEXT}; font-size:14px; margin-top:-8px;'>Autonomous Business Intelligence & Analytics</p>", unsafe_allow_html=True)

        if "auth_error" in st.session_state and st.session_state["auth_error"]:
            st.warning(st.session_state.pop("auth_error"))

        auth_tab_in, auth_tab_up = st.tabs(["Sign In", "Create Account"])

        with auth_tab_in:
            with st.form("signin_form"):
                in_email = st.text_input("Email", placeholder="you@company.com")
                in_pwd = st.text_input("Password", type="password")
                btn_signin = st.form_submit_button("Sign In", type="primary", use_container_width=True)

                if btn_signin:
                    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
                        st.error("Authentication service is not configured. Please set SUPABASE_URL and SUPABASE_ANON_KEY in your .env file or Streamlit secrets.")
                    elif not in_email or not in_pwd:
                        st.error("Please provide both email and password.")
                    else:
                        try:
                            auth_resp = requests.post(
                                f"{SUPABASE_URL}/auth/v1/token?grant_type=password",
                                headers={"apikey": SUPABASE_ANON_KEY, "Content-Type": "application/json"},
                                json={"email": in_email.strip(), "password": in_pwd},
                                timeout=15,
                            )
                            if auth_resp.status_code == 200:
                                auth_data = auth_resp.json()
                                st.session_state["auth_token"] = auth_data["access_token"]
                                st.session_state["user_email"] = in_email.strip()
                                st.session_state["user_id"] = auth_data["user"]["id"]
                                st.rerun()
                            else:
                                err_msg = auth_resp.json().get("error_description") or auth_resp.json().get("msg") or "Invalid email or password."
                                st.error(f"Sign in failed: {err_msg}")
                        except Exception as e:
                            st.error(f"Connection error: {e}")

        with auth_tab_up:
            with st.form("signup_form"):
                up_email = st.text_input("Email", placeholder="you@company.com", key="reg_email")
                up_pwd = st.text_input("Password (min 6 characters)", type="password", key="reg_pwd")
                btn_signup = st.form_submit_button("Create Account", type="primary", use_container_width=True)

                if btn_signup:
                    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
                        st.error("Authentication service is not configured. Please set SUPABASE_URL and SUPABASE_ANON_KEY in your .env file or Streamlit secrets.")
                    elif not up_email or not up_pwd:
                        st.error("Please enter email and password.")
                    elif len(up_pwd) < 6:
                        st.error("Password must be at least 6 characters.")
                    else:
                        try:
                            reg_resp = requests.post(
                                f"{SUPABASE_URL}/auth/v1/signup",
                                headers={"apikey": SUPABASE_ANON_KEY, "Content-Type": "application/json"},
                                json={"email": up_email.strip(), "password": up_pwd},
                                timeout=15,
                            )
                            if reg_resp.status_code in (200, 201):
                                reg_data = reg_resp.json()
                                if reg_data.get("access_token"):
                                    st.session_state["auth_token"] = reg_data["access_token"]
                                    st.session_state["user_email"] = up_email.strip()
                                    st.session_state["user_id"] = reg_data["user"]["id"]
                                    st.rerun()
                                else:
                                    st.success("Account created! Check your email to confirm or sign in.")
                            else:
                                err_msg = reg_resp.json().get("msg") or reg_resp.json().get("error_description") or "Sign up failed."
                                st.error(f"Sign up failed: {err_msg}")
                        except Exception as e:
                            st.error(f"Connection error: {e}")

    st.stop()


ANALYSIS_TYPES = {
    "auto": {"label": "Auto Intelligence", "desc": "Autonomous problem type and driver detection"},
    "churn": {"label": "Customer Churn", "desc": "Retention, attrition risk, and tenure drivers"},
    "sales": {"label": "Sales and Revenue", "desc": "Revenue drivers, volumes, and transaction values"},
    "fraud": {"label": "Fraud and Anomaly", "desc": "Transaction anomaly and risk score detection"},
    "hr": {"label": "Workforce and HR", "desc": "Attrition, tenure, salary, and department patterns"},
    "general": {"label": "Exploratory EDA", "desc": "Comprehensive statistical and predictive profiling"},
}


with st.sidebar:
    render_sidebar_header("AnchorIQ", "Autonomous Analytics Platform")

    user_email_display = st.session_state.get("user_email", "Authenticated")
    st.markdown(f"<div style='font-size:12px; color:{SIDEBAR_MUTED}; margin-bottom:4px;'>ACCOUNT</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:13px; color:{SIDEBAR_TEXT}; word-break:break-all;'>{user_email_display}</div>", unsafe_allow_html=True)

    if st.button("Sign out", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    st.divider()

    st.markdown("#### Pipeline Architecture")
    st.markdown("""
    - **Automated Ingestion**: Schema detection & validation
    - **Smart Imputation**: Type-safe missing value resolution
    - **Exploratory Visualizations**: Cloud-hosted high-resolution plots
    - **Tournament AutoML**: Benchmark of linear and tree models
    - **Executive Intelligence**: Decision synthesis and strategic summary
    - **On-Demand PDF**: Boardroom-ready intelligence report
    """)

    st.divider()
    st.caption("AnchorIQ Analytics Engine | Cloud Edition")


render_header(
    title="AnchorIQ Autonomous Studio",
    subtitle="Import any dataset to generate exploratory data analysis, predictive machine learning benchmarks, and executive decision reports.",
)


col_upload, col_controls = st.columns([1.2, 1], gap="large")

with col_upload:
    st.markdown("### Import Dataset")
    source = st.radio("Data source", ["Upload file", "Database"], horizontal=True)
    if source == "Upload file":
        uploaded = st.file_uploader(
            "Drop dataset (CSV, Excel, or JSON)",
            type=["csv", "xlsx", "xls", "json"],
            label_visibility="collapsed",
        )
    else:
        db_url = st.text_input(
            "PostgreSQL connection string (Supabase, Neon, ...)",
            type="password",
            help="Use a read-only database user. It is not saved with your analysis.",
        )
        if safe_button("Connect", disabled=not db_url):
            st.session_state.pop("db_file", None)
            res = api_request("POST", "/db/tables", json={"url": db_url}, timeout=45)
            if res.status_code == 200:
                st.session_state["db_tables"] = res.json()["tables"]
            else:
                st.session_state.pop("db_tables", None)
                st.error(res.json().get("detail", "Connection failed."))
        if st.session_state.get("db_tables"):
            table = st.selectbox("Table", st.session_state["db_tables"])
            if safe_button("Load table"):
                res = api_request("POST", "/db/fetch", json={"url": db_url, "table": table}, timeout=90)
                if res.status_code == 200:
                    db_file = io.BytesIO(res.content)
                    db_file.name = f"{table}.csv"
                    st.session_state["db_file"] = db_file
                    st.session_state["db_truncated"] = res.headers.get("X-Truncated") == "1"
                else:
                    st.error(res.json().get("detail", "Could not load the table."))
        uploaded = st.session_state.get("db_file")
        if uploaded:
            uploaded.seek(0)
            if st.session_state.get("db_truncated"):
                st.warning("Large table: only the first 10,000 rows were loaded.")

    df_preview = None
    target_column_choice = None

    if uploaded:
        try:
            fname = uploaded.name.lower()
            if fname.endswith(".csv"):
                df_preview = pd.read_csv(uploaded, encoding_errors="replace")
            elif fname.endswith((".xlsx", ".xls")):
                df_preview = pd.read_excel(uploaded)
            elif fname.endswith(".json"):
                df_preview = pd.read_json(uploaded)
            uploaded.seek(0)

            st.success(f"{uploaded.name} loaded — {df_preview.shape[0]:,} rows × {df_preview.shape[1]} features")

            with st.expander("Dataset Quick Inspection", expanded=True):
                safe_dataframe(df_preview.head(5), use_container_width=True)

        except Exception as e:
            st.error(f"Error reading file: {e}")
            uploaded.seek(0)

with col_controls:
    st.markdown("### Select Objective")
    analysis_type = st.radio(
        "Analysis Type",
        options=list(ANALYSIS_TYPES.keys()),
        format_func=lambda k: ANALYSIS_TYPES[k]["label"],
        label_visibility="collapsed",
    )

    t_info = ANALYSIS_TYPES[analysis_type]
    st.markdown(
        f"""
        <div style='background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 12px 16px; margin-top: 8px; margin-bottom: 14px;'>
            <div style='font-size: 14px; font-weight: 600; color: {PRIMARY_TEXT};'>{t_info['label']}</div>
            <div style='font-size: 13px; color: {SECONDARY_TEXT}; margin-top: 2px;'>{t_info['desc']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df_preview is not None and not df_preview.empty:
        temp_insp = inspect_dataset(df_preview, analysis_type=analysis_type)
        auto_t = temp_insp.get("target_column")
        all_cols = list(df_preview.columns)

        default_idx = all_cols.index(auto_t) if auto_t in all_cols else 0
        target_column_choice = st.selectbox(
            "Target Column (Auto-Selected, customizable):",
            options=all_cols,
            index=default_idx,
            help="Choose the outcome variable to predict or analyze.",
        )


st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])

with col_btn2:
    btn_disabled = uploaded is None
    analyze_btn = safe_button(
        "Run Autonomous Analysis",
        type="primary",
        use_container_width=True,
        disabled=btn_disabled,
    )
    if btn_disabled:
        st.caption("<div style='text-align:center; color:#707670; margin-top: 4px;'>Upload a CSV, Excel, or JSON file to begin analysis</div>", unsafe_allow_html=True)


if uploaded and analyze_btn:
    progress_bar = st.progress(0, text="Initializing AnchorIQ engine...")
    session_id = str(uuid.uuid4())[:8]

    try:
        uploaded.seek(0)
        fname = uploaded.name.lower()
        if fname.endswith(".csv"):
            df_raw = pd.read_csv(uploaded, encoding_errors="replace")
        elif fname.endswith((".xlsx", ".xls")):
            df_raw = pd.read_excel(uploaded)
        elif fname.endswith(".json"):
            df_raw = pd.read_json(uploaded)
        else:
            df_raw = pd.DataFrame()
        uploaded.seek(0)
        st.session_state["df_raw"] = df_raw
    except Exception:
        df_raw = pd.DataFrame()

    result = None
    progress_bar.progress(10, text="Uploading dataset to analysis engine...")

    try:
        uploaded.seek(0)
        data_payload = {"analysis_type": analysis_type}
        if target_column_choice:
            data_payload["target_column"] = target_column_choice

        api_res = api_request(
            "POST",
            "/analyze/async",
            files={"file": (uploaded.name, uploaded.getvalue(), "application/octet-stream")},
            data=data_payload,
            timeout=60,
        )

        if api_res.status_code == 202:
            job_id = api_res.json().get("job_id")
            progress_bar.progress(15, text="Queued for analysis on server...")
            disconnect_since = None

            while True:
                time.sleep(3)
                try:
                    job_res = api_request("GET", f"/jobs/{job_id}", timeout=15)
                except (ConnectionError, requests.exceptions.RequestException):
                    if disconnect_since is None:
                        disconnect_since = time.monotonic()
                    if time.monotonic() - disconnect_since > 180:
                        st.error("Lost connection to analysis server for more than 3 minutes. Please try again.")
                        progress_bar.empty()
                        break
                    progress_bar.progress(35, text="Connecting to analysis server, please wait...")
                    continue

                if job_res.status_code in (502, 503, 504):
                    if disconnect_since is None:
                        disconnect_since = time.monotonic()
                    if time.monotonic() - disconnect_since > 180:
                        st.error(f"Analysis server unavailable ({job_res.status_code}). Please try again.")
                        progress_bar.empty()
                        break
                    progress_bar.progress(35, text="Analysis server is busy or restarting, please wait...")
                    continue

                disconnect_since = None

                if job_res.status_code != 200:
                    try:
                        err_detail = job_res.json().get("detail") or job_res.text
                    except Exception:
                        err_detail = job_res.text
                    st.error(f"Analysis job failed ({job_res.status_code}): {err_detail}")
                    progress_bar.empty()
                    break

                job_data = job_res.json()
                status = job_data.get("status", "running")
                stage = job_data.get("stage", status)

                if status == "done":
                    run_id_done = job_data.get("run_id")
                    progress_bar.progress(98, text="Loading completed analysis results...")
                    run_res = api_request("GET", f"/runs/{run_id_done}", timeout=30)
                    if run_res.status_code == 200:
                        result = _run_record_to_result(run_res.json(), analysis_type)
                        progress_bar.progress(100, text="Analysis finalized successfully.")
                    else:
                        st.error(f"Failed to load completed run ({run_res.status_code}): {run_res.text}")
                        progress_bar.empty()
                    break
                elif status == "failed":
                    st.error(job_data.get("error") or "Analysis failed on the server.")
                    progress_bar.empty()
                    break
                else:
                    pct, msg = _STAGE_PROGRESS.get(stage, (50, f"Running stage: {stage}..."))
                    progress_bar.progress(pct, text=msg)

        elif api_res.status_code == 404:
            progress_bar.progress(45, text="Running autonomous data pipeline, model tournaments & insights...")
            sync_res = api_request(
                "POST",
                "/analyze",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/octet-stream")},
                data=data_payload,
                timeout=ANALYZE_TIMEOUT,
            )
            if sync_res.status_code == 200:
                result = sync_res.json()
                result["engine_used"] = "FastAPI Backend (Cloud REST API)"
                progress_bar.progress(100, text="Analysis finalized successfully.")
            else:
                try:
                    err_detail = sync_res.json().get("detail") or sync_res.json().get("error") or sync_res.text
                except Exception:
                    err_detail = sync_res.text
                st.error(f"Analysis failed ({sync_res.status_code}): {err_detail}")
                progress_bar.empty()
        else:
            try:
                err_detail = api_res.json().get("detail") or api_res.json().get("error") or api_res.text
            except Exception:
                err_detail = api_res.text
            st.error(f"Analysis failed ({api_res.status_code}): {err_detail}")
            progress_bar.empty()
    except ConnectionError as ce:
        st.error(str(ce))
        progress_bar.empty()
    except Exception as e:
        st.error(f"Analysis request error: {e}")
        progress_bar.empty()

    if result and "error" not in result:
        st.session_state["result"] = result
        st.session_state["analysis_type"] = analysis_type
        st.session_state["uploaded_file_bytes"] = uploaded.getvalue()
        st.session_state["uploaded_file_name"] = uploaded.name
        if "df_raw" in locals():
            st.session_state["df_raw"] = df_raw
        st.success("Analysis generated successfully.")
    elif result and "error" in result:
        st.error(f"Analysis failed: {result['error']}")


if "result" in st.session_state:
    res = st.session_state["result"]
    analysis_type = st.session_state.get("analysis_type", "auto")
    insp = res.get("inspection", {})
    ml = res.get("model_results", {})
    clean = res.get("cleaning", {})
    chart_paths = (
        res.get("chart_paths")
        or res.get("chart_urls")
        or res.get("charts")
        or []
    )
    engine_used = res.get("engine_used", "Autonomous Engine")

    t_name = ANALYSIS_TYPES.get(analysis_type, {}).get("label", "Analysis")

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:16px;'>
            <div style='font-size:22px; font-weight:600; color:{PRIMARY_TEXT};'>
                {t_name} Results
            </div>
            <span class='chip chip-neutral'>
                {engine_used}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    is_reg = ml.get("problem_type") == "regression"
    if is_reg:
        score_num = ml.get("r2_score") if ml.get("r2_score") is not None else ml.get("r2")
        kpi_score_val = f"{score_num:.4f}" if isinstance(score_num, (int, float)) else str(score_num or "—")
        kpi_score_lbl = "R² Champion Score"
        mae_num = ml.get("mae") if ml.get("mae") is not None else ml.get("rmse")
        kpi_sec_val = f"{mae_num:.4f}" if isinstance(mae_num, (int, float)) else str(mae_num or "—")
        kpi_sec_lbl = "MAE Error"
    else:
        auc_num = ml.get("auc") if ml.get("auc") is not None else ml.get("auc_score")
        kpi_score_val = f"{auc_num:.4f}" if isinstance(auc_num, (int, float)) else str(auc_num or "—")
        kpi_score_lbl = "AUC-ROC Score"
        acc_num = ml.get("accuracy") if ml.get("accuracy") is not None else ml.get("accuracy_score")
        kpi_sec_val = f"{acc_num}%" if acc_num is not None else "—"
        kpi_sec_lbl = "Holdout Accuracy"

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-lbl">Total Records</div>
                <div class="kpi-val">{insp.get('rows', 0):,}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">Features</div>
                <div class="kpi-val">{insp.get('columns', 0)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">Target Outcome</div>
                <div class="kpi-val" style="font-size:18px;">{str(insp.get('target_column', 'N/A'))[:16]}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">Champion Model</div>
                <div class="kpi-val" style="font-size:18px;">{ml.get('best_model', 'N/A')}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">{kpi_score_lbl}</div>
                <div class="kpi-val" style="color: {ACCENT};">{kpi_score_val}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">{kpi_sec_lbl}</div>
                <div class="kpi-val">{kpi_sec_val}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mc = ml.get("model_card", {})
    if mc:
        verdict = mc.get("reliability_verdict", "moderate")
        winner = ml.get("best_model", "Baseline")
        why_won = mc.get("why_it_won", "Evaluated via 5-fold cross-validation.")
        ens_details = mc.get("ensemble_details")
        render_reliability_card(verdict=verdict, winner=winner, why_won=why_won, ensemble_details=ens_details)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    run_warnings = res.get("warnings") or mc.get("warnings") or []
    if run_warnings:
        with st.expander("⚠️ Analysis & Chart Warnings", expanded=False):
            for w in run_warnings:
                st.warning(str(w))

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
        "EDA Visualizations",
        "Model Benchmark",
        "Executive Insights",
        "Data Quality",
        "Feature Profile",
        "PDF Report",
        "A/B Testing",
        "Prediction Form",
        "Assistant Chat",
    ])

    with tab1:
        st.markdown("### Exploratory Data Visualizations")
        chart_labels = [
            "Feature Distributions & Histograms",
            "Correlation Matrix & Co-linearity",
            "Target Distribution & Imbalance",
            "Categorical Impact & Conversion Rates",
            "Numerical Box Plots & Quartiles",
            "Domain Risk & Specialized Visualizations",
        ]

        valid_charts = []
        for c in chart_paths:
            url = c.get("cloudinary_url") if isinstance(c, dict) else c
            title = c.get("title") if isinstance(c, dict) else None
            if url and (str(url).startswith(("http://", "https://")) or os.path.exists(str(url))):
                valid_charts.append((url, title))

        if valid_charts:
            col_c1, col_c2 = st.columns(2, gap="large")
            for i, (chart_src, custom_title) in enumerate(valid_charts):
                container = col_c1 if i % 2 == 0 else col_c2
                lbl = custom_title or (chart_labels[i] if i < len(chart_labels) else f"Visual Analysis {i+1}")
                with container:
                    st.markdown(f"**{i+1}. {lbl}**")
                    st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
                    safe_image(chart_src, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("No charts generated.")

    with tab2:
        st.markdown("### Predictive Machine Learning Benchmark")

        if ml and "error" not in ml:
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Champion Model", ml.get("best_model", "—"))
            if is_reg:
                r2_val = ml.get("r2_score") if ml.get("r2_score") is not None else ml.get("r2", "—")
                m_col2.metric("R² Fit Score", f"{r2_val:.4f}" if isinstance(r2_val, (int, float)) else str(r2_val))
                mae_val = ml.get("mae") if ml.get("mae") is not None else ml.get("rmse", "—")
                m_col3.metric("MAE Error", f"{mae_val:.4f}" if isinstance(mae_val, (int, float)) else str(mae_val))
                m_col4.metric("5-Fold CV R²", f"{ml.get('cv_mean','—')} ± {ml.get('cv_std','0')}")
            else:
                auc_val = ml.get("auc") if ml.get("auc") is not None else ml.get("auc_score", "—")
                m_col2.metric("AUC-ROC", f"{auc_val:.4f}" if isinstance(auc_val, (int, float)) else str(auc_val))
                m_col3.metric("Holdout Accuracy", f"{ml.get('accuracy', '—')}%")
                m_col4.metric("5-Fold CV Score", f"{ml.get('cv_mean','—')} ± {ml.get('cv_std','0')}")

            st.divider()

            col_cmp, col_details = st.columns([1.2, 1], gap="large")

            with col_cmp:
                st.markdown("#### Model Tournament Benchmark")
                best_model_name = ml.get("best_model", "")
                metric_name = ml.get("metric", "AUC-ROC" if not is_reg else "R²")
                card_scores = ml.get("model_card", {}).get("cv_scores", {})

                if card_scores:
                    cmp_rows = []
                    for model_name, score_info in card_scores.items():
                        if isinstance(score_info, dict):
                            if "mean" in score_info:
                                mean_val = score_info["mean"]
                                std_val = score_info.get("std", 0.0)
                                score_str = f"{mean_val:.4f} ± {std_val:.4f}"
                            elif "skipped" in score_info:
                                score_str = f"Skipped: {score_info['skipped']}"
                            elif "error" in score_info:
                                score_str = f"Error: {score_info['error']}"
                            else:
                                score_str = "—"
                        else:
                            score_str = str(score_info)

                        is_winner = model_name == best_model_name
                        cmp_rows.append({
                            "Model": model_name,
                            f"CV Score ({metric_name})": score_str,
                            "Status": "Champion" if is_winner else "",
                        })
                    safe_dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)
                else:
                    cmp_data = [
                        {"Model": "Logistic Regression" if not is_reg else "Ridge", "Score": ml.get("lr_score", "—"), "Status": "Champion" if best_model_name in ["Logistic Regression", "Ridge"] else ""},
                        {"Model": "Decision Tree", "Score": ml.get("dt_score", "—"), "Status": "Champion" if best_model_name == "Decision Tree" else ""},
                        {"Model": "Random Forest", "Score": ml.get("rf_score", "—"), "Status": "Champion" if best_model_name == "Random Forest" else ""},
                        {"Model": "Extra Trees", "Score": ml.get("et_score", "—"), "Status": "Champion" if best_model_name == "Extra Trees" else ""},
                        {"Model": "XGBoost", "Score": ml.get("xgb_score", "—"), "Status": "Champion" if best_model_name == "XGBoost" else ""},
                        {"Model": "Ensemble", "Score": ml.get("ensemble_score", "—"), "Status": "Champion" if best_model_name == "Ensemble" else ""},
                    ]
                    safe_dataframe(pd.DataFrame(cmp_data), use_container_width=True, hide_index=True)

            with col_details:
                st.markdown("#### Architecture Details")
                st.markdown(f"""
                - **Champion Model:** `{best_model_name}`
                - **Training Instances:** `{ml.get('train_samples', 0):,}`
                - **Evaluation Holdout:** `{ml.get('test_samples', 0):,}`
                - **Active Engineered Features:** `{ml.get('n_features', 0)}`
                - **CV Stability (Std Dev):** `{ml.get('cv_std', '0')}`
                - **Problem Formulation:** `{ml.get('problem_type', 'N/A').title()}`
                - **Reliability Verdict:** `{str(ml.get('model_card', {}).get('reliability_verdict', 'N/A')).title()}`
                """)
                why_won = ml.get("model_card", {}).get("why_it_won")
                if why_won:
                    st.info(f"**Selection Rationale:** {why_won}")
                ens_details = ml.get("model_card", {}).get("ensemble_details")
                if ens_details:
                    st.caption(f"**Ensemble Audit:** {ens_details}")

            rules = ml.get("decision_rules") or ml.get("model_card", {}).get("decision_rules")
            if rules:
                with st.expander("Decision Tree Explainability Rules", expanded=False):
                    st.code(rules, language="text")

            fi = ml.get("feature_importance", {})
            if fi:
                st.divider()
                st.markdown("#### Influential Feature Drivers")
                fi_df = pd.DataFrame({"Feature": list(fi.keys()), "Relative Importance": list(fi.values())})
                fi_df = fi_df.sort_values("Relative Importance", ascending=True).tail(12)
                safe_bar_chart(fi_df.set_index("Feature"), use_container_width=True)

        elif ml and "error" in ml:
            st.warning(f"Machine Learning could not complete: {ml['error']}")
        else:
            st.info("No suitable outcome variable was selected for predictive modeling.")

    with tab3:
        st.markdown("### Executive Insights & Strategy")
        insights = res.get("insights", "")
        if insights:
            st.markdown(f"<div class='insight-container'>{insights}</div>", unsafe_allow_html=True)
        else:
            st.info("Insights generation in progress...")

    with tab4:
        st.markdown("### Data Cleaning & Integrity Audit")

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Raw Dimensions", str(clean.get("original_shape", "N/A")))
        q2.metric("Processed Dimensions", str(clean.get("cleaned_shape", "N/A")))
        q3.metric("Missing Values Resolved", str(insp.get("missing_total", 0)))
        q4.metric("Duplicates Purged", str(insp.get("duplicates", 0)))

        rows = insp.get("rows", 1)
        nulls = insp.get("missing_total", 0)
        dupes = insp.get("duplicates", 0)
        quality_score = max(0, 100 - (nulls + dupes) / max(rows, 1) * 100)
        q_label = "High Integrity" if quality_score >= 95 else "Good Integrity" if quality_score >= 80 else "Needs Review"

        st.markdown(f"**Data Integrity Index:** `{quality_score:.1f}%` — {q_label}")
        st.progress(quality_score / 100)

        st.divider()
        steps = clean.get("steps_applied", [])
        if steps:
            st.markdown("#### Automated Preprocessing Log")
            for s in steps:
                st.markdown(f"- {s}")
        else:
            st.info("Data was clean — no imputation transformations required.")

        missing_cols = insp.get("missing_cols", {})
        if missing_cols:
            st.divider()
            st.markdown("#### Missing Values Resolved by Column")
            safe_dataframe(pd.DataFrame(list(missing_cols.items()), columns=["Column", "Imputed Count"]), use_container_width=True)

    with tab5:
        st.markdown("### Statistical Feature Profile")
        stats = insp.get("stats", {})
        if stats:
            safe_dataframe(pd.DataFrame(stats).T, use_container_width=True)

        st.divider()
        c_num, c_cat = st.columns(2, gap="large")
        with c_num:
            st.markdown("#### Numerical Variables")
            nums = insp.get("numerical_cols", [])
            st.write(nums if nums else "None detected")

        with c_cat:
            st.markdown("#### Categorical Variables")
            cats = insp.get("categorical_cols", [])
            st.write(cats if cats else "None detected")

    with tab6:
        st.markdown("### Export Executive PDF Report")
        st.markdown("""
        Generate an executive intelligence report containing:
        - **Dataset Quality Metrics & Cleaning Log**
        - **AutoML Tournament Scores & Feature Drivers**
        - **Embedded High-Resolution Visualizations**
        - **Executive Recommendations & Strategic Synthesis**
        """)

        run_id_val = res.get("run_id") or res.get("session_id")
        pdf_state_key = f"pdf_bytes_{run_id_val}"

        if safe_button("Render Executive PDF", type="primary", use_container_width=True):
            with st.spinner("Building executive PDF in memory..."):
                try:
                    pdf_resp = api_request("GET", f"/runs/{run_id_val}/report", timeout=45)
                    if pdf_resp.status_code == 200:
                        st.session_state[pdf_state_key] = pdf_resp.content
                        st.success("Executive PDF generated successfully.")
                    else:
                        st.error(f"Failed to generate report ({pdf_resp.status_code}): {pdf_resp.text}")
                except Exception as e:
                    st.error(f"Error generating PDF: {e}")

        cached_pdf = st.session_state.get(pdf_state_key)
        if cached_pdf:
            st.download_button(
                label="Download PDF Report",
                data=cached_pdf,
                file_name=f"AnchorIQ_{analysis_type}_Executive_Report_{run_id_val}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        st.divider()
        st.markdown("#### Report Summary Metadata")
        summary_items = {
            "Dataset Name": res.get("filename", "N/A"),
            "Objective": t_name,
            "Record Volume": f"{insp.get('rows', 0):,}",
            "Target Variable": insp.get("target_column", "N/A"),
            "Champion Model": ml.get("best_model", "N/A"),
            "Primary Score": kpi_score_val,
            "Figures Embedded": f"{len(valid_charts)} figures",
        }
        for k, v in summary_items.items():
            k_col, v_col = st.columns([1, 2])
            k_col.markdown(f"**{k}**")
            v_col.markdown(str(v))

    with tab7:
        st.markdown("### Statistical A/B Testing")
        st.markdown("Evaluate statistically significant differences across customer segments or experiment groups.")

        run_id_val = res.get("run_id") or res.get("session_id")
        current_df = st.session_state.get("df_clean")
        if current_df is None:
            current_df = st.session_state.get("df_raw")
        if current_df is None and "df_clean" in locals():
            current_df = df_clean
        if current_df is None and "uploaded_file_bytes" in st.session_state:
            try:
                raw_bytes = st.session_state["uploaded_file_bytes"]
                f_name = st.session_state.get("uploaded_file_name", "data.csv").lower()
                if f_name.endswith(".csv"):
                    current_df = pd.read_csv(io.BytesIO(raw_bytes), encoding_errors="replace")
                elif f_name.endswith((".xlsx", ".xls")):
                    current_df = pd.read_excel(io.BytesIO(raw_bytes))
                elif f_name.endswith(".json"):
                    current_df = pd.read_json(io.BytesIO(raw_bytes))
            except Exception:
                pass

        col_names = list(current_df.columns) if current_df is not None else list(insp.get("stats", {}).keys())
        cat_candidates = insp.get("categorical_cols", []) or [c for c in col_names if c != insp.get("target_column")]
        num_candidates = insp.get("numerical_cols", []) or [c for c in col_names if c not in cat_candidates]

        col_ab1, col_ab2 = st.columns(2)
        with col_ab1:
            group_col_selected = st.selectbox(
                "Experiment / Group Column",
                cat_candidates if cat_candidates else col_names,
                key="tab7_group_col",
            )
        with col_ab2:
            metric_col_selected = st.selectbox(
                "Outcome / Metric Column",
                num_candidates if num_candidates else col_names,
                key="tab7_metric_col",
            )

        if safe_button("Run Statistical Test", type="primary", use_container_width=True, key="tab7_run_btn"):
            with st.spinner("Executing statistical hypothesis tests..."):
                ab_result = None
                try:
                    payload = {
                        "run_id": run_id_val,
                        "group_column": group_col_selected,
                        "metric_column": metric_col_selected,
                    }
                    r_post = api_request("POST", "/ab_test", json=payload, timeout=20)
                    if r_post.status_code == 200:
                        ab_result = r_post.json()
                    else:
                        st.error(f"A/B test returned error ({r_post.status_code}): {r_post.text}")
                except Exception as abe:
                    st.error(f"A/B test error: {abe}")

                if ab_result:
                    is_sig = ab_result.get("significant", False)
                    p_val = ab_result.get("p_value", 1.0)
                    sig_badge = "Statistically Significant" if is_sig else "Not Statistically Significant"
                    callout_class = "callout-sig" if is_sig else "callout-nonsig"
                    chip_class = "chip-accent" if is_sig else "chip-warning"

                    st.markdown(
                        f"""
                        <div class="result-callout {callout_class}">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                                <span style="font-weight:600; font-size:15px; color:{PRIMARY_TEXT};">Method: {ab_result.get("test_type", "A/B Test")}</span>
                                <span class="chip {chip_class}">{sig_badge}</span>
                            </div>
                            <p style="margin:0; color:{PRIMARY_TEXT}; font-size:14.5px;">{ab_result.get("plain_english_verdict")}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("P-Value", f"{p_val:.4f}", delta="p < 0.05" if is_sig else "p ≥ 0.05", delta_color="normal" if is_sig else "inverse")
                    m2.metric(ab_result.get("effect_size_label", "Effect Size"), f"{ab_result.get('effect_size', '—')}")
                    ci = ab_result.get("confidence_interval")
                    m3.metric("95% Confidence Interval", f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "N/A")
                    m4.metric("Metric Type", ab_result.get("metric_type", "N/A").title())

                    st.markdown("#### Group Sample Sizes & Breakdown")
                    st.json(ab_result.get("group_stats") or ab_result.get("group_sizes"))

                    if ab_result.get("warnings"):
                        for w in ab_result["warnings"]:
                            st.warning(f"{w}")

                    if ab_result.get("notes"):
                        for n in ab_result["notes"]:
                            st.caption(f"{n}")

    with tab8:
        st.markdown("### Interactive Model Predictor")
        st.markdown("Enter values for features below to produce real-time model inferences and decision drivers.")

        run_id_val = res.get("run_id") or res.get("session_id")
        schema = None
        try:
            r_schema = api_request("GET", f"/predict/schema/{run_id_val}", timeout=10)
            if r_schema.status_code == 200:
                schema = r_schema.json()
        except Exception:
            pass

        if not schema:
            schema = ml.get("schema") or {}

        cols_schema = schema.get("columns") or schema.get("fields") or {}
        if not cols_schema:
            st.info("No interactive prediction schema available for this run.")
        else:
            with st.form(key=f"predict_form_{run_id_val}"):
                input_fields = {}
                col_names = list(cols_schema.keys())
                form_cols = st.columns(2)
                for idx, col_name in enumerate(col_names):
                    meta = cols_schema[col_name]
                    target_container = form_cols[idx % 2]
                    kind = meta.get("kind") if isinstance(meta, dict) else None

                    with target_container:
                        if kind == "categorical" or (isinstance(meta, dict) and "allowed_categories" in meta):
                            categories = meta.get("allowed_categories", [])
                            input_fields[col_name] = st.selectbox(
                                f"{col_name}",
                                options=categories,
                                key=f"form_input_{col_name}",
                            )
                        else:
                            min_val = float(meta.get("min", 0.0)) if isinstance(meta, dict) and meta.get("min") is not None else 0.0
                            max_val = float(meta.get("max", 100000.0)) if isinstance(meta, dict) and meta.get("max") is not None else 100000.0
                            default_val = (min_val + max_val) / 2.0 if min_val < max_val else min_val
                            input_fields[col_name] = st.number_input(
                                f"{col_name} (Range: [{min_val:g}, {max_val:g}])",
                                min_value=min_val,
                                max_value=max_val,
                                value=default_val,
                                key=f"form_input_{col_name}",
                            )

                submitted_pred = st.form_submit_button("Calculate Prediction", type="primary", use_container_width=True)

            if submitted_pred:
                with st.spinner("Evaluating model inference and explanatory drivers..."):
                    pred_res = None
                    try:
                        r_pred = api_request("POST", f"/predict/{run_id_val}", json=input_fields, timeout=20)
                        if r_pred.status_code == 200:
                            pred_res = r_pred.json()
                        else:
                            st.error(f"Prediction failed ({r_pred.status_code}): {r_pred.text}")
                    except Exception as pe:
                        st.error(f"Prediction error: {pe}")

                    if pred_res:
                        st.divider()
                        st.markdown("### Prediction Inferences")

                        risk_tier = pred_res.get("risk_label", "Medium")
                        callout_class = "callout-sig" if risk_tier == "Low" else ("callout-caution" if risk_tier == "Medium" else "callout-nonsig")
                        chip_class = "chip-accent" if risk_tier == "Low" else ("chip-neutral" if risk_tier == "Medium" else "chip-warning")

                        p_col1, p_col2, p_col3 = st.columns(3)
                        p_col1.metric("Predicted Output", str(pred_res.get("prediction", "N/A")))
                        prob_val = pred_res.get("calibrated_probability", pred_res.get("probability", 0))
                        p_col2.metric("Calibrated Probability", f"{float(prob_val):.1%}" if isinstance(prob_val, (int, float)) else str(prob_val))
                        p_col3.metric("Risk Classification", risk_tier)

                        st.markdown(
                            f"""
                            <div class="result-callout {callout_class}">
                                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                                    <strong style="color:{PRIMARY_TEXT};">Recommendation</strong>
                                    <span class="chip {chip_class}">{risk_tier} Risk</span>
                                </div>
                                <p style="margin:0; color:{PRIMARY_TEXT};">{pred_res.get("recommendation", "")}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        st.markdown("#### Primary Decision Drivers")
                        reasons = pred_res.get("reasons", [])
                        if reasons:
                            for r_i, reason_text in enumerate(reasons[:3], 1):
                                st.markdown(f"**{r_i}.** {reason_text}")
                        else:
                            st.info("No specific explanatory drivers returned.")

                        if pred_res.get("shap_status"):
                            st.caption(f"Explanation Engine: {pred_res.get('shap_status')}")

    with tab9:
        st.markdown("### Assistant Chat")
        st.caption("Answers use stored evidence from this analysis. Probability inquiries require customer feature inputs.")
        run_id_val = res.get("run_id")
        if not run_id_val:
            st.info("Run this analysis through the FastAPI backend to enable stored conversational memory.")
        else:
            chat_key = f"anchoriq_chat_{run_id_val}"
            st.session_state.setdefault(chat_key, [])
            st.markdown("**Suggested Questions**")
            suggestions = [
                "Why are customers leaving?",
                "What would a 10 percent discount do?",
                "What is the churn probability for this customer?",
            ]
            suggestion_cols = st.columns(3)
            selected_question = None
            for index, suggestion in enumerate(suggestions):
                if suggestion_cols[index].button(suggestion, key=f"chat_suggestion_{run_id_val}_{index}", use_container_width=True):
                    selected_question = suggestion

            customer_inputs_text = st.text_area(
                "Optional Customer Features (JSON format, for probability questions)",
                placeholder='{"tenure": 12, "MonthlyCharges": 75, "Contract": "Month-to-month"}',
                key=f"chat_inputs_{run_id_val}",
            )
            typed_question = st.chat_input("Ask about this analysis")
            question = selected_question or typed_question
            for message in st.session_state[chat_key]:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            if question:
                inputs = None
                if customer_inputs_text.strip():
                    try:
                        inputs = json.loads(customer_inputs_text)
                        if not isinstance(inputs, dict):
                            raise ValueError("Expected a JSON object")
                    except (json.JSONDecodeError, ValueError) as exc:
                        st.error(f"Customer features must be a JSON object: {exc}")
                        inputs = None
                        question = None
                if question:
                    st.session_state[chat_key].append({"role": "user", "content": question})
                    try:
                        response = api_request(
                            "POST",
                            f"/chat/{run_id_val}",
                            json={"question": question, "inputs": inputs},
                            timeout=30,
                        )
                        response.raise_for_status()
                        answer = response.json().get("answer", "No response data available.")
                    except Exception as exc:
                        answer = f"Chat unavailable: {exc}"
                    st.session_state[chat_key].append({"role": "assistant", "content": answer})
                    st.rerun()

elif not uploaded:
    render_empty_state(
        title="No dataset imported",
        subtitle="Upload a CSV, Excel (.xlsx/.xls), or JSON file above to initiate automated analysis.",
    )