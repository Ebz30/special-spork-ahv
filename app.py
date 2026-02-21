import io
import os
import secrets
import time
from urllib.parse import quote

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from ai_insights import generate_llm_narrative, generate_summary_report, report_to_pdf
from auth import (
    build_google_oauth_url,
    exchange_code_for_session,
    generate_pkce_pair,
    get_user_from_access_token,
    is_authorized,
    refresh_access_token,
)
from cleaning import (
    clean_strings,
    convert_column_type,
    detect_duplicates,
    detect_missing,
    detect_outliers_iqr,
    detect_outliers_zscore,
    drop_missing,
    fill_missing,
    normalize_minmax,
    normalize_zscore,
)
from pipeline import append_step, run_pipeline, steps_from_json, steps_to_json
from stats import (
    binomial_distribution,
    chi_square_test,
    confidence_interval,
    correlation_matrix,
    linear_regression,
    normal_distribution,
    summary_stats,
    t_test,
)
from visualization import plot_bar, plot_heatmap, plot_histogram, plot_line, plot_scatter

load_dotenv()

st.set_page_config(page_title="Data Analysis Assistant", layout="wide")

AUTHORIZED_EMAIL = os.getenv("AUTHORIZED_EMAIL", "").strip()
DEMO_MODE = os.getenv("DEMO_MODE", "0").strip() == "1"
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "15"))
LOCAL_TEST_MODE = os.getenv("LOCAL_TEST_MODE", "1").strip() == "1"


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;600;700&display=swap');
        html, body, [class*="css"]  { font-family: 'Open Sans', sans-serif; }
        .app-card { background:#fff;border:1px solid #e6e6e6;border-radius:16px;padding:18px 20px;margin:10px 0 18px 0;box-shadow:0 4px 16px rgba(0,0,0,0.04); }
        .app-title { font-size: 32px; font-weight: 700; margin-bottom: 6px; }
        .app-subtitle { color:#555; margin-bottom:12px; }
        .stButton>button { border-radius:999px; }
        .stDownloadButton>button { border-radius:999px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def card(title: str):
    st.markdown(f'<div class="app-card"><h3>{title}</h3>', unsafe_allow_html=True)


def end_card():
    st.markdown("</div>", unsafe_allow_html=True)


def add_pipeline_step(action: str, params: dict):
    st.session_state["pipeline_steps"] = append_step(st.session_state.get("pipeline_steps", []), action, params)


def sample_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=14, freq="D"),
            "region": ["east", "west", "north", "south", "east", "west", "north", "south", "east", "west", "north", "south", "east", "west"],
            "sales": [120, 80, 95, 110, 130, 75, 98, 115, 140, 90, 105, 125, 150, 85],
            "cost": [70, 45, 60, 66, 77, 43, 55, 68, 80, 52, 58, 72, 89, 48],
            "channel": ["web", "store", "web", "store", "web", "store", "web", "store", "web", "store", "web", "store", "web", "store"],
        }
    )


def login_section():
    st.sidebar.header("Login")
    redirect_url = os.getenv("SUPABASE_REDIRECT_URL", "")

    if "oauth_state" not in st.session_state:
        st.session_state["oauth_state"] = secrets.token_urlsafe(16)
    if "pkce_verifier" not in st.session_state:
        verifier, challenge = generate_pkce_pair()
        st.session_state["pkce_verifier"] = verifier
        st.session_state["pkce_challenge"] = challenge

    state = st.session_state["oauth_state"]
    challenge = st.session_state.get("pkce_challenge", "")
    query_params = st.query_params if hasattr(st, "query_params") else st.experimental_get_query_params()
    code = query_params.get("code")
    returned_state = query_params.get("state")
    if isinstance(code, list):
        code = code[0]
    if isinstance(returned_state, list):
        returned_state = returned_state[0]

    if code and returned_state == state:
        session = exchange_code_for_session(code, st.session_state.get("pkce_verifier", ""))
        access_token = session.get("access_token")
        if access_token:
            st.session_state["session"] = {
                "access_token": access_token,
                "refresh_token": session.get("refresh_token"),
                "expires_at": session.get("expires_at"),
            }
            user = get_user_from_access_token(access_token)
            if is_authorized(user):
                st.session_state["user"] = user
                st.session_state["just_logged_in"] = True
                if hasattr(st, "query_params"):
                    st.query_params.clear()
                else:
                    st.experimental_set_query_params()
                return True, False
            st.sidebar.error("Not authorized.")
            return False, False

    session = st.session_state.get("session", {})
    if session.get("access_token") and session.get("expires_at") and time.time() > float(session["expires_at"]):
        refreshed = refresh_access_token(session.get("refresh_token", ""))
        if refreshed.get("access_token"):
            st.session_state["session"] = {
                "access_token": refreshed.get("access_token"),
                "refresh_token": refreshed.get("refresh_token", session.get("refresh_token")),
                "expires_at": refreshed.get("expires_at"),
            }

    user = st.session_state.get("user")
    if user and is_authorized(user):
        st.sidebar.success(f"Authorized: {user.get('email')}")
        if st.sidebar.button("Log out"):
            for key in ["user", "session", "oauth_state", "pkce_verifier", "pkce_challenge"]:
                st.session_state.pop(key, None)
        return True, False

    if DEMO_MODE:
        st.sidebar.info("Demo mode enabled. View-only access.")
        return True, True

    if LOCAL_TEST_MODE and (not os.getenv("SUPABASE_URL") or not os.getenv("SUPABASE_REDIRECT_URL")):
        st.sidebar.warning("LOCAL_TEST_MODE enabled: auth bypassed for local validation.")
        return True, False

    oauth_url = build_google_oauth_url(redirect_url, challenge, state)
    if oauth_url:
        st.sidebar.markdown(f"[Login with Google]({oauth_url})")
    else:
        st.sidebar.warning("Missing Supabase OAuth configuration.")
    return False, False


def load_dataset(uploaded):
    size_mb = uploaded.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise ValueError(f"File exceeds MAX_UPLOAD_MB ({MAX_UPLOAD_MB}MB)")
    if uploaded.name.endswith(".csv"):
        return pd.read_csv(uploaded)
    if uploaded.name.endswith((".xls", ".xlsx")):
        return pd.read_excel(uploaded)
    if uploaded.name.endswith(".json"):
        return pd.read_json(uploaded)
    raise ValueError("Unsupported file type")


def set_df_state(df: pd.DataFrame):
    st.session_state["df_raw"] = df.copy()
    st.session_state["df"] = df.copy()
    st.session_state["pipeline_steps"] = []


def get_df_state() -> pd.DataFrame:
    return st.session_state.get("df")


def main():
    inject_styles()
    st.markdown('<div class="app-title">Data Analysis Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Production-ready personal analytics copilot.</div>', unsafe_allow_html=True)
    with st.expander("Quick local test guide"):
        st.markdown("""
        1. Run `streamlit run app.py`.
        2. If OAuth env vars are not configured, LOCAL_TEST_MODE allows direct access.
        3. Click **Load sample dataset** to test cleaning, stats, visualizations, and pipeline replay instantly.
        4. Set `LOCAL_TEST_MODE=0` in production to enforce OAuth-only access.
        """)

    authorized, demo_only = login_section()
    if st.session_state.pop("just_logged_in", False):
        st.success("Login successful.")
        st.rerun()
    if not authorized:
        st.warning("Please authenticate with Google OAuth to continue.")
        st.stop()

    st.sidebar.header("Session Security")
    st.sidebar.caption(f"Max upload size: {MAX_UPLOAD_MB}MB")
    st.sidebar.caption("Env allowlist: AUTHORIZED_EMAIL / AUTHORIZED_EMAILS / AUTHORIZED_DOMAIN")

    card("Upload Dataset")
    c1, c2 = st.columns([2, 1])
    with c1:
        uploaded = st.file_uploader("Upload CSV / Excel / JSON", type=["csv", "xls", "xlsx", "json"])
    with c2:
        if st.button("Load sample dataset"):
            df = sample_dataset()
            set_df_state(df)
            st.success("Loaded built-in sample dataset for local testing")
            uploaded = None
    if uploaded:
        try:
            df = load_dataset(uploaded)
            set_df_state(df)
            st.success(f"Loaded `{uploaded.name}` - {df.shape[0]} rows, {df.shape[1]} cols")
        except Exception as e:
            st.error(f"Error loading file: {e}")
    end_card()

    df = get_df_state()
    if df is None:
        st.info("Upload a dataset to begin.")
        return

    left, right = st.columns([3, 2])

    with left:
        card("Data Quality & Cleaning")
        if st.checkbox("Show messy data detection"):
            st.table(detect_missing(df))
            st.write({"duplicates": int(detect_duplicates(df))})
            st.json(detect_outliers_zscore(df))
            st.json(detect_outliers_iqr(df))

        if st.button("Clean string columns", disabled=demo_only):
            df = df.copy()
            cols = list(df.select_dtypes(include=["object"]).columns)
            for c in cols:
                df[c] = clean_strings(df[c])
            st.session_state["df"] = df
            add_pipeline_step("clean_strings", {"columns": cols})
            st.success("String columns cleaned")

        col_choice = st.multiselect("Columns to operate on", options=list(df.columns))
        strategy = st.selectbox("Missing strategy", ["mean", "median", "mode", "value"])
        value = st.text_input("Value", value="") if strategy == "value" else None
        if st.button("Apply fill missing", disabled=demo_only):
            df = fill_missing(df, strategy=strategy, columns=col_choice or None, value=value)
            st.session_state["df"] = df
            add_pipeline_step("fill_missing", {"strategy": strategy, "columns": col_choice or None, "value": value})

        if st.button("Drop columns with >50% missing", disabled=demo_only):
            df = drop_missing(df, threshold=0.5)
            st.session_state["df"] = df
            add_pipeline_step("drop_missing", {"threshold": 0.5})

        norm_cols = st.multiselect("Numeric columns", options=list(df.select_dtypes(include=["number"]).columns))
        norm_strategy = st.selectbox("Normalization", ["min-max", "z-score"])
        if st.button("Apply normalization", disabled=demo_only):
            df = normalize_minmax(df, norm_cols or None) if norm_strategy == "min-max" else normalize_zscore(df, norm_cols or None)
            st.session_state["df"] = df
            add_pipeline_step("normalize", {"strategy": norm_strategy, "columns": norm_cols or None})

        col_to_convert = st.selectbox("Column", options=list(df.columns), key="convert_col")
        target_type = st.selectbox("Target type", ["numeric", "datetime", "string"], key="convert_type")
        if st.button("Convert", disabled=demo_only):
            df = convert_column_type(df, col_to_convert, target_type)
            st.session_state["df"] = df
            add_pipeline_step("convert_type", {"column": col_to_convert, "target": target_type})
        end_card()

        card("Processing")
        fcol = st.selectbox("Filter column", options=list(df.columns), key="filter_col")
        if pd.api.types.is_numeric_dtype(df[fcol]):
            op = st.selectbox("Operator", [">", ">=", "<", "<=", "=="], key="filter_op")
            fval = st.number_input("Value", value=0.0, key="filter_val")
            if st.button("Apply filter", disabled=demo_only):
                if op == ">":
                    df = df[df[fcol] > fval]
                elif op == ">=":
                    df = df[df[fcol] >= fval]
                elif op == "<":
                    df = df[df[fcol] < fval]
                elif op == "<=":
                    df = df[df[fcol] <= fval]
                else:
                    df = df[df[fcol] == fval]
                st.session_state["df"] = df
                add_pipeline_step("filter_numeric", {"column": fcol, "operator": op, "value": fval})
        else:
            ftext = st.text_input("Text contains", key="filter_text")
            if st.button("Apply text filter", disabled=demo_only):
                df = df[df[fcol].astype(str).str.contains(ftext, case=False, na=False)]
                st.session_state["df"] = df
                add_pipeline_step("filter_text", {"column": fcol, "contains": ftext})

        sort_col = st.selectbox("Sort by", options=list(df.columns), key="sort_col")
        ascending = st.checkbox("Ascending", value=True)
        if st.button("Apply sort", disabled=demo_only):
            df = df.sort_values(by=sort_col, ascending=ascending)
            st.session_state["df"] = df
            add_pipeline_step("sort", {"column": sort_col, "ascending": ascending})
        end_card()

    with right:
        card("Reproducible Pipeline")
        steps = st.session_state.get("pipeline_steps", [])
        st.write(f"Recorded steps: {len(steps)}")
        if steps:
            st.json(steps)

        if st.button("Replay pipeline from raw", disabled=demo_only):
            out = run_pipeline(st.session_state["df_raw"], steps)
            st.session_state["df"] = out
            st.success("Pipeline replayed")

        if steps:
            st.download_button(
                "Download pipeline JSON",
                data=steps_to_json(steps),
                file_name="pipeline.json",
                mime="application/json",
            )

        uploaded_pipeline = st.file_uploader("Import pipeline JSON", type=["json"], key="pipeline_json")
        if uploaded_pipeline is not None and st.button("Load & run imported pipeline", disabled=demo_only):
            try:
                imported_steps = steps_from_json(uploaded_pipeline.read())
                st.session_state["pipeline_steps"] = imported_steps
                st.session_state["df"] = run_pipeline(st.session_state["df_raw"], imported_steps)
                st.success("Imported pipeline executed")
            except Exception as e:
                st.error(f"Invalid pipeline: {e}")

        if st.button("Reset to raw dataset", disabled=demo_only):
            st.session_state["df"] = st.session_state["df_raw"].copy()
            st.session_state["pipeline_steps"] = []
            st.success("State reset")
        end_card()

        card("Insights & Report")
        summary = generate_summary_report(df)
        st.text(summary)

        st.subheader("AI Narrative Insights")
        if st.button("Generate AI narrative"):
            narrative, err = generate_llm_narrative(df, summary)
            if err:
                st.warning(f"AI unavailable: {err}")
            else:
                st.session_state["ai_narrative"] = narrative

        ai_narrative = st.session_state.get("ai_narrative", "")
        if ai_narrative:
            st.markdown(ai_narrative)

        if st.button("Generate report PDF", disabled=demo_only):
            charts = []
            numeric_cols = list(df.select_dtypes(include=["number"]).columns)
            if numeric_cols:
                charts.append(plot_heatmap(df.select_dtypes(include=["number"])))
            report_text = summary + ("\n\nAI Narrative\n" + ai_narrative if ai_narrative else "")
            pdf = report_to_pdf(report_text, charts)
            st.download_button("Download report PDF", data=pdf, file_name="report.pdf", mime="application/pdf")
        end_card()

    card("Statistics & Visualizations")
    numeric_cols = list(df.select_dtypes(include=["number"]).columns)
    cat_cols = list(df.select_dtypes(exclude=["number"]).columns)

    if st.checkbox("Show summary statistics"):
        st.dataframe(summary_stats(df))

    if numeric_cols:
        col = st.selectbox("CI column", options=numeric_cols)
        if st.button("Compute CI"):
            st.write({"95% CI": confidence_interval(df[col].dropna())})

    if len(numeric_cols) >= 2:
        t1 = st.selectbox("Series 1", options=numeric_cols, key="t1")
        t2 = st.selectbox("Series 2", options=numeric_cols, key="t2")
        if st.button("Run t-test"):
            st.write(t_test(df[t1], df[t2]))

        x = st.selectbox("Regression X", options=numeric_cols, key="rx")
        y = st.selectbox("Regression Y", options=numeric_cols, key="ry")
        if st.button("Run linear regression"):
            st.write(linear_regression(df[x], df[y]))

        if st.button("Show scatter"):
            st.image(plot_scatter(df, x, y), width="stretch")

    if len(cat_cols) >= 2:
        c1 = st.selectbox("Category A", options=cat_cols)
        c2 = st.selectbox("Category B", options=cat_cols)
        if st.button("Run chi-square"):
            st.write(chi_square_test(df[c1], df[c2]))

    if numeric_cols:
        hcol = st.selectbox("Histogram column", options=numeric_cols)
        if st.button("Show histogram"):
            st.image(plot_histogram(df[hcol]), width="stretch")

    if st.checkbox("Show correlation heatmap") and numeric_cols:
        st.image(plot_heatmap(df.select_dtypes(include=["number"])), width="stretch")

    dist = st.selectbox("Distribution", ["normal", "binomial"])
    if dist == "normal":
        mu = st.number_input("Mean", value=0.0)
        sigma = st.number_input("Std", value=1.0, min_value=0.0001)
        if st.button("Plot normal"):
            st.image(plot_line(normal_distribution(mu, sigma), "x", "pdf", "Normal PDF"), width="stretch")
    else:
        n = st.number_input("Trials", value=10, min_value=1, step=1)
        p = st.slider("Success probability", 0.0, 1.0, 0.5)
        if st.button("Plot binomial"):
            st.image(plot_bar(binomial_distribution(int(n), float(p)), "k", "pmf", "Binomial PMF"), width="stretch")
    end_card()

    card("Export & Share")
    if not demo_only:
        st.download_button("Download cleaned CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="cleaned.csv", mime="text/csv")
        with io.BytesIO() as buf:
            df.to_excel(buf, index=False)
            buf.seek(0)
            st.download_button("Download cleaned Excel", data=buf.read(), file_name="cleaned.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("Download cleaned JSON", data=df.to_json(orient="records").encode("utf-8"), file_name="cleaned.json", mime="application/json")

        to_email = st.text_input("Send to email")
        if to_email:
            subject = "Data Analysis Report"
            body = "Attached is your data analysis report and cleaned dataset."
            mailto = f"mailto:{to_email}?subject={quote(subject)}&body={quote(body)}"
            st.markdown(f"[Open email client]({mailto})")
    else:
        st.info("Demo mode disables exports and email links.")
    end_card()

    st.dataframe(df.head(100), width="stretch")
    st.caption(f"Authorized email anchor: {AUTHORIZED_EMAIL or 'not set'}")


if __name__ == "__main__":
    main()
