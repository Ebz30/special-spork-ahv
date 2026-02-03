import io
import os
import secrets
import time
from urllib.parse import quote

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from auth import (
    generate_pkce_pair,
    build_google_oauth_url,
    exchange_code_for_session,
    get_user_from_access_token,
    refresh_access_token,
    is_authorized,
)
from cleaning import (
    detect_missing,
    detect_duplicates,
    detect_outliers_zscore,
    detect_outliers_iqr,
    clean_strings,
    fill_missing,
    drop_missing,
    normalize_minmax,
    normalize_zscore,
    convert_column_type,
)
from stats import (
    summary_stats,
    confidence_interval,
    t_test,
    chi_square_test,
    correlation_matrix,
    normal_distribution,
    binomial_distribution,
    linear_regression,
)
from visualization import (
    plot_histogram,
    plot_scatter,
    plot_heatmap,
    plot_bar,
    plot_line,
)
from ai_insights import generate_summary_report, report_to_pdf

load_dotenv()

st.set_page_config(page_title="Data Analysis Assistant - Minimal MVP", layout="centered")

AUTHORIZED_EMAIL = os.getenv("AUTHORIZED_EMAIL", "").strip()
DEMO_MODE = os.getenv("DEMO_MODE", "0").strip() == "1"


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;600;700&display=swap');
        @import url('https://fonts.googleapis.com/icon?family=Material+Icons');

        html, body, [class*="css"]  {
            font-family: 'Open Sans', sans-serif;
        }
        .app-card {
            background: #ffffff;
            border: 1px solid #e6e6e6;
            border-radius: 16px;
            padding: 18px 20px;
            margin: 10px 0 18px 0;
            box-shadow: 0 4px 16px rgba(0,0,0,0.04);
        }
        .app-title {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .app-subtitle {
            color: #555;
            margin-bottom: 12px;
        }
        .icon-title {
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 600;
            font-size: 18px;
            margin-bottom: 8px;
        }
        .material-icons {
            font-size: 20px;
            color: #1b5eda;
        }
        .accent {
            color: #1b5eda;
            font-weight: 600;
        }
        .stButton>button {
            border-radius: 999px;
            border: 1px solid #1b5eda;
            color: #1b5eda;
            background: #ffffff;
            padding: 0.4rem 1rem;
        }
        .stButton>button:hover {
            background: #1b5eda;
            color: #ffffff;
        }
        .stTextInput>div>div>input,
        .stTextArea>div>div>textarea,
        .stSelectbox>div>div>div,
        .stMultiSelect>div>div>div {
            border-radius: 10px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, icon: str):
    st.markdown(
        f"""
        <div class="app-card">
            <div class="icon-title">
                <span class="material-icons">{icon}</span>
                <span>{title}</span>
            </div>
        """,
        unsafe_allow_html=True,
    )


def end_card():
    st.markdown("</div>", unsafe_allow_html=True)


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
                st.session_state.pop("auth_error", None)
                st.sidebar.success(f"Authorized: {user.get('email')}")
                st.sidebar.caption("Logged in via Google OAuth.")
                if hasattr(st, "query_params"):
                    st.query_params.clear()
                else:
                    st.experimental_set_query_params()
                return True, False
            st.sidebar.error("Not authorized.")
            return False, False
        st.sidebar.error("Login failed. Try again.")
        err = session.get("_error")
        if err:
            st.sidebar.caption(f"Auth error: {err}")
            st.session_state["auth_error"] = err
    elif code and returned_state != state:
        st.sidebar.error("Invalid login state. Please retry.")
        st.session_state["auth_error"] = "Invalid OAuth state returned from provider."

    session = st.session_state.get("session", {})
    access_token = session.get("access_token")
    refresh_token = session.get("refresh_token")
    expires_at = session.get("expires_at")
    if access_token and expires_at and time.time() > float(expires_at) and refresh_token:
        refreshed = refresh_access_token(refresh_token)
        if refreshed.get("access_token"):
            st.session_state["session"] = {
                "access_token": refreshed.get("access_token"),
                "refresh_token": refreshed.get("refresh_token", refresh_token),
                "expires_at": refreshed.get("expires_at"),
            }
        else:
            err = refreshed.get("_error")
            if err:
                st.sidebar.caption(f"Session refresh error: {err}")
                st.session_state["auth_error"] = err

    user = st.session_state.get("user")
    if user and is_authorized(user):
        st.sidebar.success(f"Authorized: {user.get('email')}")
        if st.sidebar.button("Log out"):
            st.session_state.pop("user", None)
            st.session_state.pop("session", None)
            st.session_state.pop("oauth_state", None)
            st.session_state.pop("pkce_verifier", None)
            st.session_state.pop("pkce_challenge", None)
            st.session_state.pop("auth_error", None)
        return True, False

    if DEMO_MODE:
        st.sidebar.info("Demo mode enabled. View-only access.")
        return True, True

    oauth_url = build_google_oauth_url(redirect_url, challenge, state)
    if oauth_url:
        st.sidebar.markdown(f"[Login with Google]({oauth_url})")
        st.sidebar.caption("Uses Supabase OAuth redirect flow.")
    else:
        st.sidebar.warning("Missing Supabase OAuth configuration.")
    return False, False


def load_dataset(uploaded):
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


def get_df_state() -> pd.DataFrame:
    return st.session_state.get("df")


def main():
    inject_styles()

    st.markdown('<div class="app-title">Data Analysis Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Secure, minimal tool for cleaning, analyzing, and visualizing datasets.</div>',
        unsafe_allow_html=True,
    )

    authorized, demo_only = login_section()
    auth_error = st.session_state.get("auth_error")
    if auth_error and not authorized:
        st.error(f"Authentication error: {auth_error}")
    if st.session_state.pop("just_logged_in", False):
        st.success("Login successful. Redirecting to your workspace.")
        if hasattr(st, "rerun"):
            st.rerun()
        else:
            st.experimental_rerun()
    disable_actions = demo_only
    if not authorized:
        st.warning("Please authenticate with Google OAuth to continue.")
        st.stop()

    card("Upload Dataset", "upload")
    uploaded = st.file_uploader("Upload CSV / Excel / JSON", type=["csv", "xls", "xlsx", "json"])
    if uploaded:
        try:
            df = load_dataset(uploaded)
            set_df_state(df)
            st.success(f"Loaded `{uploaded.name}` - {df.shape[0]} rows, {df.shape[1]} cols")
            st.dataframe(df.head(50))
        except Exception as e:
            st.error(f"Error loading file: {e}")
    end_card()

    df = get_df_state()
    if df is None:
        st.info("Upload a dataset to enable cleaning, stats, and visualizations.")
        return

    card("Data Quality & Cleaning", "cleaning_services")
    if st.checkbox("Show messy data detection"):
        st.subheader("Missing values")
        st.table(detect_missing(df))
        st.subheader("Duplicate rows")
        st.write(detect_duplicates(df))
        st.subheader("Outlier counts (Z-score)")
        st.json(detect_outliers_zscore(df))
        st.subheader("Outlier counts (IQR)")
        st.json(detect_outliers_iqr(df))

    st.subheader("String cleaning")
    if st.button("Clean string columns (trim, lower, remove special)", disabled=disable_actions):
        df = df.copy()
        for c in df.select_dtypes(include=["object"]).columns:
            df[c] = clean_strings(df[c])
        st.session_state["df"] = df
        st.success("String columns cleaned.")
        st.dataframe(df.head(20))

    st.subheader("Missing value handling")
    col_choice = st.multiselect("Columns to operate on", options=list(df.columns))
    strategy = st.selectbox("Strategy", ["mean", "median", "mode", "value"])
    value = None
    if strategy == "value":
        value = st.text_input("Value to fill with")
    if st.button("Apply fill missing", disabled=disable_actions):
        df = fill_missing(df, strategy=strategy, columns=col_choice if col_choice else None, value=value)
        st.session_state["df"] = df
        st.success("Missing values filled")

    if st.button("Drop columns with >50% missing", disabled=disable_actions):
        df = drop_missing(df, threshold=0.5)
        st.session_state["df"] = df
        st.success("Dropped sparse columns")

    st.subheader("Normalize numeric columns")
    norm_cols = st.multiselect("Numeric columns to normalize", options=list(df.select_dtypes(include=["number"]).columns))
    norm_strategy = st.selectbox("Normalization", ["min-max", "z-score"])
    if st.button("Apply normalization", disabled=disable_actions):
        if norm_strategy == "min-max":
            df = normalize_minmax(df, columns=norm_cols if norm_cols else None)
        else:
            df = normalize_zscore(df, columns=norm_cols if norm_cols else None)
        st.session_state["df"] = df
        st.success("Normalization applied")

    st.subheader("Convert column type")
    col_to_convert = st.selectbox("Column", options=list(df.columns), key="convert_col")
    target_type = st.selectbox("Target type", ["numeric", "datetime", "string"], key="convert_type")
    if st.button("Convert", disabled=disable_actions):
        df = convert_column_type(df, col_to_convert, target_type)
        st.session_state["df"] = df
        st.success("Column conversion complete")
    end_card()

    card("Processing Operations", "tune")
    st.subheader("Filter rows")
    fcol = st.selectbox("Filter column", options=list(df.columns), key="filter_col")
    if pd.api.types.is_numeric_dtype(df[fcol]):
        op = st.selectbox("Operator", [">", ">=", "<", "<=", "=="], key="filter_op")
        fval = st.number_input("Value", value=0.0, key="filter_val")
        if st.button("Apply filter", disabled=disable_actions):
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
            st.success("Filter applied")
    else:
        ftext = st.text_input("Text contains", key="filter_text")
        if st.button("Apply filter", disabled=disable_actions):
            df = df[df[fcol].astype(str).str.contains(ftext, case=False, na=False)]
            st.session_state["df"] = df
            st.success("Filter applied")

    st.subheader("Group & aggregate")
    group_cols = st.multiselect("Group by", options=list(df.columns))
    agg_cols = st.multiselect("Aggregate numeric columns", options=list(df.select_dtypes(include=["number"]).columns))
    agg_func = st.selectbox("Aggregation", ["mean", "sum", "count", "min", "max"])
    if st.button("Apply groupby"):
        if group_cols and agg_cols:
            grouped = df.groupby(group_cols)[agg_cols].agg(agg_func).reset_index()
            st.dataframe(grouped.head(50))
        else:
            st.info("Select at least one group and one numeric column.")

    st.subheader("Merge / join datasets")
    uploaded_b = st.file_uploader("Upload second dataset", type=["csv", "xls", "xlsx", "json"], key="upload_b")
    if uploaded_b:
        try:
            df_b = load_dataset(uploaded_b)
            st.success(f"Loaded `{uploaded_b.name}` - {df_b.shape[0]} rows, {df_b.shape[1]} cols")
            left_key = st.selectbox("Left key", options=list(df.columns), key="left_key")
            right_key = st.selectbox("Right key", options=list(df_b.columns), key="right_key")
            how = st.selectbox("Join type", ["left", "right", "inner", "outer"])
            if st.button("Apply merge", disabled=disable_actions):
                df = df.merge(df_b, left_on=left_key, right_on=right_key, how=how)
                st.session_state["df"] = df
                st.success("Merge completed")
        except Exception as e:
            st.error(f"Error loading second dataset: {e}")
    end_card()

    card("Statistics & Probability", "insights")
    if st.checkbox("Show summary statistics"):
        st.dataframe(summary_stats(df))

    numeric_cols = list(df.select_dtypes(include=["number"]).columns)
    if numeric_cols:
        st.subheader("Confidence Interval")
        col = st.selectbox("Column for CI", options=numeric_cols, key="ci_col")
        if st.button("Compute CI"):
            ci = confidence_interval(df[col].dropna())
            st.write({"95% CI": ci})

        st.subheader("T-test (two numeric columns)")
        tcol1 = st.selectbox("Series 1", options=numeric_cols, key="t1")
        tcol2 = st.selectbox("Series 2", options=numeric_cols, key="t2")
        if st.button("Run t-test"):
            res = t_test(df[tcol1], df[tcol2])
            st.write(res)
            p = res.get("p")
            if p is not None:
                msg = "likely different" if p < 0.05 else "not clearly different"
                st.caption(f"Plain-language: the two groups are {msg} (p < 0.05 threshold).")

    cat_cols = list(df.select_dtypes(exclude=["number"]).columns)
    if len(cat_cols) >= 2:
        st.subheader("Chi-square test (two categorical columns)")
        c1 = st.selectbox("Category A", options=cat_cols, key="c1")
        c2 = st.selectbox("Category B", options=cat_cols, key="c2")
        if st.button("Run chi-square"):
            res = chi_square_test(df[c1], df[c2])
            st.write(res)
            p = res.get("p")
            if p is not None:
                msg = "likely associated" if p < 0.05 else "not clearly associated"
                st.caption(f"Plain-language: the categories are {msg} (p < 0.05 threshold).")

    if numeric_cols:
        st.subheader("Correlation & regression")
        rcol1 = st.selectbox("X", options=numeric_cols, key="r1")
        rcol2 = st.selectbox("Y", options=numeric_cols, key="r2")
        if st.button("Compute correlation"):
            corr = correlation_matrix(df[numeric_cols])
            st.dataframe(corr)
        if st.button("Run linear regression"):
            res = linear_regression(df[rcol1], df[rcol2])
            st.write(res)
            r2 = res.get("r2")
            if r2 is not None:
                strength = "strong" if r2 >= 0.7 else "moderate" if r2 >= 0.4 else "weak"
                st.caption(f"Plain-language: the linear relationship looks {strength} (R² = {r2:.2f}).")

    st.subheader("Distributions")
    dist_choice = st.selectbox("Distribution", ["normal", "binomial"])
    if dist_choice == "normal":
        mu = st.number_input("Mean (mu)", value=0.0)
        sigma = st.number_input("Std dev (sigma)", value=1.0, min_value=0.0001)
        if st.button("Plot normal PDF"):
            pdf = normal_distribution(mu, sigma)
            png = plot_line(pdf, x_col="x", y_col="pdf", title="Normal PDF")
            st.image(png)
            st.download_button("Download PDF chart", data=png, file_name="normal_pdf.png", mime="image/png")
    else:
        n = st.number_input("Trials (n)", value=10, min_value=1, step=1)
        p = st.slider("Success probability (p)", min_value=0.0, max_value=1.0, value=0.5)
        if st.button("Plot binomial PMF"):
            pmf = binomial_distribution(int(n), float(p))
            png = plot_bar(pmf, x_col="k", y_col="pmf", title="Binomial PMF")
            st.image(png)
            st.download_button("Download PMF chart", data=png, file_name="binomial_pmf.png", mime="image/png")
    end_card()

    card("Visualizations", "stacked_line_chart")
    if numeric_cols:
        st.subheader("Histogram")
        hcol = st.selectbox("Histogram column", options=numeric_cols, key="hist")
        if st.button("Show histogram"):
            png = plot_histogram(df[hcol])
            st.image(png)
            st.download_button("Download histogram PNG", data=png, file_name=f"hist_{hcol}.png", mime="image/png")

    if len(numeric_cols) >= 2:
        st.subheader("Scatter plot")
        x = st.selectbox("X", options=numeric_cols, key="x")
        y = st.selectbox("Y", options=numeric_cols, key="y")
        if st.button("Show scatter"):
            png = plot_scatter(df, x, y)
            st.image(png)
            st.download_button("Download scatter PNG", data=png, file_name=f"scatter_{x}_{y}.png", mime="image/png")

    if cat_cols:
        st.subheader("Bar chart (category counts)")
        bcol = st.selectbox("Category column", options=cat_cols, key="bar")
        if st.button("Show bar chart"):
            counts = df[bcol].value_counts().reset_index()
            counts.columns = ["category", "count"]
            png = plot_bar(counts, x_col="category", y_col="count", title=f"Counts - {bcol}")
            st.image(png)
            st.download_button("Download bar PNG", data=png, file_name=f"bar_{bcol}.png", mime="image/png")

    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if date_cols and numeric_cols:
        st.subheader("Time-series line chart")
        dcol = st.selectbox("Date column", options=date_cols, key="date")
        vcol = st.selectbox("Value column", options=numeric_cols, key="value")
        if st.button("Show time series"):
            series_df = df[[dcol, vcol]].dropna().sort_values(by=dcol)
            png = plot_line(series_df, x_col=dcol, y_col=vcol, title=f"{vcol} over time")
            st.image(png)
            st.download_button("Download line PNG", data=png, file_name=f"line_{vcol}.png", mime="image/png")

    if st.checkbox("Show correlation heatmap"):
        png = plot_heatmap(df.select_dtypes(include=["number"]))
        st.image(png)
        st.download_button("Download heatmap PNG", data=png, file_name="heatmap.png", mime="image/png")
    end_card()

    card("Insights & Report", "summarize")
    st.subheader("Auto-summary")
    summary = generate_summary_report(df)
    st.text(summary)

    if st.button("Generate report PDF", disabled=disable_actions):
        charts = []
        if numeric_cols:
            charts.append(plot_heatmap(df.select_dtypes(include=["number"])))
        pdf = report_to_pdf(summary, charts)
        st.download_button("Download report PDF", data=pdf, file_name="report.pdf", mime="application/pdf")
    end_card()

    card("Export & Share", "download")
    if not demo_only:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download cleaned CSV", data=csv, file_name="cleaned.csv", mime="text/csv")
        with io.BytesIO() as buf:
            df.to_excel(buf, index=False)
            buf.seek(0)
            st.download_button(
                "Download cleaned Excel",
                data=buf.read(),
                file_name="cleaned.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        json_data = df.to_json(orient="records").encode("utf-8")
        st.download_button("Download cleaned JSON", data=json_data, file_name="cleaned.json", mime="application/json")
    else:
        st.info("Demo mode disables downloads.")

    st.subheader("Send Email")
    if demo_only:
        st.info("Demo mode disables email links.")
    else:
        to_email = st.text_input("Send to email")
        subject = "Data Analysis Report"
        body = "Attached is your data analysis report and cleaned dataset."
        if to_email:
            mailto = f"mailto:{to_email}?subject={quote(subject)}&body={quote(body)}"
            st.markdown(f"[Open email client]({mailto})")
            st.caption("Your email client will open. Attach files manually.")
    end_card()

    st.caption(f"Authorized email: {AUTHORIZED_EMAIL or 'not set'}")


if __name__ == "__main__":
    main()
