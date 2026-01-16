import streamlit as st
import pandas as pd
import io
import os
from dotenv import load_dotenv

load_dotenv()

from auth import validate_supabase_token, is_authorized
from cleaning import detect_missing, detect_duplicates, detect_outliers_zscore, clean_strings, fill_missing, drop_missing
from stats import summary_stats, confidence_interval, t_test, correlation_matrix
from visualization import plot_histogram, plot_scatter, plot_heatmap
from ai_insights import generate_summary_report, report_to_pdf, send_email_with_report

st.set_page_config(page_title="Data Analysis Assistant (MVP)", layout='centered')

# Minimal CSS for rounded buttons, inputs, cards, and high-contrast
_style = """
<style>
:root{--accent:#3478f6;--bg:#ffffff;--muted:#6b7280}
body {background-color: var(--bg);}
.stButton>button {border-radius: 10px; background-color: var(--accent); color: white; border: none; padding: 8px 14px}
.stButton>button:hover {filter: brightness(0.95); box-shadow: 0 4px 12px rgba(52,120,246,0.12)}
input, textarea {border-radius: 8px; border: 1px solid #e5e7eb; padding: 8px}
.stFileUpload {border-radius: 8px}
.card {background: #fff; border: 1px solid #eef2ff; border-radius: 12px; padding: 18px; box-shadow: 0 6px 18px rgba(15,23,36,0.03); margin-bottom: 16px}
h1, h2, h3 {font-family: 'Open Sans', Roboto, Arial, sans-serif}
.muted {color: var(--muted); font-size: 0.95rem}
@media (max-width: 600px) { .card {padding:12px} }
</style>
"""
st.markdown(_style, unsafe_allow_html=True)


def login_section():
    st.sidebar.header("Login")
    st.sidebar.write("Paste your Supabase user `id_token` (short-term) to authenticate.")
    token = st.sidebar.text_area("Supabase id_token", height=80)
    st.sidebar.markdown("\n")
    st.sidebar.markdown("**Demo mode**: enable view-only demo for recruiters/peers")
    demo = st.sidebar.checkbox("Demo mode (view-only)")
    if token:
        user = validate_supabase_token(token)
        if is_authorized(user):
            st.sidebar.success(f"Authorized: {user.get('email')}")
            return True, demo
        else:
            st.sidebar.error("Not authorized.")
            return False, demo
    st.sidebar.info("Sign in via Supabase Google OAuth in production (not configured).")
    return False, demo


def main():
    st.title("Data Analysis Assistant — Minimal MVP")
    authorized, demo_mode = login_section()
    if not authorized and not demo_mode:
        st.warning("Please authenticate with a Supabase id_token to continue.")
        st.stop()
    if demo_mode and not authorized:
        st.info("Demo mode: view-only access. Editing and emailing are disabled.")

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Upload Dataset")
    uploaded = st.file_uploader("Upload CSV / Excel / JSON", type=['csv', 'xls', 'xlsx', 'json'], help='Supported: CSV, XLS, XLSX, JSON')
    st.markdown('</div>', unsafe_allow_html=True)
    df = None
    # If demo mode is enabled and no file uploaded, load a small sample dataset
    if demo_mode and not uploaded:
        df = pd.DataFrame({
            'date': pd.date_range(start='2020-01-01', periods=10, freq='D'),
            'value': [10,12,9,11,13,12,14,13,15,16],
            'category': ['A','A','B','B','A','C','B','C','A','B']
        })
        st.info('Loaded demo dataset (view-only)')
        st.dataframe(df.head(20))
    if uploaded:
        try:
            if uploaded.name.endswith('.csv'):
                df = pd.read_csv(uploaded)
            elif uploaded.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(uploaded)
            elif uploaded.name.endswith('.json'):
                df = pd.read_json(uploaded)
            st.success(f"Loaded `{uploaded.name}` — {df.shape[0]} rows, {df.shape[1]} cols")
            st.dataframe(df.head(50))
        except Exception as e:
            st.error(f"Error loading file: {e}")

    if df is None:
        st.info("Upload a dataset to enable cleaning, stats, and visualizations.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Data Quality & Cleaning")
    if st.checkbox("Show messy data detection"):
        st.subheader("Missing values")
        st.table(detect_missing(df))
        st.subheader("Duplicate rows")
        st.write(detect_duplicates(df))
        st.subheader("Outlier counts (Z-score)")
        st.json(detect_outliers_zscore(df))

    st.subheader("String cleaning options")
    if not demo_mode:
        if st.button("Clean string columns (trim, lower, remove special)"):
            for c in df.select_dtypes(include=['object']).columns:
                df[c] = clean_strings(df[c])
            st.success("String columns cleaned.")
            st.dataframe(df.head(20))
    else:
        st.info("Demo mode enabled — editing disabled")

    st.subheader("Missing value handling")
    col_choice = st.multiselect("Columns to operate on", options=list(df.columns), default=None)
    strategy = st.selectbox("Strategy", ['mean', 'median', 'mode', 'value'])
    value = None
    if strategy == 'value':
        value = st.text_input("Value to fill with")
    if not demo_mode:
        if st.button("Apply fill missing"):
            df = fill_missing(df, strategy=strategy, columns=col_choice if col_choice else None, value=value)
            st.success("Missing values filled")

    if not demo_mode:
        if st.button("Drop columns with >50% missing"):
            df = drop_missing(df, threshold=0.5)
            st.success("Dropped sparse columns")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Statistics & Probability")
    if st.checkbox("Show summary statistics"):
        st.dataframe(summary_stats(df))

    numeric_cols = list(df.select_dtypes(include=['number']).columns)
    if numeric_cols:
        st.subheader("Confidence Interval")
        col = st.selectbox("Column for CI", options=numeric_cols)
        if st.button("Compute CI"):
            ci = confidence_interval(df[col].dropna())
            st.write({"95% CI": ci})

    # T-test UI
    if len(numeric_cols) >= 2:
        st.subheader("T-test (two independent samples)")
        t1 = st.selectbox("Sample 1", options=numeric_cols, key='t1')
        t2 = st.selectbox("Sample 2", options=numeric_cols, key='t2')
        if st.button("Run t-test"):
            res = t_test(df[t1], df[t2])
            st.write(res)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Visualizations")
    if numeric_cols:
        st.subheader("Histogram")
        hcol = st.selectbox("Histogram column", options=numeric_cols, key='hist')
        if st.button("Show histogram"):
            png = plot_histogram(df[hcol])
            st.image(png)
            st.download_button("Download histogram PNG", data=png, file_name=f"hist_{hcol}.png", mime='image/png')

    if len(numeric_cols) >= 2:
        st.subheader("Scatter plot")
        x = st.selectbox("X", options=numeric_cols, key='x')
        y = st.selectbox("Y", options=numeric_cols, key='y')
        if st.button("Show scatter"):
            png = plot_scatter(df, x, y)
            st.image(png)
            st.download_button("Download scatter PNG", data=png, file_name=f"scatter_{x}_{y}.png", mime='image/png')

    if st.checkbox("Show correlation heatmap"):
        png = plot_heatmap(df.select_dtypes(include=['number']))
        st.image(png)
        st.download_button("Download heatmap PNG", data=png, file_name=f"heatmap.png", mime='image/png')
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Export & Report")
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download cleaned CSV", data=csv, file_name='cleaned.csv', mime='text/csv')
    with io.BytesIO() as buf:
        df.to_excel(buf, index=False)
        buf.seek(0)
        st.download_button("Download cleaned Excel", data=buf.read(), file_name='cleaned.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

    if st.button("Generate report PDF"):
        text = generate_summary_report(df)
        charts = []
        if numeric_cols:
            charts.append(plot_heatmap(df.select_dtypes(include=['number'])))
        pdf = report_to_pdf(text, charts)
        st.download_button("Download report PDF", data=pdf, file_name='report.pdf', mime='application/pdf')

    st.subheader("Email report (SendGrid)")
    to_email = st.text_input("Send to email")
    if not demo_mode:
        if st.button("Send report"):
            text = generate_summary_report(df)
            pdf = report_to_pdf(text, [])
            ok = send_email_with_report(to_email, "Data Analysis Report", text, pdf)
            if ok:
                st.success("Email sent")
            else:
                st.error("Email failed (configure SENDGRID_API_KEY and SENDGRID_FROM)")
    else:
        st.info("Demo mode enabled — emailing disabled")

    # JSON export
    st.subheader("Exports")
    json_data = df.to_json(orient='records')
    st.download_button("Download cleaned JSON", data=json_data, file_name='cleaned.json', mime='application/json')
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    main()
