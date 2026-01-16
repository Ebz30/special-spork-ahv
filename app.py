import streamlit as st
import pandas as pd
import io
import os
from dotenv import load_dotenv

load_dotenv()

from auth import validate_supabase_token, is_authorized, SUPABASE_URL, AUTHORIZED_EMAIL
from cleaning import detect_missing, detect_duplicates, detect_outliers_zscore, clean_strings, fill_missing, drop_missing
from stats import summary_stats, confidence_interval, t_test, correlation_matrix
from visualization import plot_histogram, plot_scatter, plot_heatmap, hist_plotly, scatter_plotly, heatmap_plotly
from ai_insights import generate_summary_report, report_to_pdf

st.set_page_config(page_title="Data Analysis Assistant (MVP)", layout='centered')

# Theme + fonts
_style = """
<link href="https://fonts.googleapis.com/css2?family=Open+Sans:wght@300;400;600&display=swap" rel="stylesheet">
<style>
:root{--accent:#3478f6;--bg:#ffffff;--muted:#6b7280}
body {background-color: var(--bg);}
*{font-family: 'Open Sans', Roboto, Arial, sans-serif}
.stButton>button {border-radius: 12px; background-color: var(--accent); color: white; border: none; padding: 8px 14px}
.stButton>button:hover {filter: brightness(0.95); box-shadow: 0 6px 20px rgba(52,120,246,0.12)}
input, textarea, .stTextInput>div>input {border-radius: 10px; border: 1px solid #e5e7eb; padding: 8px}
.stFileUpload {border-radius: 8px}
.card {background: #fff; border: 1px solid #edf2ff; border-radius: 14px; padding: 20px; box-shadow: 0 8px 24px rgba(15,23,36,0.04); margin-bottom: 18px}
.login-card {max-width:420px; margin:40px auto; padding:28px}
h1, h2, h3 {color:#0f1724}
.muted {color: var(--muted); font-size: 0.95rem}
@media (max-width: 600px) { .card {padding:14px} }
</style>
"""
st.markdown(_style, unsafe_allow_html=True)


def get_theme_css(dark: bool) -> str:
    if dark:
        return """
        <style>
        :root{--bg:#0b1220;--accent:#2bb673;--muted:#94a3b8}
        body {background-color: var(--bg); color: #e6eef6}
        .card {background: #081124; border: 1px solid #122236}
        .login-card {background: #081124}
        .stButton>button {background-color: #2bb673}
        </style>
        """
    else:
        return """
        <style>
        :root{--bg:#ffffff;--accent:#3478f6;--muted:#6b7280}
        body {background-color: var(--bg); color: #0f1724}
        .card {background: #fff; border: 1px solid #edf2ff}
        .login-card {background: #fff}
        .stButton>button {background-color: #3478f6}
        </style>
        """


def centered_login_card():
    st.markdown('<div class="card login-card">', unsafe_allow_html=True)
    st.markdown('<h2 style="text-align:center;">Sign in</h2>', unsafe_allow_html=True)
    st.markdown('<p class="muted" style="text-align:center;">Sign in with Google (Supabase OAuth)</p>', unsafe_allow_html=True)
    login_url = ''
    if SUPABASE_URL:
        # Basic Supabase OAuth link (user must set redirect in Supabase)
        login_url = f"{SUPABASE_URL}/auth/v1/authorize?provider=google"
    if login_url:
        st.markdown(f'<div style="text-align:center;"><a href="{login_url}"><button class="stButton">Login with Google</button></a></div>', unsafe_allow_html=True)
    else:
        st.info('Configure SUPABASE_URL in .env to enable OAuth login')
    st.markdown('</div>', unsafe_allow_html=True)


def login_section():
    st.sidebar.header("Authentication")
    st.sidebar.markdown("Paste your Supabase `id_token` (short-term) to authenticate or use demo mode.")
    token = st.sidebar.text_area("Supabase id_token", height=80)
    st.sidebar.markdown("\n")
    demo = st.sidebar.checkbox("Demo mode (view-only)")
    if token:
        user = validate_supabase_token(token)
        if is_authorized(user):
            st.sidebar.success(f"Authorized: {user.get('email')}")
            return True, demo
        else:
            st.sidebar.error("Not authorized.")
            return False, demo
    st.sidebar.info("Or sign in via Supabase Google OAuth (button on main view)")
    return False, demo


def render_upload_section(state):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header('Upload & Preview')
    uploaded = st.file_uploader('Upload CSV / Excel / JSON', type=['csv', 'xls', 'xlsx', 'json'], help='Supported: CSV, XLS, XLSX, JSON')
    df = None
    if state['demo'] and not uploaded:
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
            st.success(f'Loaded {uploaded.name} — {df.shape[0]} rows, {df.shape[1]} cols')
            st.dataframe(df.head(50))
        except Exception as e:
            st.error(f'Error loading file: {e}')
    st.markdown('</div>', unsafe_allow_html=True)
    return df


def render_cleaning_section(df, state):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header('Messy Data Detection & Cleaning')
    if st.checkbox('Show messy data detection'):
        st.subheader('Missing values')
        st.table(detect_missing(df))
        st.subheader('Duplicate rows')
        st.write(detect_duplicates(df))
        st.subheader('Outlier counts (Z-score)')
        st.json(detect_outliers_zscore(df))

    st.subheader('String cleaning options')
    if not state['demo']:
        if st.button('Clean string columns (trim, lower, remove special)'):
            for c in df.select_dtypes(include=['object']).columns:
                df[c] = clean_strings(df[c])
            st.success('String columns cleaned.')
            st.dataframe(df.head(20))
    else:
        st.info('Demo mode enabled — editing disabled')

    st.subheader('Missing value handling')
    col_choice = st.multiselect('Columns to operate on', options=list(df.columns), default=None)
    strategy = st.selectbox('Strategy', ['mean', 'median', 'mode', 'value'])
    value = None
    if strategy == 'value':
        value = st.text_input('Value to fill with')
    if not state['demo']:
        if st.button('Apply fill missing'):
            df = fill_missing(df, strategy=strategy, columns=col_choice if col_choice else None, value=value)
            st.success('Missing values filled')
        if st.button('Drop columns with >50% missing'):
            df = drop_missing(df, threshold=0.5)
            st.success('Dropped sparse columns')
    st.markdown('</div>', unsafe_allow_html=True)
    return df


def render_stats_section(df):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header('Probability & Statistics')
    if st.checkbox('Show summary statistics'):
        st.dataframe(summary_stats(df))
    numeric_cols = list(df.select_dtypes(include=['number']).columns)
    if numeric_cols:
        st.subheader('Confidence Interval')
        col = st.selectbox('Column for CI', options=numeric_cols)
        if st.button('Compute CI'):
            ci = confidence_interval(df[col].dropna())
            st.write({'95% CI': ci})
    if len(numeric_cols) >= 2:
        st.subheader('T-test (two independent samples)')
        t1 = st.selectbox('Sample 1', options=numeric_cols, key='t1')
        t2 = st.selectbox('Sample 2', options=numeric_cols, key='t2')
        if st.button('Run t-test'):
            res = t_test(df[t1], df[t2])
            st.write(res)
    st.markdown('</div>', unsafe_allow_html=True)


def render_visualizations_section(df):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header('Visualizations')
    numeric_cols = list(df.select_dtypes(include=['number']).columns)
    if numeric_cols:
        st.subheader('Histogram')
        hcol = st.selectbox('Histogram column', options=numeric_cols, key='hist')
        fig = hist_plotly(df[hcol])
        st.plotly_chart(fig, use_container_width=True)
        png = plot_histogram(df[hcol])
        st.download_button('Download histogram PNG', data=png, file_name=f'hist_{hcol}.png', mime='image/png')
    if len(numeric_cols) >= 2:
        st.subheader('Scatter plot')
        x = st.selectbox('X', options=numeric_cols, key='x')
        y = st.selectbox('Y', options=numeric_cols, key='y')
        fig = scatter_plotly(df, x, y)
        st.plotly_chart(fig, use_container_width=True)
        png = plot_scatter(df, x, y)
        st.download_button('Download scatter PNG', data=png, file_name=f'scatter_{x}_{y}.png', mime='image/png')
    if st.checkbox('Show correlation heatmap'):
        fig = heatmap_plotly(df.select_dtypes(include=['number']))
        st.plotly_chart(fig, use_container_width=True)
        png = plot_heatmap(df.select_dtypes(include=['number']))
        st.download_button('Download heatmap PNG', data=png, file_name=f'heatmap.png', mime='image/png')
    st.markdown('</div>', unsafe_allow_html=True)


def render_export_section(df, state):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header('Insights & Export')
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button('Download cleaned CSV', data=csv, file_name='cleaned.csv', mime='text/csv')
    with io.BytesIO() as buf:
        df.to_excel(buf, index=False)
        buf.seek(0)
        st.download_button('Download cleaned Excel', data=buf.read(), file_name='cleaned.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.download_button('Download cleaned JSON', data=df.to_json(orient='records'), file_name='cleaned.json', mime='application/json')
    if st.button('Generate report PDF'):
        text = generate_summary_report(df)
        charts = []
        if list(df.select_dtypes(include=['number']).columns):
            charts.append(plot_heatmap(df.select_dtypes(include=['number'])))
        pdf = report_to_pdf(text, charts)
        st.download_button('Download report PDF', data=pdf, file_name='report.pdf', mime='application/pdf')

    st.subheader('Send report via email')
    st.markdown('Download the report above and attach it manually, or use the button below to open your email client.')
    mailto_link = 'mailto:?subject=Data Report&body=Please find the attached report.'
    st.markdown(f'<a href="{mailto_link}"><button class="stButton">Open Email Client</button></a>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


def main():
    # Initialize session state for dark mode
    if 'dark_mode' not in st.session_state:
        st.session_state.dark_mode = False
    authorized, demo_mode = login_section()
    dark_mode = st.session_state.dark_mode
    # apply theme CSS based on dark_mode
    st.markdown(get_theme_css(dark_mode), unsafe_allow_html=True)
    # Navigation
    nav = st.sidebar.radio('Navigation', ['Home', 'Upload', 'Cleaning', 'Stats', 'Visualizations', 'Export'], index=1)

    if not authorized and not demo_mode:
        centered_login_card()
        return

    state = {'demo': demo_mode, 'dark': dark_mode}
    
    # Top nav with dark-mode toggle
    col1, col2, col3 = st.columns([1, 1, 0.2])
    with col3:
        if st.button('🌙' if not dark_mode else '☀️', help='Toggle dark mode', key='dark_toggle'):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()

    df = None
    if nav == 'Home':
        st.title('Data Analysis Assistant — Minimal MVP')
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.write('Welcome — use the sidebar to navigate. Toggle demo mode for a view-only demo.')
        st.markdown('</div>', unsafe_allow_html=True)
    elif nav == 'Upload':
        df = render_upload_section(state)
    elif nav == 'Cleaning':
        # require a dataset
        st.title('Cleaning')
        df = render_upload_section(state) if df is None else df
        if df is not None:
            render_cleaning_section(df, state)
    elif nav == 'Stats':
        st.title('Statistics')
        df = render_upload_section(state) if df is None else df
        if df is not None:
            render_stats_section(df)
    elif nav == 'Visualizations':
        st.title('Visualizations')
        df = render_upload_section(state) if df is None else df
        if df is not None:
            render_visualizations_section(df, state)
    elif nav == 'Export':
        st.title('Insights & Export')
        df = render_upload_section(state) if df is None else df
        if df is not None:
            render_export_section(df, state)


if __name__ == '__main__':
    main()
