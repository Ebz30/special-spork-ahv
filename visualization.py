import io
import matplotlib
# Use non-interactive backend for headless environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_histogram(series: pd.Series, bins=30, color='#3478f6') -> bytes:
    fig, ax = plt.subplots()
    sns.histplot(series.dropna(), bins=bins, color=color, ax=ax)
    ax.set_title(series.name or 'Histogram')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def plot_scatter(df: pd.DataFrame, x: str, y: str, color='#3478f6') -> bytes:
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x=x, y=y, color=color, ax=ax)
    ax.set_title(f"{y} vs {x}")
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def plot_heatmap(df: pd.DataFrame) -> bytes:
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    ax.set_title('Correlation Heatmap')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def hist_plotly(series: pd.Series, bins=30, color='#3478f6', template: str = 'simple_white'):
    fig = px.histogram(series.dropna(), nbins=bins, title=series.name or 'Histogram', color_discrete_sequence=[color])
    fig.update_layout(template=template)
    return fig


def scatter_plotly(df: pd.DataFrame, x: str, y: str, color=None, template: str = 'simple_white'):
    color_seq = px.colors.sequential.Blues if template != 'plotly_dark' else px.colors.sequential.Teal
    fig = px.scatter(df, x=x, y=y, color=color, title=f"{y} vs {x}", color_discrete_sequence=color_seq)
    fig.update_layout(template=template)
    return fig


def heatmap_plotly(df: pd.DataFrame, template: str = 'simple_white'):
    corr = df.corr()
    colorscale = 'RdBu' if template == 'simple_white' else 'Viridis'
    fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale=colorscale, zmid=0))
    fig.update_layout(title='Correlation Heatmap', template=template)
    return fig
