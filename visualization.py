import io
import matplotlib
# Use non-interactive backend for headless environments
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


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


def plot_bar(df: pd.DataFrame, x_col: str, y_col: str, title: str = "Bar Chart", color='#3478f6') -> bytes:
    fig, ax = plt.subplots()
    sns.barplot(data=df, x=x_col, y=y_col, color=color, ax=ax)
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def plot_line(df: pd.DataFrame, x_col: str, y_col: str, title: str = "Line Chart", color='#3478f6') -> bytes:
    fig, ax = plt.subplots()
    sns.lineplot(data=df, x=x_col, y=y_col, color=color, ax=ax)
    ax.set_title(title)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf.read()