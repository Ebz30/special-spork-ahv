import pandas as pd
import numpy as np
from scipy import stats


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    return df.describe(include='all').transpose()


def confidence_interval(series: pd.Series, alpha=0.05) -> tuple:
    series = series.dropna()
    n = len(series)
    if n == 0:
        return (None, None)
    m = series.mean()
    se = stats.sem(series)
    h = se * stats.t.ppf(1 - alpha/2, n-1)
    return (m - h, m + h)


def t_test(series1: pd.Series, series2: pd.Series) -> dict:
    series1 = series1.dropna()
    series2 = series2.dropna()
    if len(series1) < 2 or len(series2) < 2:
        return {"t": None, "p": None}
    t, p = stats.ttest_ind(series1, series2, equal_var=False)
    return {"t": float(t), "p": float(p)}


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df.corr()
