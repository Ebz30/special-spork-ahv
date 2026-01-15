import pandas as pd
import numpy as np
from scipy import stats


def detect_missing(df: pd.DataFrame) -> pd.DataFrame:
    return df.isnull().sum().to_frame("missing_count")


def detect_duplicates(df: pd.DataFrame) -> int:
    return df.duplicated().sum()


def detect_outliers_zscore(df: pd.DataFrame, thresh=3.0) -> dict:
    numeric = df.select_dtypes(include=[np.number])
    z = np.abs(stats.zscore(numeric, nan_policy='omit'))
    outlier_counts = {}
    if z.size == 0:
        return outlier_counts
    for i, col in enumerate(numeric.columns):
        outlier_counts[col] = int((z[:, i] > thresh).sum())
    return outlier_counts


def clean_strings(series: pd.Series, lower=True, strip=True, remove_special=True) -> pd.Series:
    def clean_val(x):
        if pd.isnull(x):
            return x
        s = str(x)
        if strip:
            s = s.strip()
        if lower:
            s = s.lower()
        if remove_special:
            s = ''.join(ch for ch in s if ch.isalnum() or ch.isspace())
        return s
    return series.map(clean_val)


def fill_missing(df: pd.DataFrame, strategy='mean', columns=None, value=None) -> pd.DataFrame:
    out = df.copy()
    cols = columns or df.columns
    for c in cols:
        if strategy == 'mean' and pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].fillna(out[c].mean())
        elif strategy == 'median' and pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].fillna(out[c].median())
        elif strategy == 'mode':
            out[c] = out[c].fillna(out[c].mode().iloc[0] if not out[c].mode().empty else value)
        elif strategy == 'value':
            out[c] = out[c].fillna(value)
    return out


def drop_missing(df: pd.DataFrame, threshold=0.5) -> pd.DataFrame:
    return df.dropna(thresh=int((1-threshold)*len(df)), axis=1)
