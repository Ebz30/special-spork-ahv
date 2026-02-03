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


def detect_outliers_iqr(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include=[np.number])
    outlier_counts = {}
    for col in numeric.columns:
        q1 = numeric[col].quantile(0.25)
        q3 = numeric[col].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            outlier_counts[col] = 0
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_counts[col] = int(((numeric[col] < lower) | (numeric[col] > upper)).sum())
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


def normalize_minmax(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    out = df.copy()
    cols = columns or df.select_dtypes(include=[np.number]).columns
    for c in cols:
        if pd.api.types.is_numeric_dtype(out[c]):
            min_val = out[c].min()
            max_val = out[c].max()
            if pd.isna(min_val) or pd.isna(max_val) or min_val == max_val:
                continue
            out[c] = (out[c] - min_val) / (max_val - min_val)
    return out


def normalize_zscore(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    out = df.copy()
    cols = columns or df.select_dtypes(include=[np.number]).columns
    for c in cols:
        if pd.api.types.is_numeric_dtype(out[c]):
            mean = out[c].mean()
            std = out[c].std()
            if pd.isna(std) or std == 0:
                continue
            out[c] = (out[c] - mean) / std
    return out


def convert_column_type(df: pd.DataFrame, column: str, target: str) -> pd.DataFrame:
    out = df.copy()
    if target == "numeric":
        out[column] = pd.to_numeric(out[column], errors="coerce")
    elif target == "datetime":
        out[column] = pd.to_datetime(out[column], errors="coerce")
    else:
        out[column] = out[column].astype(str)
    return out
