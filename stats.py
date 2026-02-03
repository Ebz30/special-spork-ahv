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


def chi_square_test(series1: pd.Series, series2: pd.Series) -> dict:
    series1 = series1.dropna()
    series2 = series2.dropna()
    if series1.empty or series2.empty:
        return {"chi2": None, "p": None, "dof": None}
    table = pd.crosstab(series1, series2)
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof)}


def normal_distribution(mu: float, sigma: float, points: int = 200) -> pd.DataFrame:
    x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, points)
    pdf = stats.norm.pdf(x, loc=mu, scale=sigma)
    return pd.DataFrame({"x": x, "pdf": pdf})


def binomial_distribution(n: int, p: float) -> pd.DataFrame:
    k = np.arange(0, n + 1)
    pmf = stats.binom.pmf(k, n, p)
    return pd.DataFrame({"k": k, "pmf": pmf})


def linear_regression(x: pd.Series, y: pd.Series) -> dict:
    from sklearn.linear_model import LinearRegression

    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if df.empty:
        return {"slope": None, "intercept": None, "r2": None}
    model = LinearRegression()
    X = df[["x"]].values
    y_vals = df["y"].values
    model.fit(X, y_vals)
    r2 = model.score(X, y_vals)
    return {
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "r2": float(r2),
    }
