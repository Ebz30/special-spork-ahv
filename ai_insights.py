import io
import os
import tempfile

import pandas as pd
import requests
from fpdf import FPDF


def generate_summary_report(df: pd.DataFrame) -> str:
    lines = []
    lines.append("Dataset Summary")
    lines.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
    lines.append("")
    lines.append("Missing per column:")
    for c in df.columns:
        lines.append(f" - {c}: {int(df[c].isnull().sum())}")
    lines.append(f"Duplicates: {int(df.duplicated().sum())}")

    numeric = df.select_dtypes(include=["number"])
    if not numeric.empty:
        lines.append("")
        lines.append("Numeric stats (mean):")
        for c in numeric.columns:
            lines.append(f" - {c}: {numeric[c].mean():.4f}")
    return "\n".join(lines)


def _sample_csv(df: pd.DataFrame, max_rows: int = 30, max_cols: int = 12) -> str:
    sample = df.head(max_rows).copy()
    if len(sample.columns) > max_cols:
        sample = sample[sample.columns[:max_cols]]
    return sample.to_csv(index=False)


def generate_llm_narrative(df: pd.DataFrame, deterministic_summary: str) -> tuple[str, str | None]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return "", "OPENAI_API_KEY is not configured"

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    endpoint = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"

    prompt = (
        "You are a senior data analyst. Produce concise, practical business insights from the provided dataset sample and deterministic summary. "
        "Return markdown with sections: Executive Summary, Key Trends, Risks/Anomalies, Recommendations, Next Analyses. "
        "Avoid claiming certainty beyond evidence and mention assumptions."
    )
    sample_csv = _sample_csv(df)
    user_content = (
        f"Deterministic summary:\n{deterministic_summary}\n\n"
        f"Sample data (CSV, top rows):\n{sample_csv}"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.2,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=30)
        if response.status_code != 200:
            return "", f"LLM API error ({response.status_code}): {response.text[:300]}"
        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            return "", "LLM response had no choices"
        content = choices[0].get("message", {}).get("content", "").strip()
        if not content:
            return "", "LLM response was empty"
        return content, None
    except Exception as e:
        return "", str(e)


def report_to_pdf(text: str, charts: list[bytes] | None = None) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    for line in text.split("\n"):
        pdf.multi_cell(0, 6, line)
    if charts:
        for chart in charts:
            with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
                tmp.write(chart)
                tmp.flush()
                pdf.add_page()
                pdf.image(tmp.name, x=10, y=20, w=180)
    content = pdf.output(dest="S").encode("latin-1")
    out = io.BytesIO(content)
    out.seek(0)
    return out.read()
