import io
import tempfile
import pandas as pd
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


def report_to_pdf(text: str, charts: list[bytes] | None = None) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    for line in text.split("\n"):
        pdf.multi_cell(0, 6, line)
    # For chart bytes, write to temp files and add images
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