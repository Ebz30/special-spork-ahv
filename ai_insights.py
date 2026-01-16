import pandas as pd
from fpdf import FPDF
import io
import os
import tempfile
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()


def generate_summary_report(df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
    lines.append("")
    lines.append("Missing per column:")
    lines += [f" - {c}: {int(df[c].isnull().sum())}" for c in df.columns]
    lines.append("")
    lines.append(f"Duplicates: {int(df.duplicated().sum())}")
    return "\n".join(lines)


def report_to_pdf(text: str, charts: list[bytes] | None = None) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    for line in text.split('\n'):
        pdf.multi_cell(0, 6, line)
    # For chart bytes, write to temp files and add images
    if charts:
        for c in charts:
            tmpname = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tf:
                    tf.write(c)
                    tmpname = tf.name
                pdf.add_page()
                pdf.image(tmpname, x=10, y=20, w=180)
            finally:
                if tmpname:
                    try:
                        os.unlink(tmpname)
                    except Exception:
                        pass
    # Return PDF as bytes
    pdf_bytes = pdf.output(dest='S').encode('latin-1')
    return pdf_bytes

