import pandas as pd
from fpdf import FPDF
import io
import os
import requests
from dotenv import load_dotenv
import tempfile

load_dotenv()
SENDGRID_API_KEY = os.getenv('SENDGRID_API_KEY')
SENDGRID_FROM = os.getenv('SENDGRID_FROM')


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


def send_email_with_report(to_email: str, subject: str, content: str, pdf_bytes: bytes) -> bool:
    if not SENDGRID_API_KEY or not SENDGRID_FROM:
        return False
    url = "https://api.sendgrid.com/v3/mail/send"
    headers = {"Authorization": f"Bearer {SENDGRID_API_KEY}", "Content-Type": "application/json"}
    # Basic multipartless email: attach PDF via base64
    import base64
    attachment = base64.b64encode(pdf_bytes).decode()
    data = {
        "personalizations": [{"to": [{"email": to_email}], "subject": subject}],
        "from": {"email": SENDGRID_FROM},
        "content": [{"type": "text/plain", "value": content}],
        "attachments": [{"content": attachment, "type": "application/pdf", "filename": "report.pdf"}]
    }
    r = requests.post(url, headers=headers, json=data, timeout=10)
    return r.status_code in (200, 202)
