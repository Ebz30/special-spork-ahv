import base64
import hashlib
import os
import secrets
from urllib.parse import urlencode

import requests
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
AUTHORIZED_EMAIL = os.getenv("AUTHORIZED_EMAIL", "")
AUTHORIZED_EMAILS = os.getenv("AUTHORIZED_EMAILS", "")
AUTHORIZED_DOMAIN = os.getenv("AUTHORIZED_DOMAIN", "")


def _base64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("utf-8")


def generate_pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    challenge = _base64url_encode(hashlib.sha256(verifier.encode("utf-8")).digest())
    return verifier, challenge


def build_google_oauth_url(redirect_url: str, code_challenge: str, state: str) -> str:
    if not SUPABASE_URL or not redirect_url:
        return ""
    query = urlencode(
        {
            "provider": "google",
            "redirect_to": redirect_url,
            "code_challenge": code_challenge,
            "code_challenge_method": "s256",
            "state": state,
        }
    )
    return f"{SUPABASE_URL}/auth/v1/authorize?{query}"


def exchange_code_for_session(code: str, code_verifier: str) -> dict:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY or not code or not code_verifier:
        return {}
    url = f"{SUPABASE_URL}/auth/v1/token?grant_type=pkce"
    headers = {
        "apikey": SUPABASE_ANON_KEY,
        "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"auth_code": code, "code_verifier": code_verifier}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=10)
        if r.status_code == 200:
            data = r.json()
            data["_status"] = r.status_code
            return data
        return {"_status": r.status_code, "_error": r.text}
    except Exception as e:
        return {"_status": 0, "_error": str(e)}


def get_user_from_access_token(access_token: str) -> dict:
    if not SUPABASE_URL or not access_token:
        return {}
    try:
        url = f"{SUPABASE_URL}/auth/v1/user"
        headers = {"Authorization": f"Bearer {access_token}"}
        r = requests.get(url, headers=headers, timeout=5)
        if r.status_code == 200:
            return r.json()
        return {"_status": r.status_code, "_error": r.text}
    except Exception as e:
        return {"_status": 0, "_error": str(e)}


def refresh_access_token(refresh_token: str) -> dict:
    if not SUPABASE_URL or not SUPABASE_ANON_KEY or not refresh_token:
        return {}
    url = f"{SUPABASE_URL}/auth/v1/token?grant_type=refresh_token"
    headers = {
        "apikey": SUPABASE_ANON_KEY,
        "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"refresh_token": refresh_token}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=10)
        if r.status_code == 200:
            data = r.json()
            data["_status"] = r.status_code
            return data
        return {"_status": r.status_code, "_error": r.text}
    except Exception as e:
        return {"_status": 0, "_error": str(e)}


def _allowed_emails() -> set[str]:
    values = [AUTHORIZED_EMAIL, AUTHORIZED_EMAILS]
    emails: set[str] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip().lower()
            if part:
                emails.add(part)
    return emails


def is_authorized(user_info: dict) -> bool:
    email = str(user_info.get("email", "")).strip().lower()
    if not email:
        return False

    if AUTHORIZED_DOMAIN.strip():
        domain = AUTHORIZED_DOMAIN.strip().lower()
        if email.endswith(f"@{domain}"):
            return True

    return email in _allowed_emails()
