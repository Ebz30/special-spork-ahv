import os
import requests
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
AUTHORIZED_EMAIL = os.getenv("AUTHORIZED_EMAIL")


def validate_supabase_token(id_token: str) -> dict:
    """
    Validate a Supabase access token by calling Supabase auth endpoint.
    This is a minimal helper: in production, implement full OAuth redirect flow.
    Returns user info dict if valid, else empty dict.
    """
    if not SUPABASE_URL or not id_token:
        return {}
    try:
        url = f"{SUPABASE_URL}/auth/v1/user"
        headers = {"Authorization": f"Bearer {id_token}"}
        r = requests.get(url, headers=headers, timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return {}
    return {}


def is_authorized(user_info: dict) -> bool:
    email = user_info.get("email")
    if not email or not AUTHORIZED_EMAIL:
        return False
    return email.lower() == AUTHORIZED_EMAIL.lower()
