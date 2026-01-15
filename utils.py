from typing import Any

def safe_get(d: dict, k: Any, default=None):
    try:
        return d.get(k, default)
    except Exception:
        return default
