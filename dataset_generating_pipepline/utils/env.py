"""Environment / dotenv loading for Gemini and related API keys."""
from __future__ import annotations

from pathlib import Path

from core.constants import RL_ROOT


def load_local_env() -> None:
    """Load API keys from this repo's .env. Parent VisualMellow env files are optional fallbacks."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    btp = RL_ROOT.parent
    for path in (
        RL_ROOT / ".env",
        btp / ".env",
        btp / "visualMellow" / "backend" / ".env",
        btp / "visualMellow" / ".env",
    ):
        if path.is_file():
            load_dotenv(path, override=False)
