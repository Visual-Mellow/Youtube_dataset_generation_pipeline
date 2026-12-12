"""Dataset build stages: discover → process_clip → records / splits."""

from build.discover import discover
from build.process_clip import process_clip

__all__ = ["discover", "process_clip"]
