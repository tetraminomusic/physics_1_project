"""Струна гитары и рояля: finite-difference stiff-string experiments."""
import os
from pathlib import Path

_cache = Path(__file__).resolve().parents[1]/'.cache'/'matplotlib'
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(_cache))
__version__ = "1.0.0"
