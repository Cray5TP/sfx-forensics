"""sfx-forensics: measure a sound-effect file and tell real recordings from synthesised sounds."""
from .core import analyze, analyze_array, load, loudness_lufs

__all__ = ["analyze", "analyze_array", "load", "loudness_lufs"]
__version__ = "0.1.0"
