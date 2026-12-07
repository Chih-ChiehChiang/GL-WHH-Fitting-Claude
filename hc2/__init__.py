"""hc2: analysis of upper-critical-field (Hc2) transport data of superconducting thin films.

Plain Python package (no GUI code). Typical use::

    from hc2 import analyse_file, Settings
    a = analyse_file("my_RT_sweep.csv", Settings())
    a.criteria          # Tc / Hc2 per curve and criterion
    a.fits[0].derived   # Hc2(0), slope, coherence lengths ...
"""
from .pipeline import Analysis, analyse_data, analyse_file
from .session import Settings

__all__ = ["Analysis", "Settings", "analyse_data", "analyse_file"]
__version__ = "0.1.0"
