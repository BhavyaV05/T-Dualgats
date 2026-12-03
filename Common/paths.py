"""Paths and import setup. Every experiment imports this first.

ROOT = the repository (original DualGATs code + data), TD = T-Dualgats. Original files are only read, never written.
"""
import os
import sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(TD)

# T-Dualgats first (model_utils.py with the edge-bias hook), the original repo after (dataset.py, metrics_fallback.py)
if TD not in sys.path:
    sys.path.insert(0, TD)
if ROOT not in sys.path:
    sys.path.append(ROOT)

DATA_DIR = os.path.join(TD, 'data')            # data built by T-Dualgats (MELD)
SUBSETS_DIR = os.path.join(TD, 'Subsets')
