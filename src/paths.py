"""Shared locations. Override the data folder with the DM_DATA environment variable."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('DM_DATA', os.path.join(ROOT, 'data'))
EXT = os.path.join(ROOT, 'ext')
OUT = os.path.join(ROOT, 'outputs')
os.makedirs(OUT, exist_ok=True)
