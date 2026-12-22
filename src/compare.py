"""Compare a rebuilt submission with the CSV we submitted to Kaggle.

Different CPUs and BLAS builds change model predictions in the last few digits, which can swap
near-tied papers. This script measures how far a rebuild sits from the submitted file.
Usage: python compare.py [rebuilt.csv] [submitted.csv]"""
import os, sys
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, OUT

new = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, 'submission.csv')
old = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'submissions', 'submitted.csv')
a, b = pd.read_csv(new), pd.read_csv(old)
d = a.merge(b, on='id', suffixes=('_new', '_old'))
assert len(d) == len(a) == len(b) == 596, 'both files need the same 596 IDs'
zero_new, zero_old = d.priority_new == 0, d.priority_old == 0
print(f'identical priorities:        {(d.priority_new == d.priority_old).mean():.1%}')
print(f'same keep/drop decision:     {(zero_new == zero_old).mean():.1%}  (papers at 0: {zero_new.sum()} vs {zero_old.sum()})')
print(f'Spearman rank correlation:   {spearmanr(d.priority_new, d.priority_old).correlation:.4f}')
