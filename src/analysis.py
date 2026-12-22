"""Report figures for section 5: cutoff sweep, recall by rating, per-venue table,
failure cases, score spread. Run after cv2.py and blend.py (needs outputs/oof2.npy)."""
import os, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUT
from scipy.stats import rankdata
from load import load_all
from metric import simulate, score_split

CUT = 0.375
tr, te, ss = load_all()
y = tr.Label.values
P = np.load(os.path.join(OUT, 'oof2.npy'), allow_pickle=True).item()
R = lambda v: rankdata(v) / len(v)
blend = (R(P['ridge a3 ew1']) + R(P['logm C2'])) / 2
m = (tr.venue != 'iclp').values
ids, yy, p = tr.id.values[m], y[m], blend[m]


def pri_at(f):
    def pri(idx):
        q = p[idx]; t = np.quantile(q, f); out = q - q.min() + 1e-3; out[q <= t] = 0; return out
    return pri


print('== Cutoff sweep (chart "Choosing the cutoff") ==')
print('share_dropped  score    Q      R')
for f in np.arange(0.25, 0.501, 0.025):
    (s, Q, Rr), _ = simulate(ids, pri_at(f), yy, n_draws=200)
    print(f'{f:12.3f}  {s:.4f}  {Q:.3f}  {Rr:.3f}')
(s, Q, Rr), _ = simulate(ids, lambda idx: p[idx] - p[idx].min() + 1e-3, yy, n_draws=200)
print(f'keep every paper: score {s:.4f}')

d = tr.assign(s=blend)[m].copy()
d['rec'] = d.s > np.quantile(d.s, CUT)
print('\n== Share of papers kept in the list, by true rating ==')
print(d.groupby('Label').rec.mean().round(3).to_string())

print('\n== By venue: share recommended, worthwhile recall, rating-1 share inside the list ==')
for v, g in d.groupby('venue'):
    print(f'{v:6s} {g.rec.mean():.3f}  {g[g.Label > 1].rec.mean():.3f}  {(g[g.rec].Label == 1).mean():.3f}')

top = d.sort_values('s', ascending=False)
print(f'\nMean rating of top 50: {top.Label.head(50).mean():.2f}; overall: {d.Label.mean():.2f}')
print('\n== Highest-ranked rating-1 papers ==')
print(d[d.Label == 1].sort_values('s', ascending=False).head(6)[['title', 'venue', 'year', 's']].to_string())
print('\n== Lowest-ranked rating-5 papers ==')
print(d[d.Label == 5].sort_values('s').head(6)[['title', 'venue', 'year', 's']].to_string())

rng = np.random.default_rng(1); sc = []
pri = pri_at(CUT)
for _ in range(500):
    idx = rng.choice(len(ids), 298, replace=False); sc.append(score_split(ids[idx], pri(idx), yy[idx])[0])
print(f'\nScore over 500 random 298-paper subsets: mean {np.mean(sc):.4f}, '
      f'5th-95th percentile {np.percentile(sc, 5):.4f} to {np.percentile(sc, 95):.4f}')
