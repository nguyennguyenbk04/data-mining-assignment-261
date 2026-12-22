import os
"""Fit Ridge regression + multinomial logistic regression on full train, blend ranks,
zero out the bottom 37.5% (chosen by CV), write id,priority."""
import sys, numpy as np, pandas as pd, scipy.sparse as sp, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUT
from scipy.stats import rankdata
from sklearn.linear_model import Ridge, LogisticRegression
from load import load_all
from features import Featurizer

CUT = 0.375
tr, te, ss = load_all()
y = tr.Label.values
Etr, Ete = np.load(os.path.join(OUT,'emb_tr.npy')), np.load(os.path.join(OUT,'emb_te.npy'))

fz = Featurizer().fit(tr)
A = sp.hstack([fz.transform(tr), sp.csr_matrix(Etr)]).tocsr()
B = sp.hstack([fz.transform(te), sp.csr_matrix(Ete)]).tocsr()

p_ridge = Ridge(alpha=3.0).fit(A, y).predict(B)
lm = LogisticRegression(C=2.0, max_iter=4000).fit(A, y)
p_log = lm.predict_proba(B) @ ((lm.classes_ - 1) / 4)

R = lambda v: rankdata(v) / len(v)
score = (R(p_ridge) + R(p_log)) / 2
thr = np.quantile(score, CUT)
priority = np.where(score > thr, np.round(10 * score, 6), 0.0)

sub = pd.DataFrame({'id': te.id, 'priority': priority})
sub = ss[['id']].merge(sub, on='id', how='left')
assert len(sub) == 596 and sub.priority.notna().all() and sub.id.is_unique and (sub.priority >= 0).all()
sub.to_csv(os.path.join(OUT,'submission.csv'), index=False)
print(sub.describe().T, '\nzeros:', (sub.priority == 0).sum(), 'corr ridge/log:', np.corrcoef(p_ridge, p_log)[0, 1])
print(te.assign(p=priority).groupby('venue').p.apply(lambda s: (s > 0).mean()))
