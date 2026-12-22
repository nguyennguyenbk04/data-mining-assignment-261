import os
import sys, numpy as np, scipy.sparse as sp, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUT
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from cv2 import run, tr, y, E, noiclp, rskf
from features import Featurizer, author_tok
from cv import evaluate
from load import load_all
_, te, _ = load_all()
Ete = np.load(os.path.join(OUT,'emb_te.npy'))
P = np.load(os.path.join(OUT,'oof2.npy'), allow_pickle=True).item()
R = lambda v: rankdata(v) / len(v)
base = (R(P['ridge a3 ew1']) + R(P['logm C2'])) / 2
evaluate(base, 'BASE ridge+logm', noiclp)

KW = {
 'asp': r'answer set|\basp\b|stable model|clingo|logic program',
 'xai': r'explain|interpretab|xai|justif',
 'neuro': r'neural|deep|learning|graph neural|llm|language model|transformer',
 'prob': r'probabilistic|uncertain|bayes|stochastic',
 'kr': r'ontolog|description logic|knowledge|belief|argument',
 'med': r'medical|health|clinical|biolog',
 'verif': r'smt|\bsat\b|ltl|model check|verif|bisimul|automat|hardware|gpu|quantum|game',
}
def kw(df):
    t = df.title.str.lower()
    return np.c_[[t.str.contains(p).astype(float).values for p in KW.values()]].T

def build(trn, val, k=None, use_kw=False, author_te=False, cl_w=1.0):
    fz = Featurizer().fit(tr.iloc[trn])
    A = [fz.transform(tr.iloc[trn]), sp.csr_matrix(E[trn])]
    B = [fz.transform(tr.iloc[val]), sp.csr_matrix(E[val])]
    if k:
        km = KMeans(k, n_init=4, random_state=0).fit(E[trn])
        ct, cv_ = km.labels_, km.predict(E[val])
        oh = lambda c: sp.csr_matrix(np.eye(k)[c] * cl_w)
        # cluster target mean (smoothed) as feature too
        gm = y[trn].mean(); cm = np.array([(y[trn][ct == j].sum() + 5 * gm) / ((ct == j).sum() + 5) for j in range(k)])
        A += [oh(ct), sp.csr_matrix((cm[ct] - gm)[:, None])]; B += [oh(cv_), sp.csr_matrix((cm[cv_] - gm)[:, None])]
    if use_kw:
        A.append(sp.csr_matrix(kw(tr.iloc[trn]))); B.append(sp.csr_matrix(kw(tr.iloc[val])))
    return sp.hstack(A).tocsr(), sp.hstack(B).tocsr()

def model(**kw_):
    def f(trn, val):
        A, B = build(trn, val, **kw_)
        p1 = Ridge(alpha=3).fit(A, y[trn]).predict(B)
        m = LogisticRegression(C=2, max_iter=4000).fit(A, y[trn]); p2 = m.predict_proba(B) @ ((m.classes_ - 1) / 4)
        return (R(p1) + R(p2)) / 2
    return f

for name, kw_ in [('kmeans k=20', dict(k=20)), ('kmeans k=50', dict(k=50)), ('keywords', dict(use_kw=True)),
                  ('kmeans50+kw', dict(k=50, use_kw=True))]:
    P[name] = run(model(**kw_)); evaluate(P[name], name, noiclp)

# two-stage: order by blend, cut by P(worthwhile)
def binp(trn, val):
    A, B = build(trn, val)
    return LogisticRegression(C=2, max_iter=4000).fit(A, (y[trn] > 1).astype(int)).predict_proba(B)[:, 1]
P['pbin'] = run(binp)
np.save(os.path.join(OUT,'oof3.npy'), P, allow_pickle=True)
