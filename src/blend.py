import os, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUT
from scipy.stats import rankdata
from cv2 import run, ridge, knn, lgbm, tr, y, noiclp, E, Featurizer, rskf
from sklearn.linear_model import LogisticRegression
import scipy.sparse as sp
from cv import evaluate
P = np.load(os.path.join(OUT, 'oof2.npy'), allow_pickle=True).item()
def logm(C):
    def f(trn, val):
        fz = Featurizer().fit(tr.iloc[trn])
        A = sp.hstack([fz.transform(tr.iloc[trn]), sp.csr_matrix(E[trn])]).tocsr(); B = sp.hstack([fz.transform(tr.iloc[val]), sp.csr_matrix(E[val])]).tocsr()
        m = LogisticRegression(C=C, max_iter=4000).fit(A, y[trn]); return m.predict_proba(B) @ ((m.classes_ - 1) / 4)
    return f
for C in [0.5, 2]:
    P[f'logm C{C}'] = run(logm(C)); evaluate(P[f'logm C{C}'], f'logm C{C}', noiclp)
np.save(os.path.join(OUT, 'oof2.npy'), P, allow_pickle=True)
R = lambda v: rankdata(v) / len(v)
combos = {
 'ridge+logm': ['ridge a3 ew1', 'logm C0.5'],
 'ridge+logm+knn': ['ridge a3 ew1', 'logm C0.5', 'knn50t20'],
 'ridge+logm+knn+lgbm': ['ridge a3 ew1', 'logm C0.5', 'knn50t20', 'lgbm'],
 'ridge+knn': ['ridge a3 ew1', 'knn50t20'],
}
for n, ks in combos.items():
    evaluate(np.mean([R(P[k]) for k in ks], 0), n, noiclp)
evaluate(0.5 * R(P['ridge a3 ew1']) + 0.3 * R(P['logm C0.5']) + 0.2 * R(P['knn50t20']), 'w .5/.3/.2', noiclp)
evaluate((R(P['ridge a3 ew1']) + R(P['logm C2'])) / 2, 'FINAL ridge+logm C2', noiclp)
