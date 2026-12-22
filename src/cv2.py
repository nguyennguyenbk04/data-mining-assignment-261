import os
import sys, numpy as np, scipy.sparse as sp, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUT
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR
from scipy.stats import rankdata
import lightgbm as lgb
from load import load_all
from features import Featurizer, meta
from cv import evaluate

tr, te, ss = load_all()
y = tr.Label.values
E = np.load(os.path.join(OUT,'emb_tr.npy'))
noiclp = (tr.venue != 'iclp').values
rskf = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(tr, y))


def run(fn):
    pred = np.zeros(len(tr)); cnt = np.zeros(len(tr))
    for trn, val in rskf:
        pred[val] += fn(trn, val); cnt[val] += 1
    return pred / cnt


def sparse_emb(fz_kw=None, ew=1.0):
    def X(trn, val):
        fz = Featurizer(**(fz_kw or {})).fit(tr.iloc[trn])
        A = sp.hstack([fz.transform(tr.iloc[trn]), sp.csr_matrix(E[trn] * ew)]).tocsr()
        B = sp.hstack([fz.transform(tr.iloc[val]), sp.csr_matrix(E[val] * ew)]).tocsr()
        return A, B
    return X


def ridge(alpha, ew):
    Xf = sparse_emb(ew=ew)
    def f(trn, val):
        A, B = Xf(trn, val); return Ridge(alpha=alpha).fit(A, y[trn]).predict(B)
    return f


def knn(k=30, temp=10):
    def f(trn, val):
        S = E[val] @ E[trn].T
        idx = np.argpartition(-S, k, axis=1)[:, :k]
        s = np.take_along_axis(S, idx, 1); w = np.exp(temp * s)
        return (w * y[trn][idx]).sum(1) / w.sum(1)
    return f


def lgbm():
    def f(trn, val):
        venue = tr.venue.astype('category').cat.codes.values
        X = np.c_[E, meta(tr), venue]
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, random_state=0)
        m.fit(X[trn], y[trn]); return m.predict(X[val])
    return f


if __name__ == '__main__':
    P = {}
    for a in [1, 3, 10]:
        for ew in [0, 1, 2]:
            P[f'ridge a{a} ew{ew}'] = run(ridge(a, ew)); evaluate(P[f'ridge a{a} ew{ew}'], f'ridge a{a} ew{ew}', noiclp)
    for k, t in [(20, 10), (50, 10), (50, 20)]:
        P[f'knn{k}t{t}'] = run(knn(k, t)); evaluate(P[f'knn{k}t{t}'], f'knn{k} t{t}', noiclp)
    P['lgbm'] = run(lgbm()); evaluate(P['lgbm'], 'lgbm emb+meta', noiclp)
    np.save(os.path.join(OUT,'oof2.npy'), P, allow_pickle=True)
    best_r = max([k for k in P if k.startswith('ridge')], key=lambda k: 0)
