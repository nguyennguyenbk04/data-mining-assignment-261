import os
import sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import OUT
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from load import load_all
from features import Featurizer
from metric import simulate, score_split

tr, te, ss = load_all()
y = tr.Label.values
ids = tr.id.values
SEED = 42


def oof(make_model, kind, feat_kw=None, n_rep=3):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=SEED)
    pred = np.zeros(len(tr)); cnt = np.zeros(len(tr))
    for trn, val in rskf.split(tr, y):
        fz = Featurizer(**(feat_kw or {})).fit(tr.iloc[trn])
        Xt, Xv = fz.transform(tr.iloc[trn]), fz.transform(tr.iloc[val])
        m = make_model()
        if kind == 'reg':
            m.fit(Xt, y[trn]); p = m.predict(Xv)
        elif kind == 'bin':
            m.fit(Xt, (y[trn] > 1).astype(int)); p = m.predict_proba(Xv)[:, 1]
        elif kind == 'multi':
            m.fit(Xt, y[trn]); P = m.predict_proba(Xv); p = P @ ((m.classes_ - 1) / 4)
        pred[val] += p; cnt[val] += 1
    return pred / cnt


def evaluate(pred, name, mask=None, fracs=np.arange(0, 0.55, 0.05)):
    mask = np.ones(len(tr), bool) if mask is None else mask
    i, p, yy = ids[mask], pred[mask], y[mask]
    best = None; rows = []
    for f in fracs:
        def pri(idx, f=f):
            q = p[idx]; thr = np.quantile(q, f) if f > 0 else -np.inf
            pp = q - q.min() + 1e-3
            pp[q <= thr] = 0 if f > 0 else pp[q <= thr]
            return pp
        (s, Q, R), sd = simulate(i, pri, yy, n_draws=200)
        rows.append((f, s, Q, R, sd))
        if best is None or s > best[1]: best = (f, s, Q, R, sd)
    print(f"{name:28s} best frac0={best[0]:.2f} score={best[1]:.4f} Q={best[2]:.4f} R={best[3]:.4f} sd={best[4]:.4f} | all-in={rows[0][1]:.4f}")
    return rows


if __name__ == '__main__':
    noiclp = (tr.venue != 'iclp').values
    # baselines
    rng = np.random.default_rng(0)
    evaluate(rng.random(len(tr)), 'random', noiclp)
    vm = tr.groupby('venue').Label.transform('mean').values
    evaluate(vm + rng.random(len(tr)) * 1e-3, 'venue-mean (leaky-ish)', noiclp)
    p_r = oof(lambda: Ridge(alpha=3.0), 'reg'); evaluate(p_r, 'ridge', noiclp)
    p_b = oof(lambda: LogisticRegression(C=2.0, max_iter=3000), 'bin'); evaluate(p_b, 'logreg bin', noiclp)
    p_m = oof(lambda: LogisticRegression(C=2.0, max_iter=3000), 'multi'); evaluate(p_m, 'logreg multi E[gain]', noiclp)
    np.save(os.path.join(OUT,'oof_basic.npy'), np.c_[p_r, p_b, p_m])
