import numpy as np

def score_split(ids, pri, y):
    """Official metric for one split. ids: array of ids, pri: priorities, y: true labels 1-5."""
    ids = np.asarray(ids); pri = np.asarray(pri, float); y = np.asarray(y)
    worth = (y > 1).sum()
    m = pri > 0
    if m.sum() == 0 or worth == 0:
        return 0.0, 0.0, 0.0
    sid, sp, sy = ids[m], pri[m], y[m]
    # sort by priority desc, ties by id ascending as text
    order = sorted(range(len(sid)), key=lambda i: (-sp[i], str(sid[i])))
    sy = sy[order]
    r = np.arange(1, len(sy) + 1)
    w = 1 / np.log2(r + 1)
    g = (sy - 1) / 4
    Q = (w * g).sum() / w.sum()
    R = (sy > 1).sum() / worth
    if Q == 0 or R == 0:
        return 0.0, Q, R
    return 2 * Q * R / (Q + R), Q, R


def simulate(ids, pri_fn, y, n_draws=300, size=298, seed=0):
    """Average score over random subsets of `size` papers (mimics a hidden 298-paper split).
    pri_fn(idx) -> priorities for those rows (lets cutoffs be decided per subset or globally)."""
    rng = np.random.default_rng(seed)
    out = []
    n = len(ids)
    for _ in range(n_draws):
        idx = rng.choice(n, size, replace=False)
        out.append(score_split(ids[idx], pri_fn(idx), y[idx]))
    out = np.array(out)
    return out.mean(0), out[:, 0].std()
