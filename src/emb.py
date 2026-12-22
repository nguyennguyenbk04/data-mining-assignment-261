"""IDF-weighted mean of GloVe 100d vectors per title, L2-normalised. IDF uses training titles only."""
import os, sys, gzip, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXT, OUT
from collections import Counter
from load import load_all
tr, te, ss = load_all()
tok = lambda s: re.findall(r"[a-z]+", s.lower())
vocab = set(w for s in list(tr.title) + list(te.title) for w in tok(s))
vec = {}
with gzip.open(os.path.join(EXT, 'glove100.gz'), 'rt', encoding='utf-8') as f:
    next(f)
    for line in f:
        w, rest = line.split(' ', 1)
        if w in vocab: vec[w] = np.array(rest.split(), dtype=np.float32)
print('vocab', len(vocab), 'covered', len(vec))
df = Counter(w for s in tr.title for w in set(tok(s)))
N = len(tr)
stop = set('a an the of for and in on with to by from via using under its is are as at or'.split())
def emb(s):
    ws = [w for w in tok(s) if w in vec and w not in stop]
    if not ws: return np.zeros(100, np.float32)
    wt = np.array([np.log((N + 1) / (df.get(w, 0) + 1)) + 1 for w in ws])
    v = (np.stack([vec[w] for w in ws]) * wt[:, None]).sum(0) / wt.sum()
    return v / (np.linalg.norm(v) + 1e-9)
np.save(os.path.join(OUT, 'emb_tr.npy'), np.stack([emb(s) for s in tr.title]))
np.save(os.path.join(OUT, 'emb_te.npy'), np.stack([emb(s) for s in te.title]))
print('done')
