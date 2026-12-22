"""Report figures for sections 2 and 3: data analysis and insights."""
import os, sys, warnings
from collections import Counter
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from load import load_all
from metric import simulate

tr, te, ss = load_all()
y = tr.Label.values
pd.set_option('display.width', 200)

print('== Sizes ==', tr.shape, te.shape, '| sample IDs match test IDs:', set(ss.id) == set(te.id))
print('\n== Label distribution ==')
print(tr.Label.value_counts(normalize=True).sort_index().round(3).to_string())
print('worthwhile share (2 to 5):', round((y > 1).mean(), 3), '| without ICLP:', round((tr[tr.venue != 'iclp'].Label > 1).mean(), 3))

print('\n== Venues ==')
v = tr.groupby('venue').Label.agg(train='count', mean_rating='mean', worthwhile=lambda s: (s > 1).mean())
v['test'] = te.venue.value_counts()
print(v.fillna(0).round(3).to_string())

print('\n== Years: mean rating ==')
print(tr.groupby('year').Label.mean().round(2).to_string())

n_auth = tr.authors.str.count(',') + (tr.authors != '')
print('\n== Authors == mean', round(n_auth.mean(), 2), 'median', n_auth.median(), 'max', n_auth.max())
print('empty author field: train', round((tr.authors == '').mean(), 3), 'test', round((te.authors == '').mean(), 3))
print('worthwhile share, empty vs non-empty authors:',
      tr.groupby(tr.authors == '').Label.apply(lambda s: round((s > 1).mean(), 3)).to_dict())

words = tr.title.str.split().str.len()
print('\n== Titles == mean words', round(words.mean(), 1), 'median', words.median())
print('Semantic Scholar link share', round(tr.doi.str.contains('semanticscholar').mean(), 3),
      '| CEUR share', round(tr.doi.str.contains('ceur').mean(), 3))

key = tr.title.str.lower().str.strip(' .')
dup = tr[key.duplicated(keep=False)].assign(k=key).sort_values('k')
print('\n== Duplicate titles in train ==', len(dup), 'rows; test titles found in train:',
      te.title.str.lower().str.strip(' .').isin(key).sum())
print(dup[['id', 'title', 'venue', 'year', 'Label']].to_string())

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=4, stop_words='english', sublinear_tf=True)
X = vec.fit_transform(tr.title)
coef = Ridge(alpha=3).fit(X, y).coef_
names = np.array(vec.get_feature_names_out()); order = np.argsort(coef)
print('\n== Title terms with the lowest Ridge weights ==\n', list(names[order[:30]]))
print('== Title terms with the highest Ridge weights ==\n', list(names[order[-30:]]))

cnt = Counter(a.strip() for s in tr.authors for a in s.split(',') if a.strip())
rows = [(a, n, tr[tr.authors.str.contains(a, regex=False)].Label.mean()) for a, n in cnt.most_common(40)]
print('\n== Mean rating of the 40 most frequent authors ==')
print(pd.DataFrame(rows, columns=['author', 'papers', 'mean_rating']).sort_values('mean_rating').round(2).to_string(index=False))

t = tr.sort_values('id').copy()
t['res'] = t.Label - t.groupby(['venue', 'year']).Label.transform('mean')
lag = t.groupby(['venue', 'year']).res.shift(1); ok = lag.notna()
print('\n== Residual rating correlation between neighbouring IDs (lag 1) ==', round(np.corrcoef(t.res[ok], lag[ok])[0, 1], 3))

m = (tr.venue != 'iclp').values
ids, yy = tr.id.values[m], y[m]
jitter = np.random.default_rng(0).random(m.sum()) * 0.1
(s, Q, R), _ = simulate(ids, lambda idx: yy[idx] + jitter[idx], yy, n_draws=200)
print('\n== Perfect order that keeps every paper == score', round(s, 4), 'Q', round(Q, 3), 'R', round(R, 3))
