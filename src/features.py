import re
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder


def doi_kind(d):
    d = str(d)
    if 'semanticscholar' in d: return 's2'
    if 'ceur-ws' in d: return 'ceur'
    m = re.match(r'(10\.\d+)', d)
    return m.group(1) if m else 'other'


def meta(df):
    t = df.title.str.lower()
    X = np.c_[
        (df.year - 2020) / 5,
        (df.authors == '').astype(float),
        df.authors.str.count(',') + (df.authors != ''),
        t.str.len() / 100,
        t.str.contains('proceedings|preface|front matter|editorial').astype(float),
        t.str.contains(r'invited|keynote|tutorial').astype(float),
        t.str.contains(r'short paper|extended abstract|abstract').astype(float),
    ]
    return X


def author_tok(s):
    return [a.strip().lower() for a in s.split(',') if a.strip()]


class Featurizer:
    def __init__(self, word=True, char=True, authors=True, venue=True, meta_=True):
        self.flags = dict(word=word, char=char, authors=authors, venue=venue, meta=meta_)

    def fit(self, df):
        f = self.flags
        if f['word']:
            self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words='english').fit(df.title)
        if f['char']:
            self.c = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=40000).fit(df.title)
        if f['authors']:
            self.a = TfidfVectorizer(tokenizer=author_tok, token_pattern=None, lowercase=False, min_df=2).fit(df.authors)
        if f['venue']:
            self.v = OneHotEncoder(handle_unknown='ignore').fit(np.c_[df.venue, df.doi.map(doi_kind), df.year.astype(str)])
        return self

    def transform(self, df):
        f = self.flags; parts = []
        if f['word']: parts.append(self.w.transform(df.title))
        if f['char']: parts.append(self.c.transform(df.title) * 0.7)
        if f['authors']: parts.append(self.a.transform(df.authors) * 0.7)
        if f['venue']: parts.append(self.v.transform(np.c_[df.venue, df.doi.map(doi_kind), df.year.astype(str)]))
        if f['meta']: parts.append(sp.csr_matrix(meta(df)))
        return sp.hstack(parts).tocsr()
