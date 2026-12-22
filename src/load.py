import re
import csv, pandas as pd


def load_test(p):
    """Test.csv leaves authors and some titles unquoted, so locate venue and year in each row."""
    rows = []
    with open(p, newline='', encoding='utf-8') as f:
        r = csv.reader(f); next(r)
        for x in r:
            if not x: continue
            i = next(k for k in range(2, len(x) - 1) if re.fullmatch(r'[a-z]+', x[k] or '') and re.fullmatch(r'(19|20)\d\d', x[k + 1] or ''))
            rows.append(dict(id=int(x[0]), title=",".join(x[1:i]), venue=x[i], year=int(x[i + 1]),
                             authors=", ".join(a.strip() for a in x[i + 2:-1] if a.strip()), doi=x[-1]))
    return pd.DataFrame(rows)


def load_all(d=None):
    from paths import DATA
    d = d or DATA
    tr = pd.read_csv(f'{d}/train.csv'); te = load_test(f'{d}/Test.csv'); ss = pd.read_csv(f'{d}/Submission.csv')
    for df in (tr, te):
        df['authors'] = df['authors'].fillna('')
        df['title'] = df['title'].str.replace('&apos;', "'").str.replace('&amp;', '&').str.replace('&quot;', '"')
    return tr, te, ss
