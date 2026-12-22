"""Download the 100-d GloVe vectors (Wikipedia 2014 + Gigaword 5) from the gensim-data GitHub release."""
import os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXT
URL = 'https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz'
os.makedirs(EXT, exist_ok=True)
dst = os.path.join(EXT, 'glove100.gz')
if not os.path.exists(dst):
    print('downloading', URL)
    urllib.request.urlretrieve(URL, dst)
print(dst, os.path.getsize(dst), 'bytes')
