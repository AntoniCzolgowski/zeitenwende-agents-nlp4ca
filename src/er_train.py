"""Emotion vs reason scores for German parliamentary speech, following Gennaro and Ash (2022,
The Economic Journal, 'Emotion and Reason in Political Language'), replication package on Zenodo
(CC BY 4.0). Their steps, and what changes for German:

  1. Corpus preprocessing (their 0_data_creation/1_preprocess): lowercase, strip punctuation,
     gensim simple_preprocess, drop tokens with digits, keep tokens longer than 2 characters,
     Snowball stemming, drop stopwords and procedural words. CHANGES: German Snowball stemmer,
     NLTK German stopword list, a short list of Bundestag procedural words (below) in place of their
     Congressional procedural words, and no part-of-speech filter (they keep nouns, verbs and
     adjectives with an English tagger; we skip it, stopword removal does most of that work).
  2. Drop words that occur fewer than 10 times.
  3. word2vec: vector_size 300, window 8, min_count 10, sample 1e-3, 10 epochs (their parameters).
  4. Dictionaries: their final LIWC-based affect and cognition stem lists, translated into German
     (src/er_lexicon_de.py), stemmed, kept if in the vocabulary, words in both lists dropped,
     the 25% of each list farthest (cosine) from its centroid dropped, as in the paper.
  5. SIF weights a/(a+p(w)) with a = 0.001 and p(w) the corpus frequency; pole centroid = mean of
     SIF-weighted word vectors; speech vector = mean of SIF-weighted word vectors of its tokens.
  6. Score = (1 + cos(speech, affect)) / (1 + cos(speech, cognition)), i.e. their
     (2 - cosine distance) ratio. Higher = more emotional relative to reasoned language.

Training corpus: CPP-BT (Fobbe, Zenodo, CC0) Bundestag speeches from the 18th term up to
23 Feb 2022, the day before the invasion, so the embedding space knows nothing of the debate itself.
"""
import json, os, re, sys, time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from nltk.stem.snowball import GermanStemmer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from er_lexicon_de import AFFECT, COGNITION

CSV = '/scratch/alpine/ancz7294/cppbt/CPP-BT_2026-01-17_DE_CSV_Reden_Gesamt.csv'
OUT = '/projects/ancz7294/er_model'
CUTOFF = '2022-02-24'
A_SIF = 0.001

PROCEDURAL = """
präsident präsidentin vizepräsident vizepräsidentin herr frau damen herren kollege kollegin kollegen kolleginnen
liebe lieber geehrte geehrter sehr abgeordnete abgeordneter abgeordneten beifall zuruf zurufe heiterkeit rede redner
rednerin redezeit wort tagesordnung tagesordnungspunkt drucksache sitzung plenum haus hauses bundestag bundestages
bundestags zwischenfrage zwischenfragen bemerkung bitte danke vielen dank fraktion fraktionen antrag anträge
beschlussempfehlung ausschuss überweisung abstimmung aussprache
"""


def stopwords():
    try:
        from nltk.corpus import stopwords as sw
        words = set(sw.words('german'))
    except LookupError:
        import nltk
        nltk.download('stopwords', quiet=True)
        from nltk.corpus import stopwords as sw
        words = set(sw.words('german'))
    return words


STEM = GermanStemmer()
STOP = None
PROC_STEMS = None


def init():
    global STOP, PROC_STEMS
    STOP = stopwords()
    PROC_STEMS = {STEM.stem(w) for w in PROCEDURAL.split()}


def prep(text):
    if not isinstance(text, str):
        return []
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    out = []
    for t in simple_preprocess(text, deacc=False, min_len=3, max_len=40):
        if any(c.isdigit() for c in t) or t in STOP:
            continue
        s = STEM.stem(t)
        if len(s) < 3 or s in PROC_STEMS:
            continue
        out.append(s)
    return out


def load_corpus():
    df = pd.read_csv(CSV, usecols=['sitzung_datum', 'wahlperiode', 'rede_text', 'redner_rolle_kurz',
                                   'redner_fraktion', 'redner_nachname'])
    df = df[df['sitzung_datum'] < CUTOFF]
    role = df['redner_rolle_kurz'].fillna('').str.contains('räsident')
    df = df[~role]
    return df


def sif_weights(counts):
    total = sum(counts.values())
    return {w: A_SIF / (A_SIF + c / total) for w, c in counts.items()}


def doc_vector(tokens, wv, sif):
    vecs, ws = [], []
    for t in tokens:
        if t in wv.key_to_index and t in sif:
            vecs.append(wv[t]); ws.append(sif[t])
    if not vecs:
        return None
    return (np.array(vecs) * np.array(ws)[:, None]).mean(0)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_pole(words, wv, sif, other):
    stems = []
    for w in words:
        s = STEM.stem(w)
        if s in wv.key_to_index and s not in other and s not in stems:
            stems.append(s)
    vecs = np.array([wv[s] * sif[s] for s in stems])
    c = vecs.mean(0)
    d = np.array([1 - cos(v, c) for v in vecs])
    keep = d <= np.quantile(d, 0.75)
    stems = [s for s, k in zip(stems, keep) if k]
    centroid = np.array([wv[s] * sif[s] for s in stems]).mean(0)
    return stems, centroid


def score(tokens, wv, sif, ca, cc):
    v = doc_vector(tokens, wv, sif)
    if v is None:
        return None
    return (1 + cos(v, ca)) / (1 + cos(v, cc))


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    df = load_corpus()
    print(f'{len(df)} speeches before {CUTOFF}, terms {sorted(df.wahlperiode.unique())}', flush=True)
    with Pool(int(os.environ.get('NPROC', '30')), initializer=init) as p:
        docs = p.map(prep, df['rede_text'].tolist(), chunksize=500)
    init()
    counts = Counter(t for d in docs for t in d)
    keep = {w for w, c in counts.items() if c >= 10}
    docs = [[t for t in d if t in keep] for d in docs]
    counts = Counter({w: c for w, c in counts.items() if w in keep})
    print(f'prep done {time.time()-t0:.0f}s, {sum(counts.values())} tokens, {len(counts)} types', flush=True)
    model = Word2Vec(docs, vector_size=300, window=8, min_count=10, sample=1e-3, epochs=10,
                     workers=int(os.environ.get('NPROC', '30')), seed=1)
    model.save(f'{OUT}/w2v_bt_pre2022.model')
    wv = model.wv
    sif = sif_weights(counts)
    aff_raw = {STEM.stem(w) for w in AFFECT}
    cog_raw = {STEM.stem(w) for w in COGNITION}
    both = aff_raw & cog_raw
    aff, ca = build_pole(AFFECT, wv, sif, both)
    cog, cc = build_pole(COGNITION, wv, sif, both)
    np.save(f'{OUT}/centroid_affect.npy', ca)
    np.save(f'{OUT}/centroid_cognition.npy', cc)
    json.dump({'affect': aff, 'cognition': cog, 'dropped_overlap': sorted(both)},
              open(f'{OUT}/poles.json', 'w'), ensure_ascii=False, indent=1)
    json.dump(sif, open(f'{OUT}/sif.json', 'w'))
    # checks: nearest vocabulary words to each centroid, and score distribution on the training speeches
    nn = {'affect': wv.similar_by_vector(ca, topn=40), 'cognition': wv.similar_by_vector(cc, topn=40)}
    df['er'] = [score(d, wv, sif, ca, cc) for d in docs]
    by_party = df[df.wahlperiode >= 19].groupby('redner_fraktion')['er'].agg(['mean', 'std', 'count'])
    by_term = df.groupby('wahlperiode')['er'].agg(['mean', 'std', 'count'])
    rep = {'n_speeches': len(df), 'tokens': int(sum(counts.values())), 'types': len(counts),
           'affect_kept': len(aff), 'cognition_kept': len(cog), 'overlap_dropped': len(both),
           'nearest': {k: [[w, round(s, 3)] for w, s in v] for k, v in nn.items()},
           'by_party_wp19_20': by_party.round(4).reset_index().to_dict('records'),
           'by_term': by_term.round(4).reset_index().to_dict('records'),
           'seconds': round(time.time() - t0)}
    json.dump(rep, open(f'{OUT}/train_report.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False)[:3000], flush=True)
    print('ERTRAINDONE', flush=True)


if __name__ == '__main__':
    main()
