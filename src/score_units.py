"""Collect every speech (the 26 real ones and every agent speech), cut them into units of about 100
words for the deliberation classifiers (the Europolis comments they were trained on average 93 words),
and score each whole speech for emotion against reason (Gennaro and Ash, see er_train.py).

Writes to results/scores/: speeches.tsv (one row per speech, with the emotion-reason score),
units.tsv (one row per unit), docvec.npy (the SIF speech vectors, rows in speeches.tsv order).
Run in the 'dq' env after er_train.py. Usage: python score_units.py REPO_DIR [TAG]
"""
import json, os, re, sys
import numpy as np
import pandas as pd
from gensim.models import Word2Vec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import er_train as E

REPO = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else 'run'
OUT = os.environ.get('SCORES_OUT', f'{REPO}/results/scores')
SENT = re.compile(r'(?<=[.!?…])\s+(?=[„"»A-ZÄÖÜ0-9])')


def units(text, target=100, hard=160):
    out, cur, n = [], [], 0
    for para in [p for p in text.split('\n') if p.strip()]:
        for s in SENT.split(para.strip()):
            w = len(s.split())
            if cur and n + w > hard:
                out.append(' '.join(cur)); cur, n = [], 0
            cur.append(s); n += w
            if n >= target:
                out.append(' '.join(cur)); cur, n = [], 0
    if cur:
        if out and n < 30:
            out[-1] += ' ' + ' '.join(cur)
        else:
            out.append(' '.join(cur))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [json.loads(l) for l in open(f'{REPO}/results/{TAG}_speeches.jsonl')]
    slot_meta = {}
    for r in rows:
        if r['cond'] in ('A', 'P', 'G1', 'G2', 'G3', 'B0D', 'B1D', 'B0', 'B1'):
            slot_meta.setdefault(r['slot'], (r['name'], r['group']))
    real = json.load(open(f'{REPO}/data/speeches_20_19.json'))['speeches']
    recs = []
    for s in real:
        name, group = slot_meta.get(s['order'], (s['speaker']['vorname'] + ' ' + s['speaker']['nachname'], ''))
        recs.append({'cond': 'REAL', 'run': 0, 'slot': s['order'], 'name': name, 'group': group, 'text': s['text']})
    for r in rows:
        recs.append({k: r[k] for k in ('cond', 'run', 'slot', 'name', 'group', 'text')})
    sp = pd.DataFrame(recs)
    sp['sid'] = [f"{c}_{r}_{s}" for c, r, s in zip(sp.cond, sp.run, sp.slot)]
    sp['words'] = sp.text.str.split().str.len()

    E.init()
    model = Word2Vec.load(f'{E.OUT}/w2v_bt_pre2022.model')
    wv = model.wv
    sif = json.load(open(f'{E.OUT}/sif.json'))
    ca = np.load(f'{E.OUT}/centroid_affect.npy'); cc = np.load(f'{E.OUT}/centroid_cognition.npy')
    toks = [E.prep(t) for t in sp.text]
    sp['er'] = [E.score(t, wv, sif, ca, cc) for t in toks]
    vecs = [E.doc_vector(t, wv, sif) for t in toks]
    np.save(f'{OUT}/docvec.npy', np.array([v if v is not None else np.zeros(300) for v in vecs]))
    sp.drop(columns=['text']).to_csv(f'{OUT}/speeches.tsv', sep='\t', index=False)
    sp[['sid', 'text']].to_csv(f'{OUT}/speech_texts.tsv', sep='\t', index=False)

    us = []
    for sid, t in zip(sp.sid, sp.text):
        for k, u in enumerate(units(t)):
            us.append({'uid': f'{sid}_{k}', 'sid': sid, 'text': u.replace('\t', ' ')})
    us = pd.DataFrame(us)
    us.to_csv(f'{OUT}/units.tsv', sep='\t', index=False)
    print('SCOREUNITS', len(sp), 'speeches', len(us), 'units', 'mean unit words',
          round(us.text.str.split().str.len().mean(), 1), flush=True)
    print(sp.groupby('cond')['er'].agg(['mean', 'count']).round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
