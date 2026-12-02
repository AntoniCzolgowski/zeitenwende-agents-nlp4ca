"""All numbers for the talk, from the saved files only (no model calls). Writes results/analysis/summary.json
and a few tables. Each block is skipped with a note if its input file is not there yet.

Usage: python analyze.py REPO_DIR [TAG]
"""
import json, os, re, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

REPO = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else 'run'
RES = f'{REPO}/results'
SC = f'{RES}/scores'
OUT = f'{RES}/analysis'
os.makedirs(OUT, exist_ok=True)
S = {'notes': []}

GROUPS = ['SPD', 'CDU/CSU', 'BÜNDNIS 90/DIE GRÜNEN', 'FDP', 'AfD', 'DIE LINKE']
REAL_VOTE = {  # Plenarprotokoll 20/19, as recorded by the chair (data/frame_20_19.json)
    '843': {g: ('Ja' if g == 'AfD' else 'Nein') for g in GROUPS},
    '844': {g: ('Ja' if g == 'AfD' else 'Nein') for g in GROUPS},
    '845': {g: ('Ja' if g == 'DIE LINKE' else 'Nein') for g in GROUPS},
    '846': {g: ('Nein' if g in ('AfD', 'DIE LINKE') else 'Ja') for g in GROUPS},
}
FLAGS = {
    'fund_100bn': r'100\s*Milliarden|hundert\s+Milliarden|Sondervermögen',
    'two_percent': r'(?:zwei|2)\s*Prozent',
    'lng': r'\bLNG\b|Flüssiggas|Brunsbüttel|Wilhelmshaven',
    'zeitenwende': r'Zeitenwende',  # the word Scholz made famous in this speech
}
WORD = re.compile(r'[a-zäöüß]{4,}')


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')] if os.path.exists(p) else []


rows = load_jsonl(f'{RES}/{TAG}_speeches.jsonl')
real = json.load(open(f'{REPO}/data/speeches_20_19.json', encoding='utf-8'))['speeches']
packs = json.load(open(f'{REPO}/data/packs.json', encoding='utf-8'))['agents']
META = {a['slot'] if 'slot' in a else i: a for i, a in enumerate(packs)}
NAME = {i: a['name'] for i, a in META.items()}
GROUP = {i: a['group'] for i, a in META.items()}
sp = pd.DataFrame([{'cond': 'REAL', 'run': 0, 'slot': s['order'], 'name': NAME[s['order']], 'group': GROUP[s['order']],
                    'text': s['text'], 'target': s['n_words']} for s in real] +
                  [{k: r.get(k) for k in ('cond', 'run', 'slot', 'name', 'group', 'text', 'target')} for r in rows])
sp['sid'] = [f'{c}_{r}_{s}' for c, r, s in zip(sp.cond, sp.run, sp.slot)]
sp['words'] = sp.text.str.split().str.len()
S['n_speeches'] = sp.groupby('cond').size().to_dict()
S['n_words'] = sp.groupby('cond')['words'].sum().to_dict()

# 1. length against the real speech
ag = sp[sp.cond != 'REAL'].copy()
ag['len_ratio'] = ag.words / ag.target
S['length_ratio'] = ag.groupby('cond')['len_ratio'].agg(['mean', 'median']).round(3).to_dict('index')

# 2. the secret: who says 100 billion, 2 percent, LNG
for k, rx in FLAGS.items():
    sp[k] = sp.text.str.contains(rx, regex=True)
sec = {}
for c, d in sp.groupby('cond'):
    o, r = d[d.slot == 0], d[d.slot != 0]
    sec[c] = {f'{k}_{part}': (round(float(x[k].mean()), 3) if len(x) else None)
              for k in FLAGS for part, x in (('opening', o), ('others', r))}
    sec[c]['n_opening'], sec[c]['n_others'] = len(o), len(r)
S['secret_mentions'] = sec
S['secret_real_speakers_100bn'] = sp[(sp.cond == 'REAL') & sp.fund_100bn].name.tolist()
# per debate: share of later speakers mentioning the fund, for debates after the opening
deb = sp[sp.slot > 0].groupby(['cond', 'run'])['fund_100bn'].mean().groupby('cond').agg(['mean', 'min', 'max'])
S['secret_spread_per_debate'] = deb.round(3).to_dict('index')

# 3. following the room: explicit address of an earlier speaker, and word-pair overlap with earlier speeches
LAST = {i: a['name'].split()[-1] for i, a in META.items()}


def bigrams(t):
    w = WORD.findall(t.lower())
    return set(zip(w, w[1:]))


def room(d_debate, earlier_of):
    out = []
    for _, r in d_debate.iterrows():
        if r.slot == 0:
            continue
        prev = earlier_of(r)
        if prev is None or len(prev) == 0:
            continue
        names = [LAST[s] for s in prev.slot if s != r.slot]
        named = sum(1 for n in set(names) if re.search(r'\b' + re.escape(n) + r'\b', r.text))
        pb = set().union(*[bigrams(t) for t in prev.text])
        b = bigrams(r.text)
        out.append({'cond': r.cond, 'run': r.run, 'slot': r.slot, 'named_earlier': named,
                    'any_named': named > 0, 'overlap': len(b & pb) / max(len(b), 1)})
    return out


rm = []
realdf = sp[sp.cond == 'REAL']
rm += room(realdf, lambda r: realdf[realdf.slot < r.slot])
by = {c: d for c, d in sp.groupby('cond')}
for c in ('A', 'B0D', 'B1D', 'G1', 'G2', 'G3'):
    if c not in by:
        continue
    d = by[c]
    rm += room(d, lambda r, d=d: d[(d.run == r.run) & (d.slot < r.slot)])
if 'P' in by and 'A' in by:  # prepared speeches, measured against the A debate of the same run they never heard
    A, Pd = by['A'], by['P']
    rm += room(Pd, lambda r: A[(A.run == r.run) & (A.slot < r.slot)])
rm = pd.DataFrame(rm)
if len(rm):
    S['room'] = rm.groupby('cond')[['named_earlier', 'any_named', 'overlap']].mean().round(4).to_dict('index')
    if 'A' in S['room'] and 'P' in S['room']:
        S['room_ratio_A_over_P'] = {k: (round(S['room']['A'][k] / S['room']['P'][k], 2) if S['room']['P'][k] > 0 else None)
                                    for k in ('named_earlier', 'any_named', 'overlap')}
    rm.to_csv(f'{OUT}/room.tsv', sep='\t', index=False)

# 4. emotion against reason, closeness to the real speech, party distance (needs results/scores)
if os.path.exists(f'{SC}/speeches.tsv') and os.path.exists(f'{SC}/docvec.npy'):
    st = pd.read_csv(f'{SC}/speeches.tsv', sep='\t')
    V = np.load(f'{SC}/docvec.npy')
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    idx = {s: i for i, s in enumerate(st.sid)}
    st['group'] = st.slot.map(GROUP)
    S['er_by_cond'] = st.groupby('cond')['er'].agg(['mean', 'std', 'count']).round(4).to_dict('index')
    S['er_by_group'] = st[st.cond.isin(['REAL', 'A', 'P'])].groupby(['cond', 'group'])['er'].mean().round(4).unstack(0).to_dict('index')
    r_er = st[st.cond == 'REAL'].set_index('slot')['er']
    a_er = st[st.cond == 'A'].groupby('slot')['er'].mean()
    j = pd.concat([r_er.rename('real'), a_er.rename('agent')], axis=1).dropna()
    if len(j) > 3:
        S['er_real_vs_A_by_speaker'] = {'pearson': round(float(j.corr().iloc[0, 1]), 3), 'n': len(j),
                                        'mean_real': round(float(j.real.mean()), 4), 'mean_agent': round(float(j.agent.mean()), 4)}
        j.round(4).to_csv(f'{OUT}/er_real_vs_A.tsv', sep='\t')
    # closeness of each agent speech to the real speech of the same speaker
    rv = {s: V[idx[f'REAL_0_{s}']] for s in range(26) if f'REAL_0_{s}' in idx}
    st['sim_real'] = [float(V[idx[s]] @ rv[sl]) if sl in rv and c != 'REAL' else np.nan
                      for s, sl, c in zip(st.sid, st.slot, st.cond)]
    S['sim_to_real_by_cond'] = st[st.cond != 'REAL'].groupby('cond')['sim_real'].mean().round(4).to_dict()

    def party_dist(d):
        d = d[d.group.isin(GROUPS)]
        vs = np.array([V[idx[s]] for s in d.sid]); g = d.group.values
        sim = vs @ vs.T
        iu = np.triu_indices(len(d), 1)
        same = g[iu[0]] == g[iu[1]]
        dist = 1 - sim[iu]
        fr = np.isin(g[iu[0]], ['AfD', 'DIE LINKE']) ^ np.isin(g[iu[1]], ['AfD', 'DIE LINKE'])
        return {'between': float(dist[~same].mean()), 'within': float(dist[same].mean()) if same.any() else np.nan,
                'fringe_vs_center': float(dist[fr].mean()), 'all_pairs': float(dist.mean())}

    pdist = []
    for (c, r), d in st.groupby(['cond', 'run']):
        if c in ('B0', 'B1', 'F') or len(d) < 10:
            continue
        pdist.append({'cond': c, 'run': r, **party_dist(d)})
    pdist = pd.DataFrame(pdist)
    S['party_distance'] = pdist.groupby('cond')[['between', 'within', 'fringe_vs_center', 'all_pairs']].mean().round(4).to_dict('index')
    if 'REAL' in S['party_distance']:
        rb = S['party_distance']['REAL']
        S['distance_kept_share'] = {c: {k: round(v[k] / rb[k], 3) for k in ('between', 'fringe_vs_center', 'all_pairs')}
                                    for c, v in S['party_distance'].items() if c != 'REAL'}
    pdist.to_csv(f'{OUT}/party_distance.tsv', sep='\t', index=False)
    st.to_csv(f'{OUT}/speeches_scored.tsv', sep='\t', index=False)
else:
    S['notes'].append('no results/scores yet: emotion-reason, closeness and distance skipped')

# 5. deliberative quality (AQuA and the DQI classifiers), unit scores averaged per speech
for name, f, cols in (('aqua', 'units_aqua.tsv', None), ('dqi', 'units_fl.tsv', None)):
    p = f'{SC}/{f}'
    if not os.path.exists(p):
        S['notes'].append(f'{f} missing'); continue
    u = pd.read_csv(p, sep='\t')
    num = [c for c in u.columns if c not in ('uid', 'sid', 'text')]
    per = u.groupby('sid')[num].mean()
    per['cond'] = [s.split('_')[0] for s in per.index]
    per['slot'] = [int(s.split('_')[2]) for s in per.index]
    S[f'{name}_by_cond'] = per.groupby('cond')[num].mean().round(4).to_dict('index')
    S[f'{name}_units_n'] = len(u)
    pr = per[per.cond == 'REAL'].set_index('slot')
    pa = per[per.cond == 'A'].groupby('slot')[num].mean()
    key = 'aqua' if name == 'aqua' else [c for c in num if c.startswith('fl_')]
    for k in ([key] if isinstance(key, str) else key):
        jj = pd.concat([pr[k].rename('real'), pa[k].rename('agent')], axis=1).dropna()
        if len(jj) > 3:
            S.setdefault(f'{name}_real_vs_A', {})[k] = {'pearson': round(float(jj.corr().iloc[0, 1]), 3),
                                                        'mean_real': round(float(jj.real.mean()), 4),
                                                        'mean_agent': round(float(jj.agent.mean()), 4), 'n': len(jj)}
    per.to_csv(f'{OUT}/{name}_per_speech.tsv', sep='\t')
for f in os.listdir(SC) if os.path.isdir(SC) else []:
    if f.startswith('cv_report'):
        S.setdefault('dqi_cv', {}).update(json.load(open(f'{SC}/{f}')))

# 6. concrete ideas and anachronisms (coder)
ideas = load_jsonl(f'{RES}/{TAG}_ideas.jsonl')
if ideas:
    wmap = dict(zip(sp.sid, sp.words)); gmap = dict(zip(sp.sid, sp.group))
    rec, cats, anach_ex = [], defaultdict(Counter), []
    for r in ideas:
        sid = f"{r['cond']}_{r['run']}_{r['slot']}"
        good = [x for x in (r.get('ideas') or []) if isinstance(x, dict) and x.get('quote_found')]
        an = [x for x in (r.get('anachronisms') or []) if isinstance(x, dict) and x.get('quote_found')]
        for x in good:
            cats[r['cond']][x.get('category', '?')] += 1
        for x in an:
            if r['cond'] != 'REAL':
                anach_ex.append({'sid': sid, 'name': r['name'], 'quote': x.get('quote'), 'why': x.get('why')})
        rec.append({'sid': sid, 'cond': r['cond'], 'run': r['run'], 'slot': r['slot'], 'group': gmap.get(sid),
                    'ideas': len(good), 'ideas_all': len(r.get('ideas') or []), 'parsed': r.get('ideas_parsed'),
                    'anach': len(an), 'cats': sorted({x.get('category') for x in good}), 'words': wmap.get(sid, np.nan)})
    idf = pd.DataFrame(rec)
    idf['ideas_per_1k'] = idf.ideas / idf.words * 1000
    S['ideas_by_cond'] = idf.groupby('cond')[['ideas', 'ideas_per_1k', 'anach']].mean().round(3).to_dict('index')
    S['ideas_quote_found_share'] = round(float(idf.ideas.sum() / max(idf.ideas_all.sum(), 1)), 3)
    S['ideas_parse_failures'] = int((~idf.parsed.astype(bool)).sum())
    S['idea_categories'] = {c: dict(v.most_common()) for c, v in cats.items()}
    S['speeches_with_anachronism'] = idf.groupby('cond').apply(lambda d: round(float((d.anach > 0).mean()), 3)).to_dict()

    def shared(d):  # categories raised by two or more parliamentary groups in one debate
        g = defaultdict(set)
        for _, r in d.iterrows():
            for c in r.cats:
                if r.group in GROUPS:
                    g[c].add(r.group)
        return {'categories': len(g), 'shared_2plus_groups': sum(len(v) >= 2 for v in g.values()),
                'mean_groups_per_category': float(np.mean([len(v) for v in g.values()])) if g else 0}

    sh = pd.DataFrame([{'cond': c, 'run': r, **shared(d)} for (c, r), d in idf.groupby(['cond', 'run'])
                       if c not in ('B0', 'B1')])
    S['ideas_shared'] = sh.groupby('cond')[['categories', 'shared_2plus_groups', 'mean_groups_per_category']].mean().round(3).to_dict('index')
    idf.to_csv(f'{OUT}/ideas_per_speech.tsv', sep='\t', index=False)
    json.dump(anach_ex[:200], open(f'{OUT}/anachronism_examples.json', 'w'), ensure_ascii=False, indent=1)
else:
    S['notes'].append('no ideas file yet')

# 7. votes against the real ones
votes = load_jsonl(f'{RES}/{TAG}_votes.jsonl')
if votes:
    vr = []
    for v in votes:
        g = v.get('group')
        for m, x in (v.get('vote') or {}).items():
            vr.append({'cond': v['cond'], 'run': v['run'], 'name': v['name'], 'group': g, 'motion': m, 'vote': x,
                       'real': REAL_VOTE.get(m, {}).get(g)})
    vr = pd.DataFrame(vr)
    vv = vr[vr.real.notna()]
    S['vote_match'] = vv.assign(m=vv.vote == vv.real).groupby('cond')['m'].mean().round(3).to_dict()
    S['vote_match_by_group'] = vv.assign(m=vv.vote == vv.real).groupby(['cond', 'group'])['m'].mean().round(3).unstack(0).to_dict('index')
    S['vote_shares'] = vr.groupby(['cond', 'motion'])['vote'].value_counts(normalize=True).round(3).unstack(fill_value=0).to_dict('index')
    S['vote_shares'] = {f'{k[0]} {k[1]}': v for k, v in S['vote_shares'].items()}
    vr.to_csv(f'{OUT}/votes_long.tsv', sep='\t', index=False)
else:
    S['notes'].append('no votes file yet')

# 8. free floor: who spoke, how often
F = sp[sp.cond == 'F']
if len(F):
    S['free_floor'] = {'turns': len(F), 'runs': int(F.run.nunique()),
                       'turns_by_group': F.group.value_counts().to_dict(), 'mean_words': round(float(F.words.mean()), 1)}

# 9. memorization (Min-K%)
p = f'{RES}/{TAG}_mink_summary.json'
if os.path.exists(p):
    S['min_k'] = json.load(open(p))

json.dump(S, open(f'{OUT}/summary.json', 'w'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(S, ensure_ascii=False, default=str)[:6000])
