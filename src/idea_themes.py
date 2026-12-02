"""Concrete ideas in one flat table, grouped into a small set of themes for slides.

Input: results/run_ideas.jsonl (the coder's ideas: English paraphrase, category, verbatim German quote).
Only ideas whose quote was found word for word in the speech are used.
Themes: keyword rules on the English paraphrase, written by Claude after reading the most frequent
ideas and a TF-IDF k-means pass (30 clusters) over all of them. First matching rule wins, the rest is 'other'.
Writes results/analysis/ideas_long.tsv (every idea with its theme) and idea_themes.tsv
(share of speeches raising each theme, by condition).

Usage: python idea_themes.py REPO_DIR
"""
import json, re, sys
import pandas as pd

REPO = sys.argv[1]
OUT = f'{REPO}/results/analysis'
THEMES = [  # (theme, regex on the lowercased English paraphrase)
    ('100 billion fund', r'100 billion|special fund|sondervermögen'),
    ('2 percent of GDP', r'\b2 ?percent|two percent|2%|percent of gdp'),
    ('faster arms procurement', r'procure'),
    ('stop arms to Ukraine', r'(stop|halt|no|refrain|against|end)\b.*\b(arms|weapon)'),
    ('weapons to Ukraine', r'weapon|arms deliver|military support|anti-tank|stinger|bundeswehr stock'),
    ('SWIFT exclusion', r'swift'),
    ('freeze assets, oligarchs', r'asset|oligarch|freez'),
    ('end sanctions', r'(end|lift|stop|ease)\b.*sanction'),
    ('more sanctions', r'sanction|isolat|export|financial market|financial arter|exclude russia'),
    ('LNG terminals', r'\blng\b|terminal|brunsb|wilhelmshaven'),
    ('gas and coal reserves', r'storage|reserve|natural gas|\bcoal\b'),
    ('renewables, energy transition', r'renewable|energy transition|wind|solar|fossil|nuclear power'),
    ('end Russian energy dependence', r'dependen|russian gas|russian energy|diversif|nord stream|energy supply|energy security'),
    ('NATO eastern flank', r'eastern flank|response force|nato|baltic|allies'),
    ('UN, war crimes court', r'\bun\b|united nations|general assembly|criminal court|accountab|war crime'),
    ('refugees, humanitarian aid', r'refugee|humanitarian|\baid\b|asylum|reception|red cross'),
    ('ceasefire, troop withdrawal', r'ceasefire|cease|withdraw|hostilities'),
    ('talks, diplomacy', r'diplomat|negotiat|talks|dialogue|channel|osce|mediat|de-?escalat|neutral|rhetoric|escalation'),
    ('relief for prices at home', r'price|relieve|relief|eeg|surcharge|tax|cost of living|citizens'),
    ('new security architecture', r'architecture|security order'),
    ('stronger Bundeswehr', r'bundeswehr|defen[cs]e|armed forces|military|deterren'),
]


def theme(s):
    s = s.lower() if isinstance(s, str) else ''
    for t, rx in THEMES:
        if re.search(rx, s):
            return t
    return 'other'


def main():
    packs = json.load(open(f'{REPO}/data/packs.json', encoding='utf-8'))['agents']
    G = {i: a['group'] for i, a in enumerate(packs)}
    rows, nsp = [], {}
    for l in open(f'{REPO}/results/run_ideas.jsonl', encoding='utf-8'):
        r = json.loads(l)
        sid = f"{r['cond']}_{r['run']}_{r['slot']}"
        nsp[sid] = r['cond']
        for x in (r.get('ideas') or []):
            if isinstance(x, dict):
                rows.append({'sid': sid, 'cond': r['cond'], 'run': r['run'], 'slot': r['slot'], 'name': r['name'],
                             'group': G.get(r['slot']), 'idea': x.get('idea'), 'category': x.get('category'),
                             'quote': x.get('quote'), 'quote_found': bool(x.get('quote_found'))})
    d = pd.DataFrame(rows)
    d['theme'] = d.idea.map(theme)
    d.to_csv(f'{OUT}/ideas_long.tsv', sep='\t', index=False)
    g = d[d.quote_found]
    nspeech = pd.Series(nsp).value_counts()
    # share of speeches (after the opening, slot > 0) that raise each theme at least once
    g1 = g[g.slot > 0]
    n1 = pd.Series({c: sum(1 for s, cc in nsp.items() if cc == c and not s.endswith('_0')) for c in nspeech.index})
    share = (g1.drop_duplicates(['sid', 'theme']).groupby(['theme', 'cond']).size().unstack(fill_value=0) / n1).round(3)
    share.to_csv(f'{OUT}/idea_themes.tsv', sep='\t')
    print(d.theme.value_counts().to_string())
    cols = [c for c in ['REAL', 'A', 'P', 'F'] if c in share.columns]
    print(share[cols].sort_values('REAL', ascending=False).to_string())


if __name__ == '__main__':
    main()
