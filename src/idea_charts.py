"""Draft visuals of the concrete ideas: word clouds (real against agents) and a theme dot chart.
Look of the slide rules: Courier Prime, ink #1A1A1A real, pen blue #1F3FBF agents, gray context.
Usage: python idea_charts.py REPO_DIR FONT_DIR
"""
import os, re, sys
from collections import Counter
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from wordcloud import WordCloud

REPO, FONTS = sys.argv[1], sys.argv[2]
A = f'{REPO}/results/analysis'
OUT = f'{A}/charts'
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(FONTS):
    if f.endswith('.ttf'):
        font_manager.fontManager.addfont(os.path.join(FONTS, f))
plt.rcParams.update({'font.family': 'Courier Prime', 'font.size': 17})
INK, PEN, GRAY = '#1A1A1A', '#1F3FBF', '#767676'
FONT = os.path.join(FONTS, 'CourierPrime-Regular.ttf')
STOP = set('the a an of to for and in on with from by as at its their all more be will must should must its ukraine ukrainian '
           'russia russian germany german support provide ensure make immediately immediate massively significantly further '
           'new also against into via up use not no'.split())

d = pd.read_csv(f'{A}/ideas_long.tsv', sep='\t')
d = d[d.quote_found & (d.slot > 0)]


def cloud(sub, color, name):
    words = Counter(w for t in sub.idea.dropna().str.lower() for w in re.findall(r"[a-z][a-z\-]+", t) if w not in STOP and len(w) > 2)
    wc = WordCloud(width=1720, height=780, background_color='white', font_path=FONT, max_words=60,
                   color_func=lambda *a, **k: color, prefer_horizontal=1.0, random_state=1, margin=6)
    wc.generate_from_frequencies(words)
    wc.to_file(f'{OUT}/{name}.png')
    open(f'{OUT}/{name}.txt', 'w').write('\n'.join(f'{w}\t{c}' for w, c in words.most_common(60)))


cloud(d[d.cond == 'REAL'], INK, 'ideas_cloud_real')
cloud(d[d.cond == 'A'], PEN, 'ideas_cloud_agents')

# theme dot chart: share of speeches after the opening that raise a theme, real against agents (A)
t = pd.read_csv(f'{A}/idea_themes.tsv', sep='\t', index_col=0)
t = t.drop(index='other', errors='ignore')
t = t[(t.REAL > 0) | (t.A >= 0.1)]
t = t.assign(gap=t.A - t.REAL).sort_values('REAL')
fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(t) + 0.6))
y = range(len(t))
for yi, (_, r) in zip(y, t.iterrows()):
    ax.plot([r.REAL, r.A], [yi, yi], color=GRAY, lw=1, zorder=1)
ax.scatter(t.REAL, list(y), color=INK, s=60, zorder=2)
ax.scatter(t.A, list(y), color=PEN, s=60, zorder=2)
ax.set_yticks(list(y)); ax.set_yticklabels(t.index, fontsize=14)
ax.set_xlim(-0.02, 0.75); ax.set_xticks([0, 0.25, 0.5, 0.75]); ax.set_xticklabels(['0', '25%', '50%', '75%'], color=GRAY, fontsize=13)
top = len(t) - 1
ax.text(t.REAL.iloc[-1], top + 0.6, 'real MPs', color=INK, fontsize=14, ha='center')
ax.text(t.A.iloc[-1], top + 0.6, 'agents', color=PEN, fontsize=14, ha='center')
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(GRAY); ax.tick_params(left=False)
fig.tight_layout()
fig.savefig(f'{OUT}/idea_themes_dots.png', dpi=200, facecolor='white')
t[['REAL', 'A']].to_csv(f'{OUT}/idea_themes_dots.txt', sep='\t')
print('ok', len(t))
