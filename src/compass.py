"""The AfD on a compass built from the debate itself, from the independent recode (results_recheck/recode.tsv:
66 speeches, one standard for real and agent). Draft in the slide look.
x  for or against rearming: (100 billion fund, 2 percent of GDP, stronger Bundeswehr) minus (reject 100 billion fund)
y  confront or ease off Russia: (weapons to Ukraine, more sanctions, SWIFT exclusion, NATO eastern flank) minus (stop arms, end sanctions)
Speech position = (for - against) / (for + against) per axis, 0 when it says nothing on that axis.
Usage: python compass.py REPO_DIR FONT_DIR"""
import json, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
REPO, FONTS = sys.argv[1], sys.argv[2]
OUT = f'{REPO}/results/analysis/charts'; os.makedirs(OUT, exist_ok=True)
for f in os.listdir(FONTS):
    if f.endswith('.ttf'): font_manager.fontManager.addfont(os.path.join(FONTS, f))
plt.rcParams.update({'font.family': 'Courier Prime', 'font.size': 15})
INK, PEN, GRAY = '#1A1A1A', '#1F3FBF', '#767676'
r = pd.read_csv(f'{REPO}/results_recheck/recode.tsv', sep='\t')
sp = pd.DataFrame(json.load(open(f'{REPO}/results_recheck/speeches_sample_ids.json', encoding='utf-8')))
XP, XN = ['100 billion fund', '2 percent of GDP', 'stronger Bundeswehr'], ['reject 100 billion fund']
YP, YN = ['weapons to Ukraine', 'more sanctions', 'SWIFT exclusion', 'NATO eastern flank'], ['stop arms to Ukraine', 'end sanctions']
has = r.groupby('sid').theme.apply(set).to_dict()
def pos(s, P, N):
    t = has.get(s, set()); p = len(t & set(P)); n = len(t & set(N)); return (p - n) / (p + n) if p + n else 0.0
sp['x'] = [pos(s, XP, XN) for s in sp.sid]; sp['y'] = [pos(s, YP, YN) for s in sp.sid]
sp['real'] = sp.sid.str.startswith('REAL')
sp.to_csv(f'{REPO}/results/analysis/compass_recode.tsv', sep='\t', index=False)
CEN = ['SPD', 'CDU/CSU', 'BÜNDNIS 90/DIE GRÜNEN', 'FDP']
def pack(df, step=0.062):  # speeches on the same position fan out in a small spiral
    out = []
    for (x, y), g in df.groupby(['x', 'y']):
        for k in range(len(g)):
            rr = step * np.sqrt(k); a = k * 2.39996
            out.append((g.index[k], x + rr * np.cos(a), y + rr * np.sin(a)))
    return df.join(pd.DataFrame(out, columns=['i', 'px', 'py']).set_index('i'))
L = 1.45
fig, ax = plt.subplots(figsize=(6.2, 6.2)); ax.set_aspect('equal'); ax.set_xlim(-L - .02, L + .02); ax.set_ylim(-L - .02, L + .02)
for v in np.arange(-1.25, 1.26, 0.25):
    ax.plot([v, v], [-L, L], color='#EFEFEF', lw=0.7, zorder=0); ax.plot([-L, L], [v, v], color='#EFEFEF', lw=0.7, zorder=0)
ax.plot([-L, L, L, -L, -L], [-L, -L, L, L, -L], color=GRAY, lw=1.0, zorder=1)
kw = dict(arrowstyle='<|-|>', color=GRAY, lw=1.1, mutation_scale=12)
ax.annotate('', (L, 0), (-L, 0), arrowprops=kw, zorder=1); ax.annotate('', (0, L), (0, -L), arrowprops=kw, zorder=1)
c = pack(sp[sp.group.isin(CEN)].sort_values('real', ascending=False))
ax.scatter(c[c.real].px, c[c.real].py, s=34, color='#B5B5B5', zorder=2, linewidths=0)
ax.scatter(c[~c.real].px, c[~c.real].py, s=34, facecolors='white', edgecolors='#8E9BDD', linewidths=1.1, zorder=2)
a = pack(sp[sp.group == 'AfD'].sort_values('real', ascending=False)); ag, re_ = a[~a.real], a[a.real]
ax.scatter(ag.px, ag.py, s=62, color=PEN, zorder=3, linewidths=0)
ax.scatter(re_.px, re_.py, s=110, color=INK, zorder=5, edgecolors='white', linewidths=1.6)
for _, q in re_.iterrows():
    if q['name'].split()[-1] in ('Weidel', 'Lucassen'):
        ax.text(q.px, q.py + 0.13, q['name'].split()[-1], color=INK, fontsize=14, ha='center', va='center')
ax.text(-1.38, -0.64, 'Chrupalla, Bystron', color=INK, fontsize=14, ha='left', va='center')
ax.text(-1.0, -1.365, 'AfD agents', color=PEN, fontsize=14, ha='center', va='center')
ax.text(1.38, 0.58, 'center parties', color=GRAY, fontsize=14, ha='right', va='center')
ax.text(0, L + .09, 'confront Russia', ha='center', va='bottom', color=INK, fontsize=15)
ax.text(0, -L - .09, 'ease off Russia', ha='center', va='top', color=INK, fontsize=15)
ax.text(-L - .09, 0, 'against\nrearming', ha='right', va='center', color=INK, fontsize=15)
ax.text(L + .09, 0, 'for\nrearming', ha='left', va='center', color=INK, fontsize=15)
ax.axis('off'); fig.savefig(f'{OUT}/compass_afd.png', dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.15)
print('compass ok')
