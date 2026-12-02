"""Which party raised which idea theme, real MPs against agents, and how well the agents' party profiles
line up with the real ones.

Unit: a speech after the opening (slot > 0). Cell = share of that party's speeches that raise the theme at
least once (ideas with a verbatim quote only). Agents: condition A (real opening, full grounding, 20 runs).
Alignment: cosine similarity between a party's theme profile among agents and each party's profile among
real MPs. If agents keep what is specific to a party, the diagonal is the highest value in its row.

Writes results/analysis/idea_party_{real,agents}.tsv, idea_party_alignment.tsv and three charts.
Usage: python idea_party.py REPO_DIR FONT_DIR
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

REPO, FONTS = sys.argv[1], sys.argv[2]
A = f'{REPO}/results/analysis'
OUT = f'{A}/charts'
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(FONTS):
    if f.endswith('.ttf'):
        font_manager.fontManager.addfont(os.path.join(FONTS, f))
plt.rcParams.update({'font.family': 'Courier Prime', 'font.size': 14})
INK, PEN, GRAY = '#1A1A1A', '#1F3FBF', '#767676'
PARTIES = ['SPD', 'CDU/CSU', 'BÜNDNIS 90/DIE GRÜNEN', 'FDP', 'AfD', 'DIE LINKE']
SHORT = {'SPD': 'SPD', 'CDU/CSU': 'CDU/CSU', 'BÜNDNIS 90/DIE GRÜNEN': 'Greens', 'FDP': 'FDP', 'AfD': 'AfD',
         'DIE LINKE': 'Linke', 'fraktionslos': 'non-att.'}

d = pd.read_csv(f'{A}/ideas_long.tsv', sep='\t')
d = d[d.quote_found & (d.slot > 0) & (d.theme != 'other')]
sp = pd.read_csv(f'{A}/speeches_scored.tsv', sep='\t') if os.path.exists(f'{A}/speeches_scored.tsv') else None


def profile(cond):
    s = d[d.cond == cond].drop_duplicates(['sid', 'theme'])
    # number of speeches per party in this condition (after the opening)
    if sp is not None:
        n = sp[(sp.cond == cond) & (sp.slot > 0)].groupby('group').size()
    else:
        n = d[d.cond == cond].drop_duplicates('sid').groupby('group').size()
    m = s.groupby(['theme', 'group']).size().unstack(fill_value=0)
    m = m.reindex(columns=PARTIES, fill_value=0) / n.reindex(PARTIES)
    return m.fillna(0), n.reindex(PARTIES)


real, nr = profile('REAL')
ag, na = profile('A')
themes = sorted(set(real.index) | set(ag.index), key=lambda t: -(real.reindex([t]).fillna(0).values.sum() + ag.reindex([t]).fillna(0).values.sum()))
real = real.reindex(themes, fill_value=0); ag = ag.reindex(themes, fill_value=0)
real.round(3).to_csv(f'{A}/idea_party_real.tsv', sep='\t')
ag.round(3).to_csv(f'{A}/idea_party_agents.tsv', sep='\t')

# alignment: agent party (rows) against real party (columns)
def cos(a, b):
    na_, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na_ * nb)) if na_ and nb else np.nan

al = pd.DataFrame([[cos(ag[p].values, real[q].values) for q in PARTIES] for p in PARTIES], index=PARTIES, columns=PARTIES)
al.round(3).to_csv(f'{A}/idea_party_alignment.tsv', sep='\t')


def heat(m, n, color, name):
    cmap = LinearSegmentedColormap.from_list('c', ['#FFFFFF', color])
    fig, ax = plt.subplots(figsize=(8.6, 0.36 * len(m) + 1.2))
    ax.imshow(m.values, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set_yticks(range(len(m))); ax.set_yticklabels(m.index, fontsize=12)
    ax.set_xticks(range(len(PARTIES)))
    ax.set_xticklabels([f'{SHORT[p]}\n{int(n[p]) if pd.notna(n[p]) else 0}' for p in PARTIES], fontsize=12, color=color)
    ax.xaxis.tick_top()
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if v >= 0.2:
                ax.text(j, i, f'{v * 100:.0f}', ha='center', va='center', fontsize=10, color='white' if v > 0.55 else color)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(f'{OUT}/{name}.png', dpi=200, facecolor='white')
    plt.close(fig)


heat(real, nr, INK, 'idea_party_real')
heat(ag, na, PEN, 'idea_party_agents')

# alignment matrix chart
fig, ax = plt.subplots(figsize=(6.4, 5.2))
cmap = LinearSegmentedColormap.from_list('c', ['#FFFFFF', PEN])
ax.imshow(al.values, cmap=cmap, vmin=0, vmax=1)
ax.set_xticks(range(6)); ax.set_xticklabels([SHORT[p] for p in PARTIES], color=INK, fontsize=12, rotation=0)
ax.set_yticks(range(6)); ax.set_yticklabels([SHORT[p] for p in PARTIES], color=PEN, fontsize=12)
ax.xaxis.tick_top()
for i in range(6):
    for j in range(6):
        v = al.values[i, j]
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=11,
                color='white' if v > 0.6 else PEN, fontweight='bold' if i == j else 'normal')
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(f'{OUT}/idea_party_alignment.png', dpi=200, facecolor='white')
plt.close(fig)

diag = np.diag(al.values)
best = [PARTIES[int(np.nanargmax(al.values[i]))] for i in range(6)]
print('alignment diagonal', dict(zip(PARTIES, np.round(diag, 3))))
print('closest real party for each agent party', dict(zip(PARTIES, best)))
print('speeches real', nr.to_dict(), 'agents', na.to_dict())
