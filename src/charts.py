"""Candidate charts for the talk, in the look of the slide rules: Courier Prime, ink #1A1A1A for the real
record, pen blue #1F3FBF for agents, gray #767676 for context, labels on the marks, no titles or legends
inside the image. Each chart also writes its texts to charts/<name>.txt so they can be checked.

Usage: python charts.py REPO_DIR FONT_DIR
"""
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO, FONTS = sys.argv[1], sys.argv[2]
OUT = f'{REPO}/results/analysis/charts'
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(FONTS):
    if f.endswith('.ttf'):
        font_manager.fontManager.addfont(os.path.join(FONTS, f))
plt.rcParams.update({'font.family': 'Courier Prime', 'font.size': 17, 'axes.edgecolor': '#767676',
                     'axes.linewidth': 0.8, 'xtick.color': '#767676', 'ytick.color': '#1A1A1A',
                     'svg.fonttype': 'none'})
INK, PEN, GRAY = '#1A1A1A', '#1F3FBF', '#767676'
S = json.load(open(f'{REPO}/results/analysis/summary.json'))
W, H = 8.6, 3.9  # inches, the size of the evidence area on a 10 x 5.625 in slide


def bars(name, items, fmt, xmax=None):
    """items: list of (label, value, kind) with kind 'real', 'agent' or 'context'."""
    fig, ax = plt.subplots(figsize=(W, H))
    labels = [i[0] for i in items][::-1]
    vals = [i[1] for i in items][::-1]
    cols = [{'real': INK, 'agent': PEN, 'context': GRAY}[i[2]] for i in items][::-1]
    y = range(len(items))
    ax.barh(y, vals, color=cols, height=0.55)
    xm = xmax or max(vals) * 1.25
    for yi, v, c in zip(y, vals, cols):
        ax.text(v + xm * 0.015, yi, fmt(v), va='center', color=c)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels)
    for t, c in zip(ax.get_yticklabels(), cols):
        t.set_color(c)
    ax.set_xlim(0, xm); ax.set_xticks([])
    for s in ('top', 'right', 'bottom'):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    fig.savefig(f'{OUT}/{name}.png', dpi=200, transparent=False, facecolor='white')
    fig.savefig(f'{OUT}/{name}.svg', facecolor='white')
    plt.close(fig)
    open(f'{OUT}/{name}.txt', 'w').write('\n'.join(f'{l}\t{fmt(v)}' for l, v, _ in items))


pct = lambda v: f'{v * 100:.0f}%'

# 1. the 100-billion fund after the opening: real MPs against agent MPs
sec = S.get('secret_mentions', {})
if 'REAL' in sec and 'A' in sec:
    items = [('real MPs', sec['REAL']['fund_100bn_others'], 'real'),
             ('agents, heard Scholz', sec['A']['fund_100bn_others'], 'agent'),
             ('agents, did not', sec.get('P', {}).get('fund_100bn_others') or 0.0, 'agent')]
    bars('fund_mentions', items, pct, xmax=1.2)

# 2. agent Scholz alone: does the fund leak without the secret?
if 'B0' in sec and 'B1' in sec:
    bars('leakage_openings', [('no secret', sec['B0']['fund_100bn_opening'], 'agent'),
                              ('with secret', sec['B1']['fund_100bn_opening'], 'agent')], pct, xmax=1.2)

# 3. emotion against reason by condition
er = S.get('er_by_cond')
if er:
    order = [('REAL', 'real MPs', 'real'), ('A', 'agents, debate', 'agent'), ('P', 'agents, prepared', 'agent'),
             ('G1', 'party label only', 'context'), ('G2', '+ bio and wiki', 'context'), ('G3', '+ party record', 'context')]
    bars('emotion_reason', [(l, er[c]['mean'], k) for c, l, k in order if c in er], lambda v: f'{v:.2f}')

# 4. deliberative quality (AQuA, 0 to 5)
aq = S.get('aqua_by_cond')
if aq:
    order = [('REAL', 'real MPs', 'real'), ('A', 'agents, debate', 'agent'), ('P', 'agents, prepared', 'agent')]
    bars('aqua', [(l, aq[c]['aqua'], k) for c, l, k in order if c in aq], lambda v: f'{v:.2f}', xmax=5)

# 5. party distance kept
pdd = S.get('party_distance')
if pdd and 'REAL' in pdd:
    order = [('REAL', 'real MPs', 'real'), ('A', 'agents, debate', 'agent'), ('P', 'agents, prepared', 'agent')]
    bars('party_distance', [(l, pdd[c]['between'], k) for c, l, k in order if c in pdd], lambda v: f'{v:.3f}')

# 6. concrete ideas per 1,000 words
idc = S.get('ideas_by_cond')
if idc:
    order = [('REAL', 'real MPs', 'real'), ('A', 'agents, debate', 'agent'), ('P', 'agents, prepared', 'agent')]
    bars('ideas', [(l, idc[c]['ideas_per_1k'], k) for c, l, k in order if c in idc], lambda v: f'{v:.1f}')

print('charts:', sorted(f for f in os.listdir(OUT) if f.endswith('.png')))
