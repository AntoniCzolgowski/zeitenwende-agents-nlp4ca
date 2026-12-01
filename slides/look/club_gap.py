"""Real MPs against the best agent (Bielik 11B), by party club.

Share of "w Ukrainie" among real uses in the Sejm after the invasion, against the
agent's mean P(w) with the full prompt. Numbers: outputs/agent_results.json in
github.com/AntoniCzolgowski/sejm-ukraine-nlp4ca (party_gradient, "human_all" and "agent").

Usage: python club_gap.py OUT.png [FONT_DIR]
The image carries no title and no source line. The slide carries them.
"""
import sys, os, glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out = sys.argv[1]
font_dir = sys.argv[2] if len(sys.argv) > 2 else ""
for f in glob.glob(os.path.join(font_dir, "*.ttf")) if font_dir else []:
    font_manager.fontManager.addfont(f)
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = "Courier Prime" if "Courier Prime" in names else "DejaVu Sans Mono"

INK, PEN, GRAY, RULE = "#1A1A1A", "#1F3FBF", "#767676", "#D9D9D9"

clubs = [  # (label, real share of "w", agent mean P(w))
    ("Lewica",       0.647, 0.358),
    ("KO",           0.495, 0.338),
    ("Polska 2050",  0.472, 0.319),
    ("PSL",          0.212, 0.250),
    ("PiS",          0.152, 0.197),
    ("Kukiz'15",     0.071, 0.237),
    ("Konfederacja", 0.071, 0.138),
]

W, H = 8.6, 3.3           # inches, the size it takes on the slide, so points are slide points
fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")
ax = fig.add_axes([0.226, 0.108, 0.754, 0.797])
n = len(clubs)
ax.set_xlim(0, 0.72)
ax.set_ylim(n - 0.45, -1.15)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_yticks([])
ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_xticklabels(["0%", "20%", "40%", "60%"], fontsize=13, color=GRAY)
ax.tick_params(axis="x", length=0, pad=5)
for x in [0, 0.2, 0.4, 0.6]:
    ax.plot([x, x], [-0.5, n - 0.5], color=RULE, lw=0.8, zorder=1, solid_capstyle="butt")

for i, (name, real, agent) in enumerate(clubs):
    ax.plot([real, agent], [i, i], color="#B5B5B5", lw=1.8, zorder=2, solid_capstyle="round")
    ax.scatter([real], [i], s=135, color=INK, zorder=4, edgecolor="white", linewidth=1.6)
    ax.scatter([agent], [i], s=135, color=PEN, zorder=5, edgecolor="white", linewidth=1.6)
    ax.text(-0.022, i, name, ha="right", va="center", fontsize=17, color=INK)

# the two ends of each range, and which dot is which
top, bot = clubs[0], clubs[-1]
ax.text(top[1] + 0.019, 0, f"{round(top[1]*100)}%", ha="left", va="center", fontsize=17, color=INK)
ax.text(top[2] - 0.019, 0, f"{round(top[2]*100)}%", ha="right", va="center", fontsize=17, color=PEN)
ax.text(bot[1] - 0.019, n - 1, f"{round(bot[1]*100)}%", ha="right", va="center", fontsize=17, color=INK)
ax.text(bot[2] + 0.019, n - 1, f"{round(bot[2]*100)}%", ha="left", va="center", fontsize=17, color=PEN)
ax.text(top[1], -0.78, "real MPs", ha="center", va="center", fontsize=17, color=INK, fontweight="bold")
ax.text(top[2], -0.78, "agent", ha="center", va="center", fontsize=17, color=PEN, fontweight="bold")

fig.savefig(out, dpi=300, facecolor="white")
json.dump({"annotations": ["real MPs", "agent"],
           "category_labels": [c[0] for c in clubs]},
          open(os.path.splitext(out)[0] + ".labels.json", "w"), ensure_ascii=False, indent=1)
print("wrote", out)
