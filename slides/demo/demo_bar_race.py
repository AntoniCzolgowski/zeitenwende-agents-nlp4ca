"""Demo: animated bar chart (grow + reshuffle) from Proposal 2's real data.
Share of "w Ukrainie" by party club in the Sejm, per half-year.
Source: PhD/nlp4ca/proposal2/repo/outputs/human_halfyear_party.csv (mean = share of w).
Only clubs with at least 15 uses in every shown half-year.
Usage: python3 demo_bar_race.py <out_dir>
"""
import sys, os, subprocess, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib import font_manager
import matplotlib.patheffects as pe

out_dir = sys.argv[1]
frames_dir = os.path.join(out_dir, "frames")
os.makedirs(frames_dir, exist_ok=True)

fam = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams["font.family"] = fam

clubs = ["Lewica", "KO", "PSL", "PiS", "Konfederacja"]
color = {"Lewica": "#257de0", "KO": "#f47230", "PSL": "#00b894", "PiS": "#f2a600", "Konfederacja": "#ee7fac"}
periods = ["2021 H2", "2022 H1", "2022 H2", "2023 H1", "2023 H2", "2024 H1", "2024 H2"]
notes = ["before the invasion", "Russia invades on 24 Feb 2022", "", "", "", "", ""]
share = {  # share of "w Ukrainie"
    "Lewica":       [0.0, 0.6477, 0.5806, 0.4857, 0.6875, 0.8077, 0.8235],
    "KO":           [0.0, 0.3673, 0.5547, 0.5143, 0.4308, 0.6500, 0.5385],
    "PSL":          [0.0, 0.2500, 0.1667, 0.1818, 0.2632, 0.1467, 0.3125],
    "PiS":          [0.0, 0.1613, 0.2264, 0.1351, 0.0793, 0.1081, 0.1310],
    "Konfederacja": [0.0, 0.0645, 0.1463, 0.2105, 0.0000, 0.0270, 0.0417],
}
V = np.array([share[c] for c in clubs])          # clubs x periods

def ranks(vals, prev=None):
    # rank 0 = top. Ties keep the previous order (or the listed order at the start).
    key = prev if prev is not None else np.arange(len(vals))
    order = sorted(range(len(vals)), key=lambda i: (-vals[i], key[i]))
    r = np.empty(len(vals)); r[order] = np.arange(len(vals)); return r

R = np.zeros_like(V)
prev = None
for j in range(V.shape[1]):
    R[:, j] = ranks(V[:, j], prev); prev = R[:, j]

FPS, T_MOVE, T_HOLD, T_END = 20, 1.1, 0.9, 2.6
ease = lambda t: t * t * (3 - 2 * t)             # smoothstep

timeline = []                                    # (values, ypos, period index for the label)
for j in range(V.shape[1]):
    if j > 0:
        n = int(T_MOVE * FPS)
        for k in range(1, n + 1):
            e = ease(k / n); er = ease(min(1.0, (k / n) / 0.7))
            timeline.append((V[:, j-1] + (V[:, j] - V[:, j-1]) * e, R[:, j-1] + (R[:, j] - R[:, j-1]) * er, j))
    hold = T_END if j == V.shape[1] - 1 else (0.7 if j == 0 else T_HOLD)
    timeline += [(V[:, j], R[:, j], j)] * int(hold * FPS)

INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
W, H, DPI = 12.8, 7.2, 100
BAR_H = 0.46

def bar_patch(y, w, h, c, xr, z=3):
    # square at the baseline, rounded at the data end; radius in data units, corrected for aspect
    r_y = min(h / 2, 0.11)
    r_x = min(w, r_y * xr)
    x0, x1, y0, y1 = 0, w, y - h / 2, y + h / 2
    if w <= 1e-6:
        return None
    verts = [(x0, y0), (x1 - r_x, y0), (x1, y0), (x1, y0 + r_y), (x1, y1 - r_y), (x1, y1), (x1 - r_x, y1), (x0, y1), (x0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    return PathPatch(Path(verts, codes), facecolor=c, edgecolor="white", linewidth=2.5, zorder=z)

def draw(i, vals, ypos, j):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.17, 0.17, 0.74, 0.60])
    ax.set_xlim(0, 1.0); ax.set_ylim(len(clubs) - 0.45, -0.55)
    for s in ["top", "right", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(BASE); ax.spines["left"].set_linewidth(1.2)
    ax.set_xticks([0, .25, .5, .75, 1.0]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color=INK2, fontsize=14)
    ax.tick_params(axis="x", length=0, pad=8); ax.set_yticks([])
    ax.grid(axis="x", color=GRID, linewidth=1, zorder=0); ax.set_axisbelow(True)
    # data units per axis-pixel ratio, so the rounded end looks round
    bb = ax.get_position(); xr = (1.0 / (bb.width * W)) / ((len(clubs)) / (bb.height * H))
    halo = [pe.withStroke(linewidth=5, foreground="white")]
    for k, (c, v, y) in enumerate(zip(clubs, vals, ypos)):
        z = 3 + 3 * (len(clubs) - y)          # the bar that is higher up passes in front
        p = bar_patch(y, v, BAR_H, color[c], xr, z)
        if p is not None:
            ax.add_patch(p)
        ax.text(-0.015, y, c, ha="right", va="center", fontsize=19, color=INK, fontweight="medium", zorder=z + 1, path_effects=halo)
        ax.text(v + 0.012, y, f"{round(v * 100):d}%", ha="left", va="center", fontsize=18, color=INK, zorder=z + 1, path_effects=halo)
    fig.text(0.045, 0.90, "After the invasion, one preposition became a party marker", fontsize=25, color=INK, fontweight="bold", ha="left")
    fig.text(0.045, 0.835, "Share of “w Ukrainie” (over “na Ukrainie”) in the Polish Sejm, by party club", fontsize=16, color=INK2, ha="left")
    fig.text(0.955, 0.235, periods[j], fontsize=44, color="#b5b5b5", fontweight="bold", ha="right", va="bottom")
    if notes[j]:
        fig.text(0.955, 0.195, notes[j], fontsize=15, color=INK2, ha="right", va="bottom")
    fig.text(0.045, 0.045, "Polish Parliamentary Corpus, plenary sittings and committees. Clubs with at least 15 uses in every half-year shown.",
             fontsize=11.5, color=INK2, ha="left")
    fig.savefig(os.path.join(frames_dir, f"f{i:04d}.png"), dpi=DPI, facecolor="white")
    plt.close(fig)

for i, (vals, ypos, j) in enumerate(timeline):
    draw(i, vals, ypos, j)
print("frames", len(timeline), "seconds", round(len(timeline) / FPS, 1), "font", fam)

mp4 = os.path.join(out_dir, "demo_bar_race.mp4")
gif = os.path.join(out_dir, "demo_bar_race.gif")
pal = os.path.join(out_dir, "palette.png")
pat = os.path.join(frames_dir, "f%04d.png")
run = lambda a: subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", pat, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", mp4])
run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", pat, "-vf", "palettegen=max_colors=64:stats_mode=diff", pal])
run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", pat, "-i", pal, "-lavfi", "paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", gif])
shutil.copy(os.path.join(frames_dir, f"f{len(timeline)-1:04d}.png"), os.path.join(out_dir, "demo_last_frame.png"))
mid = next(i for i, t in enumerate(timeline) if t[2] == 3) + int(T_MOVE * FPS * 0.5)
shutil.copy(os.path.join(frames_dir, f"f{mid:04d}.png"), os.path.join(out_dir, "demo_mid_frame.png"))
for f in (mp4, gif):
    print(os.path.basename(f), round(os.path.getsize(f) / 1e6, 2), "MB")
