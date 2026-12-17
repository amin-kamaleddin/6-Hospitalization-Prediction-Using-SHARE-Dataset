"""Create the three figures from the aggregate tables written by analysis.py.

Run python figures.py --src RESULTS --dest FIGURES. Arial Regular and Bold must
be installed or available as TrueType files in an optional --font-dir. The SVG
files retain editable text and vector marks. TIFF files use RGB at 300 dpi.
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

NAVY = "#134970"
ORANGE = "#B24719"
TEAL = "#007A68"
GRAY = "#4B5968"
INK = "#132937"
RULE = "#B7C5CE"
GRID = "#D3DFE6"
WIDTH = 468  # 6.5 inches, in points
DPI = 300
LABELS = {
    1: ("Predictor contributions in the internal and later tests",
        "Paired gains in discrimination and reductions in Brier score on restoring predictors to the core model."),
    2: ("Performance of the expanded model by country in the later test",
        "Country estimates of discrimination and mean predicted risk minus observed frequency."),
    3: ("Calibration and decision curves in the internal and later tests",
        "Observed versus predicted risk by decile and net benefit by risk threshold in both test samples.")
}

def configure(font_dir):
    if font_dir:
        for path in Path(font_dir).iterdir():
            if path.suffix.lower() in (".ttf", ".otf"):
                font_manager.fontManager.addfont(str(path))
    for weight in ("normal", "bold"):
        fp = font_manager.FontProperties(family="Arial", weight=weight)
        font_manager.findfont(fp, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.6, "axes.titlesize": 9.5,
        "axes.labelsize": 9, "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .65, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRAY,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "savefig.dpi": DPI,
        "figure.dpi": 110, "lines.solid_capstyle": "round",
        "svg.fonttype": "none", "svg.hashsalt": "share-hospitalization-risk",
        "path.simplify": False,
    })

def paper(height):
    fig = plt.figure(figsize=(WIDTH / 72, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height * 72, 0)
    return fig, ax

def label(ax, x, y, text, align="left", size=8.6, bold=False, color=INK):
    return ax.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
                   weight="bold" if bold else "normal")

def line(ax, x, y, x2, y2, color=RULE, width=.6, **kw):
    return ax.plot([x, x2], [y, y2], color=color, lw=width, **kw)[0]

def save(fig, number, dest):
    """Use one figure canvas for both the vector source and the print file."""
    path = dest / f"Figure_{number}.svg"
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": "Matplotlib"})
    title, description = LABELS[number]
    src = path.read_text(encoding="utf-8")
    # Keep the SVG title and description available to assistive technologies.
    src = src.replace("<svg ", '<svg xml:space="preserve" role="img" aria-labelledby="title description" ', 1)
    src = src.replace("<metadata>", f'<title id="title">{title}</title>\n'
                      f' <desc id="description">{description}</desc>\n <metadata>', 1)
    path.write_text(src, encoding="utf-8")
    root = ET.parse(path).getroot()
    assert root.findall(".//{*}text") and not root.findall(".//{*}image")
    fig.set_dpi(DPI)
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    assert arr.shape[1] == 1950 and arr.shape[0] <= 2400
    Image.fromarray(arr).save(dest / f"Figure_{number}.tif",
                              compression="tiff_lzw", dpi=(DPI, DPI))
    plt.close(fig)

def interval(ax, center, y, lo, hi, color, marker, key, size=5.3):
    """Draw the caps separately so that narrow confidence intervals remain visible."""
    assert lo <= center <= hi
    line(ax, lo, y, hi, y, color, 1.02, gid=key + "-interval")
    for x, end in [(lo, "-lower"), (hi, "-upper")]:
        line(ax, x, y - 2.5, x, y + 2.5, color, .8, gid=key + end)
    ax.plot(center, y, marker=marker, color=color, mec="white", mew=.42,
            ms=size, ls="none", gid=key + "-point")

def fmt(value, digits=1):
    if abs(value) < .5 * 10**-digits:
        value = 0
    return f"{value:.{digits}f}".replace("-", "−")

def forest(src, dest):
    table = pd.read_csv(src / "contrasts.csv")
    fig, ax = paper(5.75)
    label(ax, 4, 14, "Predictors restored", bold=True, size=9.2)
    label(ax, 190, 14, "AUROC gain × 1,000", "center", 9.2, True)
    label(ax, 373, 14, "Brier score reduction × 1,000", "center", 9.2, True)
    for x, text, color, marker in [(9, "Internal test", NAVY, "o"), (87, "Later test", ORANGE, "s")]:
        interval(ax, x + 4, 36, x - 2, x + 10, color, marker, "key-" + text.split()[0])
        label(ax, x + 16, 36, text)
    label(ax, 464, 36, "Estimates with paired 95% confidence intervals", "right", 8.5, color=GRAY)
    line(ax, 4, 49, 464, 49, INK, .8)
    terms = [
        ("Mood", "Depressive symptoms"), ("Recall", "Delayed word recall"),
        ("Loneliness", "Loneliness"), ("Alone", "Living alone"),
        ("Social", "Both social measures"), ("Function", "Functional limitations"),
        ("Psychosocial", "First 4 measures"), ("Joint", "All 7 measures")
    ]
    scales = [(110, 200, -5, 10, [-5, 0, 5, 10]), (284, 374, -.5, 1.1, [-.5, 0, .5, 1])]
    for x1, x2, lo, hi, ticks in scales:
        for tick in ticks:
            x = x1 + (x2 - x1) * (tick - lo) / (hi - lo)
            line(ax, x, 50, x, 370, "#73828C" if tick == 0 else GRID, .8 if tick == 0 else .5)
            label(ax, x, 382, fmt(tick, 1 if tick % 1 else 0), "center", 8.4)
    for i, (key, name) in enumerate(terms):
        y = 69 + 40 * i
        if i:
            line(ax, 4, y - 20, 464, y - 20, GRAY if i == 4 else RULE, .8 if i == 4 else .5)
        label(ax, 4, y, name, size=8.8)
        for sample, offset, color, marker in [("Internal", -7.3, NAVY, "o"), ("Later", 7.3, ORANGE, "s")]:
            rows = table[(table["sample"] == sample) & (table["first"] == "Core") & (table["second"] == key)]
            assert len(rows) == 1
            row = rows.iloc[0]
            for j, (x1, x2, lo, hi, _) in enumerate(scales):
                if j == 0:
                    triple = 1000 * np.array([row.auc, row.auc_lo, row.auc_hi])
                else:
                    # Score reduction is reduced minus core, reversing both limits.
                    triple = -1000 * np.array([row.brier, row.brier_hi, row.brier_lo])
                estimate, lower, upper = triple
                assert lo <= lower <= upper <= hi
                px, pl, pu = x1 + (triple - lo) * (x2 - x1) / (hi - lo)
                group = f"{key}-{sample}-" + ("auc" if j == 0 else "brier")
                interval(ax, px, y + offset, pl, pu, color, marker, group)
                text = f"{fmt(estimate, j+1)} ({fmt(lower, j+1)}, {fmt(upper, j+1)})"
                label(ax, x2 + 8, y + offset, text, size=8.5, color=color).set_gid(group + "-label")
    line(ax, 4, 370, 464, 370, INK, .7)
    label(ax, 234, 402, "Positive values favor the 15-predictor core model over the reduced model.", "center", 8.6)
    save(fig, 1, dest)

def countries(src, dest):
    table = pd.read_csv(src / "performance.csv")
    pooled = table["sample"].isin(["Later", "Internal", "Shared", "Additional"])
    table = table[(table.model == "Expanded") & ~pooled].sort_values("sample")
    additional = table["sample"].isin(["Greece", "Poland", "Croatia", "Portugal"])
    if table.empty or table["sample"].duplicated().any() or not table.n.ge(20).all():
        raise ValueError("Check the country rows in performance.csv")
    if additional.sum() > 4 or (~additional).sum() > 13:
        raise ValueError("More countries than the plotting area can hold")
    fig, ax = paper(6.9)
    label(ax, 4, 13, "Country", size=8.6, bold=True)
    for x, heading in [(84, "N"), (119, "Observed"), (164, "Predicted"), (233, "AUROC"),
                       (323, "AUROC (95% CI)"), (416, "Risk gap (95% CI)")]:
        label(ax, x, 13, heading, "center", 8.5, True)
    for x, text in [(119, "%"), (164, "%"), (233, "95% CI"), (416, "Percentage points")]:
        label(ax, x, 26, text, "center", 8.25, color=GRAY)
    line(ax, 4, 38, 464, 38, INK, .8)

    def auc_position(value):
        return 191 + (value - .45) / .40 * 84

    def gap_position(value):
        return 370 + (value + 17) / 30 * 92

    for top, bottom in [(68, 339), (370, 452)]:
        for pos in [.5, .6, .7, .8]:
            line(ax, auc_position(pos), top, auc_position(pos), bottom, GRID, .6)
        for pos in [-10, 0, 10]:
            line(ax, gap_position(pos), top, gap_position(pos), bottom,
                 GRAY if pos == 0 else GRID, .8 if pos == 0 else .6)
    for rows, y0, heading, color, marker in [
        (table[~additional], 78, "Countries represented in development", NAVY, "o"),
        (table[additional], 378, "Countries absent from development", ORANGE, "s")
    ]:
        label(ax, 4, y0 - 24, heading, size=9.2, bold=True, color=color)
        for i, (_, row) in enumerate(rows.iterrows()):
            y = y0 + 21 * i
            key = row["sample"].replace(" ", "-")
            label(ax, 4, y, row["sample"], size=8.65)
            for x, text in [(94, f"{row.n:,}"), (127, fmt(row.event_rate * 100)),
                            (172, fmt(row.mean_predicted_risk * 100))]:
                label(ax, x, y, text, "right", 8.55)
            assert .45 <= row.auc_lo <= row.auc_hi <= .85
            assert -.17 <= row.gap_lo <= row.gap_hi <= .13
            interval(ax, auc_position(row.auc), y, auc_position(row.auc_lo),
                     auc_position(row.auc_hi), color, marker, key + "-auc")
            label(ax, 323, y, f"{row.auc:.3f} ({row.auc_lo:.3f}, {row.auc_hi:.3f})", "center", 8.45)
            interval(ax, gap_position(row.gap * 100), y, gap_position(row.gap_lo * 100),
                     gap_position(row.gap_hi * 100), color, marker, key + "-gap", size=4.1)
    for y in [342, 453]:
        line(ax, 4, y, 464, y, RULE, .65)
    for value in [.5, .6, .7, .8]:
        label(ax, auc_position(value), 464, fmt(value), "center", 8.35)
    for value in [-10, 0, 10]:
        label(ax, gap_position(value), 464, fmt(value, 0), "center", 8.35)
    label(ax, 234, 484, "Risk gap = mean predicted risk minus observed frequency. Positive values indicate overprediction.",
          "center", 8.55)
    save(fig, 2, dest)

def decisions(src, dest):
    deciles = pd.read_csv(src / "deciles.csv")
    decisions = pd.read_csv(src / "decision.csv", keep_default_na=False)
    fig = plt.figure(figsize=(6.5, 6.8))
    models = [("Expanded", NAVY, "o", "-", 1.55), ("Core", ORANGE, "s", (0, (4, 2)), 1.35),
              ("Basic", TEAL, "^", (0, (1.4, 1.7)), 1.35)]
    references = [("All", GRAY, "", (0, (6, 2, 1.2, 2)), 1.15), ("None", "#151D24", "", "-", .9)]
    for i, (sample, heading) in enumerate([("Internal", "Internal test"), ("Later", "Later test")]):
        for j in (0, 1):
            panel = "ABCD"[j*2 + i]
            ax = fig.add_axes([.095 + .497 * i, .605 - .451 * j, .38, .3])
            ax.set_gid("Panel-" + panel)
            ax.set_title(f"{panel}   {heading}", loc="left", fontweight="bold", pad=8, fontsize=10)
            ax.grid(axis="y", color=GRID, lw=.55, zorder=0)
            ax.tick_params(length=3, pad=3)
            if j == 0:
                ax.set_xlim(0, 41)
                ax.set_ylim(0, 41)
                ax.set_xticks([0, 10, 20, 30, 40])
                ax.set_yticks([0, 10, 20, 30, 40])
                ax.set_xlabel("Mean predicted risk (%)")
                ax.set_ylabel("Observed frequency (%)")
                ax.plot([0, 40], [0, 40], ls="--", color=GRAY, lw=.9, gid=panel + "-ideal")
                for name, color, marker, style, _ in models:
                    data = deciles[(deciles["sample"] == sample) & (deciles.model == name)].sort_values("decile")
                    assert len(data) == 10
                    ax.plot(100 * data["mean"], 100 * data.observed, marker=marker, ls=style,
                            lw=1.1, color=color, mec="white", mew=.4, ms=4.6, gid=panel + "-" + name)
            else:
                ax.set_xlim(5, 30)
                ax.set_xticks(range(5, 31, 5))
                ax.set_ylim(-2, 13)
                ax.set_yticks(range(-2, 13, 2))
                ax.set_xlabel("Risk threshold (%)")
                ax.set_ylabel("Net benefit per 100 respondents")
                for name, color, marker, style, width in references + models:
                    data = decisions[(decisions["sample"] == sample) & (decisions.model == name)].sort_values("threshold")
                    assert list(data.threshold) == list(range(5, 31))
                    start = ["Expanded", "Core", "Basic", "All", "None"].index(name)
                    ax.plot(data.threshold, data.net100, ls=style, lw=width, color=color, marker=marker,
                            ms=4 if marker else 0, markevery=(start, 5), mec="white", mew=.4,
                            clip_on=(name == "All"), gid=panel + "-" + name)
    handles = [Line2D([0], [0], color=c, marker=m, ms=4, ls=ls, lw=w)
               for _, c, m, ls, w in models + references]
    fig.legend(handles[:3], ["Expanded (34)", "Core (15)", "Basic (3)"], ncols=3, loc="upper center",
               bbox_to_anchor=(.5, .998), frameon=False, fontsize=9)
    fig.legend(handles[3:], ["Assess all", "Assess none"], ncols=2, loc="lower center",
               bbox_to_anchor=(.5, .008), frameon=False, fontsize=9)
    save(fig, 3, dest)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path, help="Optional local directory with Arial font files")
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    configure(args.font_dir)
    for draw in (forest, countries, decisions):
        draw(args.src, args.dest)
