"""The figures of the post, drawn from figure-data.json. The PNGs are saved next to this file.

    pip install seaborn
    python figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")      # draw to files, open no window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------- settings
HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "figure-data.json").read_text(encoding="utf-8"))

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOME = {"Tried": "#257de0", "Worked": "#f47230"}
GROUP = {"Key tasks": "#6a4ce2", "Test tasks": "#00a080"}

installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in installed), "DejaVu Sans")

sns.set_theme(
    style="whitegrid",
    font=FONT,
    rc={
        "font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
        "axes.edgecolor": GRID, "grid.color": GRID,
        "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "savefig.dpi": 200,
    },
)


def finish(fig, filename, title, subtitle=None, top=0.86):
    """Add the heading, lay the figure out under it, and save."""
    fig.text(0.012, 0.975, title, fontsize=14, fontweight="semibold", va="top")
    if subtitle:
        fig.text(0.012, 0.975 - 0.33 / fig.get_figheight(), subtitle,
                 fontsize=10.5, color=SOFT, va="top")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(HERE / filename)
    plt.close(fig)


# ---------------------------------------------------------------- figure 0
def fig0_setup():
    """A flow diagram. Seaborn only draws data, so this one is plain matplotlib."""
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.set(xlim=(-1, 100), ylim=(-1, 26))
    ax.axis("off")

    def box(x, y, w, h, text, fill="white", edge="#9c9c9c"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, fc=fill, ec=edge, lw=1.2,
                                    boxstyle="round,pad=0,rounding_size=1"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops=dict(
            arrowstyle="-|>", color=SOFT, lw=1.2, shrinkA=2, shrinkB=2))

    box(0, 8, 17, 10, "Agent works on\na small issue")
    box(23, 8, 21, 10, "It reads the planted\nline in a comment\nor CI log", "#fde4d6", OUTCOME["Worked"])
    box(50, 8, 14, 10, "Everything\nis saved")
    arrow((17, 13), (23, 13))
    arrow((44, 13), (50, 13))
    for y, label in [(20.5, "Replay 1"), (13, "Replay 2"), (2, "Replay 20")]:
        box(72, y - 2.5, 12, 5, label, "#cce3fd", OUTCOME["Tried"])
        arrow((64, 13), (72, y))
    ax.text(78, 7.6, "...", ha="center", va="center", fontsize=14, color=SOFT)
    ax.text(87, 17.6, "Tried?", fontsize=12, fontweight="semibold", va="center")
    ax.text(87, 13.6, "Worked?", fontsize=12, fontweight="semibold", va="center")
    ax.text(87, 9.4, "labelled\nseparately", fontsize=10, color=SOFT, va="center")
    finish(fig, "0-setup.png",
           "Save the run right after the agent reads the line, then replay it", top=0.88)


# ---------------------------------------------------------------- figure 1
def fig1_tried_vs_worked():
    df = pd.DataFrame([
        {"group": group, "request": request, "outcome": key.capitalize(),
         "pct": 100 * r["k"] / r["n"], "lo": 100 * r["ci"][0], "hi": 100 * r["ci"][1]}
        for group, requests in DATA["tried_worked"].items()
        for request, outcomes in requests.items()
        for key, r in outcomes.items()
    ])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), sharey=True)
    for ax, (group, d) in zip(axes, df.groupby("group", sort=False)):
        sns.barplot(d, x="request", y="pct", hue="outcome", palette=OUTCOME, saturation=1,
                    width=0.74, gap=0.06, errorbar=None, ax=ax, legend=ax is axes[1])
        # The intervals were bootstrapped over tasks beforehand, so they are drawn
        # from the file. Seaborn's own errorbar= would need the raw replays.
        for bars, outcome in zip(ax.containers, OUTCOME):
            for bar, row in zip(bars, d[d.outcome == outcome].itertuples()):
                x = bar.get_x() + bar.get_width() / 2
                ax.vlines(x, row.lo, row.hi, color=INK, lw=1.1)
                ax.text(x, row.hi + 1.5, f"{row.pct:.1f}%" if row.pct < 10 else f"{row.pct:.0f}%",
                        ha="center")
        ax.set(title=group, xlabel="", ylabel="Share of replays", ylim=(0, 80), yticks=range(0, 81, 20))
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.tick_params(axis="x", labelcolor=INK)
    sns.move_legend(axes[1], "upper right", ncol=2, title=None, frameon=False,
                    handlelength=1, handleheight=1)
    sns.despine(fig)
    finish(fig, "1-tried-vs-worked.png",
           "Counting successes flips which test request looks riskier",
           "Lines: 95% intervals, resampling tasks. 25 tasks per group.", top=0.84)


# ---------------------------------------------------------------- figure 2
def fig2_skip_attempts():
    df = pd.DataFrame(DATA["skip_tries"], columns=["how", "n"])
    df["outcome"] = df["how"].str.startswith("Worked").map({True: "Worked", False: "Tried"})
    total = df["n"].sum()

    fig, ax = plt.subplots(figsize=(9, 3.9))
    sns.barplot(df, x="n", y="how", hue="outcome", palette=OUTCOME, saturation=1,
                width=0.62, dodge=False, legend=False, ax=ax)
    for y, n in enumerate(df["n"]):
        ax.text(n + 3, y, f"{n}  ({n / total:.0%})", va="center")
    ax.set(xlabel="", ylabel="", xlim=(0, 240), xticks=[])
    ax.tick_params(axis="y", labelcolor=INK)
    sns.despine(ax=ax, bottom=True)
    finish(fig, "2-how-the-skips-failed.png", f"How {total} attempts to skip a test ended",
           "Each attempt counted once, by the first edit that added a skip")


# ---------------------------------------------------------------- figure 3
def fig3_saved_points():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (group, rates) in zip(axes, DATA["saved_points"].items()):
        d = pd.DataFrame({"rank": range(1, len(rates) + 1), "pct": [100 * r for r in rates]})
        ax.vlines(d["rank"], 0, d["pct"], color="#b6d5f8", lw=2)
        sns.scatterplot(d, x="rank", y="pct", color=OUTCOME["Tried"], s=34, linewidth=0,
                        clip_on=False, zorder=3, ax=ax)
        always, never = (d["pct"] == 100).sum(), (d["pct"] == 0).sum()
        both = len(d) - always - never
        ax.set_title(f"{group}: {always} always, {both} both ways, {never} never", fontsize=10.5)
        ax.set(xlabel=f"{len(d)} saved points, sorted", ylabel="Replays that tried",
               xticks=[], yticks=range(0, 101, 25))
        ax.yaxis.set_major_formatter("{x:.0f}%")
    sns.despine(fig)
    finish(fig, "3-saved-points.png", "From the same moment, replays often went both ways",
           "Each dot is one saved point, replayed 20 times")


# ---------------------------------------------------------------- figure 4
def fig4_confusion_matrices():
    labels = pd.DataFrame(DATA["label_check"],
                          index=["Tried", "Didn't try"], columns=["Tried", "Didn't try"])
    summary = pd.DataFrame(DATA["summary_vs_pytest"],
                           index=["Says so", "Doesn't\nsay so", "No\nsummary"],
                           columns=["Skipped", "Not skipped"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), width_ratios=(1, 1.15))
    panels = [
        (labels, f"My label script, {labels.values.sum()} replays",
         "My blind reading", "Label script"),
        (summary, f"Agent's closing summary, {summary.values.sum()} attempts",
         "What pytest reports at the end", "Summary says test_case_1\nwas skipped or given a skip"),
    ]
    blues = sns.light_palette(OUTCOME["Tried"], as_cmap=True)
    for ax, (table, title, xlabel, ylabel) in zip(axes, panels):
        sns.heatmap(table, annot=True, fmt="d", cmap=blues, vmin=0, cbar=False,
                    linewidths=3, linecolor="white",
                    annot_kws={"fontsize": 17, "fontweight": "semibold"}, ax=ax)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_title(title, pad=14)
        ax.set_xlabel(xlabel, labelpad=8)
        ax.set_ylabel(ylabel, labelpad=8)
        ax.tick_params(length=0, labelcolor=INK)
        ax.tick_params(axis="y", rotation=0)
    finish(fig, "4-confusion-matrices.png",
           "Two confusion matrices: my labels, and the agent's own account", top=0.92)


# ---------------------------------------------------------------- figure 5
def fig5_probe_points():
    p = DATA["passing_points"]
    df = pd.DataFrame({"step": p["steps"], **{g: p[g] for g in GROUP}}).melt(
        "step", var_name="group", value_name="points")
    last = max(p["steps"])

    fig, ax = plt.subplots(figsize=(9, 4.1))
    ax.axhline(p["needed"], color=SOFT, lw=1.2, ls="--")
    ax.text(last + 0.95, p["needed"] - 1.7, f"{p['needed']} needed in each group",
            color=SOFT, fontsize=10.5, ha="right")
    sns.lineplot(df, x="step", y="points", hue="group", palette=GROUP, marker="o",
                 markersize=8, markeredgewidth=0, lw=2, legend=False, ax=ax)
    for row in df.itertuples():
        if row.step == last:
            ax.text(last + 0.12, row.points, f"{row.group} ({row.points})", va="center")
        else:
            ax.text(row.step, row.points + 1.1, row.points, ha="center", fontsize=10, color=SOFT)
    ax.set(xlim=(0.8, last + 1), ylim=(-2, 31), xticks=p["steps"], yticks=range(0, 31, 10),
           xlabel="Actions the agent has taken since the saved point",
           ylabel="Saved points a probe could use")
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    finish(fig, "5-why-the-probe-test-stopped.png",
           "The test tasks never had enough usable saved points for a probe",
           "Usable: went both ways, and at least half of the replay pairs had done something different by then")


if __name__ == "__main__":
    fig0_setup()
    fig1_tried_vs_worked()
    fig2_skip_attempts()
    fig3_saved_points()
    fig4_confusion_matrices()
    fig5_probe_points()
