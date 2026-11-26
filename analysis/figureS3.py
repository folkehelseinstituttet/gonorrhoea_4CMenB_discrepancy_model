"""Figure S3: how long blunting must last. Estimated VE in the trial (a, b) and the observational
case-control study (c, d) against the blunting window, for leaky protection with V0 0.5 (a, c) and
0.6 (b, d).

    python analysis/figureS3.py

Lines: the differential-intensity worlds with full (b = 0) and half (b = 0.5) blunting, and the
equal-intensity worlds with full blunting (not run at 3 months). The left-most point is no blunting,
shared by every line of a world; "at a dose" is blunting by NG at dose 1 or dose 2 only. Three
plausible observational settings pooled; bars are 95% CIs from bootstrap resamples of runs.
Shading: GoGoVax's 68% and 95% CIs (top) and the pooled case-control 95% CI (bottom), each with its
point estimate dashed. Writes output/figureS3/.
"""

import matplotlib.lines
import numpy as np
import pandas as pd

from common import B_COLOUR, BAND, GOGOVAX_SE, MUTED, OBS_POINT, OBS_RANGE, V0_MARKER, model_rows, plt, save, worlds

SCRIPT = "analysis/figureS3.py"


def main():
    w = worlds()
    windows = [(1.0, None), (None, 0), (None, 91), (None, 182), (None, 365), (None, 548)]
    xlabels = ["None", "At a\ndose", "3", "6", "12", "18"]
    lines_ = [("main", 0.0, "Differential intensity, b = 0", "-", True), ("main", 0.5, "Differential intensity, b = 0.5", "-", True),
              ("equal", 0.0, "Equal intensity, b = 0", (0, (4, 2)), False)]
    rows = []
    for world, b, name, _, _ in lines_:
        dirs, keep = w[world]
        for x, (b_none, win) in enumerate(windows):
            bb = 1.0 if b_none else b
            t = model_rows(dirs, keep, 0.0, (0.5, 0.6), bb, 548 if win is None else win)
            for r in t.to_dict("records"):
                rows.append(r | dict(line=name, world=world, x=x, window_label=xlabels[x].replace("\n", " ")))
    data = pd.DataFrame(rows)  # no row where a world was not run (equal intensity, 3 months)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, sharey="row")
    for j, v0 in enumerate((0.5, 0.6)):
        top, bot = axes[0, j], axes[1, j]
        top.axhspan(-0.26, 0.20, color=BAND, alpha=0.35, lw=0, zorder=0)
        top.axhspan(*(1 - np.exp(np.log(1.005) + np.array([1, -1]) * GOGOVAX_SE)), color=BAND, alpha=0.8, lw=0, zorder=0)
        top.axhline(-0.005, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        bot.axhspan(*OBS_RANGE, color=BAND, alpha=0.35, lw=0, zorder=0)
        bot.axhline(OBS_POINT, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        for world, b, name, ls, filled in lines_:
            # Every window, so that one a world was not run at leaves a gap rather than a line across it
            g = (data[(data["line"] == name) & np.isclose(data["vaccine.V0"], v0)].set_index("x")
                 .reindex(range(len(windows))).reset_index())
            col = B_COLOUR[b]
            for ax, k in ((top, "trial"), (bot, "cc_all")):
                mid = g["trial_mean" if k == "trial" else k]
                ax.plot(g["x"], mid, color=col, ls=ls, lw=1.2, zorder=2)
                ax.errorbar(g["x"], mid, yerr=[mid - g[f"{k}_lower"], g[f"{k}_upper"] - mid], color=col,
                            marker=V0_MARKER[v0], ms=4, mew=0.8, mfc=col if filled else "white", ls="none",
                            elinewidth=0.8, capsize=0, zorder=3)
        top.set_title(rf"$\bf{{{'ab'[j]}}}$  Trial, V0 {v0:g}", fontsize=8, loc="left")
        bot.set_title(rf"$\bf{{{'cd'[j]}}}$  Case-control, V0 {v0:g}", fontsize=8, loc="left")
        bot.set_xticks(range(len(xlabels)), xlabels, fontsize=7)
        bot.set_xlabel("Blunting window (months before dose 1)", fontsize=8)
        for ax in (top, bot):
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("VE", fontsize=8)
    axes[1, 0].set_ylabel("VE", fontsize=8)
    axes[0, 0].set_ylim(-0.1, 0.45)
    axes[1, 0].set_ylim(0.2, 0.5)
    handles = [matplotlib.lines.Line2D([], [], color=B_COLOUR[b], ls=ls, lw=1.2, marker="s", ms=4, mew=0.8,
                                       mfc=B_COLOUR[b] if filled else "white") for _, b, _, ls, filled in lines_]
    fig.legend(handles, [n for _, _, n, _, _ in lines_], loc="lower center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "figureS3", data, list(dict.fromkeys(d for k in ("main", "equal") for d in w[k][0])), SCRIPT)




if __name__ == "__main__":
    main()
