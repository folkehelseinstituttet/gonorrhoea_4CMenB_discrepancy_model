"""Figure 2: estimated VE under each hypothesis, in the trial (first-episode IRR; a) and the
observational case-control study (CT controls; b), simulated together in the same runs.

    python analysis/figure2.py

Block A, heterogeneity in exposure intensity without blunting: the differential-intensity worlds
(leaky and all-or-nothing protection), then, for leaky protection, activity weights and activity
weights with light encounters (two per-act probabilities, labelled by their share of the trial
group's NG), and the equal-intensity worlds. Each label of a leaky row without blunting gives the
trial group's mean P_e. Block B, blunting by prior infection, in the differential-intensity worlds
unless stated: full or half blunting over 12 months or at a dose, for leaky and all-or-nothing
protection, and the equal-intensity worlds. Three plausible observational settings pooled
throughout; bars are 95% CIs from bootstrap resamples of runs. Writes output/figure2/.
"""

import matplotlib.lines
import matplotlib.transforms
import numpy as np
import pandas as pd

from common import (B_COLOUR, BAND, GOGOVAX_SE, INK, MUTED, OBS_META, OBS_POINT, OBS_RANGE, PBAR, TRIALS,
                    V0_MARKER, model_rows, plt, save, worlds)

SCRIPT = "analysis/figure2.py"


def main():
    w = worlds()
    blocks = [
        ("A  Heterogeneity in exposure intensity\n     due to differences in sexual behaviour", [
            ("Differential intensity, leaky", "main", 0.0, (0.5, 0.6), 1.0, 548),
            ("Differential intensity, all-or-nothing", "main", 1.0, (0.4, 0.5), 1.0, 548),
            ("+ activity weights", "activity", 0.0, (0.5, 0.6), 1.0, 548),
            ("+ light encounters, {f} of NG", "light 0.02", 0.0, (0.5, 0.6), 1.0, 548),
            ("+ light encounters, {f} of NG", "light 0.1", 0.0, (0.5, 0.6), 1.0, 548),
            ("Equal intensity, leaky", "equal", 0.0, (0.5, 0.6), 1.0, 548)]),
        ("B  Blunting by prior infection\n     (differential intensity unless stated)", [
            ("Leaky, b = 0, 12 months", "main", 0.0, (0.5, 0.6), 0.0, 365),
            ("Leaky, b = 0.5, 12 months", "main", 0.0, (0.5, 0.6), 0.5, 365),
            ("Leaky, b = 0, at a dose", "main", 0.0, (0.5, 0.6), 0.0, 0),
            ("Leaky, b = 0.5, at a dose", "main", 0.0, (0.5, 0.6), 0.5, 0),
            ("All-or-nothing, b = 0, 12 months", "main", 1.0, (0.4, 0.5), 0.0, 365),
            ("All-or-nothing, b = 0, at a dose", "main", 1.0, (0.4, 0.5), 0.0, 0),
            ("Equal intensity, leaky, b = 0, 12 months", "equal", 0.0, (0.5, 0.6), 0.0, 365),
            ("Equal intensity, leaky, b = 0, at a dose", "equal", 0.0, (0.5, 0.6), 0.0, 0)]),
    ]
    rows, data_rows, ticks, tlabels, headers, y = [], [], [], [], [], 0.0
    headers.append((y, "Trials (95% CI)"))
    y += 1.15
    for trial, ve, lo, hi in TRIALS:
        data_rows.append(dict(block="data", label=trial, y=y, panel="a", ve=ve, lower=lo, upper=hi))
        ticks.append(y)
        tlabels.append({"four trials pooled": "Pooled"}.get(trial, trial))
        y += 1
    y += 0.5
    headers.append((y, "Observational (Wang 2024)"))
    y += 1.15
    for study, ve, lo, hi in OBS_META:
        data_rows.append(dict(block="data", label=study, y=y, panel="b", ve=ve, lower=lo, upper=hi))
        ticks.append(y)
        tlabels.append({"all case-control (4 studies)": "All 4 studies", "4CMenB only (3 studies)": "4CMenB only (3)"}[study])
        y += 1
    for title, spec in blocks:
        extra = 0.7 * title.count("\n")  # room for a heading's further lines, centred on its middle
        y += 0.5
        headers.append((y + extra / 2, title))
        y += 1.15 + extra
        for label, world, alpha, v0s, b, window in spec:
            dirs, keep = w[world]
            t = model_rows(dirs, keep, alpha, v0s, b, window)
            if "{f}" in label:
                label = label.format(f=f"{100 * t['f_light'].iloc[0]:.0f}%")
            if b == 1.0 and alpha == 0.0:
                label += f" ({PBAR} {t['pbar_trial'].iloc[0]:.2f})"
            offs = dict(zip(v0s, np.linspace(-0.17, 0.17, len(v0s))))
            for r in t.to_dict("records"):
                rows.append(r | dict(block=title, label=label, world=world, y=y + offs[r["vaccine.V0"]]))
            ticks.append(y)
            tlabels.append(label)
            y += 1
    data = pd.DataFrame(rows)

    fs = 7
    fig, (a, b_) = plt.subplots(1, 2, figsize=(7.2, 0.17 * y + 0.9), sharey=True)
    a.axvspan(-0.26, 0.20, color=BAND, alpha=0.35, lw=0, zorder=0)
    a.axvspan(*(1 - np.exp(np.log(1.005) + np.array([1, -1]) * GOGOVAX_SE)), color=BAND, alpha=0.8, lw=0, zorder=0)
    a.axvline(-0.005, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    b_.axvspan(*OBS_RANGE, color=BAND, alpha=0.35, lw=0, zorder=0)
    b_.axvline(OBS_POINT, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    xmin, xmax = -0.3, 0.8
    for _, r in data.iterrows():
        col = B_COLOUR[r["vaccine.blunting_b"]]
        m = V0_MARKER[round(r["vaccine.V0"], 1)]
        for ax, k in ((a, "trial"), (b_, "cc_all")):
            mid = r["trial_mean" if k == "trial" else k]
            if pd.isna(mid):
                continue
            ax.errorbar(mid, r["y"], xerr=[[mid - r[f"{k}_lower"]], [r[f"{k}_upper"] - mid]], color=col, marker=m,
                        ms=2.8, mew=0.6, mfc=col, ls="none", elinewidth=0.8, capsize=0, zorder=3)
    for r in data_rows:
        ax = a if r["panel"] == "a" else b_
        ax.errorbar(r["ve"], r["y"], xerr=[[r["ve"] - max(r["lower"], xmin)], [r["upper"] - r["ve"]]], color=INK,
                    marker="|", ms=9, mew=2, ls="none", elinewidth=1.2, capsize=0, zorder=3)
    a.set_yticks(ticks, tlabels, fontsize=fs)
    a.tick_params(axis="y", labelcolor=INK)
    for ax, t in ((a, r"$\bf{a}$  Trial"), (b_, r"$\bf{b}$  Case-control")):
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=fs)
        ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlim(xmin, xmax)
        ax.set_title(t, fontsize=8, loc="left")
        ax.set_xlabel("VE", fontsize=fs + 1)
        ax.grid(axis="y", visible=False)
    a.set_ylim(y - 0.4, -0.7)
    line = lambda **kw: matplotlib.lines.Line2D([], [], **{"ls": "none", "ms": 5.5, "mew": 1.1, **kw})
    handles = [line(color=col, marker="s", mfc=col) for col in B_COLOUR.values()] + [line(color="none")]
    handles += [line(color=MUTED, marker=V0_MARKER[v], mfc=MUTED) for v in (0.4, 0.5, 0.6)]
    labels = ["No blunting", "Blunting, b = 0.5", "Blunting, b = 0", "", "V0 0.4", "V0 0.5", "V0 0.6"]
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), fontsize=fs, handletextpad=0.2,
               columnspacing=0.9, bbox_to_anchor=(0.5, 0.02))
    bars = [line(color=MUTED, marker="s", mfc=MUTED, ls="-", lw=0.8, ms=2.8, mew=0.6)]
    fig.legend(bars, ["Model: expected VE, 95% CI (runs pooled)"],
               loc="lower center", ncol=1, fontsize=fs, handletextpad=0.4, columnspacing=1.5, bbox_to_anchor=(0.5, 0))
    # Headings flush left in the label column, which is widened only as far as the longest needs
    hs = [a.text(0.005, yy, text, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, a.transData),
                 fontsize=fs, fontweight="bold", va="center", ha="left", color=INK, in_layout=False)
          for yy, text in headers]
    fig.tight_layout(rect=(0, 0.045, 1, 1), w_pad=0.6)
    fig.canvas.draw()
    rr, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    x0 = inv.transform((min(t.get_window_extent(rr).x0 for t in a.get_yticklabels()), 0))[0]
    right = inv.transform((max(h.get_window_extent(rr).x1 for h in hs), 0))[0] + 0.01
    if right > a.get_position().x0:
        fig.tight_layout(rect=(right - (a.get_position().x0 - x0), 0.045, 1, 1), w_pad=0.6)
    for h in hs:
        h.set_in_layout(True)  # so that the saved figure's bounding box keeps them
    dirs = list(dict.fromkeys(d for ws in w.values() for d in ws[0]))
    out = pd.concat([pd.DataFrame(data_rows), data], ignore_index=True)
    save(fig, "figure2", out, dirs, SCRIPT)


if __name__ == "__main__":
    main()
