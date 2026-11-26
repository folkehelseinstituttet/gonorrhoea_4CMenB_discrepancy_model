"""Figure S4 and Table S6: estimated VE for every vaccine model in the differential-intensity worlds.

    python analysis/figureS4.py

Panels: (a) the trial (first-episode IRR) and (b) the observational case-control study (CT
controls), on one VE axis, with the trials and the case-control meta-analysis as data. One block
per mode of protection (leaky, intermediate, all-or-nothing), one row per blunting level and window,
one marker per V0. Three plausible observational settings pooled; bars are 95% CIs from bootstrap
resamples of runs. Writes output/figureS4/ and output/tableS6/ (the same estimates as a LaTeX table).
"""

import os

import matplotlib.lines
import matplotlib.transforms
import numpy as np
import pandas as pd

from common import (BAND, GOGOVAX_SE, INK, MUTED, OBS_META, OBS_POINT, OBS_RANGE, PBAR, PLAUSIBLE, TRIALS,
                    agreement, out_dir, plt, pooled_estimates, provenance, run_dir, save)

SCRIPT = "analysis/figureS4.py"
COLOUR = {1.0: "#CC79A7", 0.5: INK, 0.0: "#56B4E9"}
MARKER = {0.4: "o", 0.5: "s", 0.6: "D"}
WORLD = "differential-intensity worlds"


def groups():
    """(title, run dirs, cell filter, alpha, V0s, [(b, window)]) per block."""
    dirs = [run_dir(n) for n in ("differential-intensity-key", "differential-intensity-rest",
                                 "differential-intensity-extra")]
    keep = lambda c: c["label"].str.contains("_hi0.8_", regex=False) & PLAUSIBLE(c)
    leaky = [(1.0, 548), (0.5, 548), (0.5, 365), (0.5, 182), (0.5, 91), (0.5, 0), (0.0, 548), (0.0, 365),
             (0.0, 182), (0.0, 91), (0.0, 0)]
    other = [(1.0, 548), (0.5, 548), (0.5, 365), (0.5, 182), (0.0, 548), (0.0, 365), (0.0, 182), (0.0, 91),
             (0.0, 0)]
    return [("Leaky (α = 0)", dirs, keep, 0.0, (0.5, 0.6), leaky),
            ("Intermediate (α = 0.5)", dirs, keep, 0.5, (0.5, 0.6), other),
            ("All-or-nothing (α = 1)", dirs, keep, 1.0, (0.4, 0.5), other)]


def figure():
    obs_lo, obs_hi = OBS_RANGE
    blocks = groups()
    rows, ticks, tlabels, headers, y = [], [], [], [], 0.0
    trials = []
    headers.append((y, "Trials (95% CI)"))
    y += 1.15
    for trial, ve, lo, hi in TRIALS:
        trials.append(dict(group="trials", world=trial, y=y, trial_mean=ve, trial_min=lo, trial_max=hi))
        ticks.append(y)
        tlabels.append({"four trials pooled": "Pooled"}.get(trial, trial))
        y += 1
    y += 0.5
    obs = []
    headers.append((y, "Observational (Wang 2024)"))
    y += 1.15
    for study, ve, lo, hi in OBS_META:
        obs.append(dict(group="observational, pooled", world=study, y=y, cc_all=ve, cc_all_lower=lo,
                        cc_all_upper=hi))
        ticks.append(y)
        tlabels.append({"all case-control (4 studies)": "All 4 studies", "4CMenB only (3 studies)": "4CMenB only (3)"}[study])
        y += 1
    y += 0.5
    trials, obs = pd.DataFrame(trials), pd.DataFrame(obs)
    # A heading for the world, with its mean P_e in each group.
    cells = pd.concat([pd.read_csv(os.path.join(d, "cells.csv")) for d in dict.fromkeys(g[1][0] for g in blocks)])
    sel = lambda c: pd.concat([g[2](c) & (c["vaccine.alpha"] == g[3]) for g in blocks], axis=1).any(axis=1)
    cells = cells[sel(cells)]
    headers.append((y + 0.2, f"Model, {WORLD}\n" + PBAR +
                    f": trial {cells['m_pbar_b_trial_placebo'].mean():.2f}, "
                    f"obs. {cells['m_pbar_b_programme_unvaccinated'].mean():.2f}"))
    y += 1.9
    for title, dirs, keep, alpha, v0s, kinds in blocks:
        sel = lambda c, keep=keep, alpha=alpha, v0s=v0s: (keep(c) & c["vaccine.V0"].isin(v0s)
                                                          & (c["vaccine.alpha"] == alpha))
        t = pooled_estimates(dirs, sel, by=("vaccine.blunting_window",))
        cells = pd.concat([pd.read_csv(os.path.join(d, "cells.csv")) for d in dirs])
        cells = cells[sel(cells)]
        pt, po = cells["m_pbar_b_trial_placebo"].mean(), cells["m_pbar_b_programme_unvaccinated"].mean()
        headers.append((y, title))
        y += 1.15
        offs = np.linspace(-0.17, 0.17, len(v0s))
        for b, w in kinds:
            for v0, dy in zip(v0s, offs):
                r = t[np.isclose(t["vaccine.blunting_b"], b) & np.isclose(t["vaccine.V0"], v0)
                      & ((t["vaccine.blunting_window"] == w) | (b == 1.0))]
                if len(r):
                    r = r.iloc[0].to_dict()
                    rows.append(r | {"y": y + dy, "group": title, "section": WORLD,
                                     "pbar_trial": pt, "pbar_obs": po,
                                     "agreement": agreement(r["trial_mean"], r["cc_all"], obs_lo, obs_hi)})
            ticks.append(y)
            tlabels.append("No blunting" if b == 1.0 else f"b = {b:g}, at a dose" if w == 0
                           else f"b = {b:g}, {round(w / 30.4)} months")
            y += 1
        y += 0.5
    data = pd.DataFrame(rows)
    data = data[[k for k in data if "prior_diag" not in k]]

    fs = 7
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.17 * y + 0.9), sharey=True)
    a, b_ = axes
    a.axvspan(-0.26, 0.20, color=BAND, alpha=0.35, lw=0, zorder=0)
    a.axvspan(*(1 - np.exp(np.log(1.005) + np.array([1, -1]) * GOGOVAX_SE)), color=BAND, alpha=0.8, lw=0,
              zorder=0)
    a.axvline(-0.005, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    b_.axvspan(obs_lo, obs_hi, color=BAND, alpha=0.35, lw=0, zorder=0)
    b_.axvline(OBS_POINT, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    cols = [(a, "trial_mean", "trial_lower", "trial_upper"), (b_, "cc_all", "cc_all_lower", "cc_all_upper")]
    for _, r in data.iterrows():
        col = COLOUR[r["vaccine.blunting_b"]]
        m = MARKER[round(r["vaccine.V0"], 1)]
        for ax, k, lo, hi in cols:
            ax.errorbar(r[k], r["y"], xerr=[[r[k] - r[lo]], [r[hi] - r[k]]], color=col, marker=m,
                        ms=2.8, mew=0.6, ls="none", elinewidth=0.8, capsize=0, zorder=3)
    for _, r in trials.iterrows():
        a.errorbar(r["trial_mean"], r["y"], xerr=[[r["trial_mean"] - max(r["trial_min"], -0.3)],
                                                   [r["trial_max"] - r["trial_mean"]]],
                   color=INK, marker="|", ms=9, mew=2, ls="none", elinewidth=1.2, capsize=0, zorder=3)
    for _, r in obs.iterrows():
        b_.errorbar(r["cc_all"], r["y"], xerr=[[r["cc_all"] - r["cc_all_lower"]], [r["cc_all_upper"] - r["cc_all"]]],
                    color=INK, marker="|", ms=9, mew=2, ls="none", elinewidth=1.2, capsize=0, zorder=3)
    a.set_yticks(ticks, tlabels, fontsize=fs)
    a.tick_params(axis="y", labelcolor=INK)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=fs)
    a.set_ylim(y - 0.4, -0.7)
    a.set_xlim(-0.3, 0.7)
    for ax in (a, b_):
        ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
        ax.set_xlim(-0.3, 0.7)
    for ax, t in zip(axes, (r"$\bf{a}$  Trial", r"$\bf{b}$  Case-control")):
        ax.set_title(t, fontsize=8, loc="left")
    for ax in axes:
        ax.set_xlabel("VE", fontsize=fs + 1)
        ax.grid(axis="y", visible=False)
    line = lambda **kw: matplotlib.lines.Line2D([], [], **{"ls": "none", "ms": 5.5, "mew": 1.1, **kw})
    handles = [line(color=col, marker="s", mfc=col) for col in COLOUR.values()]
    handles += [line(color=MUTED, marker=MARKER[v], mfc=MUTED) for v in (0.4, 0.5, 0.6)]
    handles.insert(3, line(color="none"))
    labels = ["No blunting", "Blunting, b = 0.5", "Blunting, b = 0", "", "V0 0.4", "V0 0.5", "V0 0.6"]
    bars = [line(color=MUTED, marker="s", mfc=MUTED, ls="-", lw=0.8, ms=2.8, mew=0.6)]
    # Only the blunting levels the figure shows
    shown = [b in set(data["vaccine.blunting_b"]) for b in COLOUR] + [True] * 4
    handles, labels = [h for h, k in zip(handles, shown) if k], [t for t, k in zip(labels, shown) if k]
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), fontsize=fs, handletextpad=0.2, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0.02))
    fig.legend(bars, ["Model: expected VE, 95% CI (runs pooled)"], loc="lower center", ncol=2, fontsize=fs,
               handletextpad=0.4, columnspacing=1.5, bbox_to_anchor=(0.5, 0))
    # Headings flush left in the label column, which is widened only as far as the longest needs
    hs = [a.text(0.005, yy, text, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure,
                 a.transData), fontsize=fs, fontweight="bold", va="center", ha="left", color=INK,
                 in_layout=False) for yy, text in headers]
    fig.tight_layout(rect=(0, 0.045, 1, 1), w_pad=0.6)
    fig.canvas.draw()
    r, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    x0 = inv.transform((min(t.get_window_extent(r).x0 for t in a.get_yticklabels()), 0))[0]
    right = inv.transform((max(h.get_window_extent(r).x1 for h in hs), 0))[0] + 0.01
    if right > a.get_position().x0:
        fig.tight_layout(rect=(right - (a.get_position().x0 - x0), 0.045, 1, 1), w_pad=0.6)
    for h in hs:
        h.set_in_layout(True)  # so that the saved figure's bounding box keeps them
    dirs = list(dict.fromkeys(d for g in blocks for d in g[1]))
    save(fig, "figureS4", pd.concat([trials, obs, data], ignore_index=True), dirs, SCRIPT)
    return data, dirs


# ---- Table S6 ---------------------------------------------------------------------------------------------

PANELS = [("trial_mean", "trial_lower", "trial_upper"), ("cc_all", "cc_all_lower", "cc_all_upper")]
HEADS = ["Trial", "Case-control"]
GROUPS = {"Leaky (α = 0)": r"Leaky ($\alpha = 0$)", "Intermediate (α = 0.5)": r"Intermediate ($\alpha = 0.5$)",
          "All-or-nothing (α = 1)": r"All-or-nothing ($\alpha = 1$)"}
V0S = [0.4, 0.5, 0.6]


def pct(v):
    s = f"{100 * v:.0f}"
    return "0" if s == "-0" else s.replace("-", "$-$")


def row_label(r):
    b, w = r["vaccine.blunting_b"], r["vaccine.blunting_window"]
    if b == 1.0:
        return "No blunting"
    return f"$b = {b:g}$, " + ("at a dose" if w == 0 else f"{round(w / 30.4)} months")


def table(d, dirs):
    """One row per vaccine model and V0: the trial and case-control VE (%) with 95% CIs."""
    n = len(PANELS)
    lines = [r"\begin{tabular}{@{}ll" + "c" * n + "@{}}", r"\toprule",
             r" & $V_0$ & " + " & ".join(rf"\textbf{{{p}}} {h}" for p, h in zip("ab", HEADS)) + r" \\",
             r"\midrule"]
    for k, (g, gd) in enumerate(d.groupby("group", sort=False)):
        by_row = {}
        for _, r in gd.iterrows():
            by_row.setdefault(row_label(r), {})[round(r["vaccine.V0"], 2)] = r
        if k:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{2 + n}}}{{@{{}}l}}{{\emph{{{GROUPS[g]}}}}} \\")
        for label, by in by_row.items():
            for i, v in enumerate(v for v in V0S if v in by):
                lines.append((r"\quad " + label if i == 0 else "") + f" & {v:g} & "
                             + " & ".join("{} ({}, {})".format(*(pct(by[v][c]) for c in cols)) for cols in PANELS)
                             + r" \\")
    out = out_dir("tableS6")
    with open(os.path.join(out, "tableS6.tex"), "w") as f:
        f.write("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))
    d.to_csv(os.path.join(out, "data.csv"), index=False)
    provenance("tableS6", SCRIPT, dirs)
    print("wrote", out)


if __name__ == "__main__":
    data, dirs = figure()
    table(data, dirs)
