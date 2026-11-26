"""Figure S6: cumulative incidence of the first diagnosed NG episode by arm in the simulated
GoGoVax-sized trials, and in GoGoVax.

    python analysis/figureS6.py

The differential-intensity worlds on the three plausible observational settings, 30 seeds each, so 90
trials per vaccine model. One panel per vaccine model, chosen to span the agreement classes:

- leaky protection, V0 0.5, no blunting (at the edge);
- leaky protection, V0 0.6, full blunting over the 12 months before dose 1 (agrees);
- all-or-nothing protection, V0 0.5, no blunting (disagrees), for contrast.

Each panel draws every trial's two arms faintly and, in bold, the trial whose first-episode VE
(IRR) is nearest the vaccine model's VE. That VE is pooled as in the Methods: events and person-time
summed within each setting, VE per setting, then the mean over the three settings. Follow-up has no
censoring other than its end, so the cumulative incidence is the share of an arm diagnosed by each day.

The time axis is GoGoVax's (its Figure 2): months since randomisation, which is dose 1 and the
model's day T_e, with follow-up from day 118 (GoGoVax: month 4). Open circles give GoGoVax's
cumulative probability of a first infection by arm at 3-monthly points, reconstructed from the
numbers at risk and cases under its Figure 2 (Seib et al. 2026) by the actuarial method: each
interval's cases over those at risk at its start less half its censored.

Writes output/figureS6/: the figure, data.csv (the curves shown, and every trial's arm means) and
runs.csv (per trial: VE and first diagnoses).
"""

import os

import numpy as np
import pandas as pd

from common import INK, out_dir, plt, run_dir, save
from summarise import counts, log_irr

SCRIPT = "analysis/figureS6.py"
NAME = "figureS6"
SETTINGS = ["p0.15_s0.3", "p0.3_s0.3", "p0.3_s0.7"]  # the plausible settings
# (title, agreement class, sweep, alpha, V0, blunting b, blunting window in days)
PANELS = [("Leaky, $V_0$ 0.5\nno blunting", "at the edge", "differential-intensity-key", 0.0, 0.5, 1.0, 548),
          ("Leaky, $V_0$ 0.6\nfull blunting over 12 months", "agrees", "differential-intensity-rest", 0.0, 0.6, 0.0, 365),
          ("All-or-nothing, $V_0$ 0.5\nno blunting", "disagrees", "differential-intensity-key", 1.0, 0.5, 1.0, 548)]
ARM_COLOUR, ARM_NAME = {0: INK, 1: "#0072B2"}, {0: "Placebo", 1: "Vaccine"}
DAYS = np.arange(0, 731)
# GoGoVax's Figure 2, per-protocol population: numbers at risk at months 0, 3, ..., 24 and cases in
# the 3 months from each (none before month 4, when follow-up started); a case after month 24 is left out.
GOGOVAX = {"4CMenB": ([296, 296, 272, 241, 206, 180, 155, 136, 76], [0, 24, 28, 34, 25, 21, 18, 9]),
           "Placebo": ([291, 291, 268, 231, 199, 172, 162, 142, 86], [0, 23, 36, 27, 21, 10, 19, 12])}
GOGOVAX_ARM = {"4CMenB": 1, "Placebo": 0}


def gogovax_curve(at_risk, cases):
    """Actuarial cumulative probability of a first infection at months 0, 3, ..., 24."""
    surv = [1.0]
    for k, d in enumerate(cases):
        censored = at_risk[k] - at_risk[k + 1] - d
        surv.append(surv[-1] * (1 - d / (at_risk[k] - censored / 2)))
    return np.arange(0, 25, 3), 1 - np.array(surv)


def trials(sweep, alpha, v0, b, window):
    """Every trial of one vaccine model on the plausible settings: per-arm curves and IRR counts."""
    d = run_dir(sweep)
    cells = pd.read_csv(os.path.join(d, "cells.csv"))
    cells["setting"] = cells["label"].str.extract(r"__obs_c0\.7_(p0\.\d+_s0\.\d)_", expand=False)
    keep = cells[np.isclose(cells["vaccine.alpha"], alpha) & np.isclose(cells["vaccine.V0"], v0)
                 & np.isclose(cells["vaccine.blunting_b"], b) & (cells["vaccine.blunting_trigger"] == "window")
                 & (cells["vaccine.blunting_window"] == window) & cells["setting"].isin(SETTINGS)]
    assert sorted(keep["setting"]) == sorted(SETTINGS), keep
    man = pd.read_csv(os.path.join(d, "manifest.csv"))
    runs, curves, offsets = [], {0: [], 1: []}, set()
    for cell, setting in zip(keep["cell"], keep["setting"]):
        for seed in man.loc[man["cell"] == cell, "seed"]:
            st = pd.read_csv(os.path.join(d, cell, f"statistics-{seed}.csv"))
            stat = lambda v: float(st.loc[st["variable"] == v, "value"].iloc[0])
            tmax = stat("tmax")
            # Follow-up day r (1, 2, ...) is day t_pp + r - 1 of the run, so t_pp - T_e + r - 1 since enrolment.
            offsets.add(stat("t_pp") - stat("t_enrolment") - 1)
            pop = pd.read_csv(os.path.join(d, cell, f"pop_trial-main_{seed}.csv"))
            r = counts(pop, tmax)[0]
            vacc = pop["vaccinated"].to_numpy() == 1
            t = pop["time_infected"].to_numpy()
            for arm in (0, 1):
                ta = np.sort(t[vacc == arm])
                curves[arm].append(np.searchsorted(ta, DAYS, side="right") / len(ta))
            runs.append(dict(cell=cell, seed=seed, setting=setting, ev_v=r["ev_v"], pt_v=r["pt_v"], ev_u=r["ev_u"],
                             pt_u=r["pt_u"], ve_irr=1 - np.exp(log_irr(r["ev_v"], r["pt_v"], r["ev_u"], r["pt_u"]))))
    runs = pd.DataFrame(runs)
    by = runs.groupby("setting")[["ev_v", "pt_v", "ev_u", "pt_u"]].sum()
    pooled = float(np.mean([1 - np.exp(log_irr(*row)) for row in by.itertuples(index=False)]))
    assert len(offsets) == 1, offsets
    return runs, curves, pooled, d, offsets.pop()


def main():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    data, allruns, sources = [], [], []
    gogo = {arm: gogovax_curve(*GOGOVAX[arm]) for arm in GOGOVAX}
    for k, (ax, (title, agrees, sweep, alpha, v0, b, window)) in enumerate(zip(axes, PANELS)):
        runs, curves, pooled, d, offset = trials(sweep, alpha, v0, b, window)
        sources.append(d)
        # Months since enrolment, with the curve at 0 from enrolment to the start of follow-up.
        months = np.concatenate([[0], (offset + DAYS) / 30.44])
        pad = lambda c: np.concatenate([[0], c])
        i = int((runs["ve_irr"] - pooled).abs().to_numpy().argmin())
        pick = runs.iloc[i]
        for arm in (0, 1):
            for c in curves[arm]:
                ax.plot(months, pad(c), color=ARM_COLOUR[arm], lw=0.4, alpha=0.07)
        for arm in (0, 1):
            ax.step(months, pad(curves[arm][i]), where="post", color=ARM_COLOUR[arm], lw=1.4, label=f"{ARM_NAME[arm]}, model")
        for arm, (m, f) in gogo.items():
            ax.plot(m, f, "o", ms=3.2, mfc="white", mec=ARM_COLOUR[GOGOVAX_ARM[arm]], mew=0.9, zorder=5,
                    label=f"{arm}, GoGoVax")
        lo, hi = runs["ve_irr"].quantile([0.05, 0.95])
        ax.text(0.04, 0.97, f"Model VE {pooled:.2f} ({agrees})\n5th–95th per trial: {lo:.2f} to {hi:.2f}\n"
                f"Bold trial: VE {pick['ve_irr']:.2f},\n{int(pick['ev_v'])} vs {int(pick['ev_u'])} first diagnoses".replace("-", "−"),
                transform=ax.transAxes, va="top", fontsize=6.5, color=INK)
        ax.set_title(r"$\bf{" + "abc"[k] + "}$ " + title, loc="left", fontsize=7)
        ax.set_xlim(0, 28)
        ax.set_xticks(range(0, 25, 6))
        ax.set_ylim(0, 1)
        ax.set_xlabel("Months since enrolment", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        label = f"alpha{alpha:g}_V0{v0:g}_b{b:g}_w{window}"
        data.append(pd.DataFrame({"panel": "abc"[k], "vaccine_model": label, "day_of_follow_up": DAYS,
                                  "months_since_enrolment": months[1:],
                                  **{f"ci_{ARM_NAME[a].lower()}_bold_trial": curves[a][i] for a in (0, 1)},
                                  **{f"ci_{ARM_NAME[a].lower()}_mean": np.mean(curves[a], axis=0) for a in (0, 1)}}))
        allruns.append(runs.assign(panel="abc"[k], vaccine_model=label, bold=np.arange(len(runs)) == i, pooled_ve=pooled))
    axes[0].set_ylabel("Cumulative incidence of first\ndiagnosed NG episode", fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5, frameon=False, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    data.append(pd.concat([pd.DataFrame({"panel": "gogovax", "vaccine_model": arm, "months_since_enrolment": m,
                                         f"ci_{ARM_NAME[GOGOVAX_ARM[arm]].lower()}_gogovax": f})
                           for arm, (m, f) in gogo.items()], ignore_index=True))
    save(fig, NAME, pd.concat(data, ignore_index=True), sorted(set(sources)), SCRIPT)
    pd.concat(allruns, ignore_index=True).to_csv(os.path.join(out_dir(NAME), "runs.csv"), index=False)


if __name__ == "__main__":
    main()
