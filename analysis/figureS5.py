"""Figure S5: agreement probabilities. How often would each vaccine model of the differential-intensity
worlds produce a trial as far from its own expectation as GoGoVax, and a pooled case-control estimate as
far as Wang 2024's?

    python analysis/figureS5.py

The differential-intensity worlds on the three plausible observational settings, 30 seeds each, so 90
runs per vaccine model; the 56 vaccine models of Figure S4.

- Trial. Each run's trial is GoGoVax-sized (325 per arm), so the 90 per-run estimates are the spread a
  GoGoVax would see if the vaccine model were true. A normal distribution is fitted to the per-run log
  IRR (first-episode, from the run's events and person-time; 0.5 added to an arm without events), and
  z_trial = (log 1.005 - mean) / SD, GoGoVax's VE being -0.5%.
- Case-control. A single simulated case-control study (a cohort of about 50,000) is about three times
  less precise than Wang 2024's pooled estimate (SE of log OR 0.054), so the data are compared with
  simulated meta-analyses: the Mantel-Haenszel pool of k runs drawn without replacement from the 90,
  with k = round((median per-run SE / 0.054)^2), the number of runs that gives the pooled estimate's
  precision (per-run SE from the 2 x 2 table, Woolf). 4,000 such pools per vaccine model; a normal
  distribution is fitted to their log OR, and z_cc = (log 0.66 - mean) / SD, Wang's VE being 0.34.
- p_trial and p_cc are two-sided, 2 Phi(-|z|); the empirical two-sided tail shares are kept as a check.
  The trial and the case-control come from different groups, so they are close to independent (the
  per-run correlation is reported), and the joint p is P(chi2_2 >= z_trial^2 + z_cc^2): how often the
  vaccine model gives a trial and a pooled case-control at least this far, jointly, from GoGoVax and Wang.

Panels (a) and (b) show the per-run distributions for the three vaccine models of Figure S6; panels
(c)-(e) the three p for every vaccine model, laid out as Figure S4. The agreement class in data.csv is
the one of Figures 2 and S4, on the same expected VE.

Writes output/figureS5/: the figure, data.csv (per vaccine model) and runs.csv (per run: trial and
case-control estimates, for every vaccine model).
"""

import os

import matplotlib.transforms
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from common import (B_COLOUR, INK, MUTED, OBS_META_SE, OBS_POINT, TRIAL_COUNTS, V0_MARKER, agreement, irr_ve,
                    out_dir, plt, run_dir, save)

SCRIPT = "analysis/figureS5.py"
NAME = "figureS5"
SWEEPS = ("differential-intensity-key", "differential-intensity-rest", "differential-intensity-extra")
GOGO = np.log(1.005)  # GoGoVax's log IRR (VE -0.5%)
WANG = np.log(1 - OBS_POINT)  # Wang 2024's pooled log OR (VE 0.34), SE OBS_META_SE
N_META = 4000
KEYS = ["vaccine.alpha", "vaccine.V0", "vaccine.blunting_b", "vaccine.blunting_window"]
TABLE = ["case_vx", "case_unvx", "ctrl_vx", "ctrl_unvx"]
# Rows as in Figure S4: (b, window in days; 0 is at a dose), per mode with its V0s.
LEAKY = [(1.0, 548), (0.5, 548), (0.5, 365), (0.5, 182), (0.5, 91), (0.5, 0), (0.0, 548), (0.0, 365),
         (0.0, 182), (0.0, 91), (0.0, 0)]
OTHER = [(1.0, 548), (0.5, 548), (0.5, 365), (0.5, 182), (0.0, 548), (0.0, 365), (0.0, 182), (0.0, 91), (0.0, 0)]
MODES = [("Leaky (α = 0)", 0.0, (0.5, 0.6), LEAKY), ("Intermediate (α = 0.5)", 0.5, (0.5, 0.6), OTHER),
         ("All-or-nothing (α = 1)", 1.0, (0.4, 0.5), OTHER)]
# Figure S6's three vaccine models: (label, alpha, V0, b, window)
EXAMPLES = [("Leaky, $V_0$ 0.5,\nno blunting", 0.0, 0.5, 1.0, 548),
            ("Leaky, $V_0$ 0.6, full\nblunting over 12 months", 0.0, 0.6, 0.0, 365),
            ("All-or-nothing, $V_0$ 0.5,\nno blunting", 1.0, 0.5, 1.0, 548)]


def load():
    """Per-run trial counts and case-control tables (stratum all) of the differential-intensity worlds' vaccine models."""
    tr, cc, dirs = [], [], []
    for name in SWEEPS:
        d = run_dir(name)
        dirs.append(d)
        cells = pd.read_csv(os.path.join(d, "cells.csv"))
        if "vaccine.blunting_trigger" in cells:  # blunting by infection at a dose only: window 0
            cells.loc[cells["vaccine.blunting_trigger"] == "concurrent", "vaccine.blunting_window"] = 0
        cells = cells[cells["label"].str.contains("_hi0.8_", regex=False)
                      & ~cells["label"].str.contains("_obs_c0.7_p0.15_s0.7_", regex=False) & (cells["vaccine.V0"] > 0)]
        k = cells[["cell", "label", *KEYS]].assign(cell=os.path.basename(d) + "/" + cells["cell"])
        rm = pd.read_csv(os.path.join(d, "run_metrics.csv"))
        tr.append(rm.assign(cell=os.path.basename(d) + "/" + rm["cell"])[["cell", "seed", *TRIAL_COUNTS]].merge(k, on="cell"))
        c = pd.read_csv(os.path.join(d, "cc_tables.csv"))
        c = c[c["stratum"] == "all"].assign(cell=os.path.basename(d) + "/" + c["cell"])
        cc.append(c[["cell", "seed", *TABLE]].merge(k, on="cell"))
    tr, cc = pd.concat(tr, ignore_index=True), pd.concat(cc, ignore_index=True)
    for df in (tr, cc):
        df.loc[df["vaccine.blunting_b"] == 1.0, "vaccine.blunting_window"] = 548  # no blunting: one row
        df["setting"] = df["label"].str.extract(r"_obs_c[\d.]+_(p[\d.]+_s[\d.]+)_")[0]
    x = tr[TRIAL_COUNTS].to_numpy(float).T
    x = np.where((x[0] == 0) | (x[2] == 0), x + np.array([[0.5], [0], [0.5], [0]]), x)
    tr["trial_lrr"] = np.log(1 - irr_ve(x))
    t4 = cc[TABLE].to_numpy(float)
    t4 = t4 + 0.5 * (t4 == 0).any(axis=1, keepdims=True)
    cc["cc_lor"] = np.log(t4[:, 0] * t4[:, 3] / (t4[:, 1] * t4[:, 2]))
    cc["cc_se"] = np.sqrt((1 / t4).sum(axis=1))
    return tr, cc, dirs


def two_sided(z):
    return 2 * norm.sf(np.abs(z))


def empirical(x, obs):
    """Two-sided empirical tail share of obs in the sample x."""
    return min(1.0, 2 * min(np.mean(x <= obs), np.mean(x >= obs)))


def analyse(tr, cc):
    rng = np.random.default_rng(1)
    rows, meta = [], {}
    for key, g in tr.groupby(KEYS):
        c = cc[(cc[KEYS] == key).all(axis=1)].sort_values(["cell", "seed"])
        # Trial: one GoGoVax-sized trial per run.
        m_t, s_t = g["trial_lrr"].mean(), g["trial_lrr"].std()
        z_t = (GOGO - m_t) / s_t
        # Case-control: simulated meta-analyses of k runs with the pooled estimate's precision.
        k = int(round((c["cc_se"].median() / OBS_META_SE) ** 2))
        n = c[TABLE].sum(axis=1).to_numpy(float)
        num = (c["case_vx"] * c["ctrl_unvx"]).to_numpy(float) / n
        den = (c["case_unvx"] * c["ctrl_vx"]).to_numpy(float) / n
        idx = np.argsort(rng.random((N_META, len(c))), axis=1)[:, :k]  # k distinct runs per pool
        pools = np.log(num[idx].sum(axis=1) / den[idx].sum(axis=1))
        meta[key] = pools
        m_c, s_c = pools.mean(), pools.std(ddof=1)
        z_c = (WANG - m_c) / s_c
        # The expected VE and agreement class (as Figures 2 and S4): trial VE pooled within each cell
        # (setting), then the mean over cells; case-control Mantel-Haenszel over all runs.
        trial_mean = g.groupby("cell")[TRIAL_COUNTS].sum().apply(lambda r: irr_ve(r.to_numpy(float)), axis=1).mean()
        cc_mh = 1 - num.sum() / den.sum()
        both = g.merge(c[["cell", "seed", "cc_lor"]], on=["cell", "seed"])
        rows.append(dict(zip(KEYS, key), runs=len(g), trial_mean=trial_mean, cc_all=cc_mh,
                         agreement=agreement(trial_mean, cc_mh),
                         trial_run_sd=s_t, z_trial=z_t, p_trial=two_sided(z_t),
                         p_trial_empirical=empirical(g["trial_lrr"].to_numpy(), GOGO),
                         share_trials_at_or_below_gogovax=np.mean(g["trial_lrr"] >= GOGO),
                         cc_run_se_median=c["cc_se"].median(), cc_run_sd=c["cc_lor"].std(), k=k, cc_meta_sd=s_c,
                         z_cc=z_c, p_cc=two_sided(z_c), p_cc_empirical=empirical(pools, WANG),
                         p_cc_single_study=empirical(c["cc_lor"].to_numpy(), WANG),
                         p_joint=chi2.sf(z_t ** 2 + z_c ** 2, 2),
                         corr_trial_cc=np.corrcoef(both["trial_lrr"], both["cc_lor"])[0, 1]))
    return pd.DataFrame(rows), meta


def label(b, w):
    return "No blunting" if b == 1.0 else f"b = {b:g}, " + ("at a dose" if w == 0 else f"{round(w / 30.4)} months")


def main():
    tr, cc, dirs = load()
    res, meta = analyse(tr, cc)
    fs = 7
    n_rows = sum(len(m[3]) for m in MODES)
    y_bottom = n_rows + 1.65 * len(MODES)
    fig = plt.figure(figsize=(7.2, 2.6 + 0.17 * y_bottom + 0.9))
    gs = fig.add_gridspec(2, 6, height_ratios=(2.6, 0.17 * y_bottom + 0.3), hspace=0.16, wspace=0.5)
    a, b_ = fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6])
    bottom = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(3)]

    # (a), (b): the per-run distributions for Figure S6's three vaccine models.
    runs_out = []
    for i, (lab, alpha, v0, bb, w) in enumerate(EXAMPLES):
        key = (alpha, v0, bb, w)
        r = res[(res[KEYS] == key).all(axis=1)].iloc[0]
        g = tr[(tr[KEYS] == key).all(axis=1)]
        c = cc[(cc[KEYS] == key).all(axis=1)]
        col, mk = B_COLOUR[bb], V0_MARKER[v0]
        jit = np.random.default_rng(i).uniform(-0.17, 0.17, len(g))
        a.scatter(1 - np.exp(g["trial_lrr"]), i + jit, s=6, marker=mk, color=col, alpha=0.75, lw=0, zorder=3)
        xs = np.linspace(-0.5, 0.95, 300)
        dens = norm.pdf(np.log(1 - xs), g["trial_lrr"].mean(), r["trial_run_sd"]) / (1 - xs)
        a.fill_between(xs, i - 0.22, i - 0.22 - 0.3 * dens / dens.max(), color=col, alpha=0.45, lw=0, zorder=2)
        a.text(1.0, i, f"p = {r['p_trial']:.2f}" if r["p_trial"] >= 0.01 else "p < 0.01",
               transform=a.get_yaxis_transform(), fontsize=fs, ha="right", va="center", color=INK)
        jit = np.random.default_rng(10 + i).uniform(-0.17, 0.17, len(c))
        b_.scatter(1 - np.exp(c["cc_lor"]), i + jit, s=6, marker=mk, color=col, alpha=0.3, lw=0, zorder=3)
        pools = meta[key]
        xs = np.linspace(0.0, 0.7, 300)
        dens = norm.pdf(np.log(1 - xs), pools.mean(), r["cc_meta_sd"]) / (1 - xs)
        b_.fill_between(xs, i - 0.22, i - 0.22 - 0.3 * dens / dens.max(), color=col, alpha=0.45, lw=0, zorder=2)
        b_.text(1.0, i, f"p = {r['p_cc']:.2f}" if r["p_cc"] >= 0.01 else "p < 0.01",
                transform=b_.get_yaxis_transform(), fontsize=fs, ha="right", va="center", color=INK)
        runs_out.append(g[["cell", "seed", "setting", *KEYS, "trial_lrr"]].merge(
            c[["cell", "seed", "cc_lor", "cc_se"]], on=["cell", "seed"]).assign(example=lab.replace("\n", " ")))
    a.axvline(-0.005, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    b_.axvline(OBS_POINT, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    a.set_yticks(range(len(EXAMPLES)), [e[0] for e in EXAMPLES], fontsize=fs)
    b_.set_yticks(range(len(EXAMPLES)), [])
    for ax in (a, b_):
        ax.set_ylim(len(EXAMPLES) - 0.45, -0.65)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=fs)
        ax.set_xlabel("VE", fontsize=fs + 1)
    a.set_xlim(-0.45, 1.0)
    b_.set_xlim(-0.1, 0.85)
    a.set_title(r"$\bf{a}$  Trial", fontsize=8, loc="left")
    b_.set_title(r"$\bf{b}$  Case-control", fontsize=8, loc="left")

    # (c)-(e): p for every vaccine model, laid out as Figure S4.
    ticks, tlabels, headers, y = [], [], [], 0.0
    pos = []
    for title, alpha, v0s, kinds in MODES:
        headers.append((y, title))
        y += 1.15
        offs = np.linspace(-0.17, 0.17, len(v0s))
        for bb, w in kinds:
            for v0, dy in zip(v0s, offs):
                pos.append(((alpha, v0, bb, w), y + dy))
            ticks.append(y)
            tlabels.append(label(bb, w))
            y += 1
        y += 0.5
    pos = pd.DataFrame([dict(zip(KEYS, k), y=yy) for k, yy in pos])
    res = res.merge(pos, on=KEYS, how="left")
    titles = (r"$\bf{c}$  Trial", r"$\bf{d}$  Case-control", r"$\bf{e}$  Both")
    for ax, col_, t in zip(bottom, ("p_trial", "p_cc", "p_joint"), titles):
        ax.axvline(0.05, color=MUTED, lw=0.7, ls=(0, (1, 2)), zorder=1)
        ax.axvline(0.32, color=MUTED, lw=0.7, ls=(0, (1, 2)), zorder=1)
        for _, r in res.dropna(subset=["y"]).iterrows():
            ax.plot(r[col_], r["y"], marker=V0_MARKER[round(r["vaccine.V0"], 1)], color=B_COLOUR[r["vaccine.blunting_b"]],
                    ms=3.2, mew=0.6, ls="none", zorder=3)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        for v in (0.05, 0.32):
            ax.text(v + 0.015, -0.45, f"{v:g}", fontsize=fs - 1, color=MUTED, ha="left", va="center")
        ax.set_ylim(y - 0.4, -0.7)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=fs - 0.5)
        ax.set_xlabel("Two-sided p", fontsize=fs + 1)
        ax.set_title(t, fontsize=8, loc="left")
        ax.grid(axis="x", visible=False)
    bottom[0].set_yticks(ticks, tlabels, fontsize=fs)
    for ax in (a, bottom[0]):
        ax.tick_params(axis="y", labelcolor=INK)
    for ax in bottom[1:]:
        ax.set_yticks(ticks, [])
    for yy, text in headers:
        bottom[0].text(0.012, yy, text, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, bottom[0].transData),
                       fontsize=7.5, fontweight="bold", va="center", ha="left", color=INK)
    # Legend: colour is blunting, shape V0, as in Figures 2 and S4.
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c_, marker="s", ls="none", ms=5, label=l_) for c_, l_ in
         ((B_COLOUR[1.0], "No blunting"), (B_COLOUR[0.5], "Blunting, b = 0.5"), (B_COLOUR[0.0], "Blunting, b = 0"))]
    h += [Line2D([], [], color=MUTED, marker=V0_MARKER[v], ls="none", ms=5, label=f"V0 {v}") for v in (0.4, 0.5, 0.6)]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.26, right=0.98, top=0.97, bottom=0.6 / fig.get_figheight())

    out = res.drop(columns="y")
    save(fig, NAME, out, dirs, SCRIPT)
    runs = tr[["cell", "seed", "setting", *KEYS, "trial_lrr"]].merge(cc[["cell", "seed", "cc_lor", "cc_se"]], on=["cell", "seed"])
    runs.assign(trial_ve=1 - np.exp(runs["trial_lrr"]), cc_ve=1 - np.exp(runs["cc_lor"])).to_csv(
        os.path.join(out_dir(NAME), "runs.csv"), index=False)


if __name__ == "__main__":
    main()
