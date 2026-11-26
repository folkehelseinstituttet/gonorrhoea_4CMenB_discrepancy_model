"""Shared by the figure and table scripts: paths, style, the published estimates the figures show,
the agreement criteria, and the pooling of simulated estimates over runs.

Scripts read sweeps from runs/<sweep> and write each figure or table to output/<name>/ (PDF, PNG,
the plotted data as data.csv, and provenance.json); the environment variables NGD_RUNS and
NGD_OUTPUT override the two folders.
"""

import json
import os
import subprocess

import matplotlib
import matplotlib.lines
import matplotlib.transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUNS = os.environ.get("NGD_RUNS", "runs")
OUTPUT = os.environ.get("NGD_OUTPUT", "output")
HERE = os.path.dirname(os.path.abspath(__file__))

INK, MUTED, GRID, BAND = "#222222", "#666666", "#e6e6e6", "#d9d9d9"
PBAR = r"$\bar{P}_\mathrm{e}$"  # incidence-weighted mean probability that an exposure episode infects
B_COLOUR = {1.0: "#CC79A7", 0.5: INK, 0.0: "#56B4E9"}  # colour per blunting level b
V0_MARKER = {0.0: "v", 0.4: "o", 0.5: "s", 0.6: "D"}
GROUP_COLOUR = {1: "#E69F00", 0: "#56B4E9"}  # trial group, observational group

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 5, "savefig.dpi": 200,
})

# ---- published estimates --------------------------------------------------------------------------

# GoGoVax (Seib et al. 2026): first-episode VE -0.005 (95% CI -0.262 to 0.199); the standard error of
# its log rate ratio, from the CI.
GOGOVAX_SE = (np.log(1.262) - np.log(0.801)) / 3.92
# First-episode VE and 95% CI of the four trials, and their fixed-effect pooling: log ratios
# weighted by the inverse variance each CI implies.
_TRIALS = [("GoGoVax", -0.005, -0.262, 0.199), ("DOXYVAC", 0.22, -0.01, 0.40), ("MenGO", 0.26, -0.52, 0.64),
           ("Hong Kong", 0.24, -0.87, 0.69)]
_b = np.array([np.log(1 - ve) for _, ve, _, _ in _TRIALS])
_w = np.array([(3.92 / (np.log(1 - lo) - np.log(1 - hi))) ** 2 for _, _, lo, hi in _TRIALS])
_m, _s = (_w * _b).sum() / _w.sum(), _w.sum() ** -0.5
TRIALS = _TRIALS + [("four trials pooled", 1 - np.exp(_m), 1 - np.exp(_m + 1.96 * _s), 1 - np.exp(_m - 1.96 * _s))]
# Pooled case-control VE (95% CI), fully vaccinated, from Wang et al. 2024's random-effects
# meta-analysis: all four case-control studies, and 4CMenB only.
OBS_META = [("all case-control (4 studies)", 0.34, 0.27, 0.41), ("4CMenB only (3 studies)", 0.38, 0.28, 0.48)]
OBS_META_SE = (np.log(1 - 0.27) - np.log(1 - 0.41)) / 3.92  # log odds ratio, from the 4-study 95% CI
OBS_RANGE = (0.27, 0.41)  # the 4-study pooled 95% CI: the case-control agreement criterion
OBS_POINT = 0.34


def agreement(trial_ve, cc, obs_lo=OBS_RANGE[0], obs_hi=OBS_RANGE[1]):
    """'agrees', 'at the edge' or 'disagrees' (the paper's agreement criteria). The case-control VE
    must lie in OBS_RANGE. The trial is scored by z, GoGoVax's estimate (-0.005) against the
    vaccine model's pooled trial VE on GoGoVax's standard error of the log rate ratio: below 1 it
    agrees, from 1 to 1.96 it is at the edge."""
    z = abs(np.log(1 - trial_ve) - np.log(1.005)) / GOGOVAX_SE
    if not obs_lo <= cc <= obs_hi or z >= 1.96:
        return "disagrees"
    return "agrees" if z < 1 else "at the edge"



def shade(colour, f):
    """colour mixed with white: f = 1 is the colour, 0 white."""
    c = np.array(matplotlib.colors.to_rgb(colour))
    return tuple(1 - f * (1 - c))


# ---- files --------------------------------------------------------------------------------------------

def git_commit():
    try:
        return subprocess.check_output(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def run_dir(name):
    return os.path.join(RUNS, name)


def out_dir(name):
    d = os.path.join(OUTPUT, name)
    os.makedirs(d, exist_ok=True)
    return d


def provenance(name, script, sources, outputs=None):
    """output/<name>/provenance.json: the script, the code's commit, and the run folders read with
    the commits their manifests record."""
    prov = {"script": script, "code_commit": git_commit(), "sources": []}
    if outputs:
        prov["outputs"] = outputs
    for s in sources:
        man = pd.read_csv(os.path.join(s, "manifest.csv"), usecols=["commit"])
        prov["sources"].append({"run_dir": os.path.basename(os.path.normpath(s)),
                                "manifest_commits": sorted(man["commit"].unique().tolist())})
    with open(os.path.join(out_dir(name), "provenance.json"), "w") as f:
        json.dump(prov, f, indent=2)


def save(fig, name, data, sources, script):
    """A figure as PDF and PNG, the data it plots, and its provenance."""
    out = out_dir(name)
    fig.savefig(os.path.join(out, f"{name}.png"), bbox_inches="tight")
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    data.to_csv(os.path.join(out, "data.csv"), index=False)
    provenance(name, script, sources)
    print("wrote", out)


# ---- simulated estimates pooled over runs ---------------------------------------------------------------

TRIAL_COUNTS = ["main_diag_ev_u", "main_diag_pt_u", "main_diag_ev_v", "main_diag_pt_v"]


def irr_ve(c):
    """First-episode VE, 1 - IRR, from summed counts (columns of TRIAL_COUNTS, or arrays in that order)."""
    ev_u, pt_u, ev_v, pt_v = c
    return 1 - (ev_v / pt_v) / (ev_u / pt_u)


def mh_ve(g):
    """Case-control VE, Mantel-Haenszel over runs as strata."""
    n = g[["case_vx", "case_unvx", "ctrl_vx", "ctrl_unvx"]].sum(axis=1)
    return 1 - (g["case_vx"] * g["ctrl_unvx"] / n).sum() / (g["case_unvx"] * g["ctrl_vx"] / n).sum()


def pooled_estimates(dirs, keep, by=()):
    """Cells pooled by (V0, alpha, b) and `by`: the trial's pooled first-episode IRR VE (mean, min and
    max over the cells, which are the observational settings) and the case-control VE by prior-year
    stratum, Mantel-Haenszel over the runs of all the cells. `keep` selects rows of cells.csv. `by`
    may include "world", the trial-group world read from the cell label.

    The 95% CIs describe how well the runs pin down the expected estimate:
    - trial_lower, trial_upper: from 500 bootstrap resamples of runs within each cell (each cell's
      pooled VE recomputed, then averaged over the cells, as trial_mean is);
    - cc_{stratum}_lower, _upper: from 500 bootstrap resamples of runs.
    The single-run ranges are what one study of the simulated size would see:
    - trial_single_lower, trial_single_upper: the central 95% of the per-run IRR VEs;
    - cc_{stratum}_single_lower, _upper: the central 95% of the per-run case-control VEs (odds
      ratio of the run's 2 x 2 table, 0.5 added to every cell when one is empty)."""
    tabs, runs = [], []
    for d in dirs:
        cells = pd.read_csv(os.path.join(d, "cells.csv"))
        cells["world"] = cells["label"].str.extract(r"^trial_(.*?)__", expand=False)
        if "vaccine.blunting_trigger" in cells:  # blunting by infection at a dose only: window 0
            cells.loc[cells["vaccine.blunting_trigger"] == "concurrent", "vaccine.blunting_window"] = 0
        k = cells[keep(cells)][["cell", "vaccine.V0", "vaccine.alpha", "vaccine.blunting_b", *by]]
        k = k.assign(cell=os.path.basename(d) + "/" + k["cell"])
        sub = pd.read_csv(os.path.join(d, "gogovax_subgroups.csv"))
        sub = sub[sub["stratum"] == "all"].assign(cell=os.path.basename(d) + "/" + sub["cell"])[["cell", "ve_pooled"]]
        cc = pd.read_csv(os.path.join(d, "cc_tables.csv"))
        cc = cc.assign(cell=os.path.basename(d) + "/" + cc["cell"])
        tabs.append((k.merge(sub, on="cell"), cc.merge(k, on="cell")))
        rm = pd.read_csv(os.path.join(d, "run_metrics.csv"))
        rm = rm.assign(cell=os.path.basename(d) + "/" + rm["cell"])[["cell", "seed", *TRIAL_COUNTS]]
        runs.append(rm.merge(k, on="cell"))
    trial = pd.concat([t for t, _ in tabs])
    cc = pd.concat([c for _, c in tabs])
    keys = ["vaccine.V0", "vaccine.alpha", "vaccine.blunting_b", *by]
    pooled = cc.groupby(keys + ["stratum"]).apply(mh_ve, include_groups=False).unstack("stratum")
    rng = np.random.default_rng(1)
    ci = []
    for k, g in cc.groupby(keys + ["stratum"]):
        # The MH VE is 1 - (sum of per-run numerators) / (sum of denominators), so a resample of runs
        # is a sum over the resampled runs' terms (one row per run here).
        g = g.sort_values(["cell", "seed"])
        # Runs with an empty stratum add nothing.
        n = g[["case_vx", "case_unvx", "ctrl_vx", "ctrl_unvx"]].sum(axis=1).to_numpy(float)
        n[n == 0] = np.inf
        num = (g["case_vx"] * g["ctrl_unvx"]).to_numpy(float) / n
        den = (g["case_unvx"] * g["ctrl_vx"]).to_numpy(float) / n
        idx = np.stack([rng.integers(0, len(g), len(g)) for _ in range(500)])
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = 1 - num[idx].sum(axis=1) / den[idx].sum(axis=1)
        ci.append((*k, np.nanpercentile(boot, 2.5), np.nanpercentile(boot, 97.5)))
    rng_ = pd.DataFrame(ci, columns=keys + ["stratum", "lower", "upper"]).set_index(keys + ["stratum"]).unstack("stratum")
    rng_ = rng_.swaplevel(axis=1)
    # Single case-control studies: each run's own odds ratio.
    t4 = cc[["case_vx", "case_unvx", "ctrl_vx", "ctrl_unvx"]].to_numpy(float)
    t4 = t4 + 0.5 * (t4 == 0).any(axis=1, keepdims=True)
    one = cc[keys + ["stratum"]].assign(ve=1 - t4[:, 0] * t4[:, 3] / (t4[:, 1] * t4[:, 2]))
    one = one.groupby(keys + ["stratum"])["ve"].quantile([0.025, 0.975]).unstack()
    one = one.set_axis(["single_lower", "single_upper"], axis=1).unstack("stratum").swaplevel(axis=1)
    tr = trial.groupby(keys)["ve_pooled"].agg(["mean", "min", "max"])
    runs = pd.concat(runs)
    # A separate random stream for the trial CIs.
    rng = np.random.default_rng(2)
    rows = []
    for k, g in runs.groupby(keys):
        boot = []
        for _, gc in g.groupby("cell"):
            x = gc[TRIAL_COUNTS].to_numpy(float)
            idx = rng.integers(0, len(x), (500, len(x)))
            boot.append(irr_ve(x[idx].sum(axis=1).T))
        boot = np.mean(boot, axis=0)
        x = g[TRIAL_COUNTS].to_numpy(float).T
        x = np.where((x[0] == 0) | (x[2] == 0), x + np.array([[0.5], [0], [0.5], [0]]), x)
        single = irr_ve(x)
        rows.append((*k, *np.percentile(boot, [2.5, 97.5]), *np.percentile(single, [2.5, 97.5])))
    tr = tr.join(pd.DataFrame(rows, columns=keys + ["lower", "upper", "single_lower", "single_upper"])
                 .set_index(keys))
    return pd.concat([tr.add_prefix("trial_"), pooled.add_prefix("cc_"),
                      rng_.set_axis([f"cc_{a}_{b}" for a, b in rng_.columns], axis=1),
                      one.set_axis([f"cc_{a}_{b}" for a, b in one.columns], axis=1)], axis=1).reset_index()


# ---- the worlds ---------------------------------------------------------------------------------------

PLAUSIBLE = lambda c: ~c["label"].str.contains("_obs_c0.7_p0.15_s0.7_", regex=False)  # three plausible settings


def worlds():
    """Run folders and cell filters of each world, on the three plausible observational settings:
    {world: (dirs, keep)}."""
    light = lambda p: (lambda c: PLAUSIBLE(c) & c["label"].str.contains(rf"__light_L[0-9.]+_p{p:g}(?:_o[0-9.]+)?$",
                                                                        regex=True))
    return {
        "main": ([run_dir(n) for n in ("differential-intensity-key", "differential-intensity-rest",
                                       "differential-intensity-extra")],
                 lambda c: PLAUSIBLE(c) & c["label"].str.contains("_hi0.8_", regex=False)),
        "activity": ([run_dir("activity-weights")], PLAUSIBLE),
        "light 0.02": ([run_dir("light-encounters")], light(0.02)),
        "light 0.1": ([run_dir("light-encounters")], light(0.10)),
        "equal": ([run_dir(n) for n in ("equal-intensity-key", "equal-intensity-rest")],
                  lambda c: PLAUSIBLE(c) & c["label"].str.startswith("trial_S_")),
    }


def model_rows(dirs, keep, alpha, v0s, b, window):
    """One vaccine model's pooled trial and case-control VE for each V0, at blunting b over `window`
    days (0: infection at a dose; any window when b is 1), with the groups' mean P_e from cells.csv
    and the agreement class."""
    sel = lambda c: (keep(c) & c["vaccine.V0"].isin(v0s) & (c["vaccine.alpha"] == alpha)
                     & np.isclose(c["vaccine.blunting_b"], b))
    t = pooled_estimates(dirs, sel, by=("vaccine.blunting_window",))
    t = t[(t["vaccine.blunting_window"] == window) | (b == 1.0)].drop_duplicates("vaccine.V0")
    cells = pd.concat([pd.read_csv(os.path.join(d, "cells.csv")) for d in dirs])
    cells = cells[keep(cells) & (cells["vaccine.alpha"] == alpha)]
    t = t.assign(pbar_trial=cells["m_pbar_b_trial_placebo"].mean(),
                 pbar_obs=cells["m_pbar_b_programme_unvaccinated"].mean(),
                 agreement=[agreement(tv, cv) for tv, cv in zip(t["trial_mean"], t["cc_all"])])
    if "m_main_share_inf_light_placebo" in cells:
        t["f_light"] = cells["m_main_share_inf_light_placebo"].mean()
    return t
