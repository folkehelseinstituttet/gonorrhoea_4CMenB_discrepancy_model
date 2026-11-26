"""Summaries of a finished sweep, which the figure and table scripts read.

    python analysis/summarise.py runs/<sweep> [--procs N]

Writes to the run folder:

- cells.csv: per cell, the mean over seeds of every run metric (run_metrics.csv) and the cell's
  stationarity across seeds;
- gogovax_subgroups.csv: the trial's first-diagnosed-episode VE, 1 - IRR, per cell and stratum,
  pooled over seeds (events and person-time summed over seeds by arm), with a Poisson CI, and the
  median and quartiles of the per-seed VE; also contrasts between strata, as GoGoVax reported them;
- cc_tables.csv and cc_pooled.csv: the observational case-control study (NG cases, CT controls),
  one 2 x 2 table per run and stratum, and the Mantel-Haenszel VE over the runs of a cell with a
  95% CI from bootstrap resamples of runs;
- programme_composition.csv: the observational cohort's NG and CT incidence and its share with a
  prior NG diagnosis, against what observational studies report.

The trial outcome is the first diagnosed NG episode in follow-up. An event on follow-up day r
counts if r < Tmax (the run's `tmax` statistic), and person-time runs to the event or to the end of
follow-up.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ngdiscrepancy.output import scenario_stationarity

MANIFEST_ONLY = ("seed", "overrides", "commit", "path")


def manifest(run_dir):
    return pd.read_csv(os.path.join(run_dir, "manifest.csv"))


def cell_params(man):
    """One row per cell with its grid values."""
    params = [c for c in man.columns if c not in MANIFEST_ONLY]
    return man[params].drop_duplicates("cell")


def tmax(cell_dir, seed):
    st = pd.read_csv(os.path.join(cell_dir, f"statistics-{seed}.csv"))
    return float(st.loc[st["variable"] == "tmax", "value"].iloc[0])


# ---- cells.csv ---------------------------------------------------------------------------------

def cells(run_dir):
    man = manifest(run_dir)
    metrics = pd.read_csv(os.path.join(run_dir, "run_metrics.csv"))
    rows = []
    for cell, g in metrics.groupby("cell"):
        ok, drift = scenario_stationarity(g)
        row = {"cell": cell, "drift_ok": ok,
               "worst_drift": drift["drift"].abs().max() if len(drift) else float("nan")}
        num = g.select_dtypes("number").drop(columns=["seed"], errors="ignore")
        row.update({f"m_{k}": v for k, v in num.mean().items()})
        rows.append(row)
    out = pd.DataFrame(rows).merge(cell_params(man), on="cell")
    out.to_csv(os.path.join(run_dir, "cells.csv"), index=False)


# ---- gogovax_subgroups.csv ----------------------------------------------------------------------

# GoGoVax per-protocol first-episode VE (Seib et al. 2026, Table 2 and Figure 3): (VE, lower, upper).
GOGOVAX = {"all": (-0.005, -0.262, 0.199), "prior_diag0": (0.35, -0.52, 0.72),
           "prior_diag1+": (-0.02, -0.30, 0.19)}
# Contrasts as log(IRR_a / IRR_b); GoGoVax: prior diagnosis 0.65 against 1.02.
CONTRASTS = {"prior_diag0_vs_1+": ("prior_diag0", "prior_diag1+", np.log(0.65 / 1.02)),
             "tier_lower_vs_upper": ("tier_lower", "tier_upper", None),
             "at_dose0_vs_1": ("at_dose0", "at_dose1", None),
             "blunt_win0_vs_1+": ("blunt_win0", "blunt_win1+", None)}


def strata(pop):
    prior = pop["prior_ng_diagnoses_18m"].to_numpy()
    bw = pop["prior_ng_infections_blunting_window"].to_numpy()
    return {"all": np.ones(len(pop), dtype=bool),
            "prior_diag0": prior == 0, "prior_diag1+": prior > 0,
            "prior_inf0": pop["prior_ng_infections_18m"].to_numpy() == 0,
            "prior_inf1+": pop["prior_ng_infections_18m"].to_numpy() > 0,
            # The trial's two tiers.
            "tier_lower": pop["tier"].to_numpy() == pop["tier"].min(),
            "tier_upper": pop["tier"].to_numpy() == pop["tier"].max(),
            "at_dose0": pop["ng_infected_at_dose"].to_numpy() == 0,
            "at_dose1": pop["ng_infected_at_dose"].to_numpy() == 1,
            "blunt_win0": bw == 0, "blunt_win1+": bw > 0}


def counts(pop, Tmax):
    """Events and person-time by arm in each stratum."""
    t = pop["time_infected"].to_numpy()
    event, pt = t < Tmax, np.minimum(t, Tmax - 1)
    vacc = pop["time_vaccinated"].to_numpy() < Tmax
    rows = []
    for name, s in strata(pop).items():
        rows.append(dict(stratum=name, n=int(s.sum()),
                         ev_v=int(event[s & vacc].sum()), pt_v=float(pt[s & vacc].sum()),
                         ev_u=int(event[s & ~vacc].sum()), pt_u=float(pt[s & ~vacc].sum())))
    return rows


def log_irr(ev_v, pt_v, ev_u, pt_u):
    """Log rate ratio, with 0.5 added to both arms' events when one has none."""
    if pt_v <= 0 or pt_u <= 0:
        return np.nan
    if ev_v == 0 or ev_u == 0:
        ev_v, ev_u = ev_v + 0.5, ev_u + 0.5
    return np.log((ev_v / pt_v) / (ev_u / pt_u))


def cell_counts(run_dir, cell, seeds):
    rows = []
    for seed in seeds:
        d = os.path.join(run_dir, cell)
        pop = pd.read_csv(os.path.join(d, f"pop_trial-main_{seed}.csv"))
        for r in counts(pop, tmax(d, seed)):
            rows.append(dict(cell=cell, seed=seed, **r))
    return rows


def summarise_trials(c):
    per_seed = c.assign(log_irr=[log_irr(*x) for x in c[["ev_v", "pt_v", "ev_u", "pt_u"]].to_numpy()])
    out = []
    for (cell, stratum), g in per_seed.groupby(["cell", "stratum"], sort=False):
        a, b = g["ev_v"].sum(), g["ev_u"].sum()
        irr = (a / g["pt_v"].sum()) / (b / g["pt_u"].sum()) if a > 0 and b > 0 else np.nan
        se = np.sqrt(1 / a + 1 / b) if a > 0 and b > 0 else np.nan
        ve_seed = 1 - np.exp(g["log_irr"])
        out.append(dict(cell=cell, stratum=stratum, n_seeds=len(g), n_per_trial=g["n"].mean(),
                        events_per_trial=(g["ev_v"] + g["ev_u"]).mean(), events_vax=a, events_unvax=b,
                        ve_pooled=1 - irr, ve_pooled_lower=1 - irr * np.exp(1.96 * se),
                        ve_pooled_upper=1 - irr * np.exp(-1.96 * se),
                        ve_seed_median=ve_seed.median(), ve_seed_q25=ve_seed.quantile(0.25),
                        ve_seed_q75=ve_seed.quantile(0.75),
                        gogovax_ve=GOGOVAX.get(stratum, (np.nan,) * 3)[0],
                        gogovax_lower=GOGOVAX.get(stratum, (np.nan,) * 3)[1],
                        gogovax_upper=GOGOVAX.get(stratum, (np.nan,) * 3)[2]))
    res = pd.DataFrame(out)
    # Per-seed contrasts: the split a GoGoVax-sized trial would see.
    wide = per_seed.pivot_table(index=["cell", "seed"], columns="stratum", values="log_irr")
    con = []
    for name, (a, b, observed) in CONTRASTS.items():
        d = (wide[a] - wide[b]).groupby("cell")
        for cell, x in d:
            x = x.dropna()
            con.append(dict(cell=cell, stratum=name, n_seeds=len(x),
                            irr_ratio_seed_median=np.exp(x.median()),
                            share_as_large_as_gogovax=(x <= observed).mean() if observed is not None else np.nan))
    return pd.concat([res, pd.DataFrame(con)], ignore_index=True)


def trial_subgroups(run_dir):
    man = manifest(run_dir)
    rows = []
    for cell, g in man.groupby("cell"):
        rows += cell_counts(run_dir, cell, g["seed"].tolist())
    res = summarise_trials(pd.DataFrame(rows))
    params = [c for c in man.columns if c not in ("cell", *MANIFEST_ONLY)]
    res = res.merge(man.groupby("cell")[params].first().reset_index(), on="cell")
    res.to_csv(os.path.join(run_dir, "gogovax_subgroups.csv"), index=False)


# ---- cc_tables.csv, cc_pooled.csv ----------------------------------------------------------------

N_BOOT = 500
CC_STRATA = ("all", "prior_diag_12m_0", "prior_diag_12m_1+")


def cell_tables(cell_dir):
    """Each person's first record with NG or CT: a case if NG-positive and a CT control otherwise,
    crossed with vaccination; also by an NG diagnosis in the year before dose 1."""
    cell = os.path.basename(cell_dir)
    seeds = pd.read_csv(os.path.join(os.path.dirname(cell_dir), "manifest.csv")).query("cell == @cell")["seed"]
    out = []
    for seed in seeds:
        rec = pd.read_csv(os.path.join(cell_dir, f"records_programme_{seed}.csv"))
        pop = pd.read_csv(os.path.join(cell_dir, f"pop_programme_{seed}.csv.gz"),
                          usecols=["id", "prior_ng_diagnoses_12m"])
        r = rec[(rec["ng"] == 1) | (rec["ct"] == 1)].sort_values(["id", "time_of_test"]).drop_duplicates("id")
        prior = (r["id"].map(pop.set_index("id")["prior_ng_diagnoses_12m"]) > 0).to_numpy()
        case, vx = r["ng"].to_numpy() == 1, r["vaccinated"].to_numpy() == 1
        for st, m in zip(CC_STRATA, (np.ones(len(r), bool), ~prior, prior)):
            out.append(dict(cell=cell, seed=seed, stratum=st, case_vx=int((case & vx & m).sum()),
                            case_unvx=int((case & ~vx & m).sum()), ctrl_vx=int((~case & vx & m).sum()),
                            ctrl_unvx=int((~case & ~vx & m).sum())))
    return out


def mh_or(t):
    """Mantel-Haenszel odds ratio over the rows of t (case_vx, case_unvx, ctrl_vx, ctrl_unvx)."""
    n = t.sum(axis=1)
    n[n == 0] = 1
    den = (t[:, 1] * t[:, 2] / n).sum()
    return (t[:, 0] * t[:, 3] / n).sum() / den if den > 0 else np.nan


def case_control(run_dir, procs):
    man = manifest(run_dir)
    cell_dirs = [os.path.join(run_dir, c) for c in sorted(man["cell"].unique())]
    with Pool(procs) as p:
        tab = pd.DataFrame(sum(p.map(cell_tables, cell_dirs), []))
    tab.to_csv(os.path.join(run_dir, "cc_tables.csv"), index=False)
    rng = np.random.default_rng(1)
    rows = []
    for (cell, st), g in tab.groupby(["cell", "stratum"], sort=False):
        t = g[["case_vx", "case_unvx", "ctrl_vx", "ctrl_unvx"]].to_numpy(float)
        boot = [mh_or(t[rng.integers(0, len(t), len(t))]) for _ in range(N_BOOT)]
        rows.append(dict(cell=cell, stratum=st, n_seeds=len(t), ve=1 - mh_or(t),
                         ve_lower=1 - np.nanpercentile(boot, 97.5), ve_upper=1 - np.nanpercentile(boot, 2.5),
                         cases_per_run=t[:, :2].sum() / len(t), controls_per_run=t[:, 2:].sum() / len(t)))
    res = pd.DataFrame(rows).merge(cell_params(man), on="cell")
    res.to_csv(os.path.join(run_dir, "cc_pooled.csv"), index=False)


# ---- programme_composition.csv ---------------------------------------------------------------------

# Bruxvoort et al. 2023 (MenACWY recipients, Kaiser Southern California): diagnosed incidence 0.52
# per 100 PY; 0.36% of the cohort and 11% (33 of 295) of cases with gonorrhoea in the prior year.
TARGETS = dict(inc_diag=0.52, cohort_prior_diag_12m=0.0036, cases_prior_diag_12m=0.11)


def composition_rows(run_dir, cell, seed):
    d = os.path.join(run_dir, cell)
    Tmax = tmax(d, seed)
    pop = pd.read_csv(os.path.join(d, f"pop_programme_{seed}.csv.gz"))
    t = pop["time_infected"].to_numpy()
    case = t < Tmax
    u = pop["time_vaccinated"].to_numpy() >= Tmax
    pt_u = np.minimum(t, Tmax - 1)[u].sum()
    t_true = pop["time_first_infection_true"].to_numpy()
    tc = pop["time_first_ct_diag"].to_numpy()
    prior12 = pop["prior_ng_diagnoses_12m"].to_numpy() > 0
    inf18 = pop["prior_ng_infections_18m"].to_numpy() > 0
    return dict(cell=cell, seed=seed, n=len(pop), ev_u=int(case[u].sum()), pt_u=float(pt_u),
                ev_true_u=int((t_true < Tmax)[u].sum()), pt_true_u=float(np.minimum(t_true, Tmax - 1)[u].sum()),
                ev_ct_u=int((tc < Tmax)[u].sum()), pt_ct_u=float(np.minimum(tc, Tmax - 1)[u].sum()),
                cases=int(case.sum()), ct_only=int(((tc < Tmax) & ~case).sum()),
                n_prior12=int(prior12.sum()), n_inf18=int(inf18.sum()),
                cases_prior12=int((case & prior12).sum()), cases_inf18=int((case & inf18).sum()))


def composition(run_dir):
    man = manifest(run_dir)
    # Runs that failed (the sweep reports and skips them) have no output
    done = man.merge(pd.read_csv(os.path.join(run_dir, "run_metrics.csv"))[["cell", "seed"]], on=["cell", "seed"])
    rows = pd.DataFrame([composition_rows(run_dir, r["path"], r["seed"]) for _, r in done.iterrows()])
    g = rows.groupby("cell").sum(numeric_only=True)
    res = pd.DataFrame({
        "n_seeds": rows.groupby("cell").size(),
        "inc_diag": 36525 * g["ev_u"] / g["pt_u"],
        "inc_true": 36525 * g["ev_true_u"] / g["pt_true_u"],
        "inc_ct_diag": 36525 * g["ev_ct_u"] / g["pt_ct_u"],
        "cohort_prior_diag_12m": g["n_prior12"] / g["n"],
        "cases_prior_diag_12m": g["cases_prior12"] / g["cases"],
        "cohort_prior_inf_18m": g["n_inf18"] / g["n"],
        "cases_prior_inf_18m": g["cases_inf18"] / g["cases"],
        "cases_per_run": g["cases"] / rows.groupby("cell").size(),
        "ct_only_controls_per_run": g["ct_only"] / rows.groupby("cell").size(),
    }).reset_index()
    res = res.merge(cell_params(man), on="cell")
    for k, v in TARGETS.items():
        res[f"target_{k}"] = v
    res.to_csv(os.path.join(run_dir, "programme_composition.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    cells(args.run_dir)
    first = os.path.join(args.run_dir, manifest(args.run_dir)["path"].iloc[0])
    if any(f.startswith("pop_trial-main_") for f in os.listdir(first)):
        trial_subgroups(args.run_dir)
    if any(f.startswith("records_programme_") for f in os.listdir(first)):
        case_control(args.run_dir, args.procs)
        composition(args.run_dir)
    print("summarised", args.run_dir)


if __name__ == "__main__":
    main()
