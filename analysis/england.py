"""The England-like programme: per-run outcomes, their summaries, and Figure 3.

    python analysis/england.py runs/<england sweep> [--procs N] [--stage2-only]

For each of the sweeps england-programme, england-equal-intensity and england-activity-weights;
england-programme last, since its Figure 3 also reads england-equal-intensity's summaries.

Stage 1, per run (written beside the manifest, one file per table):
- england_incidence.csv: NG infections (true) and diagnoses per quarter since the programme's start,
  by group: tiers 6-7 (eligible on partner numbers), tiers 4-5 (other GBMSM), the observational
  group. Quarters are 91 days; quarter 0 starts on the programme's first day.
- england_coverage.csv: share of tiers 6-7 with dose 1 and dose 2 by the end of each quarter.
- england_mh.csv: Mantel-Haenszel components for UKHSA's VE designs, protected (from 28 days after
  dose 2) against unvaccinated person-time or tests, by subgroup. Partial person-time (between dose
  1 and protection) is left out. The cohort is everyone in the programme's population from their
  first eligible sexual-health visit on or after the programme's start, followed to the end of the
  run; outcomes are NG-positive visits after entry.
  - cohort: rate ratio, strata quarter x tier x time since entry;
  - tnd: test-negative case-control, cases NG-positive visits, controls NG-negative background tests,
    strata 14-day period x tier x time since entry;
  - ctc: case-control with CT controls (CT-positive, NG-negative visits), same strata.
  Subgroups are fixed at entry (for acceptors, entry is the visit of dose 1): eligibility route
  (partner numbers only, or an STI in the past year), NG detected at the entry visit, an NG
  diagnosis in the year before it. MH components add across seeds, so a cell's estimate pools its
  runs with seed as a further stratum.

Stage 2: england_summary/ in the run folder: impact by quarter against the paired null runs (same
seeds), VE by design and subgroup, year-3 impact measures, and coverage. For england-programme,
also Figure 3 (output/figure3/).
"""

import argparse
import os
from multiprocessing import Pool

import matplotlib.lines
import numpy as np
import pandas as pd

from common import GRID, INK, MUTED, OBS_RANGE, plt, run_dir, save

SCRIPT = "analysis/england.py"
Q = 91  # days per quarter
PERIOD = 14  # matching window of the test-negative designs (UKHSA: for example 2 weeks)
PRE_QUARTERS = 4
# Time since cohort entry (days), a matching variable: risk is high just after a treated infection
# (an untreated steady partner reinfects), and protected person-time cannot start until 56 days
# after entry, so without it the comparison favours the vaccinated even with a null vaccine.
TSE_BANDS = [0, 30, 60, 90, 180, 365, 730, 10**6]
NEVER = 99999


def _read(d, name, seed, gz=False):
    return pd.read_csv(os.path.join(d, f"{name}_{seed}.csv" + (".gz" if gz else "")))


def incidence(ep, ro, trial_ids, T_e, horizon, n_by_group):
    """NG infections and diagnoses per quarter by group (days relative to the programme's start)."""
    gmap = pd.Series(np.where(ro["tier"] >= 6, "tiers_6_7", "tiers_4_5"), index=ro["id"])
    ng = ep[ep["pathogen"] == "ng"]
    grp = gmap.reindex(ng["id"]).to_numpy()
    grp = np.where(pd.isna(grp), np.where(ng["id"].isin(trial_ids), "trial", "obs"), grp)
    rows = []
    for kind, t in (("infections", ng["t_infected"] - T_e), ("diagnoses", np.where(ng["diagnosed"], ng["t_end"] - T_e, np.nan))):
        q = np.floor(np.asarray(t, dtype=float) / Q)
        ok = (q >= -PRE_QUARTERS) & (q < horizon // Q)
        df = pd.DataFrame({"group": grp[ok], "quarter": q[ok].astype(int)})
        c = df.groupby(["group", "quarter"]).size()
        for g, n in n_by_group.items():
            for qq in range(-PRE_QUARTERS, horizon // Q):
                rows.append(dict(kind=kind, group=g, quarter=qq, events=int(c.get((g, qq), 0)), n=n,
                                 rate_per100py=100 * c.get((g, qq), 0) / (n * Q / 365.25)))
    return pd.DataFrame(rows)


def coverage(ro, horizon):
    p = ro[ro["partner_tier"] == 1]
    return pd.DataFrame([dict(quarter=q, dose1=float((p["t_dose1"] < (q + 1) * Q).mean()),
                              dose2=float((p["t_dose2"] < (q + 1) * Q).mean()))
                         for q in range(horizon // Q)])


def cohort_entry(vi, ro):
    """Each population member's first eligible sexual-health visit on or after day 0, with the
    subgroup variables at it. Eligibility is reconstructed from the visit log as the model applies
    it: partner tier, or an NG or CT diagnosis in the 365 days up to and including the visit."""
    partner = pd.Series(ro["partner_tier"].to_numpy() == 1, index=ro["id"])
    v = vi[vi["id"].isin(ro["id"])].sort_values(["id", "day"]).reset_index(drop=True)
    pos = (v["ng"] == 1) | (v["ct"] == 1)
    v["last_pos"] = v["day"].where(pos).groupby(v["id"]).ffill()
    v["last_ng_before"] = v["day"].where(v["ng"] == 1).groupby(v["id"]).shift().groupby(v["id"]).ffill()
    shs = v["route"].isin(["background_test", "symptomatic"])
    sti = (v["day"] - v["last_pos"]) <= 365
    v["partner"] = partner.reindex(v["id"]).to_numpy()
    elig = shs & (v["day"] >= 0) & (v["partner"] | sti)
    e = v[elig].drop_duplicates("id", keep="first").reset_index(drop=True)  # the entry row itself
    e["elig_route"] = np.where(((e["day"] - e["last_pos"]) <= 365), "sti", "partner_only")
    e["ng_at_entry"] = e["ng"].astype(int)
    e["prior_ng_12m"] = ((e["day"] - e["last_ng_before"]) <= 365).astype(int)
    return e[["id", "day", "elig_route", "ng_at_entry", "prior_ng_12m"]].rename(columns={"day": "entry"}), v


SUBGROUPS = [("all", None, "all"), ("route", "elig_route", "partner_only"), ("route", "elig_route", "sti"),
             ("ng_at_entry", "ng_at_entry", 0), ("ng_at_entry", "ng_at_entry", 1),
             ("prior_ng_12m", "prior_ng_12m", 0), ("prior_ng_12m", "prior_ng_12m", 1)]


def _status(day, d1, prot):
    return np.where(day < d1, "u", np.where(day < prot, "p", "v"))


def mh_components(ro, vi, horizon):
    """Mantel-Haenszel sums for the cohort rate ratio and the two case-control odds ratios."""
    entry, v = cohort_entry(vi, ro)
    c = entry.merge(ro[["id", "tier", "t_dose1", "t_protection"]], on="id")
    end = horizon
    # Person-time by status x quarter: unvaccinated [entry+1, d1), protected [prot, end).
    pt_rows = []
    for name, lo, hi in (("u", c["entry"] + 1, np.minimum(c["t_dose1"], end)),
                         ("v", np.maximum(c["t_protection"], c["entry"] + 1), np.full(len(c), end))):
        lo, hi = np.asarray(lo), np.asarray(hi)
        ent = c["entry"].to_numpy()
        for q in range(horizon // Q + 1):
            a, b = q * Q, min((q + 1) * Q, end)
            for k in range(len(TSE_BANDS) - 1):
                l2 = np.maximum(np.maximum(lo, a), ent + TSE_BANDS[k])
                h2 = np.minimum(np.minimum(hi, b), ent + TSE_BANDS[k + 1])
                pt = np.clip(h2 - l2, 0, None)
                pt_rows.append(pd.DataFrame({"id": c["id"], "status": name, "quarter": q, "tse": k, "pt": pt}))
    pt = pd.concat(pt_rows).merge(c.drop(columns=["t_dose1", "t_protection"]), on="id")
    pt = pt[pt["pt"] > 0]
    tests = v.merge(c, on="id")
    tests = tests[(tests["day"] > tests["entry"]) & (tests["day"] < end)
                  & tests["route"].isin(["background_test", "symptomatic"])].copy()
    tests["status"] = _status(tests["day"].to_numpy(), tests["t_dose1"].to_numpy(), tests["t_protection"].to_numpy())
    tests["quarter"] = tests["day"] // Q
    tests["period"] = tests["day"] // PERIOD
    tests["tse"] = np.searchsorted(TSE_BANDS, (tests["day"] - tests["entry"]).to_numpy(), side="right") - 1
    tests = tests[tests["status"] != "p"]
    rows = []
    for sub, col, val in SUBGROUPS:
        sel_pt = pt if col is None else pt[pt[col] == val]
        sel_t = tests if col is None else tests[tests[col] == val]
        # Cohort: events = NG-positive visits.
        ev = sel_t[sel_t["ng"] == 1].groupby(["quarter", "tier", "tse", "status"]).size().unstack(fill_value=0) \
            .reindex(columns=["u", "v"], fill_value=0)
        ptq = sel_pt.groupby(["quarter", "tier", "tse", "status"])["pt"].sum().unstack(fill_value=0.0) \
            .reindex(columns=["u", "v"], fill_value=0.0)
        tab = ptq.join(ev, lsuffix="_pt", rsuffix="_ev", how="outer").fillna(0)
        for s in ("u_pt", "v_pt", "u_ev", "v_ev"):
            if s not in tab:
                tab[s] = 0.0
        T = tab["u_pt"] + tab["v_pt"]
        ok = T > 0
        num = (tab["v_ev"] * tab["u_pt"] / T)[ok].sum()
        den = (tab["u_ev"] * tab["v_pt"] / T)[ok].sum()
        rows.append(dict(design="cohort", subgroup=sub, value=str(val), num=num, den=den,
                         cases_v=tab["v_ev"].sum(), cases_u=tab["u_ev"].sum(),
                         ctrl_v=tab["v_pt"].sum() / 365.25, ctrl_u=tab["u_pt"].sum() / 365.25))
        for design, ctrl in (("tnd", (sel_t["ng"] == 0) & (sel_t["route"] == "background_test")),
                             ("ctc", (sel_t["ng"] == 0) & (sel_t["ct"] == 1))):
            case = sel_t["ng"] == 1
            d = sel_t[case | ctrl].assign(case=case[case | ctrl].astype(int))
            g = d.groupby(["period", "tier", "tse", "case", "status"]).size().unstack(["case", "status"], fill_value=0)
            for k in ((1, "v"), (1, "u"), (0, "v"), (0, "u")):
                if k not in g:
                    g[k] = 0
            a, b, cc, dd = g[(1, "v")], g[(1, "u")], g[(0, "v")], g[(0, "u")]
            n = a + b + cc + dd
            ok = n > 0
            rows.append(dict(design=design, subgroup=sub, value=str(val), num=(a * dd / n)[ok].sum(),
                             den=(b * cc / n)[ok].sum(), cases_v=a.sum(), cases_u=b.sum(),
                             ctrl_v=cc.sum(), ctrl_u=dd.sum()))
    return pd.DataFrame(rows)


def extract(task):
    rd, row = task
    d, seed = os.path.join(rd, row["path"]), int(row["seed"])
    st = pd.read_csv(os.path.join(d, f"statistics-{seed}.csv")).set_index("variable")["value"]
    T_e, horizon = int(float(st["t_enrolment"])), int(float(st["t_end"]) - float(st["t_enrolment"]))
    ep = _read(d, "episodes", seed)
    ro, vi = _read(d, "rollout", seed, gz=True), _read(d, "visits", seed, gz=True)
    trial = _read(d, "pop_trial-main", seed)
    prev = _read(d, "prevalence", seed)
    n_tier = prev.groupby("tier")["n"].first()
    n_by_group = {"tiers_6_7": int((ro["tier"] >= 6).sum()), "tiers_4_5": int((ro["tier"] < 6).sum()),
                  "obs": int(n_tier[n_tier.index < 4].sum())}
    key = dict(cell=row["cell"], seed=seed, label=row["label"])
    inc = incidence(ep, ro, set(trial["id"]), T_e, horizon, n_by_group).assign(**key)
    cov = coverage(ro, horizon).assign(**key)
    mh = mh_components(ro, vi, horizon).assign(**key)
    return inc, cov, mh


def stage1(rd, procs):
    man = pd.read_csv(os.path.join(rd, "manifest.csv"))
    tasks = [(rd, r) for r in man.to_dict("records")]
    with Pool(procs) as p:
        res = p.map(extract, tasks, chunksize=1)
    for i, name in enumerate(("incidence", "coverage", "mh")):
        pd.concat([r[i] for r in res]).to_csv(os.path.join(rd, f"england_{name}.csv"), index=False)


def split_label(df):
    parts = df["label"].str.split("|", n=1)
    # "null" would read back from CSV as missing, so the null vaccine is "null_vaccine" from here on.
    ws, vaccine = parts.str[0], parts.str[1].replace("null", "null_vaccine")
    # Worlds with activity weights are named by κ, the others by intensity.
    kappa = ws.str.extract(r"__act_k([0-9.]+)_s")[0]
    world = np.where(kappa.notna(), "k" + kappa.fillna(""),
                     np.where(ws.str.startswith("trial_D"), "differential", "equal"))
    return df.assign(world=world,
                     setting=ws.str.extract(r"__obs_c0\.7_(p[\d.]+_s[\d.]+)_eff")[0], vaccine=vaccine)


def stage2(rd):
    inc = split_label(pd.read_csv(os.path.join(rd, "england_incidence.csv")))
    cov = split_label(pd.read_csv(os.path.join(rd, "england_coverage.csv")))
    mh = split_label(pd.read_csv(os.path.join(rd, "england_mh.csv"), dtype={"value": str}))
    rm = split_label(pd.read_csv(os.path.join(rd, "run_metrics.csv")).merge(
        pd.read_csv(os.path.join(rd, "manifest.csv"))[["cell", "seed", "label"]], on=["cell", "seed"]))

    # Paired impact: each vaccine run against the null run of the same world, setting and seed.
    keys = ["world", "setting", "seed", "kind", "group", "quarter"]
    null = inc[inc["vaccine"] == "null_vaccine"].set_index(keys)["events"]
    vx = inc[inc["vaccine"] != "null_vaccine"].copy()
    vx["null_events"] = null.reindex(pd.MultiIndex.from_frame(vx[keys])).to_numpy()
    imp = (vx.groupby(["world", "vaccine", "kind", "group", "quarter"])[["events", "null_events"]].sum()
           .assign(ratio=lambda x: x["events"] / x["null_events"]).reset_index())

    # VE: pooled Mantel-Haenszel over seeds (and settings), 1 - ratio.
    ve = (mh.groupby(["world", "vaccine", "design", "subgroup", "value"])
          [["num", "den", "cases_v", "cases_u", "ctrl_v", "ctrl_u"]].sum().reset_index())
    ve["ve"] = 1 - ve["num"] / ve["den"]
    # Spread of single runs: one run is a small England; report the SD of per-run estimates.
    per = mh.assign(ve=1 - mh["num"] / mh["den"])
    sd = per.groupby(["world", "vaccine", "design", "subgroup", "value"])["ve"].std().rename("ve_sd_run")
    ve = ve.merge(sd.reset_index(), on=["world", "vaccine", "design", "subgroup", "value"])

    # The embedded trial (IRR on first diagnosis, pooled over seeds).
    tr = rm.groupby(["world", "vaccine"])[["main_diag_ev_u", "main_diag_pt_u", "main_diag_ev_v", "main_diag_pt_v"]].sum()
    tr["ve"] = 1 - (tr["main_diag_ev_v"] / tr["main_diag_pt_v"]) / (tr["main_diag_ev_u"] / tr["main_diag_pt_u"])
    trial = tr.reset_index()[["world", "vaccine", "ve"]].assign(design="trial", subgroup="all", value="all")

    # UKHSA-style impact estimates in year 3 (quarters 8-11) against the year before the start.
    def yr(df, q0, q1):
        return df[(df["quarter"] >= q0) & (df["quarter"] < q1)].groupby(["world", "vaccine", "setting", "seed", "group"])["events"].sum()
    dg = inc[inc["kind"] == "diagnoses"]
    post, pre = yr(dg, 8, 12), yr(dg, -4, 0)
    rr = (post / pre).unstack("group")
    did = (rr["tiers_6_7"] / rr["tiers_4_5"]).groupby(["world", "vaccine"]).mean().rename("did_ratio")
    true3 = imp[(imp["kind"] == "diagnoses") & (imp["group"] == "tiers_6_7") & imp["quarter"].between(8, 11)] \
        .groupby(["world", "vaccine"])[["events", "null_events"]].sum()
    true3 = (true3["events"] / true3["null_events"]).rename("true_ratio_y3")
    cov3 = cov[cov["quarter"].between(8, 11)].groupby(["world", "vaccine"])["dose2"].mean().rename("dose2_coverage_y3")
    impact = pd.concat([true3, did, cov3], axis=1).reset_index()
    impact["backcalc_ve"] = (1 - impact["true_ratio_y3"]) / impact["dose2_coverage_y3"]

    out = os.path.join(rd, "england_summary")
    os.makedirs(out, exist_ok=True)
    imp.to_csv(os.path.join(out, "impact_by_quarter.csv"), index=False)
    pd.concat([ve, trial]).to_csv(os.path.join(out, "ve.csv"), index=False)
    impact.to_csv(os.path.join(out, "impact_year3.csv"), index=False)
    cov.groupby(["world", "vaccine", "quarter"])[["dose1", "dose2"]].mean().reset_index().to_csv(
        os.path.join(out, "coverage.csv"), index=False)
    return imp, pd.concat([ve, trial]), impact, cov


SCEN = [  # (world, vaccine, label, colour, linestyle). Labels name the vaccine model and the world, which
    # carries the heterogeneity in exposure intensity
    ("differential", "leaky0.5", "No blunting (differential intensity, leaky 0.5)", "#0072B2", "-"),
    ("differential", "leaky0.5_b0_dose", "Blunting at a dose (differential intensity, leaky 0.5)", "#56B4E9", "-"),
    ("differential", "leaky0.6_b0_12m", "Blunting over 12 months (differential intensity, leaky 0.6)", "#009E73", "-"),
    ("equal", "leaky0.5_b0_12m", "Blunting over 12 months (equal intensity, leaky 0.5)", "#D55E00", "-"),
    ("differential", "leaky0.5_wane3y", "No blunting, waning (differential intensity, leaky 0.5, mean 3 years)", "#0072B2", ":"),
    ("differential", "leaky0.5_b0_dose_wane3y", "Blunting at a dose, waning (differential intensity, leaky 0.5, mean 3 years)", "#56B4E9", ":"),
    ("equal", "leaky0.5_b0_12m_wane3y", "Blunting over 12 months, waning (equal intensity, leaky 0.5)", "#D55E00", ":"),
]
NULL_COLOUR = "#999999"
# The activity-weights world (κ 0.5): the differential-intensity rows with within-tier heterogeneity
# (Table S4).
KAPPA_RUN = run_dir("england-activity-weights")
KAPPA_WORLD = "k0.5"
# The equal-intensity worlds with blunting over 12 months on the three plausible settings, in place of
# england-programme's 18-month rows.
EQUAL_RUN = run_dir("england-equal-intensity")


def summary_tables(rd):
    d = os.path.join(rd, "england_summary")
    return (pd.read_csv(os.path.join(d, "impact_by_quarter.csv")),
            pd.read_csv(os.path.join(d, "ve.csv"), dtype={"value": str}),
            pd.read_csv(os.path.join(d, "impact_year3.csv")))
DESIGNS = [("trial", "Embedded trial (IRR)", "D"), ("cohort", "Cohort (MH rate ratio)", "o"),
           ("tnd", "Test-negative", "^"), ("ctc", "CT controls", "s")]
SUBS = [("route", "partner_only", "Eligible on partner\nnumbers only"), ("route", "sti", "STI in the past year"),
        ("ng_at_entry", "0", "No NG at the\nvaccination visit"), ("ng_at_entry", "1", "NG at the\nvaccination visit"),
        ("prior_ng_12m", "0", "No NG diagnosis in\nthe year before"), ("prior_ng_12m", "1", "NG diagnosis in\nthe year before")]


def figure(rd, imp, ve, impact, cov):
    """Figure 3: the four vaccine models that stand for the hypotheses, with the null vaccine. The
    equal-intensity rows come from england-equal-intensity (blunting over 12 months)."""
    eq = summary_tables(EQUAL_RUN)
    imp, ve, impact = (pd.concat([a[a["world"] != "equal"], e], ignore_index=True)
                       for a, e in zip((imp, ve, impact), eq))
    scen = [s for s in SCEN if s[4] == "-"]
    fig = plt.figure(figsize=(7.4, 9.0))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 0.14, 0.42, 1.25], hspace=0.5)
    top, bottom = gs[0].subgridspec(1, 2, wspace=0.25), gs[3].subgridspec(1, 2, wspace=0.95)
    axA, axB = fig.add_subplot(top[0]), fig.add_subplot(top[1], sharey=None)
    axL = fig.add_subplot(gs[1])
    axCov = fig.add_subplot(gs[2])
    axC, axD = fig.add_subplot(bottom[0]), fig.add_subplot(bottom[1])
    months = lambda q: (q + 0.5) * Q / 30.44  # quarter midpoint, months since August 2025
    handles = []
    for world, vac, lab, col, ls in scen:
        for ax, group in ((axA, "tiers_6_7"), (axB, "tiers_4_5")):
            sel = lambda w: imp[(imp["world"] == w) & (imp["vaccine"] == vac) & (imp["kind"] == "diagnoses")
                                & (imp["group"] == group) & (imp["quarter"] >= 0)]
            d = sel(world)
            h, = ax.plot(months(d["quarter"]), d["ratio"], color=col, ls=ls, marker="o", ms=2.5, lw=1.3, label=lab)
        handles.append(h)
    for ax, title in ((axA, "A. GBMSM eligible on partner numbers"), (axB, "B. Other GBMSM")):
        ax.axhline(1, color=MUTED, lw=0.8)
        ax.set_ylim(0.35, 1.05)
        ax.set_xlim(0, 36)
        ax.set_xticks(range(0, 37, 12))
        ax.set_xlabel("Months since August 2025")
        ax.set_title(title, loc="left", fontsize=8.5)
    axA.set_ylabel("NG diagnoses relative to\nno programme (same seeds)")
    axL.axis("off")
    axL.legend(handles=handles, fontsize=6.5, ncol=2, loc="center", handlelength=2.5)

    c = cov[(cov["world"] == "differential") & (cov["vaccine"] == "leaky0.5")].groupby("quarter")[["dose1", "dose2"]].mean()
    axCov.plot(months(c.index), c["dose1"], color=INK, label="Dose 1")
    axCov.plot(months(c.index), c["dose2"], color=INK, ls="--", label="Dose 2")
    axCov.plot([5], [0.41], marker="*", color=INK, ms=8, ls="none", label="England: 41% with dose 1 (self-reported, November–December 2025)")
    axCov.set_ylabel("Share of tiers\neligible on partners")
    axCov.set_xlabel("Months since the programme began (August 2025)")
    axCov.set_ylim(0, 0.75)
    axCov.set_xlim(0, 36)
    axCov.set_xticks(range(0, 37, 6))
    axCov.legend(fontsize=6.5, loc="lower right")
    axCov.set_title("C. Coverage among GBMSM eligible on partner numbers", loc="left", fontsize=8.5)

    # D: what each design reads, overall; the null vaccine as the reference row (estimator bias).
    rows = []  # (world, vaccine, label, colour, open marker)
    for world, vac, lab, col, ls in [s for s in SCEN if s[4] == "-"] + [
            (w, "null_vaccine", f"Null vaccine ({'differential intensity' if w == 'differential' else 'equal intensity'})",
             NULL_COLOUR, "-") for w in ("differential", "equal")]:
        rows.append((world, vac, lab.replace(" (", "\n(", 1), col, False))
    for i, (world, vac, lab, col, hollow) in enumerate(rows):
        for j, (des, dlab, mk) in enumerate(DESIGNS):
            r = ve[(ve["world"] == world) & (ve["vaccine"] == vac) & (ve["design"] == des) & (ve["subgroup"] == "all")]
            if len(r) and not (vac == "null_vaccine" and des == "trial"):
                axC.plot(r["ve"].iloc[0], i + (j - 1.5) * 0.18, marker=mk, color=col, mfc="white" if hollow else col,
                         ms=4, ls="none")
    axC.axvspan(*OBS_RANGE, color=GRID, zorder=0)
    axC.text(sum(OBS_RANGE) / 2, -0.5, "pooled\ncase-control\nstudies", ha="center", va="top",
             fontsize=6, color=MUTED)
    axC.set_yticks(range(len(rows)))
    axC.set_yticklabels([r[2] for r in rows], fontsize=6)
    for t, r in zip(axC.get_yticklabels(), rows):
        if r[4]:
            t.set_color(MUTED)
    axC.set_ylim(len(rows) - 0.4, -0.6)
    axC.axvline(0, color=MUTED, lw=0.8)
    axC.set_xlim(-0.15, 0.6)
    axC.set_xlabel("VE (1 − ratio)")
    axC.set_title("D. Two-dose VE by study design", loc="left", fontsize=8.5)
    hs = [matplotlib.lines.Line2D([], [], marker=m, color=INK, ls="none", ms=4, label=l) for _, l, m in DESIGNS]
    axC.legend(handles=hs, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.0))

    # E: test-negative VE by subgroup.
    for k in range(0, len(SUBS), 2):
        axD.axhspan(k - 0.5, k + 1.5, color="#f4f4f4" if (k // 2) % 2 == 0 else "white", zorder=0, lw=0)
    for i, (world, vac, lab, col, hollow) in enumerate(rows):
        for k, (sub, val, slab) in enumerate(SUBS):
            r = ve[(ve["world"] == world) & (ve["vaccine"] == vac) & (ve["design"] == "tnd")
                   & (ve["subgroup"] == sub) & (ve["value"] == val)]
            if len(r):
                axD.plot(r["ve"].iloc[0], k + (i - (len(rows) - 1) / 2) * 0.12, marker="^", color=col,
                         mfc="white" if hollow else col, ms=3 if vac == "null_vaccine" else 4, ls="none")
    axD.set_yticks(range(len(SUBS)))
    axD.set_yticklabels([s[2] for s in SUBS], fontsize=6)
    axD.set_ylim(len(SUBS) - 0.5, -0.5)
    axD.axvline(0, color=MUTED, lw=0.8)
    axD.set_xlim(-0.15, 0.45)
    axD.set_xlabel("Test-negative VE")
    axD.grid(axis="y", visible=False)
    axD.set_title("E. Test-negative VE by subgroup", loc="left", fontsize=8.5)
    data = ve.merge(impact, on=["world", "vaccine"], how="left")
    shown = {(w, v) for w, v, *_ in rows}
    data = data[[(w, v) in shown for w, v in zip(data["world"], data["vaccine"])]]
    save(fig, "figure3", data, [rd, EQUAL_RUN], SCRIPT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=run_dir("england-programme"))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--stage2-only", action="store_true")
    a = ap.parse_args()
    if not a.stage2_only:
        stage1(a.run_dir, a.procs)
    res = stage2(a.run_dir)
    if os.path.basename(os.path.normpath(a.run_dir)) == "england-programme":
        figure(a.run_dir, *res)  # after the other two England sweeps' stage 2


if __name__ == "__main__":
    main()
