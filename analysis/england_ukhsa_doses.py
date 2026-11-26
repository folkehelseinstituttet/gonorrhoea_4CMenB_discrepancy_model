"""England's VE designs with UKHSA's dose classification (Supplement: UKHSA's dose classification).

    python analysis/england_ukhsa_doses.py runs/<england sweep> [--procs N] [--stage2-only]

For each England sweep, after analysis/england.py. UKHSA's plan treats vaccination as time-varying,
"none to one to 2 doses assuming immunity is acquired from day 14 after vaccination". england.py
instead counts protected time from 28 days after dose 2, when the model's protection starts, and
leaves out the time between dose 1 and then. In the model one dose gives no protection, so UKHSA's
one-dose time is unprotected, and its two-dose time starts 14 days before protection does.

The cohort, test-negative and CT-control designs are as in england.mh_components (the same cohort
entry, outcomes, controls, subgroups and strata, time since entry included), with time classified by
`DEFINITIONS`:

- model: unvaccinated before dose 1, protected from t_protection, as england.py (over the whole run
  it reproduces england_mh.csv);
- ukhsa: none before dose 1 + 14 days, one dose from then to dose 2 + 14 days, two doses after.

Each exposed level is compared with unvaccinated time; "any" pools one and two doses (UKHSA's
at least one dose).

Stage 1 (per run, beside the manifest): england_ukhsa_mh.csv, the Mantel-Haenszel components per
definition, comparison, design, subgroup and horizon (1, 2 years and the whole run).
Stage 2: england_summary/ve_ukhsa.csv, VE pooled over seeds (and settings) as in england.py.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import run_dir
from england import PERIOD, Q, SUBGROUPS, TSE_BANDS, _read, cohort_entry, split_label

DELAY = 14  # UKHSA: immunity from day 14 after each dose
HORIZONS = [365, 730, None]  # days of data after the programme's start; None is the whole run
# Per definition, each level's interval [lo, hi) as functions of the cohort table c and the end day.
DEFINITIONS = {
    "model": {"u": (lambda c, e: c["entry"] + 1, lambda c, e: np.minimum(c["t_dose1"], e)),
              "v": (lambda c, e: c["t_protection"], lambda c, e: np.full(len(c), e))},
    "ukhsa": {"u": (lambda c, e: c["entry"] + 1, lambda c, e: c["t_dose1"] + DELAY),
              "one": (lambda c, e: c["t_dose1"] + DELAY, lambda c, e: c["t_dose2"] + DELAY),
              "two": (lambda c, e: c["t_dose2"] + DELAY, lambda c, e: np.full(len(c), e))},
}
COMPARISONS = {"model": {"v": ["v"]}, "ukhsa": {"one": ["one"], "two": ["two"], "any": ["one", "two"]}}


def intervals(c, levels, end):
    """Each level's [lo, hi) per cohort member, clipped to (entry, end)."""
    return {k: (np.maximum(np.asarray(lo(c, end)), c["entry"].to_numpy() + 1),
                np.minimum(np.asarray(hi(c, end)), end)) for k, (lo, hi) in levels.items()}


def mh_components(ro, vi, horizon, definition):
    """Mantel-Haenszel sums for the cohort rate ratio and the two case-control odds ratios, each
    exposed comparison against unvaccinated time."""
    entry, v = cohort_entry(vi, ro)
    c = entry.merge(ro[["id", "tier", "t_dose1", "t_dose2", "t_protection"]], on="id")
    iv = intervals(c, DEFINITIONS[definition], horizon)
    ent = c["entry"].to_numpy()
    pt_rows = []
    for name, (lo, hi) in iv.items():
        for q in range(horizon // Q + 1):
            a, b = q * Q, min((q + 1) * Q, horizon)
            for k in range(len(TSE_BANDS) - 1):
                l2 = np.maximum(np.maximum(lo, a), ent + TSE_BANDS[k])
                h2 = np.minimum(np.minimum(hi, b), ent + TSE_BANDS[k + 1])
                pt_rows.append(pd.DataFrame({"id": c["id"], "status": name, "quarter": q, "tse": k,
                                             "pt": np.clip(h2 - l2, 0, None)}))
    pt = pd.concat(pt_rows).merge(c.drop(columns=["t_dose1", "t_dose2", "t_protection"]), on="id")
    pt = pt[pt["pt"] > 0]
    tests = v.merge(c, on="id")
    keep = ((tests["day"] > tests["entry"]) & (tests["day"] < horizon)
            & tests["route"].isin(["background_test", "symptomatic"])).to_numpy()
    tests = tests[keep].copy()
    # A test's status is the level whose interval holds its day; tests in no level are dropped.
    day, idx = tests["day"].to_numpy(), pd.Index(c["id"]).get_indexer(tests["id"])
    status = np.full(len(tests), "", dtype=object)
    for name, (lo, hi) in iv.items():
        status[(day >= lo[idx]) & (day < hi[idx])] = name
    tests["status"] = status
    tests = tests[tests["status"] != ""]
    tests["quarter"] = tests["day"] // Q
    tests["period"] = tests["day"] // PERIOD
    tests["tse"] = np.searchsorted(TSE_BANDS, (tests["day"] - tests["entry"]).to_numpy(), side="right") - 1
    rows = []
    for comp, levels in COMPARISONS[definition].items():
        # Exposed time and tests are "x", the reference is "u"; other levels are left out.
        pt_c = pt[pt["status"].isin(["u", *levels])].assign(status=lambda d: np.where(d["status"] == "u", "u", "x"))
        t_c = tests[tests["status"].isin(["u", *levels])].assign(
            status=lambda d: np.where(d["status"] == "u", "u", "x"))
        for sub, col, val in SUBGROUPS:
            sel_pt = pt_c if col is None else pt_c[pt_c[col] == val]
            sel_t = t_c if col is None else t_c[t_c[col] == val]
            ev = sel_t[sel_t["ng"] == 1].groupby(["quarter", "tier", "tse", "status"]).size().unstack(fill_value=0) \
                .reindex(columns=["u", "x"], fill_value=0)
            ptq = sel_pt.groupby(["quarter", "tier", "tse", "status"])["pt"].sum().unstack(fill_value=0.0) \
                .reindex(columns=["u", "x"], fill_value=0.0)
            tab = ptq.join(ev, lsuffix="_pt", rsuffix="_ev", how="outer").fillna(0)
            T = tab["u_pt"] + tab["x_pt"]
            ok = T > 0
            key = dict(definition=definition, comparison=comp, subgroup=sub, value=str(val))
            rows.append(dict(design="cohort", **key, num=(tab["x_ev"] * tab["u_pt"] / T)[ok].sum(),
                             den=(tab["u_ev"] * tab["x_pt"] / T)[ok].sum(),
                             cases_v=tab["x_ev"].sum(), cases_u=tab["u_ev"].sum(),
                             ctrl_v=tab["x_pt"].sum() / 365.25, ctrl_u=tab["u_pt"].sum() / 365.25))
            for design, ctrl in (("tnd", (sel_t["ng"] == 0) & (sel_t["route"] == "background_test")),
                                 ("ctc", (sel_t["ng"] == 0) & (sel_t["ct"] == 1))):
                case = sel_t["ng"] == 1
                d = sel_t[case | ctrl].assign(case=case[case | ctrl].astype(int))
                g = d.groupby(["period", "tier", "tse", "case", "status"]).size().unstack(["case", "status"], fill_value=0)
                for k in ((1, "x"), (1, "u"), (0, "x"), (0, "u")):
                    if k not in g:
                        g[k] = 0
                a, b, cc, dd = g[(1, "x")], g[(1, "u")], g[(0, "x")], g[(0, "u")]
                n = a + b + cc + dd
                ok = n > 0
                rows.append(dict(design=design, **key, num=(a * dd / n)[ok].sum(), den=(b * cc / n)[ok].sum(),
                                 cases_v=a.sum(), cases_u=b.sum(), ctrl_v=cc.sum(), ctrl_u=dd.sum()))
    return pd.DataFrame(rows)


def extract(task):
    rd, row = task
    d, seed = os.path.join(rd, row["path"]), int(row["seed"])
    st = pd.read_csv(os.path.join(d, f"statistics-{seed}.csv")).set_index("variable")["value"]
    full = int(float(st["t_end"]) - float(st["t_enrolment"]))
    ro, vi = _read(d, "rollout", seed, gz=True), _read(d, "visits", seed, gz=True)
    out = [mh_components(ro, vi, full if h is None else h, definition).assign(horizon=full if h is None else h)
           for h in HORIZONS for definition in DEFINITIONS]
    return pd.concat(out).assign(cell=row["cell"], seed=seed, label=row["label"])


def stage1(rd, procs):
    man = pd.read_csv(os.path.join(rd, "manifest.csv"))
    with Pool(procs) as p:
        res = p.map(extract, [(rd, r) for r in man.to_dict("records")], chunksize=1)
    pd.concat(res).to_csv(os.path.join(rd, "england_ukhsa_mh.csv"), index=False)


def stage2(rd):
    mh = split_label(pd.read_csv(os.path.join(rd, "england_ukhsa_mh.csv"), dtype={"value": str}))
    keys = ["world", "vaccine", "horizon", "definition", "comparison", "design", "subgroup", "value"]
    ve = mh.groupby(keys)[["num", "den", "cases_v", "cases_u", "ctrl_v", "ctrl_u"]].sum().reset_index()
    ve["ve"] = 1 - ve["num"] / ve["den"]
    ve["horizon_years"] = (ve["horizon"] / 365).round().astype(int)
    out = os.path.join(rd, "england_summary")
    os.makedirs(out, exist_ok=True)
    ve.to_csv(os.path.join(out, "ve_ukhsa.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=run_dir("england-programme"))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--stage2-only", action="store_true")
    a = ap.parse_args()
    if not a.stage2_only:
        stage1(a.run_dir, a.procs)
    stage2(a.run_dir)


if __name__ == "__main__":
    main()
