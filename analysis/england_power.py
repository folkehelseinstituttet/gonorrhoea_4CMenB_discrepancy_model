"""England-scale precision of the test-negative splits (Supplement: precision at England's scale).

    python analysis/england_power.py runs/<england sweep> [--procs N] [--stage2-only]

For england-programme and england-equal-intensity, after analysis/england.py. A run's population is
a small England, so the spread of single-run estimates, scaled by the ratio of the run's diagnoses to
England's, is the precision England's test-negative analysis would have. The spread includes
clustering of repeated tests in people and the run's own epidemic, which a case-count formula would
miss.

- Stage 1 (per run, written beside the manifest): england_mh_horizons.csv, the test-negative
  Mantel-Haenszel components of england.mh_components with 1, 2 and 3 years of data.
- Stage 2: england_summary/power.csv. For each world, vaccine, horizon and split, the pooled VE in
  each stratum, the contrast (first stratum minus second), the SD of single-run contrasts (within
  setting), the England scale (England's GBMSM diagnoses at sexual health services over the run's,
  quarters 1-2 against October 2025 to March 2026), the standard error at England's scale and the
  power at the 5% level.

Assumptions: all GBMSM diagnosed at sexual health services in England are in the modelled population
(an upper bound on England's numbers; a `half` scale is reported beside it), and England's variance
shrinks with its size as the model's does. Precision only: bias in England's data (confounding of
uptake, doxyPEP) is not in it.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import run_dir
from england import _read, mh_components, split_label

HORIZONS = [365, 730, None]  # days of data after the programme's start; None is the whole run
# England, GBMSM diagnosed with NG at SHS, Q4 2025 and Q1 2026 (UKHSA STI quarterly reports).
ENGLAND_Q4_Q1 = 9129 + 7938
SPLITS = [("route", "partner_only", "sti"), ("ng_at_entry", "0", "1"), ("prior_ng_12m", "0", "1")]


def extract(task):
    rd, row = task
    d, seed = os.path.join(rd, row["path"]), int(row["seed"])
    st = pd.read_csv(os.path.join(d, f"statistics-{seed}.csv")).set_index("variable")["value"]
    full = int(float(st["t_end"]) - float(st["t_enrolment"]))
    ro, vi = _read(d, "rollout", seed, gz=True), _read(d, "visits", seed, gz=True)
    out = []
    for h in HORIZONS:
        h = full if h is None else h
        mh = mh_components(ro, vi, h)
        out.append(mh[mh["design"] == "tnd"].assign(horizon=h))
    return pd.concat(out).assign(cell=row["cell"], seed=seed, label=row["label"])


def stage1(rd, procs):
    man = pd.read_csv(os.path.join(rd, "manifest.csv"))
    with Pool(procs) as p:
        res = p.map(extract, [(rd, r) for r in man.to_dict("records")], chunksize=1)
    pd.concat(res).to_csv(os.path.join(rd, "england_mh_horizons.csv"), index=False)


def stage2(rd):
    mh = split_label(pd.read_csv(os.path.join(rd, "england_mh_horizons.csv"), dtype={"value": str}))
    mh["value"] = mh["value"].fillna("all")
    inc = split_label(pd.read_csv(os.path.join(rd, "england_incidence.csv")))
    dg = inc[(inc["kind"] == "diagnoses") & inc["group"].isin(["tiers_6_7", "tiers_4_5"]) & inc["quarter"].isin([1, 2])]
    model_q12 = dg.groupby(["world", "vaccine", "setting", "seed"])["events"].sum()

    keys = ["world", "vaccine", "horizon", "subgroup"]
    rows = []
    for k, g in mh.groupby(keys):
        sub = k[3]
        split = next((s for s in SPLITS if s[0] == sub), None)
        if split is None:
            continue
        pooled = g.groupby("value")[["num", "den", "cases_v", "cases_u"]].sum()
        ve = 1 - pooled["num"] / pooled["den"]
        per = g.assign(ve=1 - g["num"] / g["den"]).pivot_table(index=["setting", "seed"], columns="value", values="ve")
        con = per[split[1]] - per[split[2]]
        # Within-setting SD: the equal-intensity worlds pool settings whose true VE differ.
        sd = np.sqrt(con.groupby(level="setting").var(ddof=1).mean())
        runs = model_q12.loc[k[0], k[1]].reindex(per.index)
        scale = ENGLAND_Q4_Q1 / runs.mean()
        cases_run = (pooled["cases_v"] + pooled["cases_u"]) / len(per)
        delta = ve[split[1]] - ve[split[2]]
        r = dict(zip(keys, k), ve_1=ve[split[1]], ve_2=ve[split[2]], contrast=delta, sd_run=sd, n_runs=len(per),
                 cases_run_1=cases_run[split[1]], cases_run_2=cases_run[split[2]], england_scale=scale)
        for lab, f in (("full", 1.0), ("half", 0.5)):
            se = sd / np.sqrt(scale * f)
            r[f"se_{lab}"] = se
            r[f"power_{lab}"] = norm.cdf(abs(delta) / se - 1.96) + norm.cdf(-abs(delta) / se - 1.96)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["horizon_years"] = (out["horizon"] / 365).round().astype(int)
    path = os.path.join(rd, "england_summary", "power.csv")
    out.to_csv(path, index=False)
    print(path)
    return out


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
