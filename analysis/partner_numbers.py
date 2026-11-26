"""Partner numbers in the differential-intensity worlds, against data (Figure S2b and Table S1).

    python analysis/partner_numbers.py [--procs N]

Reruns five seeds of the differential-intensity-key sweep's leaky V0 0.5 cell without blunting in
each plausible observational setting, with every partnership of the year before enrolment (day T_e)
recorded. Recording draws no random numbers, so each rerun is its sweep run. The reruns are cached
in runs/partner-numbers/. For each person, partners are the distinct people they had a partnership
with that was active on some day of the window ending on day T_e: a persistent partnership on the
days it lasts, a casual one on its day.

Writes output/partner_numbers/partners.csv:
- the trial enrolees' partners in 3 months (setting p = 0.3, s = 0.3; the trial group is the same
  in every setting): quartiles, against PROUD's condomless anal sex partners;
- the observational group's partners in a year, per setting: the mean and the shares with 0, 1, 2,
  3-4 and 5 or more, against Natsal-3 (ages 16-24).
"""

import argparse
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import out_dir, provenance, run_dir
from ngdiscrepancy import kernels as kn
from ngdiscrepancy.config import make_config, tier_groups
from ngdiscrepancy.model import Model

SCRIPT = "analysis/partner_numbers.py"
SWEEP = "differential-intensity-key"
SETTINGS = ["p0.15_s0.3", "p0.3_s0.3", "p0.3_s0.7"]
ENROLEE_SETTING = "p0.3_s0.3"
N_SEEDS = 5
LOOKBACKS = {"3 months": 91, "1 year": 365}
CACHE = os.path.join(os.environ.get("NGD_RUNS", "runs"), "partner-numbers")
# Natsal-3 Reference Tables, Table 29: opposite-sex partners in the last year, aged 16-24 (%).
NATSAL_BINS = ["0", "1", "2", "3-4", "5+"]
NATSAL = {"men": dict(zip(NATSAL_BINS, [24, 42, 15, 11, 8]), mean=1.9),
          "women": dict(zip(NATSAL_BINS, [23, 50, 12, 9, 6]), mean=1.5)}


def jobs():
    """Manifest rows of the leaky V0 0.5 cell without blunting, per setting, first N_SEEDS seeds."""
    d = run_dir(SWEEP)
    man = pd.read_csv(os.path.join(d, "manifest.csv"))
    cells = pd.read_csv(os.path.join(d, "cells.csv"))
    out = []
    for setting in SETTINGS:
        ok = cells[cells["label"].str.contains("_hi0.8_", regex=False)
                   & cells["label"].str.contains(f"obs_c0.7_{setting}_", regex=False)
                   & np.isclose(cells["vaccine.alpha"], 0) & np.isclose(cells["vaccine.V0"], 0.5)
                   & np.isclose(cells["vaccine.blunting_b"], 1)]
        cell = ok["cell"].iloc[0]
        rows = man[man["cell"] == cell].sort_values("seed").head(N_SEEDS)
        out += [dict(setting=setting, cell=str(cell), seed=int(r["seed"]), overrides=r["overrides"])
                for _, r in rows.iterrows()]
    return out


def partners(part, n, t, w):
    """Distinct partners per person in partnerships active on some day of [t - w + 1, t]."""
    lo = t - w + 1
    per = part["type"].to_numpy() == kn.SRC_PERSISTENT
    start, end = part["start"].to_numpy(), part["end"].to_numpy()
    # A persistent partnership is active on days start .. end - 1; a casual or light one on its day.
    act = np.where(per, (start <= t) & (end > lo), (start >= lo) & (start <= t))
    a, b = part["a"].to_numpy()[act], part["b"].to_numpy()[act]
    ego, alter = np.concatenate([a, b]), np.concatenate([b, a])
    pairs = np.unique(ego * n + alter)
    return np.bincount(pairs // n, minlength=n)


def simulate(job):
    path = os.path.join(CACHE, f"{SWEEP}-{job['cell']}-{job['seed']}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    cfg = make_config({**json.loads(job["overrides"]), "seed": job["seed"]})
    t = Model(cfg).T_e
    m = Model(cfg, record_partnerships=(t - 364, t + 1)).run()
    df = pd.DataFrame({"tier": m.ist[:, kn.TIER].astype(np.int8)})
    df["group"] = tier_groups(cfg)[df["tier"]].astype(np.int8)
    enrolled = np.zeros(m.N, dtype=bool)
    for e in m.enrolment:
        enrolled[e["id"]] = True
    df["enrolee"] = enrolled
    for lb, w in LOOKBACKS.items():
        df[f"partners|{lb}"] = partners(m.partnerships, m.N, t, w).astype(np.int16)
    res = dict(setting=job["setting"], seed=job["seed"], people=df)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res


def natsal_bins(x):
    return {"0": (x == 0).mean(), "1": (x == 1).mean(), "2": (x == 2).mean(),
            "3-4": ((x >= 3) & (x <= 4)).mean(), "5+": (x >= 5).mean()}


def main(procs):
    js = jobs()
    with Pool(min(procs, len(js))) as pool:
        sims = pool.map(simulate, js)
    enr = np.concatenate([s["people"].loc[s["people"]["enrolee"], "partners|3 months"] for s in sims
                          if s["setting"] == ENROLEE_SETTING])
    q = np.quantile(enr, [0.25, 0.5, 0.75])
    rows = [dict(source="model enrolees", setting=ENROLEE_SETTING, runs=N_SEEDS, q25_3m=q[0], median_3m=q[1],
                 q75_3m=q[2])]
    for setting in SETTINGS:
        obs = np.concatenate([s["people"].loc[s["people"]["group"] == 0, "partners|1 year"] for s in sims
                              if s["setting"] == setting])
        rows.append(dict(source="model observational group", setting=setting, runs=N_SEEDS, obs_mean_1y=obs.mean(),
                         **{f"obs_1y_{k}": v for k, v in natsal_bins(obs).items()}))
    for sex, d in NATSAL.items():
        rows.append(dict(source=f"Natsal-3 {sex} 16-24", obs_mean_1y=d["mean"],
                         **{f"obs_1y_{k}": d[k] / 100 for k in NATSAL_BINS}))
    out = out_dir("partner_numbers")
    pd.DataFrame(rows).to_csv(os.path.join(out, "partners.csv"), index=False, float_format="%.4g")
    provenance("partner_numbers", SCRIPT, [run_dir(SWEEP)], outputs=["partners.csv"])
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    main(ap.parse_args().procs)
