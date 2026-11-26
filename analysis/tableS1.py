"""Table S1's model values for the groups' partners, NG diagnoses and prevalence.

    python analysis/tableS1.py [--procs N]

Reruns Figure S1's three runs (calibration-check, one seed per plausible setting, no vaccine) with the
partnership record on for the first year of follow-up; recording draws no random numbers. Writes,
per run and group (g1 the trial group, g0 the observational group):

- partners (persistent and casual, no light encounters) in that year and in its first 3 months:
  shares with 0, 1, 2+ and 5+, the mean, and the share with 2+ among those with any;
- the share with a diagnosed NG infection ending in the year;
- NG and CT prevalence over the last burn-in year.

In the trial group a partner is a condomless anal sex partner, so the 2+ share compares with
surveys' "condomless anal sex with 2+ partners, past year" (Prah et al. 2016). Writes
output/tableS1/data.csv. The other model values of Table S1 are in Figures S1 and S2 and in the
summaries of the differential-intensity sweeps.
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import out_dir, provenance, run_dir
from figureS1_S2 import SWEEP, jobs
from ngdiscrepancy import kernels as kn
from ngdiscrepancy import output as out
from ngdiscrepancy.config import make_config, tier_groups
from ngdiscrepancy.model import Model

SCRIPT = "analysis/tableS1.py"


def one(args):
    d, row = args
    cfg = make_config({**json.loads(row["overrides"]), "seed": int(row["seed"])})
    w0 = Model(cfg).t_pp
    w1 = w0 + 365
    m = Model(cfg, record_partnerships=(w0, w1)).run()
    grp = np.asarray(tier_groups(cfg))
    g = grp[m.ist[:, kn.TIER]]
    p = m.partnerships
    p = p[p["type"] != kn.SRC_LIGHT]
    res = {"label": row["label"], "seed": int(row["seed"])}
    for name, lo, hi in (("year", w0, w1), ("q", w0, w0 + 91)):
        q = p[(p["start"] < hi) & (p["end"] >= lo)]
        c = np.bincount(np.concatenate([q["a"], q["b"]]), minlength=m.N)
        for gg in (1, 0):
            x = c[g == gg]
            res.update({f"{name}_g{gg}_p0": (x == 0).mean(), f"{name}_g{gg}_p1": (x == 1).mean(),
                        f"{name}_g{gg}_p2plus": (x >= 2).mean(), f"{name}_g{gg}_p5plus": (x >= 5).mean(),
                        f"{name}_g{gg}_mean": x.mean(),
                        f"{name}_g{gg}_p2plus_among_active": (x[x >= 1] >= 2).mean()})
    ep = out.episodes(m)
    ng = ep[(ep["pathogen"] == "ng") & ep["diagnosed"] & (ep["t_end"] >= w0) & (ep["t_end"] < w1)]
    dx = np.zeros(m.N, bool)
    dx[ng["id"].to_numpy()] = True
    for gg in (1, 0):
        sel = grp == gg
        n = m.tier_size[sel].sum()
        res[f"ngdx_year_g{gg}"] = dx[g == gg].mean()
        res[f"ngprev_g{gg}"] = m.prev[m.T_e - 365:m.T_e, sel, 0].sum(axis=1).mean() / n
        res[f"ctprev_g{gg}"] = m.prev[m.T_e - 365:m.T_e, sel, 1].sum(axis=1).mean() / n
    return res


def main(procs):
    with Pool(procs) as pool:
        t = pd.DataFrame(pool.map(one, jobs()))
    t.to_csv(os.path.join(out_dir("tableS1"), "data.csv"), index=False)
    provenance("tableS1", SCRIPT, [run_dir(SWEEP)], outputs=["data.csv"])
    print("wrote", out_dir("tableS1"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    main(ap.parse_args().procs)
