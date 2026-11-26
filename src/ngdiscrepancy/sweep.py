"""Parameter sweeps: a TOML grid expanded into a manifest CSV, then run.

    python -m ngdiscrepancy.sweep plan sweeps/<name>.toml [--run-dir DIR]
    python -m ngdiscrepancy.sweep run DIR [--procs N]

`plan` writes DIR/manifest.csv (one row per run: cell, seed, every grid value, the full override
set as JSON, the code commit) and DIR/sweep.toml (a copy of the grid). `run` runs every manifest
row whose statistics file does not exist yet, so an interrupted sweep resumes, and writes
DIR/run_metrics.csv (one row per run, the quick ground-truth metrics below). Downstream code
reads parameters from the manifest, never from directory names.

Grid file:

    name = "example"                # run folder: runs/<name>
    description = "..."
    seeds = 3                       # per cell; or a table keyed by one grid key, see seeds_by
    seed_base = 100000              # seeds are seed_base + 1, 2, ... in manifest order
    [base]                          # config overrides applied to every run (make_config)
    [grid]                          # cartesian product; keys are dotted config paths
    "behaviour.clumping" = [0.0, 0.5]

Special grid keys:

- `vaccine.<key>` (V0, alpha, blunting_b, blunting_trigger, symptom_s, duration_d) sets the key
  on every trial cohort, on the programme and on the rollout, so one run has one vaccine.
- `cohort.<key>` (any trial-cohort key but `name`, for example min_prior_diagnoses) sets the key
  on every trial cohort.
- `seeds_by = {key = "label", values = {"<label>" = 16, ...}}` gives seeds per cell by the
  value of one grid key (string keys, formatted with `repr`-free `str()` of the value).
- `[[cells]]`: explicit cells (tables of grid-style keys, optionally with a `label` column for
  the manifest), crossed with [grid]. For designs that are not a cartesian product.
- `paired_seeds = true`: every cell uses the same seeds (seed_base + 1, 2, ...) instead of a
  running count, so that cells differing only in the vaccine share their burn-in exactly and
  each vaccine run has its own counterfactual (paired comparisons).
"""

import argparse
import copy
import itertools
import json
import os
import subprocess
import sys
import time
import tomllib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import output as out
from .config import COHORT_DEFAULTS, make_config
from .model import Model

VACCINE_KEYS = ("V0", "alpha", "blunting_b", "blunting_trigger", "blunting_window", "symptom_s", "duration_d")
HERE = os.path.dirname(os.path.abspath(__file__))


def git_commit():
    """The code's git commit, with -dirty if the package has uncommitted changes; "unknown" outside git."""
    try:
        h = subprocess.check_output(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], text=True,
                                    stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", HERE, "diff", "--quiet", "HEAD", "--", "."]) != 0
        untracked = subprocess.check_output(
            ["git", "-C", HERE, "ls-files", "--others", "--exclude-standard", "."], text=True).strip()
        return h + ("-dirty" if dirty or untracked else "")
    except Exception:
        return "unknown"


def _set(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def cell_overrides(base, cell):
    """The make_config overrides for one cell: base, then grid values."""
    o = copy.deepcopy(base)
    for key, value in cell.items():
        if key == "label":
            continue
        if key.startswith("vaccine."):
            k = key.split(".", 1)[1]
            if k not in VACCINE_KEYS:
                raise KeyError(f"Unknown vaccine key {key}")
            for c in o.get("trial", {}).get("cohorts", []):
                c[k] = value
            for arm in ("programme", "rollout"):
                if o.get(arm, {}).get("enabled"):
                    o[arm][k] = value
        elif key.startswith("cohort."):
            k = key.split(".", 1)[1]
            if k not in COHORT_DEFAULTS or k == "name":
                raise KeyError(f"Unknown cohort key {key}")
            for c in o.get("trial", {}).get("cohorts", []):
                c[k] = value
        else:
            _set(o, key, value)
    return o


def plan(grid_path, run_dir=None):
    with open(grid_path, "rb") as f:
        spec = tomllib.load(f)
    run_dir = run_dir or os.path.join("runs", spec["name"])
    os.makedirs(run_dir, exist_ok=True)
    grid = spec.get("grid", {})
    keys = list(grid)
    # Explicit cells ([[cells]], each a table of grid-style keys, optionally with a `label`) are
    # crossed with the grid; without them the grid alone defines the cells.
    explicit = spec.get("cells", [{}])
    combos = [{**e, **dict(zip(keys, values))}
              for e in explicit for values in itertools.product(*(grid[k] for k in keys))]
    commit = git_commit()
    rows, seed = [], spec.get("seed_base", 100000)
    for i, cell in enumerate(combos):
        overrides = cell_overrides(spec.get("base", {}), cell)
        make_config(overrides)  # validate now, not in a worker hours later
        n_seeds = spec.get("seeds", 1)
        if "seeds_by" in spec:
            n_seeds = spec["seeds_by"]["values"][str(cell[spec["seeds_by"]["key"]])]
        name = f"cell_{i + 1:04d}"
        if spec.get("paired_seeds", False):
            seed = spec.get("seed_base", 100000)
        for _ in range(n_seeds):
            seed += 1
            rows.append(dict(cell=name, seed=seed, **cell, overrides=json.dumps(overrides),
                             commit=commit, path=name))
    manifest = pd.DataFrame(rows)
    manifest.to_csv(os.path.join(run_dir, "manifest.csv"), index=False)
    with open(grid_path) as f, open(os.path.join(run_dir, "sweep.toml"), "w") as g:
        g.write(f.read())
    print(f"{len(manifest)} runs in {manifest['cell'].nunique()} cells -> {run_dir}")
    return run_dir


def run_metrics(m, stats, tables, bsum):
    """Ground-truth metrics per run, for the sweep's summaries."""
    res = {k: v for k, v in stats.items()
           if k in ("stationary", "trial_share_of_eligible_tiers", "programme_share_prior_infected",
                    "programme_share_infected_at_dose", "programme_share_infected_blunting_window")
           or (k.startswith("trial_") and k.endswith(("_shortfall", "_share_prior_infected",
                                                      "_share_no_prior_diagnosis",
                                                      "_share_infected_at_dose",
                                                      "_share_infected_blunting_window",
                                                      "_share_ng_at_enrolment",
                                                      "_share_ct_at_enrolment")))
           or k.startswith("rollout_")}
    F = m.F
    for name, tt in tables.items():
        u = tt["vaccinated"].to_numpy() == 0
        for label, col in (("diag", "time_infected"), ("true", "time_first_infection_true")):
            r = tt[col].to_numpy()
            for arm, sel in (("u", u), ("v", ~u)):
                res[f"{name}_{label}_ev_{arm}"] = int((r[sel] <= F).sum())
                res[f"{name}_{label}_pt_{arm}"] = float(np.minimum(r[sel], F).sum())
        res[f"{name}_inc_diag_placebo"] = 36525 * res[f"{name}_diag_ev_u"] / max(res[f"{name}_diag_pt_u"], 1)
        res[f"{name}_inc_true_placebo"] = 36525 * res[f"{name}_true_ev_u"] / max(res[f"{name}_true_pt_u"], 1)
        if m.light:
            # f_L: the share of NG infections in follow-up from light encounters, unvaccinated arm.
            n_all = tt.loc[u, "n_ng_infections_true"].sum()
            res[f"{name}_share_inf_light_placebo"] = tt.loc[u, "n_ng_inf_from_light"].sum() / n_all if n_all else np.nan
    s = bsum[bsum["receiver_susceptible_at_start"] == 1]
    for role, g in s.groupby("role"):
        sp = g["sum_p_b"].sum()
        res[f"pbar_b_{role}"] = g["sum_p_b2"].sum() / sp if sp > 0 else np.nan
        # Per-burst VE prediction over the distribution of p_b (output.burst_summary), and the share
        # of incidence (weight p_b) from persistent partnerships.
        res[f"burst_ve_pred_{role}"] = 1.0 - g["sum_p_b_vx"].sum() / sp if sp > 0 else np.nan
        res[f"persistent_share_pb_{role}"] = (g.loc[g["partnership_type"] == "persistent", "sum_p_b"].sum() / sp
                                              if sp > 0 else np.nan)
        if m.light:
            # Mean P_e without light episodes, and their share of the incidence weight.
            h = g[g["partnership_type"] != "light"]
            res[f"pbar_b_{role}_nolight"] = h["sum_p_b2"].sum() / h["sum_p_b"].sum() if h["sum_p_b"].sum() > 0 else np.nan
            res[f"light_share_pb_{role}"] = (g.loc[g["partnership_type"] == "light", "sum_p_b"].sum() / sp
                                             if sp > 0 else np.nan)
    for k, g in s.groupby("receiver_tier"):
        res[f"pbar_b_tier{k}"] = g["sum_p_b2"].sum() / g["sum_p_b"].sum() if g["sum_p_b"].sum() > 0 else np.nan
    for k in range(m.K):
        for name in ("ng", "ct"):
            for stat in ("burnin_last_year", "burnin_mean", "rel_change", "follow_up_ratio"):
                key = f"{name}_prev_tier{k}_{stat}"
                res[key] = stats.get(key)
    res["ng_extinct"] = int(stats.get("ng_extinct", 0))
    return res


def _run_one(task):
    run_dir, row = task
    try:
        return _run_one_inner(run_dir, row)
    except Exception as e:  # reported by run(), which carries on; the run stays to do
        return {"cell": row["cell"], "seed": int(row["seed"]), "error": f"{type(e).__name__}: {e}"}


def _run_one_inner(run_dir, row):
    t0 = time.perf_counter()
    cfg = make_config({**json.loads(row["overrides"]), "seed": int(row["seed"])})
    m = Model(cfg).run()
    ep, bu = out.episodes(m), out.bursts(m)
    stats = out.write_run(m, os.path.join(run_dir, row["path"]), ep, bu)
    tables = out.trial_tables(m, ep, bu)
    prog = out.programme_table(m, ep, bu)
    if prog is not None:
        tables["programme"] = prog
    res = run_metrics(m, stats, tables, out.burst_summary(m, bu))
    res.update(out.exposure_summary(m, bu))
    res.update(cell=row["cell"], seed=int(row["seed"]), seconds=time.perf_counter() - t0)
    return res


def run(run_dir, procs=36):
    manifest = pd.read_csv(os.path.join(run_dir, "manifest.csv"))
    metrics_path = os.path.join(run_dir, "run_metrics.csv")
    done = pd.read_csv(metrics_path) if os.path.exists(metrics_path) else pd.DataFrame(columns=["cell", "seed"])
    done_keys = set(zip(done["cell"], done["seed"]))
    todo = [(run_dir, r) for r in manifest.to_dict("records") if (r["cell"], r["seed"]) not in done_keys]
    print(f"{len(todo)} of {len(manifest)} runs to do", flush=True)
    results = [done] if len(done) else []
    batch, failed, t0 = [], [], time.perf_counter()
    # Workers are replaced every 8 runs: resident memory grows by about 0.1 GB per run in a
    # long-lived worker.
    with Pool(procs, maxtasksperchild=8) as pool:
        for i, res in enumerate(pool.imap_unordered(_run_one, todo, chunksize=1)):
            # A failed run (e.g. no one eligible for the trial after NG died out) is reported and
            # left out of run_metrics.csv, so a rerun of the sweep tries it again.
            if "error" in res:
                failed.append(res)
                print(f"FAILED {res['cell']} seed {res['seed']}: {res['error']}", flush=True)
            else:
                batch.append(res)
            # Flush every 50 runs, so an interrupted sweep keeps what it finished.
            if batch and (len(batch) >= 50 or i == len(todo) - 1):
                results.append(pd.DataFrame(batch))
                batch = []
                pd.concat(results, ignore_index=True).to_csv(metrics_path, index=False)
                print(f"{i + 1}/{len(todo)} runs, {time.perf_counter() - t0:.0f} s", flush=True)
    if failed:
        print(f"{len(failed)} runs failed; rerun the sweep to retry them", flush=True)
    print("done:", run_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ngdiscrepancy.sweep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("grid")
    p.add_argument("--run-dir")
    r = sub.add_parser("run")
    r.add_argument("run_dir")
    r.add_argument("--procs", type=int, default=36)
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        plan(args.grid, args.run_dir)
    else:
        run(args.run_dir, args.procs)


if __name__ == "__main__":
    sys.exit(main())
