"""Table S5: the realised reproduction number of NG by tier in the England-like programme.

    python analysis/tableS5.py runs/england-programme runs/england-equal-intensity runs/england-activity-weights
        [--procs N] [--summary-only]

After analysis/england.py. Each run is rerun from its manifest row (same configuration and seed, so
the same run) and kept in memory, because the sweep's output has no source ids: the infection log
names the receiver only, and the exposure-episode log, which names the source, is written only with
`output.write_bursts`.

An infection's offspring are the infections its source caused while that infection lasted. A
casual or light exposure episode infects at most once, so its episode-log row is one transmission
on its day. A persistent-partnership episode stays open while the source is infectious and logs
only whether the receiver was infected, so a receiver treated and reinfected by the same partner
shows once. Persistent infections are therefore taken from the infection log and given the source
of the receiver's open persistent episode on that day (split equally between concurrent ones).
Source infections are grouped by the day they were acquired, counted from the programme's start
(T_e): months 4-12, 12-24 and 24-30. With a vaccine, each bin is compared with the null run at the
same seed. A check that the rerun is the same run compares its NG infection count with the sweep's
infection log (same_run).

Writes beside each manifest: tier_reproduction.csv (per run: source tier, receiver tier and
partnership type, with source infections and offspring) and tier_reproduction_summary.csv (per
world, observational setting, vaccine, bin and source tier: R, its spread over seeds, the share of
offspring in each receiver tier and by partnership type, and R as a ratio to the null vaccine's).
Then output/tableS5/: data.csv (the summaries, with a sweep column), ngm.csv (the largest
eigenvalue of the next-generation matrix, offspring in each receiver tier per source infection, over
all tiers and over subsets of them, so whether a set of tiers could sustain NG alone) and tableS5.tex.
"""

import argparse
import json
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import out_dir, provenance
from england import KAPPA_WORLD, SCEN, split_label
from ngdiscrepancy import kernels as kn
from ngdiscrepancy import output as out
from ngdiscrepancy.config import make_config
from ngdiscrepancy.model import Model

SCRIPT = "analysis/tableS5.py"
# Sets of tiers for ngm.csv: the trial group is tiers 4–7, the observational group 0–3.
TIER_SETS = {"all": range(8), "trial_group": [4, 5, 6, 7], "obs_group": [0, 1, 2, 3], "tiers_6_7": [6, 7], "tier_7": [7]}
# Table S5's worlds as (heading, note, sweep, world), each with Figure 3's vaccine models in that world.
TEX_WORLDS = [("Differential intensity", "", "england-programme", "differential"),
              ("Equal intensity", "", "england-equal-intensity", "equal"),
              ("Activity weights", r"($\kappa$ 0.5)", "england-activity-weights", KAPPA_WORLD)]
# Source infections acquired in months 4–12, 12–24 and 24–30 of the programme (days from its start).
BINS = [118, 365, 730, 913]
TEX_BINS = [("118-365", "Year 1"), ("365-730", "Year 2"), ("730-913", "Year 3")]


def one(task):
    rd, row = task
    cfg = make_config({**json.loads(row["overrides"]), "seed": int(row["seed"])})
    m = Model(cfg).run()
    ep, bu = out.episodes(m), out.bursts(m)
    tier = m.ist[:, kn.TIER]
    ng = ep[ep["pathogen"] == "ng"]
    old = pd.read_csv(os.path.join(rd, row["path"], f"episodes_{int(row['seed'])}.csv"), usecols=["pathogen"])
    same = int(len(ng) == (old["pathogen"] == "ng").sum())

    edges = [m.T_e + b for b in BINS]
    src = ng[(ng["t_infected"] >= edges[0]) & (ng["t_infected"] < edges[-1])].copy()
    src["bin"] = pd.cut(src["t_infected"], edges, right=False, labels=[
        f"{a - m.T_e}-{b - m.T_e}" for a, b in zip(edges[:-1], edges[1:])]).astype(str)
    src["t_stop"] = np.where(src["t_end"] >= out.NEVER_OUT, m.T_end, src["t_end"])
    tx = bu[(bu["receiver_infected"] == 1) & (bu["partnership_type"] != "persistent")]
    tx = tx[["source", "receiver", "start", "partnership_type"]].rename(columns={"start": "t"}).assign(w=1.0)
    pi = ng[(ng["source_type"] == "persistent") & (ng["t_infected"] >= m.t_pp)][["id", "t_infected"]]
    pb = bu[(bu["partnership_type"] == "persistent") & (bu["receiver_infected"] == 1)][["source", "receiver", "start", "end"]]
    pj = pi.merge(pb, left_on="id", right_on="receiver")
    pj = pj[(pj["start"] <= pj["t_infected"]) & (pj["end"] >= pj["t_infected"])]
    pj["w"] = 1.0 / pj.groupby(["id", "t_infected"])["source"].transform("size")
    pj = pj.rename(columns={"t_infected": "t"}).assign(partnership_type="persistent")
    tx = pd.concat([tx, pj[["source", "receiver", "t", "partnership_type", "w"]]], ignore_index=True)
    # Attribute each transmission to the source's infection that was running on its day.
    j = tx.merge(src[["id", "t_infected", "t_stop", "bin"]], left_on="source", right_on="id")
    j = j[(j["t"] >= j["t_infected"]) & (j["t"] <= j["t_stop"])]
    j["receiver_tier"] = tier[j["receiver"].to_numpy()]
    j["source_tier"] = tier[j["source"].to_numpy()]
    off = j.groupby(["bin", "source_tier", "receiver_tier", "partnership_type"])["w"].sum().rename("offspring").reset_index()
    # Source infections per tier, as rows with no receiver, so tiers without offspring are kept.
    n_src = pd.DataFrame({"bin": src["bin"].to_numpy(), "source_tier": tier[src["id"].to_numpy()]})
    n_src = n_src.value_counts().rename("source_infections").reset_index().assign(receiver_tier=-1, partnership_type="none", offspring=0)
    off = pd.concat([off.assign(source_infections=0), n_src], ignore_index=True)
    return off.assign(cell=row["cell"], seed=int(row["seed"]), label=row["label"], same_run=same,
                      still_infected=int((src["t_end"] >= out.NEVER_OUT).sum()))


def summarise(rd):
    t = split_label(pd.read_csv(os.path.join(rd, "tier_reproduction.csv")))
    keys = ["world", "setting", "vaccine", "bin"]
    per = t.groupby(keys + ["seed", "source_tier"], dropna=False).agg(off=("offspring", "sum"), n=("source_infections", "sum"))
    t = t[t["receiver_tier"] >= 0]
    per["R"] = per["off"] / per["n"]
    g = per.groupby(keys + ["source_tier"], dropna=False)
    s = pd.DataFrame({"source_infections": g["n"].sum(), "R": g["off"].sum() / g["n"].sum(),
                      "R_sd_seed": g["R"].std(), "seeds": g["R"].size()})
    by = t.groupby(keys + ["source_tier", "receiver_tier"], dropna=False)["offspring"].sum().unstack("receiver_tier").fillna(0)
    share = by.div(by.sum(axis=1), axis=0).add_prefix("to_tier_")
    pt = t.groupby(keys + ["source_tier", "partnership_type"], dropna=False)["offspring"].sum().unstack().fillna(0)
    pt = pt.div(pt.sum(axis=1), axis=0).add_prefix("via_")
    s = s.join(share).join(pt).reset_index()
    tot = per.groupby(keys, dropna=False)[["off", "n"]].sum()
    s = s.merge((tot["off"] / tot["n"]).rename("R_all_tiers").reset_index(), on=keys, how="left")
    # R against the null vaccine's at the same world, setting, bin and tier (the same seeds).
    null = s[s["vaccine"] == "null_vaccine"].set_index(["world", "setting", "bin", "source_tier"])
    ix = pd.MultiIndex.from_frame(s[["world", "setting", "bin", "source_tier"]])
    s["R_vs_null"] = s["R"].to_numpy() / null["R"].reindex(ix).to_numpy()
    s["R_all_tiers_vs_null"] = s["R_all_tiers"].to_numpy() / null["R_all_tiers"].reindex(ix).to_numpy()
    s.to_csv(os.path.join(rd, "tier_reproduction_summary.csv"), index=False)
    return s


def ngm(rd):
    """Largest eigenvalue of the next-generation matrix per world, setting, vaccine and bin."""
    t = split_label(pd.read_csv(os.path.join(rd, "tier_reproduction.csv")))
    keys, rows = ["world", "setting", "vaccine", "bin"], []
    for k, d in t.groupby(keys, dropna=False):
        n = d.groupby("source_tier")["source_infections"].sum().reindex(range(8), fill_value=0).to_numpy()
        o = d[d["receiver_tier"] >= 0].pivot_table(index="receiver_tier", columns="source_tier", values="offspring",
                                                  aggfunc="sum").reindex(index=range(8), columns=range(8)).fillna(0)
        K = o.to_numpy() / np.where(n > 0, n, 1)
        rows.append(dict(zip(keys, k)) | {f"eig_{name}": max(abs(np.linalg.eigvals(K[np.ix_(ix, ix)])))
                                          for name, ix in TIER_SETS.items()})
    return pd.DataFrame(rows)


def table(run_dirs):
    data, eig = [], []
    for rd in run_dirs:
        sweep = os.path.basename(os.path.normpath(rd))
        data.append(pd.read_csv(os.path.join(rd, "tier_reproduction_summary.csv")).assign(sweep=sweep))
        eig.append(ngm(rd).assign(sweep=sweep))
    out = out_dir("tableS5")
    first = lambda df: df[["sweep"] + [c for c in df.columns if c != "sweep"]]
    first(pd.concat(data, ignore_index=True)).to_csv(os.path.join(out, "data.csv"), index=False)
    first(pd.concat(eig, ignore_index=True)).to_csv(os.path.join(out, "ngm.csv"), index=False)
    provenance("tableS5", SCRIPT, run_dirs, outputs=["data.csv", "ngm.csv", "tableS5.tex"])
    dirs = {os.path.basename(os.path.normpath(rd)): rd for rd in run_dirs}
    write_tex(pd.concat(data, ignore_index=True), pd.concat(eig, ignore_index=True), dirs,
              os.path.join(out, "tableS5.tex"))
    print("wrote", out)


def write_tex(data, eig, dirs, path):
    """Two tabulars for Figure 3's worlds. Top: R by source tier and the eigenvalues without the
    programme, in its first year. Bottom: the cut in tiers 4–7's eigenvalue by period against the
    null vaccine's at the same seeds, and the fall in year-3 diagnoses in tiers 6–7 against no
    programme (Figure 3A), in per cent. Ranges are over observational settings."""
    span = lambda v: (lambda lo, hi: lo if lo == hi else f"{lo}--{hi}")(f"{min(v):.2f}", f"{max(v):.2f}")
    num = lambda x: str(int(round(x))).replace("-", "$-$")
    pct = lambda v: (lambda lo, hi: lo if lo == hi else f"{lo}--{hi}")(num(100 * (1 - max(v))), num(100 * (1 - min(v))))
    sel = lambda df, s, w, v, b: df[(df["sweep"] == s) & (df["world"] == w) & (df["vaccine"] == v) & (df["bin"] == b)]
    null = lambda df, s, w: sel(df, s, w, "null_vaccine", TEX_BINS[0][0])
    tier = lambda t: lambda s, w: null(data, s, w).query(f"source_tier == {t}")["R"]
    rows = [r"\multicolumn{4}{l}{\textit{R by source tier}} \\",
            *((f"Tier {t}", tier(t)) for t in (7, 6, 5, 4)),
            r"\multicolumn{4}{l}{\textit{Next-generation eigenvalue}} \\",
            ("Tiers 4--7", lambda s, w: null(eig, s, w)["eig_trial_group"]),
            ("Tiers 6--7 alone", lambda s, w: null(eig, s, w)["eig_tiers_6_7"])]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             " & " + " & ".join(h for h, _, _, _ in TEX_WORLDS) + r" \\",
             " & " + " & ".join(n for _, n, _, _ in TEX_WORLDS) + r" \\", r"\midrule"]
    lines += [r if isinstance(r, str) else " & ".join([r[0]] + [span(r[1](s, w)) for _, _, s, w in TEX_WORLDS]) + r" \\"
              for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\bigskip", ""]

    lines += [r"\begin{tabular}{lllcccc}", r"\toprule",
              r" & & & \multicolumn{3}{c}{Cut in $R$ (\%)} & Fall in \\",
              r"\cmidrule(lr){4-6}",
              "Vaccine & Blunting & Waning & " + " & ".join(lab for _, lab in TEX_BINS) + r" & NG (\%) \\"]
    for head, note, s, w in TEX_WORLDS:
        impact = pd.read_csv(os.path.join(dirs[s], "england_summary", "impact_year3.csv"))
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{(head + ' ' + note).strip()}}}}} \\"]
        # Figure 3's vaccine models: the world's own rows of SCEN, or for activity weights the
        # differential-intensity rows it has.
        own = "differential" if w == KAPPA_WORLD else w
        for v in [r[1] for r in SCEN if r[0] == own]:
            if not (eig["sweep"].eq(s) & eig["vaccine"].eq(v)).any():
                continue
            cuts = [pct(sel(eig, s, w, v, b).set_index("setting")["eig_trial_group"]
                        / sel(eig, s, w, "null_vaccine", b).set_index("setting")["eig_trial_group"])
                    for b, _ in TEX_BINS]
            y3 = impact.loc[(impact["world"] == w) & (impact["vaccine"] == v), "true_ratio_y3"]
            lines.append(" & ".join([*vaccine_cells(v), *cuts, pct(y3)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def vaccine_cells(v):
    """A vaccine label as (vaccine, blunting, waning): leaky0.6_b0_12m_wane3y is Leaky 0.6, 12 months, 3 years."""
    kind, v0, b, trigger, wane = re.fullmatch(r"(leaky|aon)([\d.]+)(?:_b([\d.]+)_(dose|\d+m))?(?:_wane(\d+)y)?", v).groups()
    blunt = "--" if trigger is None else "At a dose" if trigger == "dose" else f"{trigger[:-1]} months"
    if b not in (None, "0"):
        blunt += f", $b$ = {b}"
    return ("Leaky" if kind == "leaky" else "All-or-nothing") + f" {v0}", blunt, f"{wane} years" if wane else "--"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs=3, help="england-programme, england-equal-intensity, england-activity-weights")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    for rd in a.run_dirs:
        if not a.summary_only:
            man = pd.read_csv(os.path.join(rd, "manifest.csv"))
            with Pool(a.procs) as p:
                res = p.map(one, [(rd, r) for r in man.to_dict("records")], chunksize=1)
            pd.concat(res).to_csv(os.path.join(rd, "tier_reproduction.csv"), index=False)
        summarise(rd)
    table(a.run_dirs)


if __name__ == "__main__":
    main()
