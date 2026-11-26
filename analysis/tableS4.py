"""Table S4: impact measures of the England-like programme for Figure 3's worlds and vaccine models.

    python analysis/tableS4.py

After analysis/england.py on the three England sweeps. Reads the england_summary tables of
england-programme (differential-intensity worlds), england-equal-intensity (equal-intensity
worlds, blunting over 12 months, three plausible settings) and england-activity-weights (activity
weights, κ 0.5) and writes, per world and vaccine model, with each world's null vaccine:

- impact_6_7, impact_4_5: diagnosed NG in tiers 6–7 and 4–5 in year 3 (quarters 8–11) against the
  same seeds without the programme (Figure 3A, B);
- did_ratio: UKHSA's comparison of groups, the change in diagnoses in tiers 6–7 from the year before
  the start to year 3, divided by the same change in tiers 4–5;
- backcalc_ve: UKHSA's back-calculated VE, (1 − impact_6_7) / two-dose coverage of tiers 6–7 in year 3;
- cohort_ve: direct VE, the cohort design (Figure 3D);
- amplification: (1 − impact_6_7) / (coverage × cohort_ve), the fall in diagnoses as a multiple of
  the fall that direct protection alone would give.

Writes output/tableS4/: data.csv and tableS4.tex.
"""

import os

import pandas as pd

from common import out_dir, provenance, run_dir
from england import KAPPA_WORLD, SCEN
from tableS5 import TEX_WORLDS, vaccine_cells

SCRIPT = "analysis/tableS4.py"
RUNS = {s: run_dir(s) for s in ("england-programme", "england-equal-intensity", "england-activity-weights")}
NULL = "null_vaccine"


def table():
    rows = []
    for head, note, sweep, world in TEX_WORLDS:
        d = os.path.join(RUNS[sweep], "england_summary")
        imp = pd.read_csv(os.path.join(d, "impact_year3.csv"))
        q = pd.read_csv(os.path.join(d, "impact_by_quarter.csv"))
        ve = pd.read_csv(os.path.join(d, "ve.csv"), dtype={"value": str})
        y3 = q[(q["kind"] == "diagnoses") & (q["group"] == "tiers_4_5") & q["quarter"].between(8, 11)]
        other = y3.groupby(["world", "vaccine"])[["events", "null_events"]].sum()
        other = (other["events"] / other["null_events"]).rename("impact_4_5").reset_index()
        cohort = ve[(ve["design"] == "cohort") & (ve["subgroup"] == "all") & (ve["value"] == "all")]
        t = (imp.rename(columns={"true_ratio_y3": "impact_6_7"})
             .merge(other, on=["world", "vaccine"], how="left")
             .merge(cohort[["world", "vaccine", "ve"]].rename(columns={"ve": "cohort_ve"}), on=["world", "vaccine"]))
        # Figure 3's vaccine models: the world's own rows of SCEN, or for activity weights the
        # differential-intensity rows it has.
        own = "differential" if world == KAPPA_WORLD else world
        vacs = [r[1] for r in SCEN if r[0] == own and r[1] in set(t["vaccine"])] + [NULL]
        t = t[(t["world"] == world) & t["vaccine"].isin(vacs)].copy()
        t["order"] = t["vaccine"].map({v: i for i, v in enumerate(vacs)})
        rows.append(t.sort_values("order").drop(columns="order").assign(sweep=sweep, heading=(head + " " + note).strip()))
    t = pd.concat(rows, ignore_index=True)
    t.loc[t["vaccine"] == NULL, "impact_6_7"] = None
    t.loc[t["vaccine"] == NULL, "impact_4_5"] = None
    t["amplification"] = (1 - t["impact_6_7"]) / (t["dose2_coverage_y3"] * t["cohort_ve"])
    return t


def write_tex(t, path):
    """One tabular: a block of rows per world, each world's null vaccine last."""
    f2 = lambda x: "--" if pd.isna(x) else f"{x:.2f}".replace("-", "$-$")
    f1 = lambda x: "--" if pd.isna(x) else f"{x:.1f}"
    # Narrower column spacing so that nine columns fit the text width (the \input is inside the table's group).
    lines = [r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{lllcccccc}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Impact} & \multicolumn{2}{c}{UKHSA's estimators} & & \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Vaccine & Blunting & Waning & \makecell{Tiers\\6--7} & \makecell{Tiers\\4--5} & "
             r"\makecell{Ratio of\\changes} & \makecell{Back-calc.\\VE} & \makecell{Direct\\VE} & "
             r"\makecell{Amplifi-\\cation} \\"]
    for head, g in t.groupby("heading", sort=False):
        lines += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\textit{{{head}}}}} \\"]
        for r in g.itertuples():
            vac = ("Null", "", "") if r.vaccine == NULL else vaccine_cells(r.vaccine)
            lines.append(" & ".join([*vac, f2(r.impact_6_7), f2(r.impact_4_5), f2(r.did_ratio), f2(r.backcalc_ve),
                                     f2(r.cohort_ve), f1(r.amplification)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    t = table()
    out = out_dir("tableS4")
    t.to_csv(os.path.join(out, "data.csv"), index=False)
    provenance("tableS4", SCRIPT, list(RUNS.values()), outputs=["data.csv", "tableS4.tex"])
    write_tex(t, os.path.join(out, "tableS4.tex"))
    print("wrote", out)


if __name__ == "__main__":
    main()
