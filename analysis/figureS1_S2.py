"""Figure S1, the model at a glance, and Figure S2, its calibration.

    python analysis/figureS1_S2.py [--procs N]

Run analysis/partner_numbers.py first (Figure S2b).

Figure S1 shows the differential-intensity worlds with the vaccine off. A partnership in the trial
group stands for a condomless anal sex partnership. It reruns the calibration-check sweep's cells
(null vaccine; one seed in each of the three plausible observational settings) with the
partnership record on over the first year of follow-up; recording draws no random numbers. The
reruns are cached in runs/model-overview/. Light encounters, when a run has them, are drawn as well.

- (a) Schematic: the two groups' tiers to scale, with each tier's partners a year by type and NG
  prevalence at enrolment (setting p0.3_s0.3), each group's encounters, NG's course, and where the
  two studies draw their people. Parameters are read from the run's configuration.
- (b) A year of partnerships for people in each group's two highest tiers who are in neither study
  (setting p0.3_s0.3).
- (c) Where infections come from: the distribution of P_e over exposure episodes that found the
  receiver susceptible, weighted by P_e (expected infections), so its mean is the incidence-weighted
  mean P_e. Trial enrolees and the observational cohort, both arms (no vaccine), the three
  settings pooled, stacked by partnership type.
- (d) NG prevalence by tier, daily, over the whole run (setting p0.3_s0.3): seeding, burn-in to
  endemic equilibrium, and the study period.

Figure S2: the calibration targets against the same sweep (null vaccine, 10 seeds per setting):
(a) trial placebo NG incidence, trial CT:NG at enrolment, observational NG incidence and CT
diagnoses per NG diagnosis (programme_composition.csv), per setting; (b) the trial enrolees'
partners in 3 months against PROUD's condomless anal sex partners (all partners for contrast), and
the observational group's partners in a year against Natsal-3 (output/partner_numbers/).
"""

import argparse
import json
import os
import pickle
import re
from multiprocessing import Pool

import matplotlib
import matplotlib.lines
import matplotlib.patches as mpatches
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from common import BAND, GRID, GROUP_COLOUR, INK, MUTED, OUTPUT, RUNS, plt, run_dir, save, shade
from ngdiscrepancy import kernels as kn
from ngdiscrepancy import output as out
from ngdiscrepancy.config import make_config, tier_groups
from ngdiscrepancy.model import Model
from partner_numbers import NATSAL, NATSAL_BINS

SCRIPT = "analysis/figureS1_S2.py"
SWEEP = "calibration-check"
SETTINGS = ["p0.15_s0.3", "p0.3_s0.3", "p0.3_s0.7"]
MAIN = "p0.3_s0.3"  # the setting of panels (a), (b) and (d)
SETTING_RE = re.compile(r"obs_c0\.7_(p0\.\d+_s0\.\d)_")
N_EGOS = 10  # per group, half from each of the two highest tiers

GROUP_NAME = {1: "Trial group", 0: "Observational group"}
TYPE_COLOUR = {"persistent": "#9a9a9a", "casual": "#2171b5", "light": "#9ecae1"}
TYPE_NAME = {"persistent": "Persistent", "casual": "Casual", "light": "Light"}
INF_COLOUR = "#D55E00"
CMAP = matplotlib.colormaps["Blues"]
NORM = matplotlib.colors.Normalize(0, 1)


def jobs():
    d = run_dir(SWEEP)
    man = pd.read_csv(os.path.join(d, "manifest.csv"))
    man["setting"] = man["label"].map(lambda s: SETTING_RE.search(s).group(1))
    man = man.sort_values("seed")
    return [(d, man[man["setting"] == s].iloc[0].to_dict()) for s in SETTINGS]


def simulate(args):
    d, row = args
    cfg = make_config({**json.loads(row["overrides"]), "seed": int(row["seed"])})
    probe = Model(cfg)
    w0, w1 = probe.t_pp, probe.t_pp + 365
    m = Model(cfg, record_partnerships=(w0, w1)).run()
    group = tier_groups(cfg)
    tier = m.ist[:, kn.TIER].copy()
    role = out._roles(m)
    p = m.partnerships
    # Partners in the year by type, per person (both ends), then per tier.
    counts = {}
    for code, name in ((kn.SRC_PERSISTENT, "persistent"), (kn.SRC_CASUAL, "casual"), (kn.SRC_LIGHT, "light")):
        q = p[p["type"] == code]
        counts[name] = np.bincount(np.concatenate([q["a"], q["b"]]), minlength=m.N)
    tiers = pd.DataFrame({"tier": np.arange(m.K), "group": group, "n": m.tier_size,
                          **{f"{k}_per_year": [counts[k][tier == j].mean() for j in range(m.K)] for k in counts},
                          "ng_prev": m.prev[m.T_e - 365:m.T_e, :, 0].mean(axis=0) / m.tier_size,
                          "ct_prev": m.prev[m.T_e - 365:m.T_e, :, 1].mean(axis=0) / m.tier_size})
    # Exposure episodes that found the receiver susceptible (as mean P_e: output.burst_summary).
    bu = out.bursts(m)
    s = bu[(bu["censored"] != 2) & (bu["receiver_susceptible_at_start"] == 1)]
    r = role[s["receiver"].to_numpy()]
    s = pd.DataFrame({"study": np.where(r <= 2, "trial", "programme"), "type": s["partnership_type"].to_numpy(),
                      "p_e": -np.expm1(-s["hazard"].to_numpy()), "infected": s["receiver_infected"].to_numpy()})[r > 0]
    # Egos for the timelines: each group's two highest tiers, in neither study.
    rng = np.random.default_rng(1)
    egos = []
    for g in (1, 0):
        for k in np.flatnonzero(group == g)[-2:][::-1]:
            egos += [(g, k, i) for i in rng.choice(np.flatnonzero((tier == k) & (role == 0)), N_EGOS // 2, replace=False)]
    ids = np.array([e[2] for e in egos])
    ego_p = p[np.isin(p["a"], ids) | np.isin(p["b"], ids)]
    ep = out.episodes(m)
    ep = ep[(ep["pathogen"] == "ng") & ep["id"].isin(ids) & (ep["t_end"] >= w0) & (ep["t_infected"] < w1)]
    ego_bu = bu[bu["receiver"].isin(ids) & (bu["receiver_infected"] == 1) & (bu["start"] < w1)]
    # Per-act escape probability in a casual partnership, by receiver tier.
    ch = m.ng_ch
    cond = ch[:, :, 3]
    left = np.cumprod(np.concatenate([np.ones((ch.shape[0], 1)), 1 - cond[:, :-1]], axis=1), axis=1)
    escape = (left * cond * np.exp(-ch[:, :, 0])).sum(axis=1)
    return dict(setting=SETTING_RE.search(row["label"]).group(1), run_dir=d, cell=row["cell"], seed=int(row["seed"]),
                cfg=cfg, tiers=tiers, episodes_pe=s, egos=egos, ego_p=ego_p, ego_ep=ep, ego_bu=ego_bu,
                escape=escape, light_p=cfg["exposure"]["light_per_act_prob"], tier=tier, w0=w0,
                prev=m.prev.copy(), tier_size=m.tier_size.copy(), T_e=m.T_e, t_dose2=m.t_dose2, t_pp=m.t_pp,
                F=m.F, T_end=m.T_end)


def load_sims(procs):
    """The reruns, cached in runs/model-overview/."""
    js = jobs()
    key = "_".join(f"{os.path.basename(d)}-{r['cell']}-{r['seed']}" for d, r in js)
    os.makedirs(os.path.join(RUNS, "model-overview"), exist_ok=True)
    cache = os.path.join(RUNS, "model-overview", f"{key}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    with Pool(procs) as pool:
        sims = pool.map(simulate, js)
    with open(cache, "wb") as f:
        pickle.dump(sims, f)
    return sims


def months(t, w0):
    return (np.asarray(t, dtype=float) - w0) / 30.44


def ego_partnerships(sim, ego):
    p = sim["ego_p"]
    mine = p[(p["a"] == ego) | (p["b"] == ego)].copy()
    w0 = sim["w0"]
    mine["start_m"] = months(mine["start"].clip(lower=w0), w0)
    mine["end_m"] = months(mine["end"].clip(upper=w0 + 365), w0)
    k = sim["tier"][ego]
    lam_l = -np.log1p(-(sim["light_p"] or 0.0))
    mine["p_e"] = np.select([mine["type"] == kn.SRC_CASUAL, mine["type"] == kn.SRC_LIGHT],
                            [1 - sim["escape"][k] ** mine["acts"].clip(lower=0),
                             -np.expm1(-lam_l * mine["acts"].clip(lower=0))], np.nan)
    return mine


# --- (a) schematic -----------------------------------------------------------------------------------

def group_lines(cfg, g, sim):
    """The encounter and study lines of group g's block, from the run's configuration."""
    b, ng, ex = cfg["behaviour"], cfg["ng"], cfg["exposure"]
    shares = np.asarray(ex["group_shares"][g])
    chans = [(c, s) for c, s in zip(ex["channels"], shares) if s > 0]
    clump = sum(s * c["clumping"] for c, s in chans)
    acts = b["group_casual_acts_mean"][g]
    per_act = " or ".join(f"{c['per_act_prob']:g}" for c, _ in chans)
    split = " (half of acts each)" if len(chans) == 2 and np.allclose(shares[shares > 0], 0.5) else ""
    sym = ng["group_p_symptomatic"][g]
    light = (b["group_light_ratio"] or [0, 0])[g]
    kappa = (b["group_activity_shape"] or [None, None])[g]
    lines = [(None, {1: "Partners: condomless anal sex partners", 0: "Partners: sexual partners"}[g]),
             ("persistent", f"Persistent: {clump:.0%} of acts; {b['persistent_act_rate']:g} a day, "
                            f"{b['persistent_duration_mean'] / 30.44:.0f} months on average"),
             ("casual", f"Casual: {acts:g} acts; NG per act {per_act}{split}")]
    if light:
        lines.append(("light", f"Light: {light:.0f} per casual one; 1 act, NG per act "
                               f"{ex['light_per_act_prob']:g}, no CT"))
    act = ("activity varies within tiers" if kappa is not None and np.isfinite(kappa)
           else "activity even within tiers")
    lines.append((None, f"{sym:.0%} of NG symptomatic; {act}"))
    if g == 1:
        c = cfg["trial"]["cohorts"][0]
        lines.append(("study", f"Trial: {2 * c['n_per_arm']} from the outlined tiers, with NG in "
                               f"{cfg['timeline']['eligibility_window'] / 30.44:.0f} months"))
    else:
        pr = cfg["programme"]
        n = pr["cohort_fraction"] * sim["tiers"].loc[sim["tiers"]["group"] == g, "n"].sum()
        lines.append(("study", f"Case-control: a random {n:,.0f}, {pr['coverage']:.0%} vaccinated"))
    return lines


def pct(v):
    return f"{100 * v:.1f}%" if v >= 0.01 else f"{100 * v:.2g}%"


def icon(ax, kind, x, y, colour):
    if kind == "persistent":
        ax.plot([x - 0.9, x + 0.9], [y, y], color=TYPE_COLOUR["persistent"], lw=2.6, solid_capstyle="butt")
    elif kind == "casual":
        ax.scatter([x], [y], s=14, color=TYPE_COLOUR["casual"], edgecolors=INK, linewidths=0.3, zorder=3)
    elif kind == "light":
        ax.plot([x, x], [y - 1.4, y + 1.4], color=TYPE_COLOUR["light"], lw=1.0)
    elif kind == "study":
        ax.scatter([x], [y], s=12, marker="s", color=colour, edgecolors=INK, linewidths=0.4, zorder=3)


def draw_group(ax, sim, g, x0):
    cfg, t = sim["cfg"], sim["tiers"]
    t = t[t["group"] == g].sort_values("tier", ascending=False)  # most active first
    colour = GROUP_COLOUR[g]
    top, height = 82.0, 48.0
    share = t["n"] / t["n"].sum()
    ax.text(x0, 101, GROUP_NAME[g], fontsize=8, color=INK, weight="bold", va="top")
    # The trial group is all GBMSM; the trials enrol from its outlined top tiers (England's 15% eligible on
    # partner numbers).
    sub = {1: "GBMSM; the outlined tiers stand in for those on PrEP or living with HIV",
           0: "people; stands in for adolescents and young adults"}[g]
    ax.text(x0, 96, f"{t['n'].sum():,.0f} {sub}", fontsize=6.3, color=MUTED, va="top")
    light = sim["tiers"]["light_per_year"].sum() > 0
    cols = ([(x0 + 7.5, "Share"), (x0 + 15, "Main partners\na year"), (x0 + 23, "Light\na year"),
             (x0 + 31, "NG\nprevalence")] if light else
            [(x0 + 7.5, "Share"), (x0 + 17, "Partners\na year"), (x0 + 28, "NG\nprevalence")])
    for x, h in cols:
        ax.text(x, 84, h, fontsize=5.6, color=MUTED, ha="center", va="bottom", linespacing=0.95)
    rows_y = [80.5, 75.0, 69.5, 52.0]
    y = top
    n_tiers = len(t)
    for i, (_, r) in enumerate(t.iterrows()):
        h = height * share.iloc[i]
        f = 1.0 - 0.22 * i
        eligible = g == 1 and i < 2
        ax.add_patch(mpatches.Rectangle((x0, y - h), 4, h, facecolor=shade(colour, f), edgecolor=INK,
                                        lw=1.1 if eligible else 0.3, zorder=2))
        mid, ry = y - h / 2, rows_y[i]
        ax.plot([x0 + 4.2, x0 + 4.9], [mid, ry], color=MUTED, lw=0.4)
        main = r["persistent_per_year"] + r["casual_per_year"]
        vals = [f"{share.iloc[i]:.0%}", f"{main:.1f}", *([f"{r['light_per_year']:.0f}" if r["light_per_year"] else "–"]
                                                          if light else []), pct(r["ng_prev"])]
        for (x, _), v in zip(cols, vals):
            ax.text(x, ry, v, fontsize=6.3, color=INK, ha="center", va="center")
        y -= h
    if g == 0:  # the case-control samples every tier
        ax.add_patch(mpatches.Rectangle((x0 - 0.6, top - height - 0.6), 5.2, height + 1.2, facecolor="none",
                                        edgecolor=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=3))
    for j, (kind, text) in enumerate(group_lines(cfg, g, sim)):
        yy = 28 - 4.9 * j
        icon(ax, kind, x0 + 1.2, yy, colour)
        ax.text(x0 + 3, yy, text, fontsize=6.0, color=INK, va="center")


def draw_schematic(ax, sim):
    cfg = sim["cfg"]
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    draw_group(ax, sim, 1, 0.0)
    draw_group(ax, sim, 0, 62.0)
    # Bridging between the groups. 1 − within_group is the share of stubs leaving their tier's pool
    # that go to the population-wide pool, not of partnerships: 0.6–0.9% of the observational
    # group's partnerships and 1.1–1.3% of the trial group's are with the other group, so the label
    # gives the measured share.
    ax.annotate("", xy=(61, 70), xytext=(39.5, 70),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(50.25, 72, "About 1% of each group's\npartnerships with the other", fontsize=6.3, color=INK,
            ha="center", va="bottom", linespacing=1.0)
    # NG's course, the same in both groups but for the symptomatic share.
    ng, bg = cfg["ng"], cfg["testing"]["background_interval"]
    ax.text(50.25, 60, "NG infection", fontsize=6.6, color=INK, weight="bold", ha="center", va="top")
    course = [f"Symptomatic: treated after\nabout {ng['treatment_delay_mean']:.0f} days",
              f"Otherwise: found at a screen\n(every {min(bg) / 30.44:.0f}–{max(bg) / 30.44:.0f} months by tier)\n"
              f"or clears (mean {ng['natural_duration_mean'] / 30.44:.0f} months)",
              "Then susceptible again.\nCT spreads alongside"]
    y = 55.5
    for c in course:
        ax.text(50.25, y, c, fontsize=5.9, color=INK, ha="center", va="top", linespacing=1.0)
        y -= 4.1 * (c.count("\n") + 1) + 1.2
    # The study time line: burn-in, then days from enrolment.
    tl = cfg["timeline"]
    pp = tl["dose_interval"] + tl["pp_start_after_dose2"]
    end = pp + tl["follow_up_days"]
    y0, xa, xb = 14.0, 44.0, 60.5
    x = lambda d: xa + (xb - xa) * d / end
    ax.text(50.25, y0 + 8, "Time line", fontsize=6.6, color=INK, weight="bold", ha="center", va="bottom")
    ax.plot([39.5, 42.3], [y0, y0], color=MUTED, lw=2.4, solid_capstyle="butt")
    ax.text(40.9, y0 + 1.8, f"{tl['burn_in_days'] / 365:.0f}-year\nburn-in", fontsize=5.4, color=MUTED,
            ha="center", va="bottom", linespacing=0.95)
    ax.text(43.15, y0, "//", fontsize=5.4, color=MUTED, ha="center", va="center")
    ax.plot([xa, xb], [y0, y0], color=MUTED, lw=0.8)
    ax.plot([x(pp), x(end)], [y0, y0], color=INK, lw=2.4, solid_capstyle="butt")
    for d in (0, tl["dose_interval"], pp, end):
        ax.plot([x(d), x(d)], [y0 - 1.0, y0 + 1.0], color=INK, lw=0.7)
    ax.text(x(0), y0 + 1.8, "doses", fontsize=5.4, color=MUTED, va="bottom")
    ax.text((x(pp) + x(end)) / 2 + 1, y0 + 1.8, "follow-up", fontsize=5.4, color=MUTED, ha="center", va="bottom")
    ax.text(x(0), y0 - 1.8, f"0, {tl['dose_interval']}", fontsize=5.4, color=MUTED, va="top")
    ax.text(x(pp) + 2.2, y0 - 1.8, f"{pp}", fontsize=5.4, color=MUTED, ha="center", va="top")
    ax.text(x(end), y0 - 1.8, f"{end}", fontsize=5.4, color=MUTED, ha="right", va="top")
    ax.text(52, y0 - 6.0, "days from enrolment", fontsize=5.4, color=MUTED, ha="center", va="top")


# --- (b) a year of partnerships ----------------------------------------------------------------------

def draw_timelines(axes, sim):
    size = lambda acts: 4 + 6 * np.asarray(acts, dtype=float)
    data = []
    for ax, g in zip(axes, (1, 0)):
        egos = [(k, i) for gg, k, i in sim["egos"] if gg == g]
        rows = [(k, i, ego_partnerships(sim, i)) for k, i in egos]
        rows.sort(key=lambda r: (-r[0], -len(r[2])))
        n = len(rows)
        for y, (k, ego, r) in enumerate(rows):
            y = n - 1 - y
            per = r[r["type"] == kn.SRC_PERSISTENT].sort_values("start_m")
            lane_end = []
            for _, q in per.iterrows():
                lane = next((i for i, e in enumerate(lane_end) if e <= q["start_m"]), len(lane_end))
                lane_end[lane:lane + 1] = [q["end_m"]]
                yy = y + 0.12 + 0.17 * lane
                ax.plot([q["start_m"], q["end_m"]], [yy, yy], color=TYPE_COLOUR["persistent"], lw=2.6,
                        solid_capstyle="butt", zorder=1)
            li = r[r["type"] == kn.SRC_LIGHT]
            ax.vlines(li["start_m"], y - 0.02, y + 0.26, color=TYPE_COLOUR["light"], lw=0.6, zorder=1)
            cas = r[r["type"] == kn.SRC_CASUAL]
            ax.scatter(cas["start_m"], np.full(len(cas), y + 0.12), s=size(cas["acts"]), c=cas["p_e"], cmap=CMAP,
                       norm=NORM, edgecolors=INK, linewidths=0.3, zorder=3)
            ep = sim["ego_ep"][sim["ego_ep"]["id"] == ego]
            for _, e in ep.iterrows():
                a = months(max(e["t_infected"], sim["w0"]), sim["w0"])
                b = months(min(e["t_end"], sim["w0"] + 365), sim["w0"])
                ax.plot([a, b], [y - 0.22, y - 0.22], color=INF_COLOUR, lw=1.3, solid_capstyle="butt", zorder=2)
            for _, b in sim["ego_bu"][sim["ego_bu"]["receiver"] == ego].iterrows():
                if b["partnership_type"] in ("casual", "light"):
                    ax.scatter([months(b["start"], sim["w0"])], [y + 0.12], s=48, facecolors="none", edgecolors=INK,
                               linewidths=0.8, zorder=4)
                else:
                    e = ep[(ep["t_infected"] >= b["start"]) & (ep["t_infected"] <= b["end"])]
                    for t in e["t_infected"]:
                        ax.plot([months(t, sim["w0"])] * 2, [y - 0.1, y + 0.34], color=INK, lw=0.9, zorder=4)
            data.append(r.assign(group=GROUP_NAME[g], ego=ego, ego_tier=k, row=y))
        ax.set_title(GROUP_NAME[g], loc="left", fontsize=7.5, color=INK, pad=3)
        ax.set_xlim(-0.2, 12.2)
        ax.set_xticks(range(0, 13, 3))
        ax.set_ylim(-0.6, n - 0.35)
        ax.axhline(n / 2 - 0.5, color=GRID, lw=0.8)
        ax.grid(False)
        ax.tick_params(labelsize=6.5, length=0)
        ax.set_xlabel("Months", fontsize=7)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks([n * 3 / 4 - 0.5, n / 4 - 0.5])
    axes[0].set_yticklabels(["Highest\ntier", "Second\ntier"], fontsize=6.5)
    axes[1].tick_params(labelleft=False)
    L = matplotlib.lines.Line2D
    handles = [L([], [], color=TYPE_COLOUR["persistent"], lw=2.6, label="Persistent partnership"),
               L([], [], ls="", marker="o", markersize=4, markerfacecolor=TYPE_COLOUR["casual"], markeredgecolor=INK,
                 markeredgewidth=0.3, label=r"Casual encounter (size: acts; colour: $P_\mathrm{e}$, scale in c)"),
               *([L([], [], ls="", marker="|", markersize=5, markeredgecolor=TYPE_COLOUR["light"],
                    label="Light encounter")] if (sim["ego_p"]["type"] == kn.SRC_LIGHT).any() else []),
               L([], [], color=INF_COLOUR, lw=1.3, label="Own NG infection"),
               L([], [], ls="", marker="o", markersize=6.5, markerfacecolor="none", markeredgecolor=INK,
                 label="Transmitting encounter"),
               L([], [], ls="", marker="|", markersize=7, markeredgecolor=INK, label="Infection from a persistent partner")]
    return handles, pd.concat(data, ignore_index=True)


# --- (c) where infections come from -------------------------------------------------------------------

BINS = np.linspace(0, 1, 26)


def pe_table(sims):
    s = pd.concat([x["episodes_pe"] for x in sims], ignore_index=True)
    rows = []
    for study, g in s.groupby("study"):
        tot = g["p_e"].sum()
        pbar = (g["p_e"] ** 2).sum() / tot
        for typ, h in g.groupby("type"):
            w, _ = np.histogram(h["p_e"], BINS, weights=h["p_e"] / tot)
            rows += [dict(study=study, type=typ, lo=a, hi=b, share=v, type_share=h["p_e"].sum() / tot, pbar=pbar,
                          episodes=len(g), infections=int(g["infected"].sum()))
                     for a, b, v in zip(BINS[:-1], BINS[1:], w)]
    return pd.DataFrame(rows)


def draw_pe(axes, tab, n_runs):
    for ax, study, title in zip(axes, ("trial", "programme"),
                                ("Trial enrolees", "Observational cohort")):
        d = tab[tab["study"] == study]
        bottom = np.zeros(len(BINS) - 1)
        for typ in ("light", "persistent", "casual"):
            h = d[d["type"] == typ]
            if h.empty:
                continue
            ax.bar(h["lo"], h["share"], width=np.diff(BINS) * 0.88, bottom=bottom, align="edge",
                   color=TYPE_COLOUR[typ], edgecolor="none", label=f"{TYPE_NAME[typ]} {h['type_share'].iloc[0]:.0%}")
            bottom += h["share"].to_numpy()
        pbar = d["pbar"].iloc[0]
        ax.axvline(pbar, color=INK, lw=0.8, ls=(0, (2, 1.5)))
        right = pbar < 0.8
        ax.text(pbar + (0.015 if right else -0.015), 0.97, f"mean {pbar:.2f}", transform=ax.get_xaxis_transform(),
                fontsize=6.2, color=INK, va="top", ha="left" if right else "right")
        ax.set_title(title, loc="left", fontsize=7.5, color=INK, pad=3)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=6.5)
        ax.set_ylabel("Share of\ninfections", fontsize=6.8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.grid(axis="x", visible=False)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], fontsize=6.0, loc="upper right",
                  bbox_to_anchor=(0.5, 0.86) if study == "trial" else (1.0, 0.86),
                  handlelength=1.0, handleheight=0.7, borderaxespad=0.2, labelspacing=0.25)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel(r"$P_\mathrm{e}$: probability the episode infects", fontsize=7)


def colour_strip(fig, ax):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.006, pos.width, 0.006])
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=CMAP, norm=NORM, extent=(0, 1, 0, 1))
    cax.axis("off")


# --- (d) prevalence ------------------------------------------------------------------------------------

def draw_prevalence(ax, sim):
    prev = sim["prev"][:, :, 0] / sim["tier_size"]
    group = sim["tiers"]["group"].to_numpy()
    years = (np.arange(len(prev)) - sim["T_e"]) / 365.25
    rows = []
    for g in (1, 0):
        ks = np.flatnonzero(group == g)
        for i, k in enumerate(ks[::-1]):
            y = pd.Series(prev[:, k]).rolling(91, min_periods=1, center=True).mean().to_numpy()
            y = np.where(y > 0, y, np.nan)
            ax.plot(years, y, color=shade(GROUP_COLOUR[g], 1.0 - 0.22 * i), lw=1.0)
            rows.append(pd.DataFrame({"group": GROUP_NAME[g], "tier": k, "year": years[::30], "ng_prev": y[::30]}))
    end = (sim["T_end"] - sim["T_e"]) / 365.25
    ax.axvspan(0, end, color=BAND, alpha=0.6, lw=0)
    ax.text(end / 2, 0.03, "studies", transform=ax.get_xaxis_transform(), fontsize=6.0, color=MUTED, ha="center",
            va="bottom", rotation=90)
    ax.text(years[0] + 0.6, sim["cfg"]["population"]["seed_prevalence_ng"],
            f"seeded at {sim['cfg']['population']['seed_prevalence_ng']:.0%}", fontsize=6.0, color=MUTED, va="center")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.5)
    ax.set_xlim(years[0], end)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Years from enrolment", fontsize=7)
    ax.set_ylabel("NG prevalence by tier\n(darker: more active)", fontsize=6.8)
    ax.grid(axis="x", visible=False)
    L = matplotlib.lines.Line2D
    ax.legend(handles=[L([], [], color=GROUP_COLOUR[1], lw=1.0, label="Trial group"),
                       L([], [], color=GROUP_COLOUR[0], lw=1.0, label="Observational group")],
              fontsize=6.0, loc="upper right", bbox_to_anchor=(0.9, 1.0), ncol=2, handlelength=1.2,
              borderaxespad=0.2, columnspacing=1.0)
    return pd.concat(rows, ignore_index=True)


def fig_overview(sims):
    main = next(s for s in sims if s["setting"] == MAIN)
    fig = plt.figure(figsize=(7.2, 8.6))
    outer = GridSpec(2, 1, figure=fig, height_ratios=[3.1, 4.6], hspace=0.08, left=0.07, right=0.985, top=0.985,
                     bottom=0.11)
    ax_a = fig.add_subplot(outer[0])
    draw_schematic(ax_a, main)
    bottom = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.35, 1], wspace=0.24)
    gb = GridSpecFromSubplotSpec(1, 2, subplot_spec=bottom[0], wspace=0.06)
    ax_b = [fig.add_subplot(gb[0]), fig.add_subplot(gb[1])]
    ax_b[1].sharey(ax_b[0])
    handles, ego_data = draw_timelines(ax_b, main)
    gr = GridSpecFromSubplotSpec(3, 1, subplot_spec=bottom[1], height_ratios=[1, 1, 1.45], hspace=0.42)
    ax_c = [fig.add_subplot(gr[0]), fig.add_subplot(gr[1])]
    ax_c[1].sharex(ax_c[0])
    tab = pe_table(sims)
    draw_pe(ax_c, tab, len(sims))
    ax_d = fig.add_subplot(gr[2])
    prev = draw_prevalence(ax_d, main)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(ax_b[0].get_position().x0 - 0.04, 0.062), ncol=2,
               fontsize=6.0, frameon=False, handlelength=1.6, columnspacing=1.2, labelspacing=0.35)
    colour_strip(fig, ax_c[1])
    for ax, letter, dx in ((ax_a, "a", -0.06), (ax_b[0], "b", -0.055), (ax_c[0], "c", -0.06), (ax_d, "d", -0.06)):
        pos = ax.get_position()
        fig.text(pos.x0 + dx, pos.y1 + (0.0 if ax is ax_a else 0.012), letter, fontsize=10, weight="bold",
                 color=INK, va="bottom" if ax is not ax_a else "top")
    tiers = pd.concat([s["tiers"].assign(setting=s["setting"]) for s in sims], ignore_index=True)
    data = pd.concat([tiers.assign(panel="a"), ego_data.assign(panel="b"), tab.assign(panel="c"),
                      prev.assign(panel="d")], ignore_index=True)
    return fig, data


# --- Figure S2: calibration -----------------------------------------------------------------------------

TARGETS = [("trial_ng", "Trial group: placebo NG\nper 100 PY", 44.5),
           ("trial_ct_ratio", "Trial group: CT:NG\nat enrolment", 0.77),
           ("obs_ng", "Observational: NG\nper 100 PY (unvaccinated)", 0.52),
           ("obs_ct_ratio", "Observational: CT per\nNG diagnosis", 4.5)]
SETTING_COLOUR = {"p0.15_s0.3": "#cbc9e2", "p0.3_s0.3": "#9e9ac8", "p0.3_s0.7": "#6a51a3"}  # apart from the blues
# As the paper writes the settings: observational per-act probability p and symptomatic share s.
SETTING_LABEL = {st: "$p$ = {}, $s$ = {}".format(*re.fullmatch(r"p([\d.]+)_s([\d.]+)", st).groups()) for st in SETTING_COLOUR}
DATA_COLOUR = INF_COLOUR
# PROUD baseline (Dolling et al. 2016, Trials): partners in the last 90 days, median (IQR).
PROUD = [("PROUD: condomless anal,\nreceptive", 1, 2, 5), ("PROUD: condomless anal,\ninsertive", 1, 2, 6),
         ("PROUD: all partners\n(not modelled)", 5, 10, 20)]


def calibration_table():
    """Per plausible setting: the trial's placebo NG incidence and CT:NG at enrolment, and the
    observational NG incidence among the programme's unvaccinated, with SEs over seeds (as
    the light-encounter checks); CT per NG diagnosis from programme_composition.csv."""
    d = run_dir(SWEEP)
    man = pd.read_csv(os.path.join(d, "manifest.csv"), usecols=["cell", "seed", "label"])
    met = pd.read_csv(os.path.join(d, "run_metrics.csv")).merge(man, on=["cell", "seed"])
    met["setting"] = met["label"].map(lambda s: SETTING_RE.search(s).group(1))
    comp = pd.read_csv(os.path.join(d, "programme_composition.csv"))
    comp["setting"] = comp["label"].map(lambda s: SETTING_RE.search(s).group(1))
    rows = []
    for st in SETTINGS:
        g = met[met["setting"] == st]
        c = comp[comp["setting"] == st].iloc[0]
        se = lambda col: g[col].std() / np.sqrt(len(g))
        rows.append(dict(setting=st, seeds=len(g), trial_ng=g["main_inc_diag_placebo"].mean(),
                         trial_ng_se=se("main_inc_diag_placebo"),
                         trial_ct_ratio=g["trial_main_share_ct_at_enrolment"].mean()
                         / g["trial_main_share_ng_at_enrolment"].mean(),
                         obs_ng=g["programme_inc_diag_placebo"].mean(), obs_ng_se=se("programme_inc_diag_placebo"),
                         obs_ct_ratio=c["inc_ct_diag"] / c["inc_diag"]))
    return pd.DataFrame(rows)


def fig_calibration():
    cal = calibration_table()
    part = pd.read_csv(os.path.join(OUTPUT, "partner_numbers", "partners.csv"))
    enr = part[part["source"] == "model enrolees"].iloc[0]
    obs = part[(part["source"] == "model observational group") & part["setting"].isin(SETTINGS)]
    obs = obs.drop(columns=["source", "q25_3m", "median_3m", "q75_3m"])
    fig = plt.figure(figsize=(7.2, 4.8))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.25], hspace=0.8, wspace=0.45, left=0.1, right=0.99,
                  top=0.9, bottom=0.12)
    for j, (col, title, target) in enumerate(TARGETS):
        ax = fig.add_subplot(gs[0, j])
        for i, st in enumerate(SETTINGS):
            r = cal[cal["setting"] == st].iloc[0]
            se = r.get(f"{col}_se")
            ax.errorbar([r[col]], [i], xerr=None if se is None or pd.isna(se) else 1.96 * se, fmt="o", ms=4.5,
                        color=SETTING_COLOUR[st], mec=INK, mew=0.4, ecolor=MUTED, elinewidth=0.7, capsize=0)
        ax.axvline(target, color=DATA_COLOUR, lw=1.0)
        ax.set_title(title, fontsize=6.8, color=INK, loc="left")
        ax.set_yticks(range(len(SETTINGS)))
        ax.set_yticklabels([SETTING_LABEL[st] for st in SETTINGS] if j == 0 else [], fontsize=6.5)
        ax.set_ylim(len(SETTINGS) - 0.5, -0.5)
        ax.margins(x=0.25)
        ax.tick_params(labelsize=6.3)
        ax.grid(axis="y", visible=False)
    # Trial enrolees' partners in 3 months against PROUD.
    ax = fig.add_subplot(gs[1, :2])
    rows = [("Model enrolees", enr["q25_3m"], enr["median_3m"], enr["q75_3m"], GROUP_COLOUR[1])] + [
        (lab, lo, med, hi, DATA_COLOUR if "not modelled" not in lab else MUTED) for lab, lo, med, hi in PROUD]
    for i, (lab, lo, med, hi, c) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=c, lw=2.2, solid_capstyle="butt", alpha=0.5 if c == MUTED else 1)
        ax.plot([med], [i], "o", ms=5, color=c, mec=INK, mew=0.4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.3)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Trial enrolees: partners in 3 months, median and IQR", fontsize=7)
    ax.tick_params(labelsize=6.3)
    ax.grid(axis="y", visible=False)
    # The observational group's partners in a year against Natsal-3.
    ax = fig.add_subplot(gs[1, 2:])
    cols = {"0": "obs_1y_0", "1": "obs_1y_1", "2": "obs_1y_2", "3-4": "obs_1y_3-4", "5+": "obs_1y_5+"}
    series = [(f"Natsal-3 {sex}, 16–24", [NATSAL[sex][b] / 100 for b in NATSAL_BINS], c)
              for sex, c in (("men", DATA_COLOUR), ("women", "#f0a875"))]
    series += [(f"Model, {SETTING_LABEL[r['setting']]}", [r[cols[b]] for b in NATSAL_BINS], SETTING_COLOUR[r["setting"]])
               for _, r in obs.set_index("setting").loc[SETTINGS].reset_index().iterrows()]
    w = 0.8 / len(series)
    for i, (lab, v, c) in enumerate(series):
        ax.bar(np.arange(len(NATSAL_BINS)) + (i - (len(series) - 1) / 2) * w, v, width=w * 0.9, color=c,
               label=lab, edgecolor="none")
    ax.set_xticks(range(len(NATSAL_BINS)))
    ax.set_xticklabels(NATSAL_BINS, fontsize=6.5)
    ax.set_xlabel("Observational group: partners in a year", fontsize=7)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.tick_params(labelsize=6.3)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=5.8, loc="upper right", handlelength=1.0, labelspacing=0.25)
    L = matplotlib.lines.Line2D
    handles = ([L([], [], color=DATA_COLOUR, lw=1.0, label="Target (data)")]
               + [L([], [], ls="", marker="o", ms=4.5, mfc=SETTING_COLOUR[st], mec=INK, mew=0.4, label=f"Model, {SETTING_LABEL[st]}")
                  for st in SETTINGS])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6.0,
               handlelength=1.2, columnspacing=1.2)
    # The runs behind each panel (calibration-check, 10 runs per setting, no vaccine; partners from
    # partner_numbers.py) are given in the paper's caption, not drawn.
    for x, y, letter in ((0.005, 0.92, "a"), (0.005, 0.47, "b")):
        fig.text(x, y, letter, fontsize=10, weight="bold", color=INK)
    part = pd.concat([pd.DataFrame([dict(source="model enrolees", q25_3m=enr["q25_3m"], median_3m=enr["median_3m"],
                                         q75_3m=enr["q75_3m"])]),
                      pd.DataFrame([dict(source=lab.replace("\n", " "), q25_3m=lo, median_3m=med, q75_3m=hi)
                                    for lab, lo, med, hi in PROUD]),
                      obs.assign(source="model observational group")], ignore_index=True)
    data = pd.concat([cal.assign(panel="a"), part.assign(panel="b")], ignore_index=True)
    return fig, data


def main(procs):
    sims = load_sims(procs)
    fig, data = fig_overview(sims)
    save(fig, "figureS1", data, [run_dir(SWEEP)], SCRIPT)
    fig, data = fig_calibration()
    save(fig, "figureS2", data, [run_dir(SWEEP)], SCRIPT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    main(ap.parse_args().procs)
