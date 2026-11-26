"""Output tables from a finished run, and writing them to a scenario directory.

Times in the individual tables are relative to the per-protocol start: r = t - t_pp + 1, so
follow-up days are 1..F, and an event on day r is in follow-up if r < Tmax = F + 1 (the `tmax`
statistic). "Never" is 99999.
"""

import json
import os

import numpy as np
import pandas as pd

from . import kernels as kn

NEVER_OUT = 99999
ROUTE_NAMES = {kn.ROUTE_ONGOING: "ongoing", kn.ROUTE_NATURAL: "natural",
               kn.ROUTE_SYMPTOMATIC: "symptomatic", kn.ROUTE_BACKGROUND: "background_test",
               kn.ROUTE_VISIT: "trial_visit"}
SOURCE_NAMES = {kn.SRC_SEED: "seed", kn.SRC_PERSISTENT: "persistent", kn.SRC_CASUAL: "casual", kn.SRC_LIGHT: "light"}
PARTNERSHIP_NAMES = np.array(["persistent", "casual", "light"])


def episodes(m):
    """Every logged infection, both pathogens, with absolute and relative times."""
    log = m.ilog[: m.ilog_n[0]]
    df = pd.DataFrame({
        "id": log[:, kn.IL_ID],
        "pathogen": np.where(log[:, kn.IL_PATH] == 0, "ng", "ct"),
        "t_infected": log[:, kn.IL_T],
        "source_type": [SOURCE_NAMES[s] for s in log[:, kn.IL_SRC]],
        "acts_before_transmission": log[:, kn.IL_ACTS],
        "t_end": np.where(log[:, kn.IL_TEND] >= kn.NEVER, NEVER_OUT, log[:, kn.IL_TEND]),
        "end_route": [ROUTE_NAMES[r] for r in log[:, kn.IL_ROUTE]],
        "v_at_infection": m.ilog_v[: m.ilog_n[0]],
        "t_natural_clearance_drawn": log[:, kn.IL_TNAT],
        "t_presentation_drawn": np.where(log[:, kn.IL_TTREAT] >= kn.NEVER, NEVER_OUT, log[:, kn.IL_TTREAT]),
    })
    df["diagnosed"] = df["end_route"].isin(["symptomatic", "background_test", "trial_visit"])
    df["r_infected"] = df["t_infected"] - m.t_pp + 1
    df["r_end"] = np.where(df["end_route"] == "ongoing", NEVER_OUT, df["t_end"] - m.t_pp + 1)
    return df


def bursts(m):
    log = m.blog[: m.blog_n[0]]
    return pd.DataFrame({
        "partnership_type": PARTNERSHIP_NAMES[log[:, kn.BL_TYPE]],
        "partnership_id": log[:, kn.BL_PID],
        "source": log[:, kn.BL_SRC],
        "receiver": log[:, kn.BL_RECV],
        "receiver_tier": m.ist[log[:, kn.BL_RECV], kn.TIER],
        "start": log[:, kn.BL_START],
        "end": log[:, kn.BL_END],
        "acts": log[:, kn.BL_ACTS],
        "challenges": log[:, kn.BL_CHAL],
        "receiver_susceptible_at_start": log[:, kn.BL_SUSC],
        "receiver_infected": log[:, kn.BL_INF],
        "censored": log[:, kn.BL_CENS],
        "receiver_v": m.blog_v[: m.blog_n[0], 0],
        # Sum over the burst's at-risk days of that day's infection probability, until the receiver
        # is first infected by this burst; its expectation equals receiver_infected.
        "compensator": m.blog_v[: m.blog_n[0], 1],
        "compensator_variance": m.blog_v[: m.blog_n[0], 2],
        # Sum over the burst's acts of the per-act hazard for an unvaccinated receiver; with exposure
        # channels, P_b = 1 - exp(-hazard).
        "hazard": m.blog_v[: m.blog_n[0], 3],
    })


def _individuals(m, ids, vaccinated, v, blunted, prior_inf, prior_diag, blunt_inf, prior_diag_12m, at_dose, ep,
                bu):
    """One row per individual: study variables, plus ground truth."""
    in_window = lambda r: (r >= 1) & (r <= m.F)
    ng = ep[ep["pathogen"] == "ng"]
    diag = ng[ng["diagnosed"] & in_window(ng["r_end"])]
    first_diag = diag.groupby("id")["r_end"].min()
    n_diag = diag.groupby("id").size()
    inf = ng[in_window(ng["r_infected"])]
    first_inf = inf.groupby("id")["r_infected"].min()
    n_inf = inf.groupby("id").size()
    # By detection route (symptomatic presentation against screening: trial visit or background
    # test) and by the source partnership type of the infection.
    symp = diag["end_route"] == "symptomatic"
    first_diag_symp = diag[symp].groupby("id")["r_end"].min()
    first_diag_screen = diag[~symp].groupby("id")["r_end"].min()
    n_diag_symp = diag[symp].groupby("id").size()
    n_diag_screen = diag[~symp].groupby("id").size()
    types = ("casual", "persistent") + (("light",) if m.light else ())
    n_diag_src = {t: diag[diag["source_type"] == t].groupby("id").size() for t in types}
    n_inf_src = {t: inf[inf["source_type"] == t].groupby("id").size() for t in types}
    first_inf_src = (inf.sort_values("r_infected").groupby("id")["source_type"].first())
    ct = ep[(ep["pathogen"] == "ct") & ep["diagnosed"] & in_window(ep["r_end"])]
    first_ct_diag = ct.groupby("id")["r_end"].min()
    n_ct_diag = ct.groupby("id").size()
    # NG infection present at the per-protocol start (acquired before it, not yet ended).
    prevalent = ng[(ng["r_infected"] < 1) & (ng["r_end"] >= 1)].groupby("id").size()
    # Distinct infectious partnerships in follow-up: persistent by id, each casual burst its own.
    bw = bu[(bu["start"] >= m.t_pp) & (bu["start"] < m.t_pp + m.F)]
    pers = bw[bw["partnership_type"] == "persistent"].groupby("receiver")["partnership_id"].nunique()
    cas = bw[bw["partnership_type"] != "persistent"].groupby("receiver").size()  # casual and light

    get = lambda s, fill: s.reindex(ids).fillna(fill).to_numpy()
    df = pd.DataFrame({
        "id": ids,
        "in_trial": 1,
        "tier": m.ist[ids, kn.TIER],
        "vaccinated": vaccinated.astype(int),
        "time_vaccinated": np.where(vaccinated, 0, NEVER_OUT),
        "time_infected": get(first_diag, NEVER_OUT).astype(np.int64),
        "time_hospitalized": NEVER_OUT,
        "time_first_infection_true": get(first_inf, NEVER_OUT).astype(np.int64),
        "n_ng_diagnoses": get(n_diag, 0).astype(np.int64),
        "n_ng_infections_true": get(n_inf, 0).astype(np.int64),
        "time_first_diag_symptomatic": get(first_diag_symp, NEVER_OUT).astype(np.int64),
        "time_first_diag_screen": get(first_diag_screen, NEVER_OUT).astype(np.int64),
        "n_ng_diag_symptomatic": get(n_diag_symp, 0).astype(np.int64),
        "n_ng_diag_screen": get(n_diag_screen, 0).astype(np.int64),
        "n_ng_diag_from_casual": get(n_diag_src["casual"], 0).astype(np.int64),
        "n_ng_diag_from_persistent": get(n_diag_src["persistent"], 0).astype(np.int64),
        "n_ng_inf_from_casual": get(n_inf_src["casual"], 0).astype(np.int64),
        "n_ng_inf_from_persistent": get(n_inf_src["persistent"], 0).astype(np.int64),
        "first_infection_source": get(first_inf_src, "none"),
        "time_first_ct_diag": get(first_ct_diag, NEVER_OUT).astype(np.int64),
        "n_ct_diagnoses": get(n_ct_diag, 0).astype(np.int64),
        "ng_prevalent_at_start": (get(prevalent, 0) > 0).astype(int),
        "v_individual": v,
        "blunted": blunted.astype(int),
        "prior_ng_infections_18m": prior_inf,
        "prior_ng_diagnoses_18m": prior_diag,
        # NG infections acquired in the blunting window before dose 1 (both arms; equal to
        # prior_ng_infections_18m when the blunting window is the eligibility window).
        "prior_ng_infections_blunting_window": blunt_inf,
        "prior_ng_diagnoses_12m": prior_diag_12m,
        # NG-infected at dose 1 or dose 2 (both arms), as a test at the dose visits would find.
        "ng_infected_at_dose": at_dose.astype(int),
        "number_of_exposures_received": m.fst[ids, kn.EXP].astype(np.int64),
        "number_of_challenges_received": m.fst[ids, kn.CHAL].astype(np.int64),
        "number_of_exposures_received_while_susceptible": m.fst[ids, kn.EXP_S].astype(np.int64),
        "number_of_challenges_received_while_susceptible": m.fst[ids, kn.CHAL_S].astype(np.int64),
        "n_infectious_partnerships": (get(pers, 0) + get(cas, 0)).astype(np.int64),
    })
    if m.light:
        # Light encounters, only when they are on.
        df.insert(df.columns.get_loc("first_infection_source"), "n_ng_diag_from_light",
                  get(n_diag_src["light"], 0).astype(np.int64))
        df.insert(df.columns.get_loc("first_infection_source"), "n_ng_inf_from_light",
                  get(n_inf_src["light"], 0).astype(np.int64))
    return df


def trial_tables(m, ep=None, bu=None):
    ep = episodes(m) if ep is None else ep
    bu = bursts(m) if bu is None else bu
    out = {}
    for e in m.enrolment:
        df = _individuals(m, e["id"], e["vaccinated"], e["v"], e["blunted"], e["prior_inf"],
                          e["prior_diag"], e["blunt_inf"], e["prior_diag_12m"], e["infected_at_dose"], ep, bu)
        df.insert(1, "cohort", e["cohort"])
        out[e["cohort"]] = df
    return out


def programme_table(m, ep=None, bu=None):
    if m.programme is None:
        return None
    ep = episodes(m) if ep is None else ep
    bu = bursts(m) if bu is None else bu
    p = m.programme
    df = _individuals(m, p["id"], p["vaccinated"], p["v"], p["blunted"], p["prior_inf"],
                      p["prior_diag"], p["blunt_inf"], p["prior_diag_12m"], p["infected_at_dose"], ep, bu)
    df["in_trial"] = 1  # the analysis cohort
    return df


def diagnosis_records(m, ids, vaccinated, ep):
    """Dated diagnosis records for a cohort, one row per person and day with a diagnosis, for the
    case-control designs: a test detects both pathogens, so a record can be NG, CT or both. Route
    is the reason for the test (symptomatic presentation takes precedence)."""
    in_window = (ep["r_end"] >= 1) & (ep["r_end"] <= m.F)
    d = ep[ep["diagnosed"] & in_window & ep["id"].isin(ids)]
    if d.empty:
        return pd.DataFrame(columns=["id", "tier", "vaccinated", "time_of_test", "ng", "ct", "route"])
    rank = d["end_route"].map({"symptomatic": 0, "trial_visit": 1, "background_test": 2})
    d = d.assign(is_ng=(d["pathogen"] == "ng"), is_ct=(d["pathogen"] == "ct"), rank=rank)
    g = d.groupby(["id", "r_end"]).agg(ng=("is_ng", "max"), ct=("is_ct", "max"), rank=("rank", "min")).reset_index()
    vacc = pd.Series(vaccinated.astype(int), index=ids)
    return pd.DataFrame({
        "id": g["id"], "tier": m.ist[g["id"].to_numpy(), kn.TIER],
        "vaccinated": vacc.reindex(g["id"]).to_numpy(), "time_of_test": g["r_end"],
        "ng": g["ng"].astype(int), "ct": g["ct"].astype(int),
        "route": g["rank"].map({0: "symptomatic", 1: "trial_visit", 2: "background_test"}),
    })


def _rel(t, t0):
    """Days relative to t0, NEVER_OUT for never."""
    return np.where(t >= kn.NEVER, NEVER_OUT, t - t0)


def rollout_table(m):
    """One row per member of the rollout population. Days are relative
    to the rollout's start (day T_e = day 0); 99999 is never. Routes and infection flags are as at
    dose 1 (ng_at_dose2 at dose 2); ng_inf_window is any NG infection in the blunting window before
    dose 1, known only in the model."""
    r = m.ro
    ids = np.flatnonzero(r["in_pop"])
    return pd.DataFrame({
        "id": ids, "tier": m.ist[ids, kn.TIER], "acceptor": r["acceptor"][ids].astype(int),
        "partner_tier": r["partner"][ids].astype(int),
        "t_dose1": _rel(r["t_dose1"][ids], m.T_e), "t_dose2": _rel(r["t_dose2"][ids], m.T_e),
        "t_protection": _rel(r["t_prot"][ids], m.T_e), "t_wane": _rel(r["t_wane"][ids], m.T_e),
        "route_partner": r["route_partner"][ids].astype(int), "route_sti": r["route_sti"][ids].astype(int),
        "ng_at_dose1": r["ng_at_dose1"][ids].astype(int), "ng_at_dose2": r["ng_at_dose2"][ids].astype(int),
        "ng_inf_window": r["ng_inf_window"][ids].astype(int), "ng_diag_12m": r["ng_diag_12m"][ids].astype(int),
        "ct_only_diag_12m": r["ct_diag_12m"][ids].astype(int),
        "v": r["v"][ids], "blunted": r["blunted"][ids].astype(int),
    })


def visits_table(m):
    """Every test of the rollout population's tiers from rollout.log_visits_from days before the
    rollout: day relative to its start, person, reason for the test, and whether NG and CT were
    detected. Negative tests are rows too, so test-negative designs can use them."""
    v = m.visits
    return pd.DataFrame({"day": v[:, 0], "id": v[:, 1], "route": [ROUTE_NAMES[x] for x in v[:, 2]],
                         "ng": v[:, 3], "ct": v[:, 4]})


ROLE_NAMES = {0: "none", 1: "trial_placebo", 2: "trial_vaccine", 3: "programme_unvaccinated",
              4: "programme_vaccinated"}
# Lower edges of the act-count bins of burst_summary. Bin 0 holds bursts with no act (a persistent
# partnership whose infectious stretch had none).
ACT_BINS = np.array([0, 1, 2, 3, 4, 5, 6, 8, 11, 16, 21, 31, 51, 101])


def _roles(m):
    """Each agent's role in the studies (ROLE_NAMES)."""
    role = np.zeros(m.N, dtype=np.int64)
    for e in m.enrolment:
        role[e["id"]] = np.where(e["vaccinated"], 2, 1)
    if m.programme is not None:
        role[m.programme["id"]] = np.where(m.programme["vaccinated"], 4, 3)
    return role


def _protection_levels(m):
    """(weight, v) pairs of the run's vaccine (the first trial cohort's V0 and alpha, else the
    programme's) on the α-continuum: a share V0 at the higher level, 1 - V0 at the lower."""
    arms = m._arms()
    V0, alpha = (arms[0]["V0"], arms[0]["alpha"]) if arms else (0.0, 0.0)
    return ((V0, V0 + (1.0 - V0) * alpha), (1.0 - V0, V0 * (1.0 - alpha)))


def exposure_summary(m, bu):
    """Person-level exposure in follow-up, by role: the VE estimator-artefact paper's κ_X.

    X is the total NG hazard on a person over the bursts of follow-up that found them susceptible,
    for an unvaccinated receiver, including bursts still open at the end. κ_X = E[X^2] / E[X] is the
    risk-weighted mean of X: the total hazard carried by the person a random unit of risk lands on.
    It does not depend on how many people are never exposed. The person-level prediction is
    1 - E[1 - exp(-(1 - v) X)] / E[1 - exp(-X)], with v drawn per person from the run's vaccine:
    what a cumulative-incidence ratio over follow-up would read if each person's exposure were
    fixed. It adds saturation across bursts, and the spread of X across people, to the per-burst
    prediction (burst_ve_pred). Also: mean X over the role (zeros included) and the share with X > 0.
    """
    role = _roles(m)
    d = bu[(bu["receiver_susceptible_at_start"] == 1) & (bu["start"] >= m.t_pp) & (bu["start"] < m.t_pp + m.F)]
    X = np.bincount(d["receiver"].to_numpy(), weights=d["hazard"].to_numpy(), minlength=m.N)
    levels = _protection_levels(m)
    res = {}
    for k, name in ROLE_NAMES.items():
        if k == 0 or not (role == k).any():
            continue
        x = X[role == k]
        sx = x.sum()
        p_u = -np.expm1(-x).sum()
        p_v = sum(w * -np.expm1(-(1.0 - v) * x).sum() for w, v in levels)
        res[f"kappa_x_{name}"] = (x ** 2).sum() / sx if sx > 0 else np.nan
        res[f"mean_x_{name}"] = x.mean()
        res[f"share_exposed_{name}"] = (x > 0).mean()
        res[f"person_ve_pred_{name}"] = 1.0 - p_v / p_u if p_u > 0 else np.nan
    return res


def burst_summary(m, bu):
    """NG bursts in follow-up, aggregated by receiver role and tier, partnership type and act-count
    bin, for P_b and for the distribution of acts per infectious partnership.

    p_b = 1 - (1 - p)^acts is the probability that the burst infects an unvaccinated receiver who
    is susceptible throughout; a burst's act count does not depend on the receiver's outcome. With
    exposure channels the per-act probability varies within a burst, and p_b = 1 - exp(-hazard). The
    incidence-weighted mean over a group is sum(p_b^2) / sum(p_b), over bursts whose receiver was
    susceptible at the start.

    sum_p_b_vx is the sum of the same burst's infection probability for a receiver drawn from the
    run's vaccine (the first trial cohort's V0 and alpha, else the programme's) under hazard
    scaling: 1 - (1 - p_b)^(1 - v), averaged over the two protection levels of the α-continuum.
    1 - sum_p_b_vx / sum_p_b is then the per-burst prediction of VE over the whole distribution of
    p_b, not at its mean.
    """
    role = _roles(m)
    d = bu[bu["censored"] != 2]
    if m.channels:
        p_b = -np.expm1(-d["hazard"].to_numpy())
    else:
        p = m.ng_tier[d["receiver_tier"].to_numpy(), 1]
        p_b = 1.0 - (1.0 - p) ** d["acts"].to_numpy()
        if m.light:  # light episodes have their own per-act probability
            light = d["partnership_type"].to_numpy() == "light"
            p_b = np.where(light, -np.expm1(-d["hazard"].to_numpy()), p_b)
    p_b_vx = sum(w * (1.0 - (1.0 - p_b) ** (1.0 - v)) for w, v in _protection_levels(m))
    d = d.assign(role=[ROLE_NAMES[r] for r in role[d["receiver"].to_numpy()]],
                 act_bin=ACT_BINS[np.searchsorted(ACT_BINS, d["acts"].to_numpy(), side="right") - 1],
                 p_b=p_b, p_b2=p_b ** 2, p_b_vx=p_b_vx, protected=(d["receiver_v"] > 0).astype(int))
    return (d.groupby(["role", "receiver_tier", "partnership_type", "act_bin", "protected",
                       "receiver_susceptible_at_start"])
            .agg(bursts=("acts", "size"), acts=("acts", "sum"), infected=("receiver_infected", "sum"),
                 censored=("censored", "sum"), sum_p_b=("p_b", "sum"), sum_p_b2=("p_b2", "sum"),
                 sum_p_b_vx=("p_b_vx", "sum"), compensator=("compensator", "sum"))
            .reset_index())


def sentinel_table(m):
    ids = np.flatnonzero(m.ist[:, kn.SENT] == 1)
    return pd.DataFrame({
        "id": ids,
        "tier": m.ist[ids, kn.TIER],
        "number_of_exposures_received": m.fst[ids, kn.EXP].astype(np.int64),
        "number_of_challenges_received": m.fst[ids, kn.CHAL].astype(np.int64),
    })


def prevalence_table(m):
    t, k = np.meshgrid(np.arange(m.T_end), np.arange(m.K), indexing="ij")
    return pd.DataFrame({
        "t": t.ravel(), "tier": k.ravel(),
        "n": m.tier_size[k.ravel()],
        "ng": m.prev[:, :, 0].ravel(), "ct": m.prev[:, :, 1].ravel(),
    })


def stationarity(m):
    """Stationarity: the second-last against the last window of burn-in (two years by
    default), per tier and pathogen. The per-run flag mostly records the endemic level's own slow
    fluctuation; drift is judged across seeds by scenario_stationarity()."""
    out = m.cfg["output"]
    tol, floor, w = out["stationarity_tol"], out["stationarity_min_prevalence"], out["stationarity_window_days"]
    t1 = m.T_e
    if t1 < 2 * w:
        return {"stationary": np.nan}
    res, ok = {}, True
    for path, name in ((0, "ng"), (1, "ct")):
        prev = m.prev[:, :, path] / m.tier_size
        w1 = prev[t1 - 2 * w:t1 - w].mean(axis=0)
        w2 = prev[t1 - w:t1].mean(axis=0)
        y2 = prev[t1 - 365:t1].mean(axis=0)
        if m.prev[t1 - 1, :, path].sum() == 0:
            ok = False
            res[f"{name}_extinct"] = 1
        for k in range(m.K):
            mean = 0.5 * (w1[k] + w2[k])
            rel = (w2[k] - w1[k]) / mean if mean > 0 else 0.0
            res[f"{name}_prev_tier{k}_burnin_last_year"] = y2[k]
            res[f"{name}_prev_tier{k}_burnin_mean"] = mean
            res[f"{name}_prev_tier{k}_rel_change"] = rel
            if mean >= floor and abs(rel) > tol:
                ok = False
    res["stationary"] = int(ok)
    # How far the studies move each tier during follow-up (trial screening, vaccine effects):
    # mean prevalence over follow-up relative to the last year of burn-in.
    for path, name in ((0, "ng"), (1, "ct")):
        prev = m.prev[:, :, path] / m.tier_size
        y2 = prev[t1 - 365:t1].mean(axis=0)
        fu = prev[m.t_pp:m.T_end].mean(axis=0)
        for k in range(m.K):
            res[f"{name}_prev_tier{k}_follow_up"] = fu[k]
            res[f"{name}_prev_tier{k}_follow_up_ratio"] = fu[k] / y2[k] if y2[k] > 0 else np.nan
    return res


def behaviour_check(m):
    """Clumping-dial invariant: realised against target, by tier."""
    days = m.T_end - m.act_win0
    res = {}
    for k in range(m.K):
        person_days = m.tier_size[k] * days
        acts = m.acts_tier[k].sum()
        res[f"act_rate_tier{k}_target"] = m.rates["target_act_rate"][k]
        res[f"act_rate_tier{k}_realised"] = acts / person_days
        res[f"persistent_share_tier{k}_target"] = m.rates["target_persistent_share"][k]
        res[f"persistent_share_tier{k}_realised"] = m.acts_tier[k, 0] / acts if acts else np.nan
        if m.light:
            # Light encounters per person-day and acts per light encounter, against their targets.
            res[f"light_rate_tier{k}_target"] = m.rates["light_rate"][k]
            res[f"light_rate_tier{k}_realised"] = m.light_n_tier[k] / person_days
            res[f"light_acts_tier{k}_realised"] = (m.light_tier[k] / m.light_n_tier[k] if m.light_n_tier[k]
                                                   else np.nan)
    return res


def scenario_stationarity(stats, tol=0.02, floor=0.005, min_seeds=5):
    """Drift across seeds.

    stats: one row per run of one scenario, with the statistics columns (optionally prefixed
    "stat_"). For each pathogen and tier whose mean prevalence is at least `floor`, the mean signed
    relative change between the two burn-in windows, its SE across seeds, and whether there is no
    evidence of drift beyond `tol`: |mean| - 1.96 SE <= tol. With fewer than `min_seeds` runs the
    SE is not trusted and the scenario is not judged. Returns (passes, table); passes is None
    when not judged.
    """
    if len(stats) < min_seeds:
        return None, pd.DataFrame()
    pre = "stat_" if any(c.startswith("stat_") for c in stats.columns) else ""
    rows = []
    for name in ("ng", "ct"):
        k = 0
        while f"{pre}{name}_prev_tier{k}_rel_change" in stats.columns:
            rel = stats[f"{pre}{name}_prev_tier{k}_rel_change"].astype(float)
            level = stats[f"{pre}{name}_prev_tier{k}_burnin_mean"].astype(float).mean()
            if level >= floor:
                se = rel.std(ddof=1) / np.sqrt(len(rel)) if len(rel) > 1 else np.nan
                margin = abs(rel.mean()) - (1.96 * se if np.isfinite(se) else 0.0)
                rows.append(dict(pathogen=name, tier=k, prevalence=level, drift=rel.mean(), se=se,
                                 ok=margin <= tol))
            k += 1
    table = pd.DataFrame(rows)
    return bool(table["ok"].all()) if len(table) else False, table


def statistics(m):
    stats = dict(m.stats)
    if m.dur_tally[1]:
        stats["persistent_duration_drawn_mean"] = m.dur_tally[0] / m.dur_tally[1]
        stats["persistent_duration_target"] = m.cfg["behaviour"]["persistent_duration_mean"]
    stats.update(stationarity(m))
    stats.update(behaviour_check(m))
    stats.update({"t_enrolment": m.T_e, "t_pp": m.t_pp, "t_end": m.T_end,
                  "follow_up_days": m.F, "tmax": m.F + 1, "seed": m.cfg["seed"]})
    return stats


def write_run(m, scenario_dir, ep=None, bu=None):
    """Write one run (one seed) into scenario_dir as <table>_{seed}.csv."""
    os.makedirs(scenario_dir, exist_ok=True)
    seed = m.cfg["seed"]
    path = lambda name: os.path.join(scenario_dir, f"{name}_{seed}.csv")
    ep = episodes(m) if ep is None else ep
    bu = bursts(m) if bu is None else bu
    for name, df in trial_tables(m, ep, bu).items():
        df.to_csv(path(f"pop_trial-{name}"), index=False)
    prog = programme_table(m, ep, bu)
    if prog is not None:
        prog.to_csv(path("pop_programme") + ".gz", index=False)
        diagnosis_records(m, m.programme["id"], m.programme["vaccinated"], ep).to_csv(
            path("records_programme"), index=False)
    if m.ro is not None:
        rollout_table(m).to_csv(path("rollout") + ".gz", index=False)
        visits_table(m).to_csv(path("visits") + ".gz", index=False)
    burst_summary(m, bu).to_csv(path("burst_summary"), index=False)
    if m.cfg["output"]["write_episodes"]:
        ep.to_csv(path("episodes"), index=False)
    if m.cfg["output"]["write_bursts"]:
        bu.to_csv(path("bursts"), index=False)
    if m.ist[:, kn.SENT].any():
        sentinel_table(m).to_csv(path("sentinels"), index=False)
    prevalence_table(m).to_csv(path("prevalence"), index=False)
    stats = statistics(m)
    # Long format: variable, value.
    pd.DataFrame({"variable": list(stats), "value": list(stats.values())}).to_csv(
        os.path.join(scenario_dir, f"statistics-{seed}.csv"), index=False)
    params = {k: v for k, v in m.cfg.items() if k != "seed"}
    with open(os.path.join(scenario_dir, "params.json"), "w") as f:
        json.dump(params, f, indent=2, default=float)
    return stats
