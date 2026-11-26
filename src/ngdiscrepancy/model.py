"""The model: set-up, study events, and the daily loop.

The daily loop runs in Python and calls the Numba kernels in `kernels.py`; per-day Python
overhead is a few kernel calls. Time line:

    0 ............ T_e ......... T_e + 90 ......... t_pp ................. t_pp + F ...... T_end
    burn-in        enrolment /   dose 2             per-protocol start     end of trial    end of
                   dose 1                           (follow-up F days)     follow-up       run
                   rollout starts

T_end = t_pp + F + timeline.post_trial_days; with the default 0 the run ends with the trial.
"""

import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from . import kernels as kn
from .config import (activity_shapes, behaviour_rates, ct_per_act_prob, hazard, light_on, ng_channels,
                     ng_p_symptomatic, ng_per_act_prob, tier_groups)


def protection(u, V0, alpha):
    """Individual protection from the α-continuum given uniform take draws `u`."""
    take = u < V0
    return np.where(take, V0 + (1.0 - V0) * alpha, V0 * (1.0 - alpha))


def draw_protection(rng, n, V0, alpha):
    """Individual protection from the α-continuum.

    `V0` may be an array (blunted vaccinees have b * V0). A take, with probability V0, gets
    V0 + (1 - V0) alpha; a failure gets V0 (1 - alpha). Mean protection is V0 for every alpha.
    """
    V0 = np.broadcast_to(np.asarray(V0, dtype=np.float64), (n,))
    return protection(rng.random(n), V0, alpha)


class Model:
    def __init__(self, cfg, record_partnerships=None):
        """record_partnerships = (t0, t1): keep every partnership active on days t0 <= t < t1
        (self.partnerships, after run), for pictures of the network. It draws nothing, so a run
        is the same with or without it."""
        self.cfg = cfg
        self.rec = record_partnerships
        self._rec_rows = []
        self.rng = np.random.default_rng(cfg["seed"])
        pop, tl = cfg["population"], cfg["timeline"]
        self.N = n = pop["n"]
        props = np.asarray(pop["tier_props"], dtype=np.float64)
        self.K = k_tiers = len(props)

        # Tiers: deterministic sizes, random assignment.
        sizes = np.floor(props * n).astype(np.int64)
        sizes[-1] = n - sizes[:-1].sum()
        tier = self.rng.permutation(np.repeat(np.arange(k_tiers), sizes))
        self.order = np.argsort(tier, kind="stable").astype(np.int64)
        self.tier_size = sizes
        self.tier_start = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        # Tier groups (separate populations: the observational and the trial group).
        self.tier_group = tier_groups(cfg)
        self.n_groups = int(self.tier_group.max()) + 1
        self._activity(cfg, tier)

        self.rates = behaviour_rates(cfg)
        self.pp = np.zeros((2, 7))
        for path, name in enumerate(("ng", "ct")):
            c = cfg[name]
            self.pp[path] = [hazard(c["per_act_prob"]), c["per_act_prob"], c["natural_duration_mean"],
                             c["natural_duration_shape"], c["p_symptomatic"],
                             c["treatment_delay_mean"], c["treatment_delay_shape"]]
        # NG (lambda, p) by receiver tier (ng.group_per_act_prob), and the channel table the kernels
        # use (exposure.channels; one channel, the same values, without them).
        p_tier = ng_per_act_prob(cfg)
        self.ng_tier = np.column_stack([hazard(p_tier), p_tier])
        self.ng_ch = ng_channels(cfg)
        self.channels = cfg["exposure"]["channels"] is not None
        # Light encounters: their one-channel NG table, the
        # same (lambda, p) for every receiver tier.
        self.light = light_on(cfg)
        if self.light:
            p_l = cfg["exposure"]["light_per_act_prob"]
            self.ng_light = np.tile(np.array([hazard(p_l), p_l, 1.0, 1.0]), (k_tiers, 1, 1))

        # Agent state.
        ist = np.zeros((n, kn.N_ICOLS), dtype=np.int64)
        fst = np.zeros((n, kn.N_FCOLS), dtype=np.float64)
        ist[:, kn.TIER] = tier
        for off in (kn.NG, kn.CT):
            ist[:, off + kn.T_TREAT] = kn.NEVER
            ist[:, off + kn.T_NAT] = kn.NEVER
            ist[:, off + kn.LOG] = -1
            ist[:, off + kn.LAST] = -kn.NEVER
        for col in (kn.T_PROT, kn.NEXT_VISIT, kn.VISIT_END, kn.NEXT_BG):
            ist[:, col] = kn.NEVER
        fst[:, kn.SYM_FACTOR] = 1.0
        fst[:, kn.DUR_FACTOR] = 1.0
        fst[:, kn.P_SYMP_NG] = ng_p_symptomatic(cfg)[tier]
        fst[:, kn.LAM_CT] = hazard(ct_per_act_prob(cfg))[tier]
        bg = np.asarray(cfg["testing"]["background_interval"], dtype=np.float64)
        fst[:, kn.BG_INTERVAL] = bg[tier]
        tested = fst[:, kn.BG_INTERVAL] > 0
        ist[tested, kn.NEXT_BG] = self.rng.geometric(1.0 / np.maximum(fst[tested, kn.BG_INTERVAL], 1.0)) - 1
        n_sent = int(round(pop["sentinel_fraction"] * n))
        if n_sent:
            ist[self.rng.choice(n, n_sent, replace=False), kn.SENT] = 1
        self.ist, self.fst = ist, fst

        # Time line.
        self.T_e = tl["burn_in_days"]
        self.t_dose2 = self.T_e + tl["dose_interval"]
        self.t_prot = self.t_dose2 + tl["protection_delay"]
        self.t_pp = self.t_dose2 + tl["pp_start_after_dose2"]
        self.F = tl["follow_up_days"]
        self.T_end = self.t_pp + self.F + tl["post_trial_days"]
        longest = max([tl["eligibility_window"]] + [self._blunting_window(a) for a in self._arms()])
        self.log_start = max(0, self.T_e - longest - tl["log_margin"])
        self.blog_start = self.t_pp
        self.act_win0 = max(0, self.T_e - 365)

        # Persistent partnerships, logs, scratch.
        self.P = np.zeros((1024, kn.N_PCOLS), dtype=np.int64)
        # Per-direction burst floats: receiver v at start (0, 1), compensator (2, 3), its variance
        # (4, 5), hazard for an unvaccinated receiver (6, 7).
        self.pfl = np.zeros((1024, 8))
        self.n_p = 0
        self.next_pid = 0
        self.ilog = np.zeros((4096, kn.N_ILCOLS), dtype=np.int64)
        self.ilog_v = np.zeros(4096)
        self.ilog_n = np.zeros(1, dtype=np.int64)
        self.blog = np.zeros((4096, kn.N_BLCOLS), dtype=np.int64)
        self.blog_v = np.zeros((4096, 4))
        self.blog_n = np.zeros(1, dtype=np.int64)
        self.new_list = np.zeros((2, n), dtype=np.int64)
        self.n_new = np.zeros(2, dtype=np.int64)
        self.acts_tier = np.zeros((k_tiers, 2), dtype=np.int64)
        self.dur_tally = np.zeros(2, dtype=np.int64)
        self.carry_persistent = np.full(k_tiers + self.n_groups + 1, -1, dtype=np.int64)
        self.carry_casual = np.full(k_tiers + self.n_groups + 1, -1, dtype=np.int64)
        self.carry_light = np.full(k_tiers + self.n_groups + 1, -1, dtype=np.int64)
        self.light_tier = np.zeros(k_tiers, dtype=np.int64)  # light acts from act_win0, by tier
        self.light_n_tier = np.zeros(k_tiers, dtype=np.int64)  # light encounters from act_win0, by tier
        self.prev = np.zeros((self.T_end, k_tiers, 2), dtype=np.int32)
        self.enrolment = []  # one dict of arrays per trial cohort
        self.programme = None
        self.stats = {}
        # Today's tests (kernels.test_and_clear), and the rollout's state (_start_rollout).
        self.vbuf = np.zeros((n, 4), dtype=np.int64)
        self.vbuf_n = np.zeros(1, dtype=np.int64)
        self.ro = None
        self.last_diag_any = np.full(n, -kn.NEVER, dtype=np.int64)  # last NG or CT diagnosis
        self.last_diag_ng = np.full(n, -kn.NEVER, dtype=np.int64)
        self._visit_rows = []
        ro = cfg["rollout"]
        groups = tier_groups(cfg)
        self.ro_pop_tiers = (np.flatnonzero(groups == groups.max()) if ro["population_tiers"] is None
                             else np.asarray(ro["population_tiers"]))
        self.ro_partner_tiers = (np.array([k_tiers - 2, k_tiers - 1]) if ro["partner_tiers"] is None
                                 else np.asarray(ro["partner_tiers"]))

    def _activity(self, cfg, tier):
        """Person-level activity weights w (mean 1 within each weighted tier) and the alias tables
        match_stubs draws stub owners from. The weights come
        from their own generator, so the main stream is untouched by drawing them."""
        shapes = activity_shapes(cfg)
        self.activity = np.ones(self.N)
        weighted = np.isfinite(shapes)
        if weighted.any():
            wrng = np.random.default_rng([cfg["seed"], 1_000_003])
            cap = cfg["behaviour"]["activity_weight_cap"]
            for k in np.flatnonzero(weighted):
                ids = np.flatnonzero(tier == k)
                w = wrng.gamma(shapes[k], 1.0 / shapes[k], ids.size)
                if cap is not None:
                    w = np.minimum(w, cap)
                self.activity[ids] = w / w.mean()
            self.wprob, self.walias = kn.build_alias(self.order, self.tier_start, self.tier_size, self.activity)
            self.weighted = weighted
        else:
            self.wprob, self.walias, self.weighted = kn.no_weights(self.N, self.K)

    # -- capacity ---------------------------------------------------------------------------

    @staticmethod
    def _grow(arr, needed):
        if needed <= arr.shape[0]:
            return arr
        new = np.zeros((max(needed, 2 * arr.shape[0]),) + arr.shape[1:], dtype=arr.dtype)
        new[: arr.shape[0]] = arr
        return new

    def _ensure_logs(self, max_new_bursts, max_new_infections):
        need_b = int(self.blog_n[0]) + max_new_bursts
        self.blog = self._grow(self.blog, need_b)
        self.blog_v = self._grow(self.blog_v, need_b)
        need_i = int(self.ilog_n[0]) + max_new_infections
        self.ilog = self._grow(self.ilog, need_i)
        self.ilog_v = self._grow(self.ilog_v, need_i)

    # -- set-up and study events ------------------------------------------------------------

    def _seed_infections(self):
        pop = self.cfg["population"]
        eligible = np.flatnonzero(self.ist[:, kn.SENT] == 0)
        self._ensure_logs(0, 2 * self.N)
        for path, key in ((0, "seed_prevalence_ng"), (1, "seed_prevalence_ct")):
            chosen = eligible[self.rng.random(eligible.size) < pop[key]]
            for i in chosen:
                kn.infect(0, self.rng, i, path, kn.SRC_SEED, 0, self.ist, self.fst, self.pp,
                          self.ilog, self.ilog_v, self.ilog_n, self.log_start)

    def _arms(self):
        """Settings of every vaccinating study: the trial cohorts, the programme, the rollout."""
        prog, ro = self.cfg["programme"], self.cfg["rollout"]
        return (list(self.cfg["trial"]["cohorts"]) + ([prog] if prog["enabled"] else [])
                + ([ro] if ro["enabled"] else []))

    def _blunting_window(self, arm):
        w = arm["blunting_window"]
        return self.cfg["timeline"]["eligibility_window"] if w is None else w

    def _prior_counts(self, t, w=None):
        """NG infections (by acquisition) and NG diagnoses per agent in the w days before day t;
        by default the eligibility window."""
        w = self.cfg["timeline"]["eligibility_window"] if w is None else w
        log = self.ilog[: self.ilog_n[0]]
        ng = log[:, kn.IL_PATH] == 0
        inf = ng & (log[:, kn.IL_T] >= t - w) & (log[:, kn.IL_T] < t)
        diag = (ng & (log[:, kn.IL_ROUTE] > kn.ROUTE_NATURAL)
                & (log[:, kn.IL_TEND] >= t - w) & (log[:, kn.IL_TEND] < t))
        n_inf = np.bincount(log[inf, kn.IL_ID], minlength=self.N)
        n_diag = np.bincount(log[diag, kn.IL_ID], minlength=self.N)
        return n_inf, n_diag

    def _vaccinate(self, ids, arm, blunt_inf, infected_now):
        """Give the vaccine to `ids` under arm settings (V0, alpha, blunting_b, blunting_trigger,
        symptom_s, duration_d). `blunt_inf` counts NG infections in the arm's blunting window.
        Returns protection, blunting and the uniform take draws, which `_dose2` reuses when
        blunting is triggered by infection at dose 2."""
        trigger = blunt_inf[ids] > 0 if arm["blunting_trigger"] == "window" else infected_now[ids]
        blunted = trigger & (arm["blunting_b"] < 1.0)
        u = self.rng.random(ids.size)
        v = protection(u, np.where(blunted, arm["blunting_b"] * arm["V0"], arm["V0"]), arm["alpha"])
        self.ist[ids, kn.T_PROT] = self.t_prot
        self.fst[ids, kn.V_PROT] = v
        self.fst[ids, kn.SYM_FACTOR] = 1.0 - arm["symptom_s"]
        self.fst[ids, kn.DUR_FACTOR] = arm["duration_d"]
        return v, blunted, u

    def _assign_arms(self, n_take):
        """1:1 randomisation: True for the vaccine arm."""
        vacc = np.zeros(n_take, dtype=bool)
        vacc[self.rng.permutation(n_take)[: n_take // 2]] = True
        return vacc

    def _study(self, ids, vacc, arm, prior_inf, prior_diag, infected_now):
        """Vaccinate the `vacc` members of `ids`; the per-person record of one trial cohort or the
        programme."""
        w = self._blunting_window(arm)
        blunt_inf = (prior_inf if w == self.cfg["timeline"]["eligibility_window"]
                     else self._prior_counts(self.T_e, w)[0])
        v, u = np.zeros(ids.size), np.full(ids.size, np.nan)
        blunted = np.zeros(ids.size, dtype=bool)
        v[vacc], blunted[vacc], u[vacc] = self._vaccinate(ids[vacc], arm, blunt_inf, infected_now)
        return dict(id=ids, vaccinated=vacc, v=v, blunted=blunted, u=u,
                    prior_inf=prior_inf[ids], prior_diag=prior_diag[ids],
                    blunt_inf=blunt_inf[ids], prior_diag_12m=self.prior_diag_12m[ids],
                    infected_at_dose=infected_now[ids].copy())

    def _draw_enrolees(self, cohort, tier_ok, prior_diag):
        """Enrolees of one trial cohort. A share `alt_route_share` comes from people in the
        eligible tiers without the required prior diagnoses (GoGoVax's infectious-syphilis route)."""
        meets = prior_diag >= cohort["min_prior_diagnoses"]
        pool = np.flatnonzero(tier_ok & meets)
        n_want = 2 * cohort["n_per_arm"]
        if cohort["alt_route_share"] == 0.0:
            n_take = min(n_want, pool.size - pool.size % 2)
            return self.rng.choice(pool, n_take, replace=False), pool.size
        alt = np.flatnonzero(tier_ok & ~meets)
        n_alt = min(int(round(cohort["alt_route_share"] * n_want)), alt.size)
        n_main = min(n_want - n_alt, pool.size)
        n_main -= (n_main + n_alt) % 2
        ids = np.concatenate([self.rng.choice(pool, n_main, replace=False),
                              self.rng.choice(alt, n_alt, replace=False)])
        return ids, pool.size

    def _start_studies(self):
        t = self.T_e
        prior_inf, prior_diag = self._prior_counts(t)
        # NG diagnoses in the year before dose 1, as observational studies report prior STIs.
        self.prior_diag_12m = self._prior_counts(t, 365)[1]
        # NG infection at dose 1, as a test at the vaccination visit would find it.
        infected_now = self.ist[:, kn.NG + kn.INF] == 1
        available = self.ist[:, kn.SENT] == 0
        n_enrolled = 0
        for cohort in self.cfg["trial"]["cohorts"]:
            tier_ok = np.isin(self.ist[:, kn.TIER], cohort["eligible_tiers"]) & available
            ids, n_eligible = self._draw_enrolees(cohort, tier_ok, prior_diag)
            n_take, n_want = ids.size, 2 * cohort["n_per_arm"]
            vacc = self._assign_arms(n_take)
            e = self._study(ids, vacc, cohort, prior_inf, prior_diag, infected_now)
            self.ist[ids, kn.NEXT_VISIT] = t
            self.ist[ids, kn.VISIT_END] = self.t_pp + self.F - 1
            available[ids] = False
            n_enrolled += n_take
            self.enrolment.append(dict(cohort=cohort["name"], **e))
            self.stats[f"trial_{cohort['name']}_eligible"] = int(n_eligible)
            self.stats[f"trial_{cohort['name']}_enrolled"] = int(n_take)
            self.stats[f"trial_{cohort['name']}_shortfall"] = int(n_want - n_take)
            self.stats[f"trial_{cohort['name']}_share_prior_infected"] = float((prior_inf[ids] > 0).mean())
            self.stats[f"trial_{cohort['name']}_share_no_prior_diagnosis"] = float((prior_diag[ids] == 0).mean())
            self.stats[f"trial_{cohort['name']}_share_infected_blunting_window"] = float((e["blunt_inf"] > 0).mean())
            # NG and CT infection at enrolment, as baseline testing finds them (DOXYVAC: 13% and 10%).
            self.stats[f"trial_{cohort['name']}_share_ng_at_enrolment"] = float(infected_now[ids].mean())
            self.stats[f"trial_{cohort['name']}_share_ct_at_enrolment"] = float(
                (self.ist[ids, kn.CT + kn.INF] == 1).mean())
        self.stats["trial_fraction"] = n_enrolled / self.N
        # The trial removes infections from the tiers it enrols from (screening every 90 days, and
        # any vaccine effect), so what matters for indirect effects is its share of those tiers.
        enrolled_tiers = self.ist[~available & (self.ist[:, kn.SENT] == 0), kn.TIER]
        for k in range(self.K):
            self.stats[f"trial_share_of_tier{k}"] = float((enrolled_tiers == k).sum() / self.tier_size[k])
        if self.cfg["trial"]["cohorts"]:
            tiers = sorted({k for c in self.cfg["trial"]["cohorts"] for k in c["eligible_tiers"]})
            self.stats["trial_share_of_eligible_tiers"] = n_enrolled / self.tier_size[tiers].sum()

        prog = self.cfg["programme"]
        if prog["enabled"]:
            in_cohort = np.isin(self.ist[:, kn.TIER], prog["cohort_tiers"]) & available
            if prog["cohort_fraction"] < 1.0:
                in_cohort &= self.rng.random(self.N) < prog["cohort_fraction"]
            ids = np.flatnonzero(in_cohort)
            tiers = self.ist[ids, kn.TIER]
            log_or = np.log(prog["uptake_or"])
            # Intercept so that mean uptake over the cohort equals the target coverage.
            f = lambda a: expit(a + log_or * tiers).mean() - prog["coverage"]
            a = brentq(f, -50.0, 50.0)
            vacc = self.rng.random(ids.size) < expit(a + log_or * tiers)
            self.programme = self._study(ids, vacc, prog, prior_inf, prior_diag, infected_now)
            for k in np.unique(tiers):
                self.stats[f"programme_coverage_tier{k}"] = float(vacc[tiers == k].mean())
            self.stats["programme_share_prior_infected"] = float((prior_inf[ids] > 0).mean())
            self.stats["programme_share_infected_blunting_window"] = float((self.programme["blunt_inf"] > 0).mean())

    def _dose2(self):
        """Record NG infection at dose 2. Under blunting_trigger = "concurrent", vaccinees infected
        at dose 1 or dose 2 are blunted; protection (which starts after dose 2) is redrawn from the
        same take draws."""
        infected_now = self.ist[:, kn.NG + kn.INF] == 1
        studies = list(zip(self.enrolment, self.cfg["trial"]["cohorts"]))
        if self.programme is not None:
            studies.append((self.programme, self.cfg["programme"]))
        for e, arm in studies:
            e["infected_at_dose"] |= infected_now[e["id"]]
            if arm["blunting_trigger"] == "concurrent" and arm["blunting_b"] < 1.0:
                vx = e["vaccinated"]
                e["blunted"] |= vx & infected_now[e["id"]]
                V0 = np.where(e["blunted"][vx], arm["blunting_b"] * arm["V0"], arm["V0"])
                e["v"][vx] = protection(e["u"][vx], V0, arm["alpha"])
                self.fst[e["id"][vx], kn.V_PROT] = e["v"][vx]
        for e in self.enrolment:
            self.stats[f"trial_{e['cohort']}_share_infected_at_dose"] = float(e["infected_at_dose"].mean())
        if self.programme is not None:
            self.stats["programme_share_infected_at_dose"] = float(self.programme["infected_at_dose"].mean())

    # -- rollout (opportunistic vaccination at visits) -----------------------------------------

    def _start_rollout(self):
        """Per-person rollout state, set on day T_e after the trial has enrolled. Acceptance is a
        fixed trait drawn here, so a run with V0 = 0 draws the same numbers as one with a vaccine
        until protection first changes an infection."""
        ro, n = self.cfg["rollout"], self.N
        never = np.full(n, kn.NEVER, dtype=np.int64)
        in_pop = np.isin(self.ist[:, kn.TIER], self.ro_pop_tiers) & (self.ist[:, kn.SENT] == 0)
        for e in self.enrolment:
            in_pop[e["id"]] = False
        self.ro = dict(
            in_pop=in_pop,
            partner=np.isin(self.ist[:, kn.TIER], self.ro_partner_tiers),
            acceptor=self.rng.random(n) < ro["acceptance"],
            t_dose1=never.copy(), t_dose2=never.copy(), t_prot=never.copy(), t_wane=never.copy(),
            route_partner=np.zeros(n, dtype=bool), route_sti=np.zeros(n, dtype=bool),
            ng_at_dose1=np.zeros(n, dtype=bool), ng_at_dose2=np.zeros(n, dtype=bool),
            ng_inf_window=np.zeros(n, dtype=bool), ng_diag_12m=np.zeros(n, dtype=bool),
            ct_diag_12m=np.zeros(n, dtype=bool),
            v=np.zeros(n), blunted=np.zeros(n, dtype=bool),
        )

    def _rollout_day(self, t):
        """After today's tests: track diagnoses, log visits, then give doses at today's
        sexual-health visits (background tests and symptomatic presentations)."""
        ro_cfg = self.cfg["rollout"]
        rows = self.vbuf[: self.vbuf_n[0]]
        ids, route, ng, ct = rows[:, 0], rows[:, 1], rows[:, 2] == 1, rows[:, 3] == 1
        self.last_diag_any[ids[ng | ct]] = t
        self.last_diag_ng[ids[ng]] = t
        if t >= self.T_e - ro_cfg["log_visits_from"]:
            keep = np.isin(self.ist[ids, kn.TIER], self.ro_pop_tiers)
            self._visit_rows.append(np.column_stack([np.full(keep.sum(), t - self.T_e), rows[keep]]))
        if t < self.T_e:
            return
        if self.ro is None:
            self._start_rollout()
        r = self.ro
        shs = (route == kn.ROUTE_SYMPTOMATIC) | (route == kn.ROUTE_BACKGROUND)
        ids, ng = ids[shs], ng[shs]
        sel = r["in_pop"][ids]
        ids, ng = ids[sel], ng[sel]
        # NG at the visit: detected (and treated) today, or acquired today and not yet detectable.
        ng_now = ng | (self.ist[ids, kn.NG + kn.INF] == 1)

        d2 = (r["t_dose1"][ids] < kn.NEVER) & (r["t_dose2"][ids] == kn.NEVER) \
            & (t - r["t_dose1"][ids] >= ro_cfg["dose_interval_min"])
        i2 = ids[d2]
        if i2.size:
            r["t_dose2"][i2] = t
            r["ng_at_dose2"][i2] = ng_now[d2]
            trigger = (r["ng_at_dose1"][i2] | r["ng_at_dose2"][i2] if ro_cfg["blunting_trigger"] == "concurrent"
                       else r["ng_inf_window"][i2])
            blunted = trigger & (ro_cfg["blunting_b"] < 1.0)
            v = protection(self.rng.random(i2.size),
                           np.where(blunted, ro_cfg["blunting_b"] * ro_cfg["V0"], ro_cfg["V0"]), ro_cfg["alpha"])
            r["v"][i2], r["blunted"][i2] = v, blunted
            r["t_prot"][i2] = t + ro_cfg["protection_delay"]
            self.ist[i2, kn.T_PROT] = r["t_prot"][i2]
            self.fst[i2, kn.V_PROT] = v
            self.fst[i2, kn.SYM_FACTOR] = 1.0 - ro_cfg["symptom_s"]
            self.fst[i2, kn.DUR_FACTOR] = ro_cfg["duration_d"]
            if ro_cfg["waning_mean"] is not None:
                r["t_wane"][i2] = r["t_prot"][i2] + np.round(
                    self.rng.exponential(ro_cfg["waning_mean"], i2.size)).astype(np.int64)

        partner = r["partner"][ids]
        sti = self.last_diag_any[ids] >= t - ro_cfg["sti_window"]
        d1 = (r["t_dose1"][ids] == kn.NEVER) & r["acceptor"][ids] & (partner | sti)
        i1 = ids[d1]
        if i1.size:
            w = self._blunting_window(ro_cfg)
            r["t_dose1"][i1] = t
            r["route_partner"][i1], r["route_sti"][i1] = partner[d1], sti[d1]
            r["ng_at_dose1"][i1] = ng_now[d1]
            r["ng_inf_window"][i1] = self.ist[i1, kn.NG + kn.LAST] >= t - w
            r["ng_diag_12m"][i1] = self.last_diag_ng[i1] >= t - 365
            r["ct_diag_12m"][i1] = (self.last_diag_any[i1] >= t - 365) & ~r["ng_diag_12m"][i1]

        if ro_cfg["waning_mean"] is not None:
            gone = np.flatnonzero(r["t_wane"] == t)
            self.fst[gone, kn.V_PROT] = 0.0
            self.fst[gone, kn.SYM_FACTOR] = 1.0
            self.fst[gone, kn.DUR_FACTOR] = 1.0

    def _rollout_stats(self):
        r, T_e = self.ro, self.T_e
        pop = r["in_pop"]
        partner = pop & r["partner"]
        for d in (150, 365, 730, 1095, 1460):
            if T_e + d <= self.T_end:
                self.stats[f"rollout_dose1_partner_tiers_day{d}"] = float((r["t_dose1"][partner] < T_e + d).mean())
                self.stats[f"rollout_dose2_partner_tiers_day{d}"] = float((r["t_dose2"][partner] < T_e + d).mean())
        got = r["t_dose1"] < kn.NEVER
        self.stats["rollout_dose1_n"] = int(got.sum())
        self.stats["rollout_dose2_n"] = int((r["t_dose2"] < kn.NEVER).sum())
        if got.any():
            self.stats["rollout_share_route_sti"] = float(r["route_sti"][got].mean())
            self.stats["rollout_share_route_partner_only"] = float((r["route_partner"] & ~r["route_sti"])[got].mean())
            self.stats["rollout_share_ng_at_dose1"] = float(r["ng_at_dose1"][got].mean())
            self.stats["rollout_share_ng_inf_window"] = float(r["ng_inf_window"][got].mean())
            two = r["t_dose2"] < kn.NEVER
            if two.any():
                self.stats["rollout_share_blunted"] = float(r["blunted"][two].mean())

    # -- daily loop -------------------------------------------------------------------------

    def _day(self, t):
        r, beh, rng = self.rates, self.cfg["behaviour"], self.rng
        self.n_p = kn.dissolve(t, self.P, self.pfl, self.n_p, self.ist, self.blog, self.blog_v,
                               self.blog_n, self.blog_start)
        mix = (self.tier_group, self.n_groups, beh["within_group"], self.wprob, self.walias, self.weighted)
        pa, pb = kn.match_stubs(rng, self.order, self.tier_start, self.tier_size,
                                r["persistent_formation_rate"], beh["assortativity"],
                                self.carry_persistent, *mix)
        n_old = self.n_p
        self.P = self._grow(self.P, self.n_p + pa.size)
        self.pfl = self._grow(self.pfl, self.n_p + pa.size)
        dist = 0 if beh["persistent_duration_dist"] == "geometric" else 1
        self.n_p, self.next_pid = kn.add_persistent(
            t, rng, self.P, self.pfl, self.n_p, self.next_pid, pa, pb,
            beh["persistent_duration_mean"], dist, beh["persistent_duration_shape"], self.dur_tally)
        ca, cb = kn.match_stubs(rng, self.order, self.tier_start, self.tier_size,
                                r["casual_rate"], beh["assortativity"], self.carry_casual, *mix)
        la = lb = None
        if self.light:
            # Within the group only (within = 1): no bridging light encounters.
            la, lb = kn.match_stubs(rng, self.order, self.tier_start, self.tier_size, r["light_rate"],
                                    beh["assortativity"], self.carry_light, self.tier_group, self.n_groups,
                                    1.0, self.wprob, self.walias, self.weighted)
        n_dir = 2 * (self.n_p + ca.size + (la.size if self.light else 0))
        self._ensure_logs(n_dir, min(2 * self.N, 2 * n_dir))
        args = (self.ist, self.fst, self.pp, self.ng_ch, self.t_pp, self.t_pp + self.F, self.act_win0, self.acts_tier,
                self.new_list, self.n_new, self.blog, self.blog_v, self.blog_n, self.blog_start)
        kn.acts_persistent(t, rng, self.P, self.pfl, self.n_p, r["persistent_act_rate"], *args)
        cas_n = np.zeros(ca.size, dtype=np.int64)
        kn.acts_casual(t, rng, ca, cb, r["casual_acts_mean"], *args, cas_n)
        light_n = None
        if self.light:
            light_n = np.zeros(la.size, dtype=np.int64)
            kn.acts_light(t, rng, la, lb, beh["light_acts_mean"], self.ng_light, self.ist, self.fst, self.t_pp,
                          self.t_pp + self.F, self.light_tier, self.act_win0, self.new_list, self.n_new, self.blog,
                          self.blog_v, self.blog_n, self.blog_start, light_n)
            if t >= self.act_win0:
                self.light_n_tier += np.bincount(self.ist[la, kn.TIER], minlength=self.K)
                self.light_n_tier += np.bincount(self.ist[lb, kn.TIER], minlength=self.K)
        if self.rec is not None and self.rec[0] <= t < self.rec[1]:
            self._record(t, n_old, ca, cb, cas_n, la, lb, light_n)
        kn.apply_new(t, rng, self.ist, self.fst, self.pp, self.new_list, self.n_new,
                     self.ilog, self.ilog_v, self.ilog_n, self.log_start)
        testing = self.cfg["testing"]
        kn.test_and_clear(t, rng, self.ist, self.fst, self.ilog, testing["trial_visit_interval"],
                          testing["trial_visits_replace_background"], self.prev[t], self.vbuf, self.vbuf_n)

    def _record(self, t, n_old, ca, cb, cas_n, la=None, lb=None, light_n=None):
        """Rows (type, a, b, start, end, acts, pid): persistent partnerships formed today, and on the
        first recorded day every one already running (end is the day it dissolves; acts -1, not
        recorded); casual and light ones with start = end = t and their acts."""
        P = self.P
        lo = 0 if t == self.rec[0] else n_old
        per = np.column_stack([np.full(self.n_p - lo, kn.SRC_PERSISTENT), P[lo:self.n_p, kn.PA],
                               P[lo:self.n_p, kn.PB], P[lo:self.n_p, kn.PT0], P[lo:self.n_p, kn.PEND],
                               np.full(self.n_p - lo, -1), P[lo:self.n_p, kn.PID]])
        cas = np.column_stack([np.full(ca.size, kn.SRC_CASUAL), ca, cb, np.full(ca.size, t),
                               np.full(ca.size, t), cas_n, np.full(ca.size, -1)])
        self._rec_rows += [per, cas]
        if la is not None:
            self._rec_rows.append(np.column_stack([np.full(la.size, kn.SRC_LIGHT), la, lb, np.full(la.size, t),
                                                   np.full(la.size, t), light_n, np.full(la.size, -1)]))

    def run(self, progress=False):
        t0 = time.perf_counter()
        self._seed_infections()
        for t in range(self.T_end):
            if t == self.T_e:
                self._start_studies()
            if t == self.t_dose2:
                self._dose2()
            self._day(t)
            if self.cfg["rollout"]["enabled"]:
                self._rollout_day(t)
            if progress and t % 365 == 0:
                print(f"day {t}/{self.T_end}: NG prevalence by tier "
                      f"{np.round(self.prev[t, :, 0] / self.tier_size, 4)}")
        kn.close_all_bursts(self.T_end - 1, self.P, self.pfl, self.n_p, self.ist, self.blog,
                            self.blog_v, self.blog_n, self.blog_start)
        if self.cfg["rollout"]["enabled"]:
            self.visits = (np.concatenate(self._visit_rows) if self._visit_rows
                           else np.zeros((0, 5), dtype=np.int64))
            self._visit_rows = []
            self._rollout_stats()
        if self.rec is not None:
            rows = np.concatenate(self._rec_rows) if self._rec_rows else np.zeros((0, 7), dtype=np.int64)
            self.partnerships = pd.DataFrame(rows, columns=["type", "a", "b", "start", "end", "acts", "pid"])
            self._rec_rows = []
        self.stats["runtime_seconds"] = time.perf_counter() - t0
        return self
