"""Model-level invariants on a small population (tens of seconds)."""

import numpy as np
import pytest

from ngdiscrepancy import Model, make_config
from ngdiscrepancy import kernels as kn
from ngdiscrepancy import output as out

SMALL = {"population": {"n": 8000}, "timeline": {"burn_in_days": 1200, "follow_up_days": 365},
         "behaviour": {"act_rate": [0.008, 0.032, 0.095, 0.2]}}


class SwappedArms(Model):
    def _assign_arms(self, n_take):
        return ~super()._assign_arms(n_take)


def _cfg(seed, testing=None, **cohort):
    c = {"name": "main", "n_per_arm": 150, **cohort}
    # These tests check code paths, not realism, so the trial may be a large share of the core.
    return make_config({**SMALL, "seed": seed, "testing": testing or {},
                        "trial": {"cohorts": [c], "max_share_of_eligible_tiers": 1.0}})


def test_same_seed_same_run():
    a, b = Model(_cfg(3, V0=0.4)).run(), Model(_cfg(3, V0=0.4)).run()
    assert a.ilog_n[0] == b.ilog_n[0]
    assert np.array_equal(a.ilog[: a.ilog_n[0]], b.ilog[: b.ilog_n[0]])


def test_null_vaccine_is_inert():
    """With V0 = 0, swapping the arm labels leaves every trajectory bit-identical.

    The swap leaves the number of protection draws unchanged, so the RNG stream is the same; any
    effect of the vaccination code path itself would show up as a different infection log.
    """
    for seed in (1, 2):
        a = Model(_cfg(seed, V0=0.0)).run()
        b = SwappedArms(_cfg(seed, V0=0.0)).run()
        assert a.ilog_n[0] == b.ilog_n[0]
        assert np.array_equal(a.ilog[: a.ilog_n[0]], b.ilog[: b.ilog_n[0]])
        assert np.all(a.enrolment[0]["vaccinated"] != b.enrolment[0]["vaccinated"])


def test_sentinels_never_infected_or_source():
    cfg = make_config({**SMALL, "seed": 4, "population": {"n": 8000, "sentinel_fraction": 0.05}})
    m = Model(cfg).run()
    sent = np.flatnonzero(m.ist[:, kn.SENT] == 1)
    ep, bu = out.episodes(m), out.bursts(m)
    assert sent.size > 0
    assert not ep["id"].isin(sent).any()
    assert not bu["source"].isin(sent).any()


def test_infections_end_on_schedule():
    m = Model(_cfg(5, V0=0.4)).run()
    ep = out.episodes(m)
    due = np.minimum(ep["t_natural_clearance_drawn"], ep["t_presentation_drawn"])
    ended = ep["end_route"] != "ongoing"
    assert not (ended & (ep["t_end"] > due)).any()
    assert not ((~ended) & (due < m.T_end)).any()


def test_trial_visits_replace_background_tests():
    """While visits are scheduled, no enrolee infection ends at a background test, unless the
    visits are configured to add to background testing. Background testing resumes after the last
    visit."""
    for replace in (True, False):
        m = Model(_cfg(4, V0=0.0, testing={"trial_visits_replace_background": replace})).run()
        ep = out.episodes(m)
        interval = m.cfg["testing"]["trial_visit_interval"]
        last_visit = m.T_e + interval * ((m.T_end - 1 - m.T_e) // interval)
        enrolled = (ep["id"].isin(m.enrolment[0]["id"]) & (ep["t_end"] >= m.T_e)
                    & (ep["t_end"] < last_visit))
        n_bg = int((enrolled & (ep["end_route"] == "background_test")).sum())
        assert (n_bg == 0) if replace else (n_bg > 0)


def test_prior_diagnosis_eligibility_and_blunting():
    """Enrolees meet min_prior_diagnoses; with b = 0 exactly the previously infected get no protection."""
    for k in (0, 2):
        m = Model(_cfg(6, V0=0.4, alpha=1.0, blunting_b=0.0, min_prior_diagnoses=k)).run()
        e = m.enrolment[0]
        assert e["id"].size > 0
        assert np.all(e["prior_diag"] >= k)
        assert np.array_equal(e["blunted"][e["vaccinated"]], e["prior_inf"][e["vaccinated"]] > 0)
        assert np.all(e["v"][e["blunted"]] == 0.0)
    # Without the requirement some enrolees have never been diagnosed in the window.
    assert np.any(Model(_cfg(6, min_prior_diagnoses=0)).run().enrolment[0]["prior_diag"] == 0)


def test_concurrent_blunting_and_alt_route():
    """With blunting_trigger = "concurrent" exactly the vaccinees NG-infected at dose 1 or 2 are
    blunted; alt_route_share sets the share of enrolees without the required diagnoses."""
    m = Model(_cfg(6, V0=0.4, alpha=1.0, blunting_b=0.0, blunting_trigger="concurrent",
                   alt_route_share=0.2)).run()
    e = m.enrolment[0]
    vx = e["vaccinated"]
    assert e["infected_at_dose"][vx].any() and not e["infected_at_dose"][vx].all()
    assert np.array_equal(e["blunted"][vx], e["infected_at_dose"][vx])
    assert np.all(e["v"][e["blunted"]] == 0.0)
    assert np.array_equal(m.fst[e["id"][vx], kn.V_PROT], e["v"][vx])
    assert (e["prior_diag"] == 0).sum() == 60 and (e["prior_diag"] >= 1).sum() == e["id"].size - 60


def test_group_per_act_prob_by_receiver():
    """The NG per-act probability is the receiver's group's: with p = 0 in a group that does not
    bridge, nobody in it is infected after the seeds, while the other group's epidemic goes on."""
    cfg = make_config({**SMALL, "seed": 7,
                       "population": {"n": 8000, "tier_props": [0.3, 0.2, 0.3, 0.2], "tier_group": [0, 0, 1, 1]},
                       "behaviour": {"act_rate": [0.03, 0.2, 0.03, 0.2]},
                       "ng": {"per_act_prob": 0.3, "group_per_act_prob": [0.0, 0.3]},
                       "testing": {"background_interval": [730.0, 180.0, 730.0, 180.0]}})
    m = Model(cfg).run()
    il = m.ilog[:m.ilog_n[0]]
    ng = il[il[:, kn.IL_PATH] == 0]
    recv_tier = m.ist[ng[:, kn.IL_ID], kn.TIER]
    assert ng[:, kn.IL_T].min() > 0
    assert not np.any(recv_tier < 2)
    assert np.any(recv_tier >= 2)
    assert np.array_equal(m.ng_tier[:, 1], [0.0, 0.0, 0.3, 0.3])


def test_ct_group_per_act_prob_by_receiver():
    """The CT per-act probability is the receiver's group's: with p = 0 in one group, nobody in it
    acquires CT after the seeds, while CT goes on in the other group and NG in both."""
    cfg = make_config({**SMALL, "seed": 13,
                       "population": {"n": 8000, "tier_props": [0.3, 0.2, 0.3, 0.2], "tier_group": [0, 0, 1, 1]},
                       "behaviour": {"act_rate": [0.03, 0.2, 0.03, 0.2]},
                       "ct": {"per_act_prob": 0.2, "group_per_act_prob": [0.0, 0.2]},
                       "testing": {"background_interval": [730.0, 180.0, 730.0, 180.0]}})
    m = Model(cfg).run()
    il = m.ilog[:m.ilog_n[0]]
    recv_tier = m.ist[il[:, kn.IL_ID], kn.TIER]
    ct, ng = il[:, kn.IL_PATH] == 1, il[:, kn.IL_PATH] == 0
    assert np.any(ct & (recv_tier >= 2)) and not np.any(ct & (recv_tier < 2) & (il[:, kn.IL_T] > 0))
    assert np.any(ng & (recv_tier < 2))
    assert np.allclose(m.fst[:, kn.LAM_CT], np.where(m.ist[:, kn.TIER] >= 2, -np.log(0.8), 0.0))


def test_group_casual_acts_and_p_symptomatic():
    """With no bridging between groups, a casual burst in group 0 (acts per encounter 1) is one act,
    and in group 1 (4) it averages 4. About half the NG infections in group 0 (symptomatic
    probability 0.5) are treated on symptoms, and none in group 1 (0)."""
    cfg = make_config({**SMALL, "seed": 11,
                       "population": {"n": 8000, "tier_props": [0.3, 0.2, 0.3, 0.2], "tier_group": [0, 0, 1, 1]},
                       "behaviour": {"act_rate": [0.03, 0.2, 0.03, 0.2], "clumping": 0.3, "within_group": 1.0,
                                     "casual_acts_mean": 4.0, "group_casual_acts_mean": [1.0, 4.0]},
                       "ng": {"p_symptomatic": 0.0, "group_p_symptomatic": [0.5, 0.0]},
                       "testing": {"background_interval": [730.0, 180.0, 730.0, 180.0]}})
    m = Model(cfg).run()
    bu = out.bursts(m)
    cas = bu[bu["partnership_type"] == "casual"]
    g1 = cas["receiver_tier"] >= 2
    assert (~g1).sum() > 100 and g1.sum() > 100
    assert np.all(cas.loc[~g1, "acts"] == 1)
    assert abs(cas.loc[g1, "acts"].mean() - 4.0) < 0.3
    il = m.ilog[:m.ilog_n[0]]
    ng = il[il[:, kn.IL_PATH] == 0]
    grp1 = m.ist[ng[:, kn.IL_ID], kn.TIER] >= 2
    treated = ng[:, kn.IL_TTREAT] != kn.NEVER
    assert (~grp1).sum() > 100 and grp1.sum() > 100
    assert not treated[grp1].any()
    assert abs(treated[~grp1].mean() - 0.5) < 0.05


def test_blunting_window():
    """With a blunting window shorter than the eligibility window exactly the vaccinees infected in
    it are blunted; the default window is the eligibility window."""
    m = Model(_cfg(6, V0=0.4, alpha=1.0, blunting_b=0.0, blunting_window=91)).run()
    e = m.enrolment[0]
    vx = e["vaccinated"]
    assert np.all(e["blunt_inf"] <= e["prior_inf"])
    assert np.all(e["prior_diag_12m"] <= e["prior_diag"])
    assert e["blunted"][vx].any() and (e["blunted"][vx] < (e["prior_inf"][vx] > 0)).any()
    assert np.array_equal(e["blunted"][vx], e["blunt_inf"][vx] > 0)
    assert np.all(e["v"][e["blunted"]] == 0.0)
    d = Model(_cfg(6, V0=0.4, alpha=1.0, blunting_b=0.0)).run().enrolment[0]
    assert np.array_equal(d["blunt_inf"], d["prior_inf"])


def test_one_channel_is_the_model_without_channels():
    """One exposure channel with the scalar per-act probability and clumping reproduces a run
    without channels exactly."""
    a = Model(_cfg(3, V0=0.4)).run()
    one = make_config({**SMALL, "seed": 3,
                       "trial": {"cohorts": [{"name": "main", "n_per_arm": 150, "V0": 0.4}],
                                 "max_share_of_eligible_tiers": 1.0},
                       "exposure": {"channels": [{"name": "all", "per_act_prob": 0.3, "clumping": 0.5}],
                                    "group_shares": [[1.0]]}})
    b = Model(one).run()
    assert a.ilog_n[0] == b.ilog_n[0]
    assert np.array_equal(a.ilog[: a.ilog_n[0]], b.ilog[: b.ilog_n[0]])
    assert np.array_equal(a.blog[: a.blog_n[0]], b.blog[: b.blog_n[0]])


def test_channels_confine_exposure_and_match_compensator():
    """A channel with clumping 1 carries every persistent act and a channel with clumping 0 every
    casual one. With p = 0 in the casual channel, no NG infection comes from a casual partnership
    after the seeds (CT, which ignores channels, still does); persistent bursts carry the
    hazard acts x lambda_hi. In a two-channel world mixing both, infections match the
    compensator."""
    lam_hi = -np.log1p(-0.6)
    conf = {**SMALL, "seed": 8, "trial": {"cohorts": [{"name": "main", "n_per_arm": 150, "V0": 0.4}],
                                          "max_share_of_eligible_tiers": 1.0},
            "exposure": {"channels": [{"name": "hi", "per_act_prob": 0.6, "clumping": 1.0},
                                      {"name": "lo", "per_act_prob": 0.0, "clumping": 0.0}],
                         "group_shares": [[0.5, 0.5]]}}
    m = Model(make_config(conf)).run()
    il = m.ilog[: m.ilog_n[0]]
    after = il[:, kn.IL_T] > 0
    ng, ct = after & (il[:, kn.IL_PATH] == 0), after & (il[:, kn.IL_PATH] == 1)
    assert ng.any() and not np.any(il[ng, kn.IL_SRC] == kn.SRC_CASUAL)
    assert np.any(il[ct, kn.IL_SRC] == kn.SRC_CASUAL)
    bu = out.bursts(m)
    per = bu[bu["partnership_type"] == "persistent"]
    assert np.allclose(per["hazard"], per["acts"] * lam_hi)
    assert np.all(bu.loc[bu["partnership_type"] == "casual", "hazard"] == 0.0)
    s = out.burst_summary(m, bu)
    assert np.isclose(s["sum_p_b"].sum(), (-np.expm1(-bu.loc[bu["censored"] != 2, "hazard"])).sum())

    mixed = {**conf, "seed": 9, "exposure": {"channels": [{"name": "hi", "per_act_prob": 0.6, "clumping": 0.9},
                                                           {"name": "lo", "per_act_prob": 0.1, "clumping": 0.2}],
                                              "group_shares": [[0.4, 0.6]]}}
    bu = out.bursts(Model(make_config(mixed)).run())
    z = (bu["receiver_infected"].sum() - bu["compensator"].sum()) / np.sqrt(bu["compensator_variance"].sum())
    assert abs(z) < 4
    # Hazard per act lies between the two channels' lambdas (a persistent burst can close with no
    # acts).
    lam = -np.log1p(-np.array([0.6, 0.1]))
    acted = bu[bu["acts"] > 0]
    per_act = acted["hazard"] / acted["acts"]
    assert per_act.between(lam[1] - 1e-12, lam[0] + 1e-12).all()


def test_exposure_summary():
    """Person-level exposure (κ_X): bounded below by the mean among the exposed (Cauchy–Schwarz),
    a person-level VE prediction of 0 under a null vaccine and between 0 and V0 under a leaky one,
    and, without channels, a logged burst hazard of acts x -log(1 - p)."""
    for V0 in (0.0, 0.4):
        m = Model(_cfg(4, V0=V0)).run()
        bu = out.bursts(m)
        e = out.exposure_summary(m, bu)
        for arm in ("trial_placebo", "trial_vaccine"):
            k, mx, sh = e[f"kappa_x_{arm}"], e[f"mean_x_{arm}"], e[f"share_exposed_{arm}"]
            assert 0 < sh <= 1 and k >= mx / sh - 1e-12
        pred = e["person_ve_pred_trial_placebo"]
        assert pred == 0.0 if V0 == 0.0 else 0.0 < pred < V0
    acted = bu[bu["acts"] > 0]
    p = m.ng_tier[acted["receiver_tier"].to_numpy(), 1]
    assert np.allclose(-acted["acts"] * np.log1p(-p), acted["hazard"])


def _rollout_cfg(seed, post=365, **ro):
    return make_config({**SMALL, "seed": seed,
                        "population": {"n": 8000, "tier_props": [0.6, 0.25, 0.1, 0.05]},
                        "timeline": {"burn_in_days": 1200, "follow_up_days": 365, "post_trial_days": post},
                        "rollout": {"enabled": True, "population_tiers": [1, 2, 3], **ro}})


def test_post_trial_days_leave_the_trial_unchanged():
    """Days after the trial's follow-up neither move its visits nor change its tables."""
    a = Model(_cfg(9, V0=0.4)).run()
    cfg = _cfg(9, V0=0.4)
    cfg["timeline"]["post_trial_days"] = 200
    b = Model(cfg).run()
    assert b.T_end == a.T_end + 200
    ta, tb = out.trial_tables(a)["main"], out.trial_tables(b)["main"]
    assert ta.equals(tb)
    assert (b.ist[b.enrolment[0]["id"], kn.NEXT_VISIT] == kn.NEVER).all()


def test_rollout_null_vaccine_pairs_with_vaccine():
    """A rollout with V0 = 0 is the counterfactual: identical to one with a vaccine until the
    first day protection starts."""
    a = Model(_rollout_cfg(10, V0=0.0)).run()
    b = Model(_rollout_cfg(10, V0=0.6)).run()
    t1 = b.ro["t_prot"].min()
    assert a.T_e < t1 < kn.NEVER
    la, lb = a.ilog[: a.ilog_n[0]], b.ilog[: b.ilog_n[0]]
    before = lambda log: log[log[:, kn.IL_T] < t1][:, [kn.IL_PATH, kn.IL_ID, kn.IL_T]]
    assert np.array_equal(before(la), before(lb))
    assert np.array_equal(a.ro["acceptor"], b.ro["acceptor"])


def test_rollout_pairs_with_light_encounters():
    """The pairing holds with activity weights and light encounters in the rollout's group (the
    england-light sweep), and the vaccine changes the run once protection has started."""
    def cfg(V0):
        return make_config({**TWO_GROUPS, "seed": 12, "exposure": {"light_per_act_prob": 0.05},
                            "behaviour": {**TWO_GROUPS["behaviour"], "group_activity_shape": [None, 0.5],
                                          "group_light_ratio": [0.0, 3.0]},
                            "timeline": {"burn_in_days": 1200, "follow_up_days": 365, "post_trial_days": 365},
                            "rollout": {"enabled": True, "population_tiers": [4, 5, 6, 7], "partner_tiers": [6, 7],
                                        "V0": V0}})
    a, b = Model(cfg(0.0)).run(), Model(cfg(0.6)).run()
    t1 = b.ro["t_prot"].min()
    assert a.T_e < t1 < kn.NEVER
    la, lb = a.ilog[: a.ilog_n[0]], b.ilog[: b.ilog_n[0]]
    before = lambda log: log[log[:, kn.IL_T] < t1][:, [kn.IL_PATH, kn.IL_ID, kn.IL_T]]
    assert np.array_equal(before(la), before(lb))
    assert len(la) != len(lb) or not np.array_equal(la, lb)


def test_rollout_doses_follow_the_rules():
    for trigger in ("concurrent", "window"):
        m = Model(_rollout_cfg(11, V0=0.5, blunting_b=0.0, blunting_trigger=trigger, waning_mean=200.0,
                               acceptance=0.7, partner_tiers=[3])).run()
        ro, vi = out.rollout_table(m), out.visits_table(m)
        assert set(ro["tier"]) <= {1, 2, 3}
        d1 = ro[ro["t_dose1"] < out.NEVER_OUT]
        assert len(d1) > 50
        assert (d1["acceptor"] == 1).all() and ((d1["route_partner"] == 1) | (d1["route_sti"] == 1)).all()
        assert (d1["route_partner"] == (d1["tier"] == 3)).all()
        # Every dose falls on one of the person's own sexual-health visits.
        shs = vi[vi["route"].isin(["background_test", "symptomatic"])]
        on_visit = d1.merge(shs, left_on=["id", "t_dose1"], right_on=["id", "day"], how="left")
        assert on_visit["day"].notna().all()
        # A visit that diagnoses NG at dose 1 also makes the person eligible on infection history.
        assert (d1.loc[d1["ng_at_dose1"] == 1, "route_sti"] == 1).all()
        d2 = d1[d1["t_dose2"] < out.NEVER_OUT]
        assert (d2["t_dose2"] - d2["t_dose1"] >= 28).all()
        assert (d2["t_protection"] - d2["t_dose2"] == 28).all()
        trig = (d2["ng_at_dose1"] | d2["ng_at_dose2"]) if trigger == "concurrent" else d2["ng_inf_window"]
        assert (d2["blunted"] == trig).all()
        assert (d2.loc[d2["blunted"] == 1, "v"] == 0).all() and (d2.loc[d2["blunted"] == 0, "v"] == 0.5).all()
        # Waning: protection is gone for everyone whose t_wane has passed, present for the rest.
        now = m.T_end - 1 - m.T_e
        waned = d2[d2["t_wane"] < now]
        live = d2[(d2["t_wane"] > now) & (d2["blunted"] == 0)]
        assert len(waned) > 0 and (m.fst[waned["id"], kn.V_PROT] == 0).all()
        assert (m.fst[live["id"], kn.V_PROT] == 0.5).all()


TWO_GROUPS = {"population": {"n": 16000, "tier_props": [0.30, 0.125, 0.05, 0.025] * 2,
                             "tier_group": [0] * 4 + [1] * 4},
              "behaviour": {"act_rate": [0.008, 0.032, 0.095, 0.2] * 2, "within_group": 0.98},
              "testing": {"background_interval": [730.0, 365.0, 180.0, 90.0] * 2},
              "timeline": {"burn_in_days": 1200, "follow_up_days": 365}}


def _two(seed, **beh):
    return make_config({**TWO_GROUPS, "seed": seed, "behaviour": {**TWO_GROUPS["behaviour"], **beh}})


def test_activity_weights_off_and_on():
    """group_activity_shape: all None is the model without the key; a set shape is reproducible,
    gives mean-1 weights in its group's tiers only, and overdispersed persistent degree there
    (gamma-Poisson: variance about mu + mu^2 / kappa) while the other group stays Poisson."""
    a = Model(_two(7)).run()
    b = Model(_two(7, group_activity_shape=[None, None])).run()
    assert np.array_equal(a.ilog[: a.ilog_n[0]], b.ilog[: b.ilog_n[0]])
    c = Model(_two(7, group_activity_shape=[None, 0.5])).run()
    d = Model(_two(7, group_activity_shape=[None, 0.5])).run()
    assert np.array_equal(c.ilog[: c.ilog_n[0]], d.ilog[: d.ilog_n[0]])
    tier = c.ist[:, kn.TIER]
    for k in range(8):
        w = c.activity[tier == k]
        if k < 4:
            assert np.all(w == 1.0)
        else:
            assert w.mean() == pytest.approx(1.0, abs=1e-9) and w.var() > 1.0
    # Concurrent persistent partnerships at the end of the run, per person, in the top tier of each group.
    P = c.P[: c.n_p]
    deg = np.bincount(np.concatenate([P[:, kn.PA], P[:, kn.PB]]), minlength=c.N)
    for k, kappa in ((3, None), (7, 0.5)):
        x, w = deg[tier == k], c.activity[tier == k]
        if kappa is None:
            assert x.var() / x.mean() == pytest.approx(1.0, abs=0.25)
        else:
            mu = x.mean()
            assert x.var() == pytest.approx(mu + mu ** 2 * w.var(), rel=0.3)
            assert np.corrcoef(x, w)[0, 1] > 0.3


def test_light_encounters():
    """group_light_ratio: [0, 0] is the model without the key;
    with light encounters in group 1 only, they form at rho x the casual rate with the mean acts
    asked for, never cross groups or leave group 1, carry no CT, are logged as type 2 with their own
    per-act probability, and their compensator matches their infections."""
    a = Model(_two(5)).run()
    b = Model(_two(5, group_light_ratio=[0.0, 0.0])).run()
    assert np.array_equal(a.ilog[: a.ilog_n[0]], b.ilog[: b.ilog_n[0]])
    cfg = make_config({**TWO_GROUPS, "seed": 5, "exposure": {"light_per_act_prob": 0.1},
                       "behaviour": {**TWO_GROUPS["behaviour"], "group_light_ratio": [0.0, 3.0], "light_acts_mean": 1.5}})
    m = Model(cfg, record_partnerships=(1000, 1100)).run()
    st = out.behaviour_check(m)
    for k in range(8):
        target = st[f"light_rate_tier{k}_target"]
        if k < 4:
            assert target == 0.0 and st[f"light_rate_tier{k}_realised"] == 0.0
        else:
            assert target == pytest.approx(3.0 * m.rates["casual_rate"][k])
            assert st[f"light_rate_tier{k}_realised"] == pytest.approx(target, rel=0.05)
            assert st[f"light_acts_tier{k}_realised"] == pytest.approx(1.5, rel=0.05)
    # Recorded light encounters: within group 1, never between groups.
    rec = m.partnerships
    light = rec[rec["type"] == kn.SRC_LIGHT]
    assert len(light)
    g = m.tier_group[m.ist[:, kn.TIER]]
    assert np.all(g[light["a"]] == 1) and np.all(g[light["b"]] == 1)
    # Infections: NG from light encounters, CT never.
    il = m.ilog[: m.ilog_n[0]]
    assert np.any((il[:, kn.IL_PATH] == 0) & (il[:, kn.IL_SRC] == kn.SRC_LIGHT))
    assert not np.any((il[:, kn.IL_PATH] == 1) & (il[:, kn.IL_SRC] == kn.SRC_LIGHT))
    # Episodes: type "light", hazard = acts x lambda_L, compensator against infections.
    bu = out.bursts(m)
    lb = bu[bu["partnership_type"] == "light"]
    assert len(lb) > 200
    assert np.allclose(lb["hazard"], lb["acts"] * -np.log1p(-0.1))
    s = lb[lb["receiver_susceptible_at_start"] == 1]
    assert s["receiver_infected"].sum() == pytest.approx(s["compensator"].sum(),
                                                         abs=4 * np.sqrt(s["compensator_variance"].sum()))
    bs = out.burst_summary(m, bu)
    one = bs[(bs["partnership_type"] == "light") & (bs["act_bin"] == 1)]
    assert one["sum_p_b"].sum() == pytest.approx(0.1 * one["bursts"].sum())
