"""Fast unit tests: vaccine rule, α-continuum, stub matching, dial arithmetic, configuration."""

import numpy as np
import pytest

from ngdiscrepancy import behaviour_rates, draw_protection, make_config
from ngdiscrepancy.config import ct_per_act_prob, light_on, ng_channels, ng_p_symptomatic, ng_per_act_prob
from ngdiscrepancy import kernels as kn


def test_block_probability_matches_hazard_scaling():
    lam = -np.log(0.7)
    for v in (0.0, 0.2, 0.4, 0.9, 1.0):
        bp = kn.block_probability(v, lam)
        # A challenge (prob 1 - e^-lam) that is not blocked infects: 1 - e^-(1-v)lam overall.
        assert (1 - np.exp(-lam)) * (1 - bp) == pytest.approx(1 - np.exp(-(1 - v) * lam), abs=1e-12)


@pytest.mark.parametrize("n_acts", [1, 2, 5, 10, 20])
@pytest.mark.parametrize("v", [0.0, 0.4])
def test_forced_burst_matches_analytic(n_acts, v):
    """P(infected | n acts) = 1 - (1 - p)^(n (1 - v))."""
    p, reps = 0.3, 200_000
    rng = np.random.default_rng(1000 + n_acts + int(10 * v))
    sim = kn.simulate_forced_bursts(rng, n_acts, p, v, reps)
    exact = 1 - (1 - p) ** (n_acts * (1 - v))
    se = np.sqrt(exact * (1 - exact) / reps)
    assert abs(sim - exact) < 4 * se + 1e-12


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_alpha_continuum_mean_and_support(alpha):
    rng = np.random.default_rng(2)
    V0, n = 0.4, 400_000
    v = draw_protection(rng, n, V0, alpha)
    assert v.mean() == pytest.approx(V0, abs=4 * np.sqrt(v.var() / n) + 1e-12)
    support = {round(V0 * (1 - alpha), 12), round(V0 + (1 - V0) * alpha, 12)}
    assert set(np.round(np.unique(v), 12)) <= support


def test_alpha_continuum_blunted_vector_V0():
    rng = np.random.default_rng(3)
    V0 = np.where(np.arange(200_000) % 2 == 0, 0.4, 0.2)
    v = draw_protection(rng, V0.size, V0, 0.0)
    assert np.allclose(v, V0)


def _tiers(sizes):
    tier = np.repeat(np.arange(len(sizes)), sizes)
    order = np.argsort(tier, kind="stable").astype(np.int64)
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    return tier, order, start, np.asarray(sizes, dtype=np.int64)


def test_match_stubs_per_person_rate_with_carry():
    """Each person's partnership rate equals their stub rate, even at a few stubs a day."""
    tier, order, start, sizes = _tiers([5000, 500])
    rate = np.array([0.0005, 0.004])  # about 2.5 and 2 stubs a day per tier
    rng = np.random.default_rng(4)
    carry = np.full(4, -1, dtype=np.int64)
    one = np.zeros(2, dtype=np.int64)
    counts = np.zeros(tier.size)
    days = 20_000
    for _ in range(days):
        a, b = kn.match_stubs(rng, order, start, sizes, rate, 0.5, carry, one, 1, 1.0, *kn.no_weights(order.size, sizes.size))
        np.add.at(counts, a, 1)
        np.add.at(counts, b, 1)
    for k in range(2):
        realised = counts[tier == k].mean() / days
        assert realised == pytest.approx(rate[k], rel=0.03)


def test_match_stubs_full_assortativity_within_tier():
    tier, order, start, sizes = _tiers([1000, 1000, 1000])
    rng = np.random.default_rng(5)
    carry = np.full(5, -1, dtype=np.int64)
    a, b = kn.match_stubs(rng, order, start, sizes, np.array([0.1, 0.2, 0.3]), 1.0, carry,
                          np.zeros(3, dtype=np.int64), 1, 1.0, *kn.no_weights(order.size, sizes.size))
    assert a.size > 0 and np.all(tier[a] == tier[b])
    assert np.all(a != b)


def test_build_alias_draws_in_proportion_to_weight():
    tier, order, start, sizes = _tiers([300, 50])
    rng = np.random.default_rng(11)
    w = rng.gamma(0.5, 2.0, tier.size)
    prob, alias = kn.build_alias(order, start, sizes, w)
    for k in range(2):
        m, s0 = sizes[k], start[k]
        # Exact draw probabilities from the table: accept j with prob[j], else go to alias[j].
        p = prob[s0:s0 + m] / m
        np.add.at(p, alias[s0:s0 + m], (1 - prob[s0:s0 + m]) / m)
        members = order[s0:s0 + m]
        assert p == pytest.approx(w[members] / w[members].sum(), abs=1e-12)


def test_match_stubs_weighted_rate_proportional_to_weight():
    """With activity weights, a person's partnership rate is rate_k w / mean w within the tier,
    and its count over many days is Poisson given w (negative binomial over a gamma w)."""
    tier, order, start, sizes = _tiers([4000, 1000])
    rate = np.array([0.002, 0.01])
    rng = np.random.default_rng(12)
    w = np.ones(tier.size)
    w[tier == 1] = rng.gamma(1.0, 1.0, (tier == 1).sum())
    w[tier == 1] /= w[tier == 1].mean()
    prob, alias = kn.build_alias(order, start, sizes, w)
    weighted = np.array([False, True])
    carry = np.full(4, -1, dtype=np.int64)
    one = np.zeros(2, dtype=np.int64)
    counts = np.zeros(tier.size)
    days = 4000
    for _ in range(days):
        a, b = kn.match_stubs(rng, order, start, sizes, rate, 0.5, carry, one, 1, 1.0, prob, alias, weighted)
        np.add.at(counts, a, 1)
        np.add.at(counts, b, 1)
    hi = tier == 1
    mu = rate[1] * days * w[hi]
    # Regression of counts on the expected count: slope 1, and residual variance Poisson.
    assert np.polyfit(mu, counts[hi], 1)[0] == pytest.approx(1.0, abs=0.03)
    assert np.var(counts[hi] - mu) / mu.mean() == pytest.approx(1.0, abs=0.12)
    # The unweighted tier keeps a Poisson rate.
    assert counts[~hi].mean() / days == pytest.approx(rate[0], rel=0.03)
    assert counts[~hi].var() / counts[~hi].mean() == pytest.approx(1.0, abs=0.12)


def test_activity_shape_config():
    base = {"population": {"tier_props": [0.6, 0.25, 0.1, 0.05] * 2, "tier_group": [0] * 4 + [1] * 4},
            "behaviour": {"act_rate": [0.0066, 0.026, 0.079, 0.165] * 2},
            "testing": {"background_interval": [730.0, 365.0, 180.0, 90.0] * 2}}
    base["population"]["tier_props"] = [x / 2 for x in base["population"]["tier_props"]]
    from ngdiscrepancy.config import activity_shapes
    assert np.all(np.isinf(activity_shapes(make_config(base))))
    cfg = make_config({**base, "behaviour": {**base["behaviour"], "group_activity_shape": [None, 0.5]}})
    assert np.array_equal(np.isinf(activity_shapes(cfg)), [True] * 4 + [False] * 4)
    cfg = make_config({**base, "behaviour": {**base["behaviour"], "group_activity_shape": [float("inf"), 0.5]}})
    assert np.array_equal(np.isinf(activity_shapes(cfg)), [True] * 4 + [False] * 4)
    for bad in ([0.5], [0.0, 1.0], [None, -1.0]):
        with pytest.raises(ValueError):
            make_config({**base, "behaviour": {**base["behaviour"], "group_activity_shape": bad}})
    with pytest.raises(ValueError):
        make_config({**base, "behaviour": {**base["behaviour"], "activity_weight_cap": 1.0}})


def test_match_stubs_tier_groups_and_bridging():
    """Without bridging, partnerships never cross tier groups; with within_group = w, a stub
    leaving its tier pool reaches the other group's half of the population-wide pool."""
    tier, order, start, sizes = _tiers([2000, 2000, 2000, 2000])
    group = np.array([0, 0, 1, 1], dtype=np.int64)
    rate = np.full(4, 0.05)
    for within, crossing in ((1.0, 0.0), (0.6, 0.4 * 0.5 * 0.5)):
        rng = np.random.default_rng(6)
        carry = np.full(4 + 2 + 1, -1, dtype=np.int64)
        n_cross = n_all = 0
        for _ in range(200):
            a, b = kn.match_stubs(rng, order, start, sizes, rate, 0.5, carry, group, 2, within, *kn.no_weights(order.size, sizes.size))
            n_cross += (group[tier[a]] != group[tier[b]]).sum()
            n_all += a.size
        # A pair crosses only when both stubs went to the population-wide pool (share
        # (1 - assort)(1 - within) each, so the pool holds that share of stubs) and their groups
        # differ (half the time): pairs in that pool are 0.5 * 0.4 of all, half of them crossing.
        assert n_cross / n_all == pytest.approx(crossing, abs=0.01)


@pytest.mark.parametrize("clumping", [0.0, 0.3, 1.0])
def test_dial_holds_act_rate(clumping):
    cfg = make_config({"behaviour": {"clumping": clumping}})
    r = behaviour_rates(cfg)
    assert np.allclose(r["target_act_rate"], cfg["behaviour"]["act_rate"])
    assert np.allclose(r["target_persistent_share"], clumping)


def test_iso_incidence_routes():
    base = behaviour_rates(make_config())
    a = behaviour_rates(make_config({"behaviour": {"partner_rate_scale": 2.0}}))
    b = behaviour_rates(make_config({"behaviour": {"persistent_act_rate_scale": 2.0}}))
    # Route (a): twice the partners, same acts per partnership.
    assert np.allclose(a["persistent_degree"], 2 * base["persistent_degree"])
    assert np.allclose(a["casual_rate"], 2 * base["casual_rate"])
    assert a["persistent_act_rate"] == base["persistent_act_rate"]
    # Route (b): same partners, twice the acts per persistent-partnership day.
    assert np.allclose(b["persistent_degree"], base["persistent_degree"])
    assert b["persistent_act_rate"] == 2 * base["persistent_act_rate"]


def test_unknown_key_is_an_error():
    with pytest.raises(KeyError):
        make_config({"behaviour": {"clumpng": 0.5}})
    with pytest.raises(KeyError):
        make_config({"trial": {"cohorts": [{"name": "a", "V_0": 0.3}]}})


def test_trial_share_ceiling():
    # Tiers 2-3 hold 15 000 of 100 000; 2 x 375 = 750 is exactly 5%.
    make_config({"trial": {"cohorts": [{"name": "a", "n_per_arm": 375}]}})
    with pytest.raises(ValueError):
        make_config({"trial": {"cohorts": [{"name": "a", "n_per_arm": 200},
                                           {"name": "b", "n_per_arm": 200}]}})


def test_cohort_defaults_to_two_highest_tiers():
    cfg = make_config({"trial": {"cohorts": [{"name": "a"}]}})
    assert cfg["trial"]["cohorts"][0]["eligible_tiers"] == [2, 3]


def test_scenario_stationarity_judges_drift_not_spread():
    import pandas as pd
    from ngdiscrepancy.output import scenario_stationarity

    rng = np.random.default_rng(0)
    base = {"ng_prev_tier0_burnin_mean": 0.2, "ct_prev_tier0_burnin_mean": 0.001}
    # Large per-run spread around zero: passes. Tier below the prevalence floor: ignored.
    wide = pd.DataFrame([{**base, "ng_prev_tier0_rel_change": x, "ct_prev_tier0_rel_change": 0.5}
                         for x in rng.normal(0.0, 0.08, 200)])
    ok, table = scenario_stationarity(wide)
    assert ok and list(table["pathogen"]) == ["ng"]
    # Small spread around a systematic rise: fails.
    drift = wide.assign(ng_prev_tier0_rel_change=rng.normal(0.05, 0.01, 200))
    assert not scenario_stationarity(drift)[0]
    # A rise of 3% measured with an SE of 1%: no evidence beyond 2%, so it passes.
    few = wide.iloc[:6].assign(ng_prev_tier0_rel_change=[0.01, 0.03, 0.05, 0.03, 0.02, 0.04])
    assert scenario_stationarity(few)[0]
    # Fewer than five seeds: not judged.
    assert scenario_stationarity(wide.iloc[:2])[0] is None


def test_cohort_sweep_key_sets_every_cohort():
    from ngdiscrepancy.sweep import cell_overrides

    base = {"trial": {"cohorts": [{"name": "a"}, {"name": "b"}]}}
    o = cell_overrides(base, {"cohort.min_prior_diagnoses": 0})
    assert [c["min_prior_diagnoses"] for c in o["trial"]["cohorts"]] == [0, 0]
    with pytest.raises(KeyError):
        cell_overrides(base, {"cohort.name": "x"})
    with pytest.raises(ValueError):
        make_config({"trial": {"cohorts": [{"name": "a", "min_prior_diagnoses": -1}]}})


def test_group_partner_scale():
    """group_partner_scale multiplies partner numbers per tier group, on top of partner_rate_scale."""
    two = {"population": {"tier_props": [0.3, 0.2, 0.3, 0.2], "tier_group": [0, 0, 1, 1]},
           "behaviour": {"act_rate": [0.01, 0.05, 0.01, 0.05], "partner_rate_scale": 1.5,
                         "group_partner_scale": [0.5, 1.0]},
           "testing": {"background_interval": [365.0, 90.0, 365.0, 90.0]}}
    r = behaviour_rates(make_config(two))
    assert np.allclose(r["casual_rate"][:2], 0.5 * r["casual_rate"][2:])
    assert np.allclose(r["persistent_degree"][:2], 0.5 * r["persistent_degree"][2:])
    with pytest.raises(ValueError):
        make_config({**two, "population": {**two["population"], "tier_group": [0, 1, 0, 1]}})


def test_group_clumping_and_per_act_prob():
    """group_clumping and ng.group_per_act_prob set clumping and the NG per-act probability per tier
    group; the last group's entry must equal the scalar, which stays the calibration key."""
    two = {"population": {"tier_props": [0.3, 0.2, 0.3, 0.2], "tier_group": [0, 0, 1, 1]},
           "behaviour": {"act_rate": [0.01, 0.05, 0.01, 0.05], "clumping": 0.85, "group_clumping": [0.25, 0.85]},
           "ng": {"per_act_prob": 0.3, "group_per_act_prob": [0.15, 0.3]},
           "testing": {"background_interval": [365.0, 90.0, 365.0, 90.0]}}
    cfg = make_config(two)
    r = behaviour_rates(cfg)
    assert np.allclose(r["target_persistent_share"], [0.25, 0.25, 0.85, 0.85])
    assert np.allclose(r["target_act_rate"], two["behaviour"]["act_rate"])
    assert np.allclose(ng_per_act_prob(cfg), [0.15, 0.15, 0.3, 0.3])
    one = make_config({"behaviour": {"clumping": 0.85}})
    assert np.allclose(behaviour_rates(one)["target_persistent_share"], 0.85)
    assert np.allclose(ng_per_act_prob(one), 0.3)
    for bad in ({"behaviour": {**two["behaviour"], "group_clumping": [0.85, 0.25]}},
                {"ng": {"per_act_prob": 0.3, "group_per_act_prob": [0.15]}}):
        with pytest.raises(ValueError):
            make_config({**two, **bad})


def test_group_casual_acts_and_p_symptomatic():
    """behaviour.group_casual_acts_mean sets acts per casual encounter per tier group, at the same
    act rate (fewer, longer encounters); ng.group_p_symptomatic sets the NG symptomatic probability
    per tier group. The last group's entry must equal the scalar."""
    two = {"population": {"tier_props": [0.3, 0.2, 0.3, 0.2], "tier_group": [0, 0, 1, 1]},
           "behaviour": {"act_rate": [0.01, 0.05, 0.01, 0.05], "clumping": 0.3,
                         "casual_acts_mean": 4.0, "group_casual_acts_mean": [1.5, 4.0]},
           "ng": {"p_symptomatic": 0.1, "group_p_symptomatic": [0.8, 0.1]},
           "testing": {"background_interval": [365.0, 90.0, 365.0, 90.0]}}
    cfg = make_config(two)
    r = behaviour_rates(cfg)
    assert np.allclose(r["casual_acts_mean"], [1.5, 1.5, 4.0, 4.0])
    assert np.allclose(r["casual_rate"] * r["casual_acts_mean"], 0.7 * np.array(two["behaviour"]["act_rate"]))
    assert np.allclose(r["target_act_rate"], two["behaviour"]["act_rate"])
    assert np.allclose(ng_p_symptomatic(cfg), [0.8, 0.8, 0.1, 0.1])
    assert np.allclose(ng_p_symptomatic(make_config({})), 0.3)
    for bad in ({"behaviour": {**two["behaviour"], "group_casual_acts_mean": [4.0, 1.5]}},
                {"behaviour": {**two["behaviour"], "group_casual_acts_mean": [0.5, 4.0]}},
                {"ng": {"p_symptomatic": 0.1, "group_p_symptomatic": [1.2, 0.1]}},
                {"ng": {"p_symptomatic": 0.1, "group_p_symptomatic": [0.1]}}):
        with pytest.raises(ValueError):
            make_config({**two, **bad})


def test_ct_group_per_act_prob():
    """ct.group_per_act_prob sets the CT per-act probability per tier group; the last group's
    entry must equal ct.per_act_prob."""
    two = {"population": {"tier_props": [0.3, 0.2, 0.3, 0.2], "tier_group": [0, 0, 1, 1]},
           "behaviour": {"act_rate": [0.01, 0.05, 0.01, 0.05]},
           "ct": {"per_act_prob": 0.2, "group_per_act_prob": [0.05, 0.2]},
           "testing": {"background_interval": [365.0, 90.0, 365.0, 90.0]}}
    assert np.allclose(ct_per_act_prob(make_config(two)), [0.05, 0.05, 0.2, 0.2])
    assert np.allclose(ct_per_act_prob(make_config({})), 0.2)
    for bad in ({"ct": {"per_act_prob": 0.2, "group_per_act_prob": [0.05, 0.1]}},
                {"ct": {"per_act_prob": 0.2, "group_per_act_prob": [0.05]}},
                {"ct": {"per_act_prob": 0.2, "group_per_act_prob": [1.0, 0.2]}}):
        with pytest.raises(ValueError):
            make_config({**two, **bad})


CHANNELS = {"exposure": {"channels": [{"name": "hi", "per_act_prob": 0.8, "clumping": 1.0},
                                      {"name": "lo", "per_act_prob": 0.15, "clumping": 0.2}],
                         "group_shares": [[0.4, 0.6]]}}


def test_exposure_channels_config():
    """Channels set each group's effective clumping (sum of share x channel clumping) and the
    conditional split probabilities; the last channel with positive weight gets exactly 1."""
    cfg = make_config(CHANNELS)
    r = behaviour_rates(cfg)
    assert np.allclose(r["target_persistent_share"], 0.4 * 1.0 + 0.6 * 0.2)
    t = ng_channels(cfg)
    assert t.shape == (4, 2, 4)
    assert np.allclose(t[:, :, 1], [0.8, 0.15]) and np.allclose(t[:, :, 0], -np.log1p(-np.array([0.8, 0.15])))
    # Persistent acts: 0.4 / (0.4 + 0.12) in hi; casual acts: none in hi.
    assert np.allclose(t[:, 0, 2], 0.4 / 0.52) and np.all(t[:, 1, 2] == 1.0)
    assert np.all(t[:, 0, 3] == 0.0) and np.all(t[:, 1, 3] == 1.0)
    # Without channels: one channel, the group per-act probabilities, split probability 1.
    one = ng_channels(make_config({}))
    assert one.shape == (4, 1, 4) and np.allclose(one[:, 0, 1], 0.3) and np.all(one[:, 0, 2:] == 1.0)
    bad = [
        {"exposure": {**CHANNELS["exposure"], "group_shares": [[0.4, 0.5]]}},
        {"exposure": {**CHANNELS["exposure"], "group_shares": [[0.4, 0.6], [0.5, 0.5]]}},
        {"exposure": {"channels": None, "group_shares": [[1.0]]}},
        {**CHANNELS, "behaviour": {"group_clumping": [0.5]}},
    ]
    for b in bad:
        with pytest.raises(ValueError):
            make_config(b)
    with pytest.raises(KeyError):
        make_config({"exposure": {"channels": [{"name": "a", "per_act_prob": 0.3}], "group_shares": [[1.0]]}})


def test_expose_ng_channels_infection_probability():
    """With channels, a vaccinee's infection probability from n acts is
    1 - (sum_c w_c exp(-(1 - v) lambda_c))^n, the acts' channels drawn with weights w_c; and the
    returned hazard has mean n sum_c w_c lambda_c."""
    cfg = make_config({**CHANNELS, "exposure": {**CHANNELS["exposure"], "channels": [
        {"name": "hi", "per_act_prob": 0.8, "clumping": 0.5}, {"name": "lo", "per_act_prob": 0.15, "clumping": 0.5}]}})
    tab = ng_channels(cfg)
    ist = np.zeros((2, kn.N_ICOLS), dtype=np.int64)
    fst = np.zeros((2, kn.N_FCOLS))
    ist[:, kn.T_PROT] = 0
    fst[1, kn.V_PROT] = 0.4
    rng = np.random.default_rng(11)
    n, reps = 3, 200_000
    lam = tab[0, :, 0]
    w = np.array([0.4, 0.6])
    for ptype in (kn.SRC_PERSISTENT, kn.SRC_CASUAL):
        hits, hsum = 0, 0.0
        for _ in range(reps):
            c, inf, q, h = kn._expose_ng(rng, ist, fst, 0, 1, n, 1, tab, ptype, -1, -1)
            hits += inf
            hsum += h
        expected = 1.0 - (w @ np.exp(-(1.0 - 0.4) * lam)) ** n
        se = np.sqrt(expected * (1.0 - expected) / reps)
        assert abs(hits / reps - expected) < 4 * se
        assert abs(hsum / reps - n * (w @ lam)) < 0.01 * n * (w @ lam)


def test_light_config():
    """group_light_ratio needs one value >= 0 (or None) per group, and light_per_act_prob when on."""
    two = {"population": {"tier_props": [0.5, 0.5], "tier_group": [0, 1]},
           "behaviour": {"act_rate": [0.01, 0.1]}, "testing": {"background_interval": [365.0, 90.0]}}
    beh = lambda **b: {**two, "behaviour": {**two["behaviour"], **b}}
    assert not light_on(make_config(two))
    assert not light_on(make_config(beh(group_light_ratio=[0.0, None])))
    with pytest.raises(ValueError):
        make_config(beh(group_light_ratio=[0.0, 2.0]))  # no light_per_act_prob
    with pytest.raises(ValueError):
        make_config(beh(group_light_ratio=[2.0]))
    cfg = make_config({**beh(group_light_ratio=[0.0, 2.0]), "exposure": {"light_per_act_prob": 0.05}})
    r = behaviour_rates(cfg)
    assert np.allclose(r["light_rate"], [0.0, 2.0 * r["casual_rate"][1]])
    assert np.allclose(behaviour_rates(make_config(two))["target_act_rate"], r["target_act_rate"])
