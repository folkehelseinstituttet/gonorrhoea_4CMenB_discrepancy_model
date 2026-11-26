"""Configuration: defaults, TOML loading, and the clumping dial.

The defaults are generic starting values; the paper's parameter values are set in the sweep files
(sweeps/*.toml). A configuration overrides any subset of the defaults; an unknown key is an error,
so a typo cannot silently fall back to a default.
"""

import copy
import tomllib

import numpy as np

DEFAULTS = {
    "seed": 1,
    "population": {
        "n": 100_000,
        "tier_props": [0.60, 0.25, 0.10, 0.05],
        # Tier group (population) of each tier, contiguous from 0; None = one group. Groups mix
        # only through bridging (behaviour.within_group).
        "tier_group": None,
        # Immune sentinels: receive and log exposures, never infected, never transmit.
        "sentinel_fraction": 0.0,
        "seed_prevalence_ng": 0.05,
        "seed_prevalence_ct": 0.05,
    },
    "behaviour": {
        # Mean acts per person-day, by tier. Held fixed by the clumping dial.
        "act_rate": [0.0066, 0.026, 0.079, 0.165],
        # Clumping dial: share of each tier's acts that fall in persistent partnerships.
        "clumping": 0.5,
        # Per tier group, replacing clumping (None = clumping for every group). The last group's
        # entry must equal clumping, which stays the calibration key.
        "group_clumping": None,
        "persistent_act_rate": 0.15,  # acts per persistent-partnership day
        "persistent_duration_mean": 180.0,  # days
        "persistent_duration_dist": "geometric",  # or "gamma"
        "persistent_duration_shape": 1.0,  # gamma shape; ignored for geometric
        "casual_acts_mean": 1.5,  # acts per casual (one-day) partnership; at least 1
        # Per tier group, replacing casual_acts_mean (None = casual_acts_mean for every group): more
        # acts per encounter at the same act rate, so fewer, more intense casual encounters. A
        # casual partnership takes the higher of its two partners' values. The last group's entry
        # must equal casual_acts_mean.
        "group_casual_acts_mean": None,
        # 0 = proportionate mixing, 1 = fully within-tier.
        "assortativity": 0.5,
        # Iso-incidence routes. Both 1 leaves the dial's invariant intact.
        # Route (a): scale partner numbers (persistent degree and casual rate), acts per
        # partnership fixed. Route (b): scale acts per persistent-partnership day, partner
        # numbers fixed.
        "partner_rate_scale": 1.0,
        "persistent_act_rate_scale": 1.0,
        # Per tier group, multiplying partner_rate_scale (None = 1 for every group), so that a
        # calibrated partner_rate_scale keeps its meaning for one group while another is set apart.
        "group_partner_scale": None,
        # Probability that a stub leaving its tier pool stays within its tier group; 1 = no
        # bridging between groups. Ignored with one group.
        "within_group": 1.0,
        # Person-level activity within a tier (activity weights): per tier group, the shape kappa
        # of a gamma-distributed weight w with mean 1, or None (or inf, which TOML can write) for
        # w = 1. A person owns each of the tier's stubs, persistent and casual, with probability
        # proportional to w, so partner counts within a tier are negative binomial (variance
        # mu + mu^2 / kappa) and the tier's mean rates are unchanged. None = no weights.
        "group_activity_shape": None,
        # Upper bound on w before it is renormalised to mean 1 within the tier; None = no bound.
        "activity_weight_cap": None,
        # Light encounters: per tier group, light encounters per casual encounter, rho (None, or 0
        # within the list, = none). A tier's light rate is rho times its casual rate (after the
        # partner scales), drawn from the same activity weights. One-day, within the group only, NG
        # only (no CT), with exposure.light_per_act_prob per act; their acts come on top of
        # act_rate, so the clumping dial keeps its meaning. None = no light encounters.
        "group_light_ratio": None,
        "light_acts_mean": 1.0,  # acts per light encounter; at least 1
    },
    "ng": {
        "per_act_prob": 0.3,  # unvaccinated p; the per-act hazard is lambda = -log(1 - p)
        # Per tier group of the receiver, replacing per_act_prob (None = per_act_prob for every
        # group); a stand-in for a different mix of acts and anatomical sites. The last group's
        # entry must equal per_act_prob, which stays the calibration key.
        "group_per_act_prob": None,
        "natural_duration_mean": 120.0,
        "natural_duration_shape": 2.0,
        "p_symptomatic": 0.3,
        # Per tier group of the infected person, replacing p_symptomatic (None = p_symptomatic for
        # every group); a stand-in for a different mix of sites and sexes. The last group's entry
        # must equal p_symptomatic.
        "group_p_symptomatic": None,
        "treatment_delay_mean": 7.0,
        "treatment_delay_shape": 2.0,
    },
    "ct": {
        "per_act_prob": 0.2,
        # Per tier group of the receiver, replacing per_act_prob (None = per_act_prob for every
        # group), so that CT's level can be set per group against data. The last group's entry
        # must equal per_act_prob.
        "group_per_act_prob": None,
        "natural_duration_mean": 365.0,
        "natural_duration_shape": 2.0,
        "p_symptomatic": 0.1,
        "treatment_delay_mean": 10.0,
        "treatment_delay_shape": 2.0,
    },
    "exposure": {
        # Exposure channels, a reduced form of anatomical sites and act types. Each act belongs to
        # a channel with its own NG per-act probability and its own clumping (the share of the
        # channel's acts in persistent partnerships). A list of tables {name, per_act_prob,
        # clumping}; None = one channel.
        "channels": None,
        # Share of each tier group's acts in each channel: one row per tier group, one entry per
        # channel, each row summing to 1. The receiver's group's row splits the acts.
        "group_shares": None,
        # NG per-act probability of a light act (behaviour.group_light_ratio), whatever the
        # receiver's tier; needed when light encounters are on.
        "light_per_act_prob": None,
    },
    "testing": {
        # Background (opportunistic) testing, mean days between tests by tier; 0 = never.
        "background_interval": [730.0, 365.0, 180.0, 90.0],
        "trial_visit_interval": 90,
        # Trial visits replace an enrolee's background tests while visits are scheduled, rather
        # than adding to them (GoGoVax enrolees were already in quarterly PrEP or HIV care).
        "trial_visits_replace_background": True,
    },
    "timeline": {
        "burn_in_days": 3650,
        "dose_interval": 90,
        "protection_delay": 28,  # days after dose 2
        "pp_start_after_dose2": 28,
        "follow_up_days": 730,
        # Days simulated after the trial's follow-up ends (trial visits stop; a rollout goes on).
        "post_trial_days": 0,
        "eligibility_window": 548,  # 18 months
        # Infections are logged from this many days before the eligibility window opens, so that
        # an infection acquired before the window but diagnosed inside it is seen.
        "log_margin": 365,
    },
    "trial": {
        "cohorts": [],
        # Ceiling on all cohorts' enrolees as a share of the tiers they enrol from. A trial that
        # screens a large share of the core lowers the incidence it is meant to measure. GoGoVax
        # enrolled 654, about 1.5% of the roughly 45 000 people on PrEP in Australia.
        "max_share_of_eligible_tiers": 0.05,
    },
    "programme": {
        "enabled": False,
        "cohort_tiers": [0, 1],
        # Random share of the cohort tiers that forms the study cohort (a surveillance database's
        # catchment); coverage applies within it. 1 = everyone in the cohort tiers.
        "cohort_fraction": 1.0,
        "coverage": 0.5,
        # Odds ratio of uptake per tier step; 1 = uptake independent of activity.
        "uptake_or": 1.0,
        "V0": 0.4,
        "alpha": 0.0,
        "blunting_b": 1.0,
        "blunting_trigger": "window",
        "blunting_window": None,
        "symptom_s": 0.0,
        "duration_d": 1.0,
    },
    # Opportunistic vaccination at sexual-health visits from day T_e, as England's 4CMenB
    # programme from August 2025. Unlike the one-off programme, doses
    # are given at each person's own tests (background or symptomatic), so the share vaccinated,
    # the eligibility route and infection at a dose emerge from the testing schedule.
    "rollout": {
        "enabled": False,
        # Tiers whose members can be vaccinated (sexual-health attenders of the targeted
        # population); None = the last tier group's tiers.
        "population_tiers": None,
        # Tiers eligible on partner numbers alone (England: at least 5 partners in 3 months);
        # None = the two highest tiers.
        "partner_tiers": None,
        # Eligible on infection history: an NG or CT diagnosis (England: a bacterial STI) in the
        # sti_window days up to and including the visit, so a visit that diagnoses one qualifies.
        "sti_window": 365,
        # Share of the population who accept dose 1 at their first eligible visit; the rest never
        # accept. Coverage over time then follows from how often people test.
        "acceptance": 0.6,
        # Dose 2 at the first visit at least this many days after dose 1.
        "dose_interval_min": 28,
        # Protection starts this many days after dose 2.
        "protection_delay": 28,
        # Mean days of protection (exponential), counted from its start; None = no waning.
        "waning_mean": None,
        # Visits of the rollout population are logged from this many days before T_e.
        "log_visits_from": 548,
        "V0": 0.4,
        "alpha": 0.0,
        "blunting_b": 1.0,
        # "window": any NG infection acquired in the blunting_window days before dose 1;
        # "concurrent": NG infection at dose 1 or dose 2. Protection is drawn at dose 2.
        "blunting_trigger": "window",
        "blunting_window": None,
        "symptom_s": 0.0,
        "duration_d": 1.0,
    },
    "output": {
        "write_bursts": True,
        "write_episodes": True,
        "stationarity_tol": 0.10,
        # Two windows of this length at the end of burn-in are compared.
        "stationarity_window_days": 730,
        "stationarity_min_prevalence": 0.005,
    },
}

COHORT_DEFAULTS = {
    "name": None,
    "n_per_arm": 325,  # GoGoVax randomised 654
    "V0": 0.4,
    "alpha": 0.0,
    "blunting_b": 1.0,
    # What blunts a vaccinee (V0 -> b * V0): "window" = any NG infection acquired in the
    # blunting_window days before dose 1; "concurrent" = NG infection at dose 1 or dose 2.
    "blunting_trigger": "window",
    # Days; None = timeline.eligibility_window, so that the trial's eligibility criterion and the
    # blunting criterion coincide.
    "blunting_window": None,
    "symptom_s": 0.0,
    "duration_d": 1.0,
    "eligible_tiers": None,  # None = the two highest tiers
    # NG diagnoses in the eligibility window required to enrol. GoGoVax required a gonorrhoea or
    # syphilis diagnosis in the last 18 months: 1. 0 = no requirement.
    "min_prior_diagnoses": 1,
    # Share of enrolees drawn from the eligible tiers without the required NG diagnoses: the
    # model's stand-in for GoGoVax's infectious-syphilis route (10% had no NG in 18 months).
    "alt_route_share": 0.0,
}


CHANNEL_KEYS = ("name", "per_act_prob", "clumping")


def _merge(base, override, path=""):
    for key, value in override.items():
        if key not in base:
            raise KeyError(f"Unknown configuration key: {path}{key}")
        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value, path=f"{path}{key}.")
        else:
            base[key] = value
    return base


def _cohort(spec, k_tiers):
    cohort = copy.deepcopy(COHORT_DEFAULTS)
    _merge(cohort, spec, path="trial.cohorts[].")
    if cohort["name"] is None:
        raise ValueError("Every trial cohort needs a name")
    if cohort["eligible_tiers"] is None:
        cohort["eligible_tiers"] = [k_tiers - 2, k_tiers - 1]
    return cohort


def make_config(overrides=None):
    """Defaults merged with a (possibly nested) dict of overrides, then validated."""
    cfg = copy.deepcopy(DEFAULTS)
    if overrides:
        _merge(cfg, copy.deepcopy(overrides))
    k_tiers = len(cfg["population"]["tier_props"])
    cfg["trial"]["cohorts"] = [_cohort(c, k_tiers) for c in cfg["trial"]["cohorts"]]
    validate(cfg)
    return cfg


def load_config(path, overrides=None):
    with open(path, "rb") as f:
        file_cfg = tomllib.load(f)
    cfg = make_config(file_cfg)
    if overrides:
        cfg = make_config(_merge(cfg, copy.deepcopy(overrides)))
    return cfg


def validate(cfg):
    pop, beh = cfg["population"], cfg["behaviour"]
    k = len(pop["tier_props"])
    if not np.isclose(sum(pop["tier_props"]), 1.0):
        raise ValueError("population.tier_props must sum to 1")
    for key in ("act_rate",):
        if len(beh[key]) != k:
            raise ValueError(f"behaviour.{key} needs one value per tier ({k})")
    if len(cfg["testing"]["background_interval"]) != k:
        raise ValueError(f"testing.background_interval needs one value per tier ({k})")
    if not 0.0 <= beh["clumping"] <= 1.0:
        raise ValueError("behaviour.clumping must be in [0, 1]")
    if not 0.0 <= beh["assortativity"] <= 1.0:
        raise ValueError("behaviour.assortativity must be in [0, 1]")
    if pop["tier_group"] is not None:
        g = list(pop["tier_group"])
        if len(g) != k or g[0] != 0 or any(b - a not in (0, 1) for a, b in zip(g, g[1:])):
            raise ValueError("population.tier_group needs one group per tier, contiguous from 0")
    n_groups = int(tier_groups(cfg).max()) + 1
    if beh["group_partner_scale"] is not None and (len(beh["group_partner_scale"]) != n_groups
                                                   or min(beh["group_partner_scale"]) <= 0):
        raise ValueError(f"behaviour.group_partner_scale needs one positive value per tier group ({n_groups})")
    if not 0.0 <= beh["within_group"] <= 1.0:
        raise ValueError("behaviour.within_group must be in [0, 1]")
    shapes = beh["group_activity_shape"]
    if shapes is not None and (len(shapes) != n_groups
                               or not all(x is None or x > 0 for x in shapes)):
        raise ValueError(f"behaviour.group_activity_shape needs one positive value, inf or None per tier group ({n_groups})")
    cap = beh["activity_weight_cap"]
    if cap is not None and not cap > 1.0:
        raise ValueError("behaviour.activity_weight_cap must be None or above 1")
    light = beh["group_light_ratio"]
    if light is not None:
        if len(light) != n_groups or not all(x is None or x >= 0 for x in light):
            raise ValueError(f"behaviour.group_light_ratio needs one value >= 0 or None per tier group ({n_groups})")
        if any(x for x in light) and not 0.0 < (cfg["exposure"]["light_per_act_prob"] or 0.0) < 1.0:
            raise ValueError("light encounters need exposure.light_per_act_prob in (0, 1)")
    if beh["light_acts_mean"] < 1.0:
        raise ValueError("behaviour.light_acts_mean must be at least 1")
    for section, key, scalar, lo, hi in (("behaviour", "group_clumping", "clumping", 0.0, 1.0),
                                         ("ng", "group_per_act_prob", "per_act_prob", 0.0, 0.999999),
                                         ("ct", "group_per_act_prob", "per_act_prob", 0.0, 0.999999),
                                         ("behaviour", "group_casual_acts_mean", "casual_acts_mean", 1.0, np.inf),
                                         ("ng", "group_p_symptomatic", "p_symptomatic", 0.0, 1.0)):
        values = cfg[section][key]
        if values is None:
            continue
        if len(values) != n_groups or not all(lo <= x <= hi for x in values):
            raise ValueError(f"{section}.{key} needs one value in [{lo:g}, {hi:g}] per tier group ({n_groups})")
        if not np.isclose(values[-1], cfg[section][scalar]):
            raise ValueError(f"{section}.{key}: the last group's entry must equal {section}.{scalar}, "
                             f"the calibration key")
    validate_channels(cfg, n_groups)
    if beh["casual_acts_mean"] < 1.0:
        raise ValueError("behaviour.casual_acts_mean must be at least 1")
    if beh["persistent_duration_dist"] not in ("geometric", "gamma"):
        raise ValueError("behaviour.persistent_duration_dist must be 'geometric' or 'gamma'")
    for pathogen in ("ng", "ct"):
        if not 0.0 <= cfg[pathogen]["per_act_prob"] < 1.0:
            raise ValueError(f"{pathogen}.per_act_prob must be in [0, 1)")
    names = [c["name"] for c in cfg["trial"]["cohorts"]]
    if len(set(names)) != len(names):
        raise ValueError("Trial cohort names must be unique")
    if cfg["trial"]["cohorts"]:
        # Tier sizes as Model draws them (deterministic).
        sizes = np.floor(np.asarray(pop["tier_props"]) * pop["n"]).astype(np.int64)
        sizes[-1] = pop["n"] - sizes[:-1].sum()
        tiers = sorted({t for c in cfg["trial"]["cohorts"] for t in c["eligible_tiers"]})
        share = sum(2 * c["n_per_arm"] for c in cfg["trial"]["cohorts"]) / sizes[tiers].sum()
        if share > cfg["trial"]["max_share_of_eligible_tiers"]:
            raise ValueError(f"Trial cohorts would enrol {share:.1%} of tiers {tiers}, above "
                             f"trial.max_share_of_eligible_tiers")
    for c in cfg["trial"]["cohorts"]:
        if not (isinstance(c["min_prior_diagnoses"], int) and c["min_prior_diagnoses"] >= 0):
            raise ValueError("min_prior_diagnoses must be a non-negative integer")
        if not 0.0 <= c["alt_route_share"] < 1.0:
            raise ValueError("alt_route_share must be in [0, 1)")
    arms = list(cfg["trial"]["cohorts"])
    if cfg["programme"]["enabled"]:
        arms.append(cfg["programme"])
    ro = cfg["rollout"]
    if ro["enabled"]:
        arms.append(ro)
        for key in ("population_tiers", "partner_tiers"):
            if ro[key] is not None and not all(0 <= x < k for x in ro[key]):
                raise ValueError(f"rollout.{key} must list tiers in 0..{k - 1}")
        if cfg["programme"]["enabled"]:
            groups = tier_groups(cfg)
            pop_tiers = (np.flatnonzero(groups == groups.max()) if ro["population_tiers"] is None
                         else ro["population_tiers"])
            if set(pop_tiers) & set(cfg["programme"]["cohort_tiers"]):
                raise ValueError("rollout.population_tiers must not overlap programme.cohort_tiers")
        if not 0.0 <= ro["acceptance"] <= 1.0:
            raise ValueError("rollout.acceptance must be in [0, 1]")
        if ro["waning_mean"] is not None and not ro["waning_mean"] > 0:
            raise ValueError("rollout.waning_mean must be None or positive")
        for key in ("sti_window", "dose_interval_min", "protection_delay", "log_visits_from"):
            if not (isinstance(ro[key], int) and ro[key] >= 0):
                raise ValueError(f"rollout.{key} must be a non-negative integer")
    if not (isinstance(cfg["timeline"]["post_trial_days"], int) and cfg["timeline"]["post_trial_days"] >= 0):
        raise ValueError("timeline.post_trial_days must be a non-negative integer")
    for arm in arms:
        for key in ("V0", "alpha", "blunting_b", "symptom_s"):
            if not 0.0 <= arm[key] <= 1.0:
                raise ValueError(f"{key} must be in [0, 1]")
        if arm["blunting_trigger"] not in ("window", "concurrent"):
            raise ValueError("blunting_trigger must be 'window' or 'concurrent'")
        w = arm["blunting_window"]
        if w is not None and not (isinstance(w, int) and 0 < w < cfg["timeline"]["burn_in_days"]):
            raise ValueError("blunting_window must be None or a positive number of days within burn-in")


def validate_channels(cfg, n_groups):
    ex = cfg["exposure"]
    if ex["channels"] is None:
        if ex["group_shares"] is not None:
            raise ValueError("exposure.group_shares needs exposure.channels")
        return
    chans = ex["channels"]
    if not chans:
        raise ValueError("exposure.channels must list at least one channel")
    for ch in chans:
        if set(ch) != set(CHANNEL_KEYS):
            raise KeyError(f"An exposure channel needs exactly the keys {CHANNEL_KEYS}, got {sorted(ch)}")
        if not 0.0 <= ch["per_act_prob"] < 1.0 or not 0.0 <= ch["clumping"] <= 1.0:
            raise ValueError(f"Channel {ch['name']}: per_act_prob must be in [0, 1) and clumping in [0, 1]")
    if len({ch["name"] for ch in chans}) != len(chans):
        raise ValueError("Exposure channel names must be unique")
    shares = ex["group_shares"]
    if shares is None or len(shares) != n_groups or any(len(row) != len(chans) for row in shares):
        raise ValueError(f"exposure.group_shares needs one row per tier group ({n_groups}) and one "
                         f"entry per channel ({len(chans)})")
    for row in shares:
        if min(row) < 0.0 or not np.isclose(sum(row), 1.0):
            raise ValueError("Each row of exposure.group_shares must be non-negative and sum to 1")
    # With channels, clumping and the NG per-act probability come from the channels.
    if cfg["behaviour"]["group_clumping"] is not None or cfg["ng"]["group_per_act_prob"] is not None:
        raise ValueError("exposure.channels replaces behaviour.group_clumping and ng.group_per_act_prob")


def behaviour_rates(cfg):
    """Translate the clumping dial into per-tier partnership rates.

    Each tier's act rate A_k is split into a persistent share c * A_k and a casual share
    (1 - c) * A_k. Persistent: a person with on average n_k concurrent persistent partnerships,
    each with a_p acts per day, has n_k * a_p = c * A_k acts per day, so n_k = c * A_k / a_p; by
    Little's law the formation rate is n_k / D. Casual: r_k = (1 - c) * A_k / mu_c one-day
    partnerships per day, mu_c the tier group's behaviour.group_casual_acts_mean when that is set.
    An act counts once for each partner, and each person's partnerships come from their own stubs
    (`kernels.match_stubs`), so A_k is a per-person rate.

    c is the tier group's behaviour.group_clumping when that is set, and with exposure channels
    the group's effective clumping, sum over channels of share x channel clumping. The two
    iso-incidence scales are then applied: partner_rate_scale multiplies n_k and r_k,
    persistent_act_rate_scale multiplies a_p only.
    """
    beh = cfg["behaviour"]
    act_rate = np.asarray(beh["act_rate"], dtype=np.float64)
    c = effective_clumping(cfg)
    a_p = beh["persistent_act_rate"]
    mu_c = group_values(cfg, beh["casual_acts_mean"], beh["group_casual_acts_mean"])
    duration = beh["persistent_duration_mean"]
    persistent_degree = c * act_rate / a_p
    casual_rate = (1.0 - c) * act_rate / mu_c
    scale = beh["partner_rate_scale"] * np.ones_like(act_rate)
    if beh["group_partner_scale"] is not None:
        scale = scale * np.asarray(beh["group_partner_scale"], dtype=np.float64)[tier_groups(cfg)]
    persistent_degree = persistent_degree * scale
    casual_rate = casual_rate * scale
    a_p_eff = a_p * beh["persistent_act_rate_scale"]
    return {
        "persistent_degree": persistent_degree,
        "persistent_formation_rate": persistent_degree / duration,
        "persistent_act_rate": a_p_eff,
        "casual_rate": casual_rate,
        "casual_acts_mean": mu_c,
        # Light encounters per person-day (behaviour.group_light_ratio; zeros without them). Their
        # acts are not in target_act_rate.
        "light_rate": light_ratios(cfg) * casual_rate,
        # Targets the run reports against (statistics-{seed}.csv).
        "target_act_rate": persistent_degree * a_p_eff + casual_rate * mu_c,
        "target_persistent_share": np.where(
            persistent_degree * a_p_eff + casual_rate * mu_c > 0,
            persistent_degree * a_p_eff / np.maximum(persistent_degree * a_p_eff + casual_rate * mu_c, 1e-300),
            0.0,
        ),
    }


def activity_shapes(cfg):
    """Per-tier gamma shape of the person-level activity weight; inf where there is none."""
    shapes = cfg["behaviour"]["group_activity_shape"]
    k = len(cfg["population"]["tier_props"])
    if shapes is None:
        return np.full(k, np.inf)
    return np.array([np.inf if x is None else float(x) for x in shapes])[tier_groups(cfg)]


def light_ratios(cfg):
    """Per-tier light encounters per casual encounter; zeros without light encounters."""
    rho = cfg["behaviour"]["group_light_ratio"]
    k = len(cfg["population"]["tier_props"])
    if rho is None:
        return np.zeros(k)
    return np.array([0.0 if x is None else float(x) for x in rho])[tier_groups(cfg)]


def light_on(cfg):
    return bool(light_ratios(cfg).any())


def group_values(cfg, scalar, per_group):
    """A per-tier array: per_group[group of tier] if per_group is set, else scalar."""
    if per_group is None:
        return np.full(len(cfg["population"]["tier_props"]), float(scalar))
    return np.asarray(per_group, dtype=np.float64)[tier_groups(cfg)]


def effective_clumping(cfg):
    """Share of acts in persistent partnerships, by tier."""
    ex = cfg["exposure"]
    if ex["channels"] is None:
        return group_values(cfg, cfg["behaviour"]["clumping"], cfg["behaviour"]["group_clumping"])
    c = np.array([ch["clumping"] for ch in ex["channels"]], dtype=np.float64)
    return (np.asarray(ex["group_shares"], dtype=np.float64) @ c)[tier_groups(cfg)]


def ng_channels(cfg):
    """NG channel table by receiver tier, shape (tiers, channels, 4): lambda, p, and the conditional
    probabilities that split an act count across channels in a persistent and in a casual
    partnership (kernels._expose_ng).

    A channel's share of a group's persistent acts is s_c c_c / sum_j s_j c_j, and of its casual
    acts s_c (1 - c_c) / sum_j s_j (1 - c_j). The kernel draws the split channel by channel, each
    from the acts left, with probability w_c / sum_{j >= c} w_j: the last channel with positive
    weight gets probability exactly 1, so no act falls in a channel of weight 0. Without channels
    the table has one channel: p = ng_per_act_prob, and probability 1 for both partnership types.
    """
    ex = cfg["exposure"]
    k = len(cfg["population"]["tier_props"])
    if ex["channels"] is None:
        p = ng_per_act_prob(cfg)[:, None]
        cond = np.ones((k, 1, 2))
    else:
        p = np.array([ch["per_act_prob"] for ch in ex["channels"]], dtype=np.float64)
        c = np.array([ch["clumping"] for ch in ex["channels"]], dtype=np.float64)
        s = np.asarray(ex["group_shares"], dtype=np.float64)[tier_groups(cfg)]
        p = np.broadcast_to(p, s.shape)
        cond = np.zeros(s.shape + (2,))
        for j, w in enumerate((s * c, s * (1.0 - c))):
            tail = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]  # sum_{j >= c} w_j
            cond[:, :, j] = np.where(w > 0, w / np.where(tail > 0, tail, 1.0), 0.0)
    return np.concatenate([hazard(p)[:, :, None], p[:, :, None], cond], axis=2)


def ng_p_symptomatic(cfg):
    """NG symptomatic probability by tier of the infected person."""
    return group_values(cfg, cfg["ng"]["p_symptomatic"], cfg["ng"]["group_p_symptomatic"])


def ng_per_act_prob(cfg):
    """NG per-act probability by receiver tier."""
    return group_values(cfg, cfg["ng"]["per_act_prob"], cfg["ng"]["group_per_act_prob"])


def ct_per_act_prob(cfg):
    """CT per-act probability by receiver tier."""
    return group_values(cfg, cfg["ct"]["per_act_prob"], cfg["ct"]["group_per_act_prob"])


def tier_groups(cfg):
    """Tier group of each tier (an int array); all zeros when population.tier_group is None."""
    g = cfg["population"]["tier_group"]
    k = len(cfg["population"]["tier_props"])
    return np.zeros(k, dtype=np.int64) if g is None else np.asarray(g, dtype=np.int64)


def hazard(p):
    """Per-act hazard lambda for an unvaccinated per-act probability p."""
    return -np.log1p(-p)
