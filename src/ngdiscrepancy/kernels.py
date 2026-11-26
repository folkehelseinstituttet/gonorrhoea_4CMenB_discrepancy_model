"""Numba kernels for the daily step.

Agent state is held in two 2-D arrays, `ist` (int64) and `fst` (float64), indexed by the column
constants below, so that the kernels take a short argument list. Each pathogen has its own block
of integer columns, at offset NG or CT.

Within a day: partnerships dissolve, new ones form, acts happen and transmission is drawn from the
start-of-day state, new infections are applied, then testing and natural clearance end infections.
An infection acquired on day t is infectious, and detectable, from day t + 1.
"""

import numpy as np
from numba import njit

NEVER = 1_000_000_000

# Integer columns per pathogen, relative to the pathogen offset (NG or CT).
INF = 0  # 1 if currently infected
T_INF = 1  # day of current infection
T_NAT = 2  # day of natural clearance (end of day)
T_TREAT = 3  # day of symptomatic presentation, NEVER if asymptomatic
LOG = 4  # row in the infection log, -1 if not logged
LAST = 5  # day of the most recent infection, -NEVER if none
NEW = 6  # 1 if infected today (applied at the end of the act step)
NEW_SRC = 7  # source partnership type of today's infection: 0 persistent, 1 casual, 2 light
NEW_ACTS = 8  # acts in the source burst up to and including today
P_STRIDE = 9
NG = 0
CT = P_STRIDE
# Other integer columns.
TIER = 2 * P_STRIDE
SENT = TIER + 1  # 1 for an immune sentinel
T_PROT = TIER + 2  # day vaccine protection (and any symptom/duration effect) starts
NEXT_VISIT = TIER + 3  # next trial visit
VISIT_END = TIER + 4  # last day a trial visit may fall on
NEXT_BG = TIER + 5  # next background test
N_ICOLS = TIER + 6

# Float columns.
V_PROT = 0  # individual vaccine protection v once protection has started
SYM_FACTOR = 1  # multiplier on p_symptomatic for NG once protection has started (1 - s)
DUR_FACTOR = 2  # multiplier on NG natural duration once protection has started (d)
BG_INTERVAL = 3  # mean days between background tests, 0 = never
EXP = 4  # offered NG exposures (acts with an infectious partner) in the analysis window
CHAL = 5  # offered NG challenges in the analysis window
EXP_S = 6  # the same, counted only while susceptible
CHAL_S = 7
P_SYMP_NG = 8  # NG symptomatic probability before any vaccine effect (ng.group_p_symptomatic)
LAM_CT = 9  # CT per-act hazard as a receiver (ct.group_per_act_prob)
N_FCOLS = 10

# Pathogen parameter rows (pathogen index 0 = NG, 1 = CT).
PP_LAM, PP_P, PP_NAT_MEAN, PP_NAT_SHAPE, PP_SYMP, PP_TREAT_MEAN, PP_TREAT_SHAPE = range(7)

# Persistent partnership columns.
PA, PB, PEND, PID, PT0 = 0, 1, 2, 3, 4
# Per-direction burst state; direction 0 is a -> b (source a), direction 1 is b -> a.
B_OPEN, B_START, B_ACTS, B_CHAL, B_SUSC, B_INF = range(6)
B_BASE = 5
B_STRIDE = 6
N_PCOLS = B_BASE + 2 * B_STRIDE

# Infection log columns (int64), plus a float column for v at infection.
# IL_TNAT and IL_TTREAT are the drawn natural-clearance and presentation days, for checks of the
# drawn durations.
IL_PATH, IL_ID, IL_T, IL_SRC, IL_ACTS, IL_TEND, IL_ROUTE, IL_TNAT, IL_TTREAT = range(9)
N_ILCOLS = 9
# Burst log columns (int64), plus float columns: receiver v at burst start, compensator, its
# variance, and the burst's hazard for an unvaccinated receiver.
BL_TYPE, BL_PID, BL_SRC, BL_RECV, BL_START, BL_END, BL_ACTS, BL_CHAL, BL_SUSC, BL_INF, BL_CENS = range(11)
N_BLCOLS = 11

# Infection end routes. A diagnosis is any route other than ROUTE_NATURAL.
ROUTE_ONGOING = -1
ROUTE_NATURAL = 0
ROUTE_SYMPTOMATIC = 1
ROUTE_BACKGROUND = 2
ROUTE_VISIT = 3
# Infection source types.
SRC_SEED = -1
SRC_PERSISTENT = 0
SRC_CASUAL = 1
SRC_LIGHT = 2  # light encounters


@njit(cache=True)
def block_probability(v, lam):
    """Probability that a vaccinee's challenge is blocked under hazard scaling.

    A challenge occurs with probability 1 - exp(-lam) whatever the receiver's status, and blocking
    it with this probability makes the per-act infection probability 1 - exp(-(1 - v) lam).
    """
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return 1.0 - np.expm1(-(1.0 - v) * lam) / np.expm1(-lam)


@njit(cache=True)
def challenge_then_infect(rng, n_acts, p, lam, v):
    """Challenges from n acts, and whether at least one gets past the vaccine.

    Returns (challenges, infected). The infection draw assumes a susceptible receiver.
    """
    c = rng.binomial(n_acts, p)
    if c == 0:
        return 0, False
    bp = block_probability(v, lam)
    if bp == 0.0:
        return c, True
    return c, rng.random() < 1.0 - bp ** c


@njit(cache=True)
def simulate_forced_bursts(rng, n_acts, p, v, reps):
    """Share of `reps` forced bursts of n acts that infect a receiver with v (a check of the
    per-act rule)."""
    lam = -np.log1p(-p)
    hits = 0
    for _ in range(reps):
        c, inf = challenge_then_infect(rng, n_acts, p, lam, v)
        if inf:
            hits += 1
    return hits / reps


@njit(cache=True)
def build_alias(order, tier_start, tier_size, w):
    """Walker alias tables, one per tier, for drawing a tier member with probability proportional
    to its weight w[person]. Indexed by position in `order` (tier_start[k] + j for the j-th member
    of tier k): accept j with probability prob[.], else take alias[.] (a position within the tier).
    Vose's method."""
    n = order.shape[0]
    prob = np.ones(n)
    alias = np.zeros(n, dtype=np.int64)
    for k in range(tier_start.shape[0]):
        m, s0 = tier_size[k], tier_start[k]
        if m == 0:
            continue
        total = 0.0
        for j in range(m):
            total += w[order[s0 + j]]
        scaled = np.empty(m)
        small = np.empty(m, dtype=np.int64)
        large = np.empty(m, dtype=np.int64)
        ns, nl = 0, 0
        for j in range(m):
            scaled[j] = w[order[s0 + j]] * m / total
            if scaled[j] < 1.0:
                small[ns] = j
                ns += 1
            else:
                large[nl] = j
                nl += 1
        while ns > 0 and nl > 0:
            ns -= 1
            sj = small[ns]
            nl -= 1
            lj = large[nl]
            prob[s0 + sj] = scaled[sj]
            alias[s0 + sj] = lj
            scaled[lj] = scaled[lj] + scaled[sj] - 1.0
            if scaled[lj] < 1.0:
                small[ns] = lj
                ns += 1
            else:
                large[nl] = lj
                nl += 1
        for i in range(nl):
            prob[s0 + large[i]] = 1.0
            alias[s0 + large[i]] = large[i]
        for i in range(ns):
            prob[s0 + small[i]] = 1.0
            alias[s0 + small[i]] = small[i]
    return prob, alias


def no_weights(n, k_tiers):
    """match_stubs' weight arguments for a model without person-level activity."""
    return np.ones(n), np.zeros(n, dtype=np.int64), np.zeros(k_tiers, dtype=np.bool_)


@njit(cache=True)
def match_stubs(rng, order, tier_start, tier_size, rate, assort, carry, group, n_groups, within,
                wprob, walias, weighted):
    """Pair partnership stubs for one day.

    Tier k draws Poisson(size_k * rate_k) stubs, each owned by a uniformly chosen tier member, so
    each person's stub count is Poisson(rate_k). A stub goes to its own tier's pool with
    probability `assort`, otherwise to its tier group's common pool, where partner choice is
    proportionate to activity. With several groups, a stub that leaves its tier pool goes instead
    to a population-wide pool with probability 1 - `within` (bridging between groups); that draw
    is made only when 0 < within < 1, so one group, or none bridging, uses no extra random
    numbers. Pools: tiers 0..K-1, groups K..K+G-1, population-wide K+G. Pools are shuffled and paired consecutively. A pool's leftover odd stub is carried
    to the next day in `carry` (one owner per pool, -1 for none): when a pool sees only a few
    stubs a day, dropping it instead would lose a large share of partnerships. Self-pairs are
    dropped.

    In a tier with `weighted[k]`, a stub's owner is drawn with probability proportional to the
    person's activity weight, from the alias tables `wprob`, `walias` (build_alias); a person's
    stub count is then Poisson(rate_k w / mean w). Unweighted tiers draw one integer per stub, so
    a model without weights does not use the alias tables' random draws.
    """
    k_tiers = tier_start.shape[0]
    n_pools = k_tiers + n_groups + 1
    bridge = n_groups > 1 and 0.0 < within < 1.0
    counts = np.zeros(k_tiers, dtype=np.int64)
    total = 0
    for k in range(k_tiers):
        if tier_size[k] > 0 and rate[k] > 0.0:
            counts[k] = rng.poisson(tier_size[k] * rate[k])
            total += counts[k]
    for q in range(n_pools):
        if carry[q] >= 0:
            total += 1
    owner = np.empty(total, dtype=np.int64)
    pool = np.empty(total, dtype=np.int64)
    j = 0
    for q in range(n_pools):
        if carry[q] >= 0:
            owner[j] = carry[q]
            pool[j] = q
            j += 1
            carry[q] = -1
    for k in range(k_tiers):
        for _ in range(counts[k]):
            jj = rng.integers(0, tier_size[k])
            if weighted[k] and rng.random() >= wprob[tier_start[k] + jj]:
                jj = walias[tier_start[k] + jj]
            owner[j] = order[tier_start[k] + jj]
            if rng.random() < assort:
                pool[j] = k
            elif bridge and rng.random() >= within:
                pool[j] = k_tiers + n_groups
            else:
                pool[j] = k_tiers + group[k]
            j += 1
    # Counting sort by pool, then shuffle each pool segment.
    pool_count = np.zeros(n_pools, dtype=np.int64)
    for j in range(total):
        pool_count[pool[j]] += 1
    pool_start = np.zeros(n_pools + 1, dtype=np.int64)
    for q in range(n_pools):
        pool_start[q + 1] = pool_start[q] + pool_count[q]
    fill = pool_start[:-1].copy()
    sorted_owner = np.empty(total, dtype=np.int64)
    for j in range(total):
        sorted_owner[fill[pool[j]]] = owner[j]
        fill[pool[j]] += 1
    pa = np.empty(total // 2 + n_pools, dtype=np.int64)
    pb = np.empty(total // 2 + n_pools, dtype=np.int64)
    n_pairs = 0
    for q in range(n_pools):
        s0 = pool_start[q]
        m = pool_start[q + 1] - s0
        for i in range(m - 1, 0, -1):
            jj = rng.integers(0, i + 1)
            tmp = sorted_owner[s0 + i]
            sorted_owner[s0 + i] = sorted_owner[s0 + jj]
            sorted_owner[s0 + jj] = tmp
        for i in range(0, m - 1, 2):
            a = sorted_owner[s0 + i]
            b = sorted_owner[s0 + i + 1]
            if a != b:
                pa[n_pairs] = a
                pb[n_pairs] = b
                n_pairs += 1
        if m % 2 == 1:
            carry[q] = sorted_owner[s0 + m - 1]
    return pa[:n_pairs], pb[:n_pairs]


@njit(cache=True)
def _susceptible(ist, r, off):
    return ist[r, off + INF] == 0 and ist[r, off + NEW] == 0 and ist[r, SENT] == 0


@njit(cache=True)
def _infectious(ist, s, off, t):
    return ist[s, off + INF] == 1 and ist[s, off + T_INF] < t


@njit(cache=True)
def _v_active(ist, fst, r, t):
    if t >= ist[r, T_PROT]:
        return fst[r, V_PROT]
    return 0.0


@njit(cache=True)
def _mark_new(ist, r, off, src_type, acts, new_list, n_new, path):
    ist[r, off + NEW] = 1
    ist[r, off + NEW_SRC] = src_type
    ist[r, off + NEW_ACTS] = acts
    new_list[path, n_new[path]] = r
    n_new[path] += 1


@njit(cache=True)
def _expose_ct(rng, ist, fst, s, r, n, src_type, t, new_list, n_new):
    if n > 0 and _infectious(ist, s, CT, t) and _susceptible(ist, r, CT):
        if rng.random() < -np.expm1(-n * fst[r, LAM_CT]):
            _mark_new(ist, r, CT, src_type, n, new_list, n_new, 1)


@njit(cache=True)
def _expose_ng(rng, ist, fst, s, r, n, t, ng_ch, ptype, win0, win1):
    """n acts from an NG-infectious source s to receiver r, in a partnership of type ptype
    (SRC_PERSISTENT or SRC_CASUAL).

    ng_ch[k, c] = (lambda, p, split probability in a persistent partnership, in a casual one) for
    exposure channel c and a receiver in tier k (config.ng_channels). With one channel this is the
    single per-act probability, and no draws are spent on splitting acts across channels.

    Returns (challenges, infected, q, h): q is today's infection probability from these acts if
    the receiver is at risk, 1 - exp(-(1 - v) h), and -1 if not at risk; h = sum over channels of
    acts x lambda is the acts' hazard for an unvaccinated receiver. Summed over a burst's at-risk
    days, q is the compensator of the burst's infection count; summed over
    all its days, h gives the burst's P_b = 1 - exp(-h).
    """
    c, inf, q, h = 0, False, -1.0, 0.0
    if n == 0:
        return c, inf, q, h
    k = ist[r, TIER]
    susc = _susceptible(ist, r, NG)
    v = _v_active(ist, fst, r, t) if susc else 0.0
    if ng_ch.shape[1] == 1:
        lam = ng_ch[k, 0, 0]
        p = ng_ch[k, 0, 1]
        h = n * lam
        if susc:
            q = -np.expm1(-n * (1.0 - v) * lam)
            c, inf = challenge_then_infect(rng, n, p, lam, v)
        else:
            c = rng.binomial(n, p)
    else:
        # Split the acts across channels, then draw each channel's challenges. The infection draw
        # is made once: no challenge gets past the vaccine with probability prod_c bp_c^(c_c).
        col = 2 if ptype == SRC_PERSISTENT else 3
        left = n
        blocked = 1.0
        for ch in range(ng_ch.shape[1]):
            if left == 0:
                break
            w = ng_ch[k, ch, col]
            if w <= 0.0:
                continue
            n_c = left if w >= 1.0 else rng.binomial(left, w)
            left -= n_c
            if n_c == 0:
                continue
            lam = ng_ch[k, ch, 0]
            h += n_c * lam
            c_c = rng.binomial(n_c, ng_ch[k, ch, 1])
            c += c_c
            if susc and c_c > 0:
                blocked *= block_probability(v, lam) ** c_c
        if susc:
            q = -np.expm1(-(1.0 - v) * h)
            if c > 0:
                inf = True if blocked == 0.0 else rng.random() < 1.0 - blocked
    if win0 <= t < win1:
        fst[r, EXP] += n
        fst[r, CHAL] += c
        if susc:
            fst[r, EXP_S] += n
            fst[r, CHAL_S] += c
    return c, inf, q, h


@njit(cache=True)
def _log_burst(blog, blog_v, blog_n, btype, pid, s, r, start, end, acts, chal, susc, inf, v, comp, cvar,
               haz, ist, cens_admin):
    row = blog_n[0]
    blog[row, BL_TYPE] = btype
    blog[row, BL_PID] = pid
    blog[row, BL_SRC] = s
    blog[row, BL_RECV] = r
    blog[row, BL_START] = start
    blog[row, BL_END] = end
    blog[row, BL_ACTS] = acts
    blog[row, BL_CHAL] = chal
    blog[row, BL_SUSC] = susc
    blog[row, BL_INF] = inf
    # Censored: 1 = receiver infected through another partnership during the burst,
    # 2 = burst still open when the simulation ended.
    cens = 0
    if cens_admin:
        cens = 2
    elif susc == 1 and inf == 0 and ist[r, NG + LAST] >= start:
        cens = 1
    blog[row, BL_CENS] = cens
    blog_v[row, 0] = v
    blog_v[row, 1] = comp
    blog_v[row, 2] = cvar
    blog_v[row, 3] = haz
    blog_n[0] += 1


@njit(cache=True)
def _close_burst(P, i, d, end, blog, blog_v, blog_n, blog_start, ist, pfl, cens_admin):
    o = B_BASE + d * B_STRIDE
    if P[i, o + B_START] >= blog_start:
        s = P[i, PA] if d == 0 else P[i, PB]
        r = P[i, PB] if d == 0 else P[i, PA]
        _log_burst(blog, blog_v, blog_n, SRC_PERSISTENT, P[i, PID], s, r, P[i, o + B_START], end,
                   P[i, o + B_ACTS], P[i, o + B_CHAL], P[i, o + B_SUSC], P[i, o + B_INF],
                   pfl[i, d], pfl[i, 2 + d], pfl[i, 4 + d], pfl[i, 6 + d], ist, cens_admin)
    P[i, o + B_OPEN] = 0


@njit(cache=True)
def dissolve(t, P, pfl, n_p, ist, blog, blog_v, blog_n, blog_start):
    """Remove persistent partnerships whose end day is t, closing open bursts at t - 1."""
    j = 0
    for i in range(n_p):
        if P[i, PEND] <= t:
            for d in range(2):
                if P[i, B_BASE + d * B_STRIDE + B_OPEN] == 1:
                    _close_burst(P, i, d, t - 1, blog, blog_v, blog_n, blog_start, ist, pfl, False)
        else:
            if j != i:
                P[j, :] = P[i, :]
                pfl[j, :] = pfl[i, :]
            j += 1
    return j


@njit(cache=True)
def close_all_bursts(end, P, pfl, n_p, ist, blog, blog_v, blog_n, blog_start):
    """At the end of the run, log every open burst as administratively censored."""
    for i in range(n_p):
        for d in range(2):
            if P[i, B_BASE + d * B_STRIDE + B_OPEN] == 1:
                _close_burst(P, i, d, end, blog, blog_v, blog_n, blog_start, ist, pfl, True)


@njit(cache=True)
def add_persistent(t, rng, P, pfl, n_p, next_pid, pa, pb, dur_mean, dur_dist, dur_shape, dur_tally):
    """Append new persistent partnerships. dur_dist 0 = geometric, 1 = gamma (rounded, >= 1).

    dur_tally accumulates [sum, count] of drawn durations, to check them against their means.
    Tallying at formation avoids the truncation bias of tallying at dissolution.
    """
    for k in range(pa.shape[0]):
        if dur_dist == 0:
            dur = rng.geometric(1.0 / dur_mean)
        else:
            dur = max(1, int(round(rng.gamma(dur_shape, dur_mean / dur_shape))))
        P[n_p, :] = 0
        P[n_p, PA] = pa[k]
        P[n_p, PB] = pb[k]
        P[n_p, PEND] = t + dur
        P[n_p, PID] = next_pid
        P[n_p, PT0] = t
        pfl[n_p, :] = 0.0
        dur_tally[0] += dur
        dur_tally[1] += 1
        next_pid += 1
        n_p += 1
    return n_p, next_pid


@njit(cache=True)
def acts_persistent(t, rng, P, pfl, n_p, a_p, ist, fst, pp, ng_ch, win0, win1, act_win0,
                    acts_tier, new_list, n_new, blog, blog_v, blog_n, blog_start):
    for i in range(n_p):
        n = rng.poisson(a_p)
        a = P[i, PA]
        b = P[i, PB]
        if t >= act_win0:
            acts_tier[ist[a, TIER], 0] += n
            acts_tier[ist[b, TIER], 0] += n
        for d in range(2):
            s = a if d == 0 else b
            r = b if d == 0 else a
            o = B_BASE + d * B_STRIDE
            src_inf = _infectious(ist, s, NG, t)
            if P[i, o + B_OPEN] == 1 and not src_inf:
                _close_burst(P, i, d, t - 1, blog, blog_v, blog_n, blog_start, ist, pfl, False)
            if src_inf:
                if P[i, o + B_OPEN] == 0:
                    P[i, o + B_OPEN] = 1
                    P[i, o + B_START] = t
                    P[i, o + B_ACTS] = 0
                    P[i, o + B_CHAL] = 0
                    P[i, o + B_SUSC] = 1 if _susceptible(ist, r, NG) else 0
                    P[i, o + B_INF] = 0
                    pfl[i, d] = _v_active(ist, fst, r, t)
                    pfl[i, 2 + d] = 0.0
                    pfl[i, 4 + d] = 0.0
                    pfl[i, 6 + d] = 0.0
                c, inf, q, h = _expose_ng(rng, ist, fst, s, r, n, t, ng_ch, SRC_PERSISTENT, win0, win1)
                P[i, o + B_ACTS] += n
                P[i, o + B_CHAL] += c
                pfl[i, 6 + d] += h
                # Compensator of the burst's first infection: accumulate while at risk and not yet
                # infected by this burst.
                if q >= 0.0 and P[i, o + B_INF] == 0:
                    pfl[i, 2 + d] += q
                    pfl[i, 4 + d] += q * (1.0 - q)
                if inf:
                    P[i, o + B_INF] = 1
                    _mark_new(ist, r, NG, SRC_PERSISTENT, P[i, o + B_ACTS], new_list, n_new, 0)
            _expose_ct(rng, ist, fst, s, r, n, SRC_PERSISTENT, t, new_list, n_new)


@njit(cache=True)
def acts_casual(t, rng, ca, cb, mu_c, ist, fst, pp, ng_ch, win0, win1, act_win0,
                acts_tier, new_list, n_new, blog, blog_v, blog_n, blog_start, cas_n):
    """Acts in today's casual partnerships; cas_n[i] receives partnership i's act count (for the
    optional partnership record; it draws nothing)."""
    for i in range(ca.shape[0]):
        a = ca[i]
        b = cb[i]
        mu = max(mu_c[ist[a, TIER]], mu_c[ist[b, TIER]])  # acts per encounter, by tier
        n = 1 + rng.poisson(mu - 1.0) if mu > 1.0 else 1
        cas_n[i] = n
        if t >= act_win0:
            acts_tier[ist[a, TIER], 1] += n
            acts_tier[ist[b, TIER], 1] += n
        for d in range(2):
            s = a if d == 0 else b
            r = b if d == 0 else a
            if _infectious(ist, s, NG, t):
                susc = 1 if _susceptible(ist, r, NG) else 0
                v = _v_active(ist, fst, r, t)
                c, inf, q, h = _expose_ng(rng, ist, fst, s, r, n, t, ng_ch, SRC_CASUAL, win0, win1)
                if inf:
                    _mark_new(ist, r, NG, SRC_CASUAL, n, new_list, n_new, 0)
                if t >= blog_start:
                    qq = max(q, 0.0)
                    _log_burst(blog, blog_v, blog_n, SRC_CASUAL, -1, s, r, t, t, n, c, susc,
                               1 if inf else 0, v, qq, qq * (1.0 - qq), h, ist, False)
            _expose_ct(rng, ist, fst, s, r, n, SRC_CASUAL, t, new_list, n_new)


@njit(cache=True)
def acts_light(t, rng, la, lb, mu_l, ng_light, ist, fst, win0, win1, light_tier, act_win0,
               new_list, n_new, blog, blog_v, blog_n, blog_start, cas_n):
    """Acts in today's light encounters: 1 + Poisson(mu_l - 1)
    acts, NG only, with the one-channel table ng_light (kernels._expose_ng's layout, the same
    (lambda, p) in every receiver tier). No CT. Exposure episodes are logged with type SRC_LIGHT.
    light_tier[k] counts the light acts of tier k from act_win0 (the acts are not in acts_tier, so
    the clumping check is unchanged); cas_n[i] receives encounter i's act count."""
    for i in range(la.shape[0]):
        a = la[i]
        b = lb[i]
        n = 1 + rng.poisson(mu_l - 1.0) if mu_l > 1.0 else 1
        cas_n[i] = n
        if t >= act_win0:
            light_tier[ist[a, TIER]] += n
            light_tier[ist[b, TIER]] += n
        for d in range(2):
            s = a if d == 0 else b
            r = b if d == 0 else a
            if _infectious(ist, s, NG, t):
                susc = 1 if _susceptible(ist, r, NG) else 0
                v = _v_active(ist, fst, r, t)
                c, inf, q, h = _expose_ng(rng, ist, fst, s, r, n, t, ng_light, SRC_CASUAL, win0, win1)
                if inf:
                    _mark_new(ist, r, NG, SRC_LIGHT, n, new_list, n_new, 0)
                if t >= blog_start:
                    qq = max(q, 0.0)
                    _log_burst(blog, blog_v, blog_n, SRC_LIGHT, -1, s, r, t, t, n, c, susc,
                               1 if inf else 0, v, qq, qq * (1.0 - qq), h, ist, False)


@njit(cache=True)
def _draw_duration(rng, mean, shape):
    return max(1, int(round(rng.gamma(shape, mean / shape))))


@njit(cache=True)
def infect(t, rng, i, path, src_type, acts, ist, fst, pp, ilog, ilog_v, ilog_n, log_start):
    """Start an infection of agent i with pathogen `path` (0 NG, 1 CT) on day t."""
    off = NG if path == 0 else CT
    protected = path == 0 and t >= ist[i, T_PROT]
    nat_mean = pp[path, PP_NAT_MEAN]
    p_symp = fst[i, P_SYMP_NG] if path == 0 else pp[path, PP_SYMP]
    if protected:
        nat_mean = nat_mean * fst[i, DUR_FACTOR]
        p_symp = p_symp * fst[i, SYM_FACTOR]
    ist[i, off + INF] = 1
    ist[i, off + T_INF] = t
    ist[i, off + LAST] = t
    ist[i, off + T_NAT] = t + _draw_duration(rng, nat_mean, pp[path, PP_NAT_SHAPE])
    if rng.random() < p_symp:
        ist[i, off + T_TREAT] = t + _draw_duration(rng, pp[path, PP_TREAT_MEAN], pp[path, PP_TREAT_SHAPE])
    else:
        ist[i, off + T_TREAT] = NEVER
    if t >= log_start:
        row = ilog_n[0]
        ilog[row, IL_PATH] = path
        ilog[row, IL_ID] = i
        ilog[row, IL_T] = t
        ilog[row, IL_SRC] = src_type
        ilog[row, IL_ACTS] = acts
        ilog[row, IL_TEND] = NEVER
        ilog[row, IL_ROUTE] = ROUTE_ONGOING
        ilog[row, IL_TNAT] = ist[i, off + T_NAT]
        ilog[row, IL_TTREAT] = ist[i, off + T_TREAT]
        ilog_v[row] = fst[i, V_PROT] if protected else 0.0
        ist[i, off + LOG] = row
        ilog_n[0] += 1
    else:
        ist[i, off + LOG] = -1


@njit(cache=True)
def apply_new(t, rng, ist, fst, pp, new_list, n_new, ilog, ilog_v, ilog_n, log_start):
    for path in range(2):
        off = NG if path == 0 else CT
        for j in range(n_new[path]):
            i = new_list[path, j]
            infect(t, rng, i, path, ist[i, off + NEW_SRC], ist[i, off + NEW_ACTS],
                   ist, fst, pp, ilog, ilog_v, ilog_n, log_start)
            ist[i, off + NEW] = 0
        n_new[path] = 0


@njit(cache=True)
def _clear(t, i, off, route, ist, ilog):
    ist[i, off + INF] = 0
    row = ist[i, off + LOG]
    if row >= 0:
        ilog[row, IL_TEND] = t
        ilog[row, IL_ROUTE] = route
    ist[i, off + LOG] = -1


@njit(cache=True)
def _next_gap(rng, interval):
    return rng.geometric(1.0 / interval) if interval > 1.0 else 1


@njit(cache=True)
def test_and_clear(t, rng, ist, fst, ilog, visit_interval, visits_replace_bg, prev, vbuf, vbuf_n):
    """Testing (symptomatic presentation, trial visit, background), then natural clearance.

    A test detects every infection with either pathogen acquired before today, which ends at
    once. Route precedence on a day with several reasons to test: symptomatic, then visit, then
    background. If visits_replace_bg, an enrolee with trial visits still scheduled has no
    background tests: the visits are their routine screening, as for GoGoVax participants already
    in quarterly PrEP or HIV care. The background schedule is still advanced, so the random stream
    does not depend on who is enrolled. Also tallies end-of-day prevalence by tier into
    prev[tier, pathogen].

    Today's tests go to vbuf (id, route, NG detected, CT detected; vbuf_n[0] rows), for the
    rollout and the visit log. Recording draws nothing.
    """
    n = ist.shape[0]
    vbuf_n[0] = 0
    for i in range(n):
        route = -1
        if (ist[i, NG + INF] == 1 and ist[i, NG + T_TREAT] == t) or (ist[i, CT + INF] == 1 and ist[i, CT + T_TREAT] == t):
            route = ROUTE_SYMPTOMATIC
        if ist[i, NEXT_VISIT] == t:
            if route < 0:
                route = ROUTE_VISIT
            nxt = t + visit_interval
            ist[i, NEXT_VISIT] = nxt if nxt <= ist[i, VISIT_END] else NEVER
        if ist[i, NEXT_BG] == t:
            if route < 0 and not (visits_replace_bg and ist[i, NEXT_VISIT] < NEVER):
                route = ROUTE_BACKGROUND
            ist[i, NEXT_BG] = t + _next_gap(rng, fst[i, BG_INTERVAL])
        if route >= 0:
            row = vbuf_n[0]
            vbuf[row, 0] = i
            vbuf[row, 1] = route
            vbuf[row, 2] = 0
            vbuf[row, 3] = 0
            for off in (NG, CT):
                if ist[i, off + INF] == 1 and ist[i, off + T_INF] < t:
                    vbuf[row, 2 if off == NG else 3] = 1
                    _clear(t, i, off, route, ist, ilog)
            vbuf_n[0] += 1
        for off in (NG, CT):
            if ist[i, off + INF] == 1 and ist[i, off + T_NAT] <= t:
                _clear(t, i, off, ROUTE_NATURAL, ist, ilog)
        k = ist[i, TIER]
        prev[k, 0] += ist[i, NG + INF]
        prev[k, 1] += ist[i, CT + INF]
