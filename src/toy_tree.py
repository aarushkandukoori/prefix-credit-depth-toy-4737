"""Prefix mean credit helpers for a toy illustration on synthetic data.

Inspired by Chen et al., PTGPO: Prefix Tree Group Policy Optimization
(arXiv:2610.14737). The setup here is the toy's own: one anchor state, a fixed
horizon of binary actions drawn independently, an additive synthetic return
with Gaussian noise, and a rule that a node is split only if it holds at
least two samples. Because actions are independent and the return is
additive, the true change in expected return revealed by each action is
known exactly. That lets the toy measure how well empirical credits track it.
Nothing here reproduces any experiment from the paper.

Standard library only, so the demo runs where numpy is not installed.
"""

import math


def sample_group(rng, n, horizon, p_good, weights, noise_sd):
    """Draw one group of `n` action sequences from the anchor state.

    Action 1 is the "good" action at every step and is chosen with
    probability `p_good`. The return of a sequence is
    sum_k weights[k] * good_k plus Gaussian noise with sd `noise_sd`.
    `rng` is a random.Random instance. Returns a list of action tuples and
    a list of returns.
    """
    actions, returns = [], []
    for _ in range(n):
        a = tuple(1 if rng.random() < p_good else 0 for _ in range(horizon))
        r = sum(w * g for w, g in zip(weights, a)) + noise_sd * rng.gauss(0.0, 1.0)
        actions.append(a)
        returns.append(r)
    return actions, returns


def true_increments(action_seq, p_good, weights):
    """Exact change in expected return when each action is revealed.

    With independent actions and an additive return, conditioning on one
    more action changes the expected return by weights[k] * (good_k - p_good),
    whatever the earlier actions were.
    """
    return [w * (g - p_good) for w, g in zip(weights, action_seq)]


def prefix_edge_credits(actions, returns, min_size=2):
    """Child minus parent mean return for every sample and depth in one group.

    Samples are grouped by their first k actions (the parent node at depth k)
    and by their first k + 1 actions (the child node). The credit given to
    action k of a sample is mean(child) minus mean(parent). If the parent
    node holds fewer than `min_size` samples, the edge is not expanded and
    the credit is set to zero (a choice of this toy). Returns credits and a
    matching list of booleans marking expanded edges, one row per sample.
    """
    horizon = len(actions[0])
    stats = []  # stats[d][prefix of length d] = (mean return, count)
    for d in range(horizon + 1):
        node = {}
        for a, r in zip(actions, returns):
            key = a[:d]
            s = node.get(key)
            if s is None:
                node[key] = [r, 1]
            else:
                s[0] += r
                s[1] += 1
        stats.append({k: (s[0] / s[1], s[1]) for k, s in node.items()})

    credits, expanded = [], []
    for a in actions:
        c_row, e_row = [], []
        for k in range(horizon):
            p_mean, p_cnt = stats[k][a[:k]]
            if p_cnt >= min_size:
                c_mean = stats[k + 1][a[:k + 1]][0]
                c_row.append(c_mean - p_mean)
                e_row.append(True)
            else:
                c_row.append(0.0)
                e_row.append(False)
        credits.append(c_row)
        expanded.append(e_row)
    return credits, expanded


def pearson(xs, ys):
    """Pearson correlation of two equal-length lists; nan if either is constant."""
    n = len(xs)
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0.0 or syy <= 0.0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def _phi(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def analytic_conflict_rate(lam, horizon, p_good, w_first, noise_sd):
    """Large-group formula for the sign conflict rate of the first action.

    The per-sample residual R - E[R] equals w_first * (good_0 - p) +
    lam * (B - m * p) + noise, where B is Binomial(m, p), the count of good
    later actions, and m = horizon - 1. A conflict means this residual has
    the opposite sign to the true first-action increment w_first * (good_0 - p).
    The group mean is replaced by E[R], so finite group effects are ignored.
    """
    m = horizon - 1
    rate = 0.0
    for b in range(m + 1):
        pb = math.comb(m, b) * p_good ** b * (1 - p_good) ** (m - b)
        later = lam * (b - m * p_good)
        good_mean = w_first * (1 - p_good) + later
        bad_mean = -w_first * p_good + later
        rate += pb * (p_good * _phi(-good_mean / noise_sd)
                      + (1 - p_good) * _phi(bad_mean / noise_sd))
    return rate
