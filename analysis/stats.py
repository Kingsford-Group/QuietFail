"""Statistics helpers for the QuietFail analysis: Wilson confidence
intervals for proportions, two-proportion z-tests, a chi-square test of
independence (with Cramer's V), and the Cochran--Armitage trend test. Pure
Python + scipy; used by report_stats.py and safe to re-run on any model set.
"""
import math
from scipy import stats as _sps


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a proportion. Returns (pct, lo, hi) in %."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (100 * p, 100 * (center - half), 100 * (center + half))


def two_prop_z(k1, n1, k2, n2):
    """Two-sided two-proportion z-test (pooled). Returns (diff_pct, z, p)."""
    if n1 == 0 or n2 == 0:
        return (0.0, 0.0, 1.0)
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return (100 * (p1 - p2), 0.0, 1.0)
    z = (p1 - p2) / se
    pval = 2 * (1 - _sps.norm.cdf(abs(z)))
    return (100 * (p1 - p2), z, pval)


def chi2_independence(table):
    """Chi-square test of independence on a counts matrix (rows x cols).
    Returns (chi2, p, dof, cramers_v)."""
    chi2, p, dof, _ = _sps.chi2_contingency(table)
    n = sum(sum(r) for r in table)
    k = min(len(table), len(table[0]))
    v = math.sqrt(chi2 / (n * (k - 1))) if n and k > 1 else 0.0
    return (chi2, p, dof, v)


def cochran_armitage(groups, scores=None):
    """Cochran--Armitage test for trend in a proportion across ordered groups.
    `groups` = list of (events, totals) in order; `scores` = group weights
    (default 0,1,2,...). Returns (z, p, slope_sign)."""
    m = len(groups)
    if scores is None:
        scores = list(range(m))
    N = sum(t for _, t in groups)
    R = sum(e for e, _ in groups)          # total events
    if N == 0 or R == 0 or R == N:
        return (0.0, 1.0, 0)
    pbar = R / N
    t_mean = sum(scores[i] * groups[i][1] for i in range(m)) / N
    T = sum(scores[i] * groups[i][0] for i in range(m))
    num = T - R * t_mean
    var = pbar * (1 - pbar) * sum(groups[i][1] * (scores[i] - t_mean) ** 2 for i in range(m))
    if var <= 0:
        return (0.0, 1.0, 0)
    z = num / math.sqrt(var)
    p = 2 * (1 - _sps.norm.cdf(abs(z)))
    return (z, p, (1 if num > 0 else -1 if num < 0 else 0))


def fmt_p(p):
    """Compact p-value string for prose/tables."""
    if p < 1e-4:
        return "$p<10^{-4}$"
    if p < 1e-3:
        return "$p<0.001$"
    if p < 0.01:
        return f"$p={p:.3f}$"
    if p < 0.05:
        return f"$p={p:.3f}$"
    return f"$p={p:.2f}$ (n.s.)"


def ci_str(k, n):
    """'42.5 [40.4, 44.6]' style for a proportion."""
    pct, lo, hi = wilson_ci(k, n)
    return f"{pct:.1f} [{lo:.1f}, {hi:.1f}]"


def pearson_r(x, y):
    """Pearson correlation with a two-sided p-value (t-test on n-2 df)."""
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return float("nan"), float("nan")
    r = sxy / (sx * sy)
    r = max(-0.999999, min(0.999999, r))
    t = r * math.sqrt((n - 2) / (1 - r * r))
    return r, float(_sps.t.sf(abs(t), n - 2) * 2)


def _rank(v):
    """Average ranks, ties shared."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_rho(x, y):
    """Spearman rank correlation with a two-sided p-value."""
    return pearson_r(_rank(x), _rank(y))
