"""Development-only screening and selection for industrial defect detection."""
from itertools import combinations
from math import isfinite
from statistics import fmean

CONDITIONS = ("blur", "noise", "defocus", "jpeg", "contrast", "motion",
              "shot", "impulse", "gamma", "illumination")


def _check(row, keys):
    if set(row) != set(keys):
        raise ValueError(f"Missing or unexpected keys: {set(row) ^ set(keys)}")
    if not all(isfinite(x) for x in row.values()):
        raise ValueError("Non-finite score")


def pool(reference, size=5):
    """A shared clean-image baseline cancels from the drop ordering."""
    _check(reference, CONDITIONS)
    if not 3 <= size <= len(CONDITIONS):
        raise ValueError("Invalid pool size")
    hardest = sorted(CONDITIONS, key=lambda c: (reference[c], c))[:size]
    return tuple(c for c in CONDITIONS if c in hardest)


def plan(reference, size=5):
    ops = pool(reference, size)
    return {name: ["_".join(t) for t in combinations(ops, n)]
            for name, n in (("pairs", 2), ("triplets", 3))}


def _ordered(scores):
    return sorted(scores, key=lambda k: (-scores[k], k))


def additive(gains, ops):
    """Project a complete pair matrix onto the additive operation model."""
    n = len(ops)
    if n < 3 or len(set(ops)) != n:
        raise ValueError("Expected at least three distinct operations")
    pairs = {"_".join(p): p for p in combinations(ops, 2)}
    if set(gains) != set(pairs):
        raise ValueError("Expected all unordered pairs in library order")
    for row in gains.values():
        _check(row, CONDITIONS)
    effects = {}
    for c in CONDITIONS:
        total = sum(row[c] for row in gains.values()) / (n - 1)
        for op in ops:
            marginal = sum(gains[k][c] for k, pair in pairs.items() if op in pair)
            effects[op, c] = (marginal - total) / (n - 2)
    return {k: {c: effects[a, c] + effects[b, c] for c in CONDITIONS}
            for k, (a, b) in pairs.items()}


def screen(reference, rows, method="pair_worst", size=5):
    """Return ordered triplet scores. Pair and single rows are reference deltas."""
    ops = pool(reference, size)
    jobs = plan(reference, size)
    expected = {"pair_worst": jobs["pairs"], "pair_mean": jobs["pairs"],
                "additive_worst": jobs["pairs"], "single_worst": ops,
                "direct_mean": jobs["triplets"], "direct_min": jobs["triplets"],
                "direct_gain": jobs["triplets"], "clean": []}
    if method not in expected or set(rows) != set(expected[method]):
        raise ValueError("Invalid method or incomplete/unexpected probe IDs")
    for row in rows.values():
        _check(row, CONDITIONS)
    if method == "additive_worst":
        rows = additive(rows, ops)
    scores = {}
    for key in jobs["triplets"]:
        triple = key.split("_")
        if method == "clean":
            scores[key] = -sum(reference[t] for t in triple)
            continue
        if method.startswith("direct_"):
            v = [rows[key][c] - (reference[c] if method == "direct_gain" else 0)
                 for c in CONDITIONS]
        else:
            ids = triple if method == "single_worst" else [
                "_".join(p) for p in combinations(triple, 2)]
            v = [sum(rows[i][c] for i in ids) for c in CONDITIONS]
        scores[key] = fmean(v) if method.endswith("_mean") else min(v)
    return {k: scores[k] for k in _ordered(scores)}


def select(development, rule="mean"):
    """Select one fully trained detector using ten development conditions."""
    if len(development) != 3 or rule not in ("mean", "rank"):
        raise ValueError("Expected three candidates and rule mean or rank")
    for row in development.values():
        _check(row, CONDITIONS)
    means = {k: fmean(row.values()) for k, row in development.items()}
    if rule == "mean":
        return _ordered(means)[0]

    def points(k):
        return sum((x > row[c]) + 0.5 * (x == row[c])
                   for c, x in development[k].items() for row in development.values())

    return min(means, key=lambda k: (-points(k), -means[k], k))


def evaluate(shortlist, selected, holdout):
    """Retrospective evaluation only. Holdout values are per-policy averages."""
    ids = set(shortlist)
    if len(ids) != 3 or selected not in ids or not ids <= holdout.keys():
        raise ValueError("Invalid shortlist, decision or holdout coverage")
    _check(holdout, holdout)
    best = max(holdout[k] for k in ids)
    return dict(selected=holdout[selected], ceiling=best,
                selection_loss=best - holdout[selected],
                regret_in_supplied_pool=max(holdout.values()) - best)


def inspection_delta(fp, fn, base_fp, base_fn, images, miss_cost):
    """Change in weighted box errors per 100 image presentations."""
    if images <= 0 or min(fp, fn, base_fp, base_fn, miss_cost) < 0:
        raise ValueError("Invalid counts or cost")
    return 100 * ((fp - base_fp) + miss_cost * (fn - base_fn)) / images
