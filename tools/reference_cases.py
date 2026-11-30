"""Deterministic, small datasets for the constant-node GUIDE acceptance milestone."""
import csv
import io
import math
import random


def case(name, classification, features, rows, targets, *, weights=None,
         priors=None, costs=None, depth=2, loss=None, offsets=None, node_model=None):
    schema = [{"name": f[0], "feature_type": {"kind": f[1]},
               "role": f[2] if len(f) > 2 else "split"} for f in features]
    options = {
        "task": {"kind": "classification"} if classification else
                {"kind": "regression", "loss": loss or {"kind": "squared_error"}},
        "node_model": node_model or {"kind": "constant"}, "max_depth": depth,
        "min_samples_leaf": 2, "min_gain": 0.0, "interactions": True,
        "linear_splits": False, "significance_level": 0.1,
        "max_split_candidates": 0, "pruning": {"kind": "none"},
        "seed": 0, "class_priors": priors, "class_costs": costs, "mtry": None,
    }
    return {"name": name, "classification": classification,
            "dataset": {"schema": schema, "rows": rows, "targets": targets,
                        "weights": weights or [], "offsets": offsets or []},
            "options": options}


def cases():
    result = {}
    def add(*args, **kwargs):
        value = case(*args, **kwargs)
        result[value["name"]] = value
    numeric = [("x", "numeric")]
    categorical = [("group", "categorical")]
    for left in (5, 10, 15):
        add(f"ls-stump-{left}", False, numeric, [[i] for i in range(20)],
            [2 if i < left else 8 for i in range(20)], depth=1)
    rows = [[i if i % 7 else None] for i in range(80)]
    add("ls-numeric-missing", False, numeric, rows,
        [2 if r[0] is not None and r[0] < 40 else 8 for r in rows], depth=1)
    rows = [[None if i % 4 == 3 else "abc"[i % 4]] for i in range(80)]
    add("ls-categorical-missing", False, categorical, rows,
        [2 if r[0] in ("a", "b") else 8 for r in rows], depth=1)
    add("ls-mixed-predictors", False,
        [("noise", "numeric"), ("group", "categorical"), ("signal", "numeric")],
        [[(i * 37) % 83, "abcd"[i % 4], i] for i in range(80)],
        [2 if i < 40 else 8 for i in range(80)], depth=1)
    xor = [[(i // 20) % 2, (i // 40) % 2] for i in range(80)]
    for classification in (False, True):
        add("class-interaction" if classification else "ls-interaction", classification,
            [("a", "numeric"), ("b", "numeric")], xor,
            [("yes" if a != b else "no") if classification else
             (8 if a != b else 2) for a, b in xor])
    add("ls-weights", False, numeric, [[i] for i in range(40)],
        [i % 3 + (4 if i >= 19 else 0) for i in range(40)],
        weights=[1 + i % 5 for i in range(40)], depth=1)
    add("ls-tied-predictors", False, [("first", "numeric"), ("second", "numeric")],
        [[i, i] for i in range(40)], [2 if i < 20 else 8 for i in range(40)], depth=1)
    add("ls-constant-response", False, numeric, [[i] for i in range(40)], [3] * 40)
    add("class-balanced", True, numeric, [[i] for i in range(80)],
        ["a" if i < 40 else "b" for i in range(80)], depth=1)
    add("class-imbalanced", True, numeric, [[i] for i in range(80)],
        ["a" if i < 60 else "b" for i in range(80)], depth=1)
    add("class-multiclass", True, numeric, [[i] for i in range(90)],
        ["abc"[i // 30] for i in range(90)])
    add("class-categorical", True, categorical, [["abcd"[i % 4]] for i in range(80)],
        ["a" if i % 4 < 2 else "b" for i in range(80)], depth=1)
    add("class-numeric-missing", True, numeric, [[i if i % 7 else None] for i in range(80)],
        ["a" if i % 7 and i < 40 else "b" for i in range(80)], depth=1)
    add("class-categorical-missing", True, categorical, rows,
        ["a" if r[0] in ("a", "b") else "b" for r in rows], depth=1)
    # Both classes occur in both regions: exercise prior adjustment and costs,
    # rather than merely rechecking an unchanged pure split.
    target = ["a" if i % 10 < (8 if i < 40 else 3) else "b" for i in range(80)]
    add("class-priors", True, numeric, [[i] for i in range(80)], target,
        priors=[0.2, 0.8], depth=1)
    add("class-costs", True, numeric, [[i] for i in range(80)], target,
        costs=[[0.0, 1.0], [4.0, 0.0]], depth=1)
    add("class-constant-response", True, numeric, [[i] for i in range(40)], ["a"] * 40)
    # Zero-gain splits: every cut leaves both child means at 5, yet the
    # residual signs still associate with x, so GUIDE splits anyway.
    pattern = [(0, [0, 10]), (1, [5, 5]), (2, [5, 5]), (3, [0, 10])]
    zero_x = [x for x, pair in pattern for _ in range(3) for _ in pair]
    zero_y = [t for _, pair in pattern for _ in range(3) for t in pair]
    add("ls-zero-gain-numeric", False, numeric, [[x] for x in zero_x], zero_y, depth=1)
    add("ls-zero-gain-categorical", False, categorical, [["abcd"[x]] for x in zero_x], zero_y, depth=1)
    # Same-class sibling leaves merge bottom-up, regardless of association
    # strength; a split survives only if some leaf below changes the class.
    shares = [39, 21, 21, 39]
    add("class-same-class-stump", True, numeric, [[x] for x in range(4) for _ in range(40)],
        ["a" if k < shares[x] else "b" for x in range(4) for k in range(40)], depth=1)
    pair = [("A", "numeric"), ("B", "numeric")]
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    def merge_case(name, last, shares=None, **kwargs):
        share = dict(zip(cells, shares or [40, 40, 38, last]))
        add(name, True, pair, [[a, b] for a, b in cells for _ in range(40)],
            ["a" if k < share[a, b] else "b" for a, b in cells for k in range(40)],
            depth=2, **kwargs)
    merge_case("class-same-class-kept", 12)
    merge_case("class-same-class-cascade", 24)
    merge_case("class-same-class-costs", 24, costs=[[0.0, 1.0], [3.0, 0.0]])
    # With priors or unequal costs, count-weighted Gini can rise at a split
    # whose children predict different classes; GUIDE still makes the split.
    merge_case("class-impurity-increase-priors", 24, priors=[0.3, 0.7])
    merge_case("class-impurity-increase-priors-2", None, shares=[38, 38, 40, 12],
               priors=[0.3, 0.7])
    merge_case("class-impurity-increase-costs", None, shares=[0, 12, 36, 0],
               costs=[[0.0, 1.0], [3.0, 0.0]])
    # Categorical orientation: the side with fewer levels goes left, whatever
    # its row count or response. Each spec lists (level, rows, low response).
    for k, spec in enumerate([[("p", 10, 1), ("q", 10, 1), ("r", 40, 0)],
                              [("p", 40, 1), ("q", 10, 0), ("r", 10, 0)],
                              [("p", 20, 0), ("q", 20, 0), ("r", 20, 1)],
                              [("p", 20, 0), ("q", 20, 1), ("r", 20, 1)]], 1):
        rows = [[level] for level, n, _ in spec for _ in range(n)]
        low = [flag for _, n, flag in spec for _ in range(n)]
        add(f"ls-categorical-orientation-{k}", False, categorical, rows,
            [0 if f else 10 for f in low], depth=1)
        add(f"class-categorical-orientation-{k}", True, categorical, rows,
            ["a" if f else "b" for f in low], depth=1)
    # Multiclass splits on categorical variables with more than 11 levels
    # search cuts on the first two discriminant coordinates. Designs use an
    # odd total number of categories (counting NA), so the fewer-levels-left
    # orientation never ties. random.random() is platform independent.
    def many_levels(n, classes, seed, missing=0.0):
        rnd, rows, ys = random.Random(seed), [], []
        for level in range(n):
            p = [rnd.random() ** 2 for _ in range(classes)]
            for _ in range(12):
                rows.append([f"L{level:02d}"])
                ys.append("abcdefghijkl"[rnd.choices(range(classes), p)[0]])
        holes = random.Random(seed + 999)
        return [[None] if holes.random() < missing else r for r in rows], ys
    for name, (n, classes, seed, missing, depth) in {
            "class-multiclass-many-13": (13, 3, 511, 0.0, 1),
            "class-multiclass-many-21": (21, 3, 502, 0.0, 1),
            "class-multiclass-many-second-coordinate": (19, 3, 50, 0.0, 1),
            "class-multiclass-many-12-classes": (15, 12, 503, 0.0, 1),
            "class-multiclass-many-missing": (14, 3, 505, 0.15, 1),
            "class-multiclass-many-depth2": (25, 4, 504, 0.0, 2)}.items():
        rows, ys = many_levels(n, classes, seed, missing)
        add(name, True, categorical, rows, ys, depth=depth)
    return result


def pruning_cases():
    """LOOCV removes dependence on the native and Rust random-number streams."""
    import copy
    result = {}
    def add(value, name, pruning):
        value = copy.deepcopy(value)
        value.update(name=name, family="pruning")
        value["options"]["pruning"] = pruning
        result[name] = value
    original = cases()
    for se, suffix in [(0.25, "default"), (4.6, "se-boundary"), (5.0, "wide-se")]:
        add(original["ls-stump-10"], f"ls-loocv-{suffix}",
            {"kind": "cross_validation", "folds": 20, "standard_errors": se})
    weighted = copy.deepcopy(original["ls-stump-10"])
    weighted["dataset"]["weights"] = [1 + i % 5 for i in range(20)]
    add(weighted, "ls-loocv-weights", {"kind": "cross_validation", "folds": 20, "standard_errors": 0.25})
    for tied, means in [(True, [0, 2, 8, 10]), (False, [0, 1, 7, 10])]:
        value = case("unused", False, [("x", "numeric")], [[i] for i in range(24)],
                     [means[i // 6] for i in range(24)], depth=2)
        add(value, "ls-loocv-" + ("tied-path" if tied else "path"),
            {"kind": "cross_validation", "folds": 24, "standard_errors": 0.25})
        if tied:
            add(value, "ls-fixed-ties", {"kind": "fixed_leaves", "max_leaves": 3})
    for left, suffix in [(10, "balanced"), (15, "imbalanced")]:
        value = case("unused", True, [("x", "numeric")], [[i] for i in range(20)],
                     ["a" if i < left else "b" for i in range(20)], depth=1)
        add(value, "class-loocv-" + suffix,
            {"kind": "cross_validation", "folds": 20, "standard_errors": 0.25})
    for setting in ["priors", "costs"]:
        value = case("unused", True, [("x", "numeric")], [[i] for i in range(20)],
                     ["a" if i < 10 else "b" for i in range(20)], depth=1,
                     priors=[0.2, 0.8] if setting == "priors" else None,
                     costs=[[0.0, 1.0], [4.0, 0.0]] if setting == "costs" else None)
        add(value, "class-loocv-" + setting,
            {"kind": "cross_validation", "folds": 20, "standard_errors": 0.25})
    value = case("unused", True, [("x", "numeric")], [[i] for i in range(24)],
                 ["abcd"[i // 6] for i in range(24)], depth=2)
    add(value, "class-loocv-multiclass", {"kind": "cross_validation", "folds": 24, "standard_errors": 0.25})
    add(value, "class-fixed-root-tie", {"kind": "fixed_leaves", "max_leaves": 3})
    for name in ["ls-interaction", "class-interaction"]:
        add(original[name], name.replace("interaction", "fixed-interaction"),
            {"kind": "fixed_leaves", "max_leaves": 3})
    return result


def glm_cases():
    """Poisson and quantile constant trees: GUIDE's fixed cutpoint grid and
    Poisson's positive-count children."""
    result = {}
    def add(name, rows, targets, loss, depth=1, offsets=None, features=None, weights=None):
        value = case(name, False, features or [("x", "numeric")], rows, targets,
                     depth=depth, loss=loss, offsets=offsets, weights=weights)
        result[name] = value
    poisson, median = {"kind": "poisson"}, {"kind": "quantile", "probability": 0.5}
    rng = random.Random(46)
    xs = [rng.random() for _ in range(200)]
    rows = [[round(x, 4)] for x in xs]
    def counts(rate, n=40):
        return sum(1 for _ in range(n) if rng.random() < rate / n)
    add("poisson-cut-grid", rows, [counts(2.5 if r[0] > 0.5 else 1.0) for r in rows], poisson)
    add("poisson-zero-child", [[i + 1] for i in range(40)],
        [0 if i < 12 else 6 for i in range(40)], poisson)
    exposure = [round(rng.uniform(0.2, 3.0), 4) for _ in rows[:150]]
    add("poisson-exposure", rows[:150],
        [counts(e * (2.5 if r[0] > 0.5 else 1.0), 80) for r, e in zip(rows, exposure)],
        poisson, offsets=exposure)
    add("quantile-cut-grid", rows,
        [round((2 if r[0] > 0.5 else 0) + rng.gauss(0, 1), 4) for r in rows], median)
    pairs = [[round(rng.random(), 4), round(rng.random(), 4)] for _ in range(150)]
    add("poisson-constant-response", [[i + 1, (i * 7) % 11] for i in range(40)], [1] * 40,
        poisson, depth=2, features=[("a", "numeric"), ("b", "numeric")])
    for name, loss, seed, integer in GLM_TREE_CASES:
        rows, targets = glm_tree_design(seed, loss, integer)
        add(name, rows, targets, poisson if loss == "poisson" else median, depth=3,
            features=[("a", "numeric"), ("b", "numeric")])
    add("quantile-depth-2", pairs,
        [round((2 if a > 0.5 else 0) + (1 if b > 0.3 else 0) + rng.gauss(0, 1), 4)
         for a, b in pairs], median, depth=2, features=[("a", "numeric"), ("b", "numeric")])
    # GUIDE's cut scan: missing values anywhere in the file change its span, tied
    # or missing blocks are followed by consecutive cuts, and missing rows go left.
    scan = random.Random(2811)
    pair = [("x", "numeric"), ("z", "numeric")]
    def noisy(value, sd=1.0):
        return round(value + scan.gauss(0, sd), 4)
    upper = {"kind": "quantile", "probability": 0.9}

    rows = [[i + 1, round(scan.random(), 4)] for i in range(300)]
    rows[100][1] = None
    add("quantile-scan-companion-missing", rows,
        [noisy(2 if r[0] > 190 else 0) for r in rows], median, features=pair)

    rows = [[i + 1, round(scan.random(), 4)] for i in range(300)]
    rows += [[None, round(scan.random(), 4)] for _ in range(60)]
    scan.shuffle(rows)
    add("quantile-scan-x-missing", rows,
        [noisy(2 if r[0] is not None and r[0] > 170 else 0) for r in rows], median,
        depth=2, features=pair)

    rows = [[0.0, round(scan.random(), 4)] for _ in range(250)]
    rows += [[float(i + 1), round(scan.random(), 4)] for i in range(250)]
    scan.shuffle(rows)
    add("quantile-scan-tied-block", rows,
        [noisy(2 if r[0] > 43 else 0) for r in rows], median, features=pair)

    rows = [[float(i % 30), round(scan.random(), 4)] for i in range(400)]
    rows[7][1] = None
    add("quantile-scan-few-values", rows,
        [noisy(2 if r[0] > 11 else 0) for r in rows], median, features=pair)

    rows = [[i + 1, round(scan.random(), 4)] for i in range(300)]
    rows[40][1] = None
    add("quantile-scan-weights", rows, [noisy(3 if r[0] > 180 else 0) for r in rows], upper,
        features=pair, weights=[round(scan.uniform(1, 500), 2) for _ in rows])

    rows = [[i + 1, round(scan.random(), 4)] for i in range(300)]
    rows[200][1] = None
    add("poisson-scan-companion-missing", rows,
        [sum(1 for _ in range(40) if scan.random() < (2.5 if r[0] > 190 else 1.0) / 40)
         for r in rows], poisson, features=pair)
    return result


def glm_tree_design(seed, loss, integer=False):
    """Two uniform predictors with additive step effects: Poisson counts, or a
    median-regression response, optionally rounded to integers."""
    rng = random.Random(seed)
    rows, targets = [], []
    for _ in range(120):
        a, b = round(rng.random(), 4), round(rng.random(), 4)
        if loss == "poisson":
            rate = math.exp(0.2 + (1.0 if a > 0.5 else 0) + (0.6 if b > 0.3 else 0))
            # Knuth's method keeps the draw reproducible across Python versions.
            k, p, limit = 0, rng.random(), math.exp(-rate)
            while p > limit:
                k += 1
                p *= rng.random()
            targets.append(k)
        else:
            y = (2 if a > 0.5 else 0) + (1 if b > 0.3 else 0) + rng.gauss(0, 1.5)
            targets.append(float(round(y)) if integer else round(y, 4))
        rows.append([a, b])
    return rows, targets


def pair_design(seed, classification):
    """Two uniform predictors whose interaction GUIDE selects as a pair:
    an XOR pattern plus random main effects."""
    rng = random.Random(seed)
    rows, targets = [], []
    sa, sb = rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)
    for _ in range(160):
        a, b = rng.random(), rng.random()
        xor = (a > 0.5) != (b > 0.5)
        if classification:
            p = 0.15 + 0.7 * xor * (0.6 + 0.4 * sa) + 0.1 * sb * b
            targets.append("b" if rng.random() < p else "a")
        else:
            targets.append(round(3 * xor + sa * a + sb * b + rng.gauss(0, 1), 4))
        rows.append([round(a, 4), round(b, 4)])
    return rows, targets


def pair_cases():
    """Interaction pairs: GUIDE's two-level lookahead at every depth, with
    root cuts on its fixed grid."""
    result = {}
    for name, classification, seed, depth in PAIR_CASES:
        rows, targets = pair_design(seed, classification)
        result[name] = case(name, classification, [("u", "numeric"), ("v", "numeric")],
                            rows, targets, depth=depth)
    return result


# (name, classification, design seed, depth); the seeds give pairs whose
# variable, cuts and predictions guide-rs reproduces in both versions.
PAIR_CASES = [
    ("ls-pair-last-level", False, 103, 1),
    ("ls-pair-depth-2", False, 112, 2),
    ("class-pair-last-level", True, 119, 1),
    ("class-pair-depth-2", True, 104, 2),
]


# (name, loss, design seed, integer response); see glm_tree_design.
GLM_TREE_CASES = [
    ("poisson-anscombe-groups", "poisson", 343, False),
    ("quantile-zero-residuals", "quantile", 112, False),
    ("quantile-zero-residuals-integer", "quantile", 104, True),
]


def categorical_search_cases():
    """GUIDE's categorical search and variable ranking by family: quantile, two-quantile,
    Poisson and polynomial trees, with ties, weights and missing levels."""
    result = {}
    rng = random.Random(2911)
    def add(name, features, rows, targets, loss=None, **kwargs):
        result[name] = case(name, False, features, rows, targets, loss=loss, **kwargs)
    def groups(k, low=4, high=30):
        """Row labels with level-specific location and spread, shuffled."""
        rows = []
        for j in range(k):
            location, spread = rng.gauss(0, 1), rng.choice([0.3, 1.0, 2.0])
            for _ in range(rng.randint(low, high)):
                rows.append((f"L{j:02d}", math.exp(location + spread * rng.gauss(0, 1))))
        rng.shuffle(rows)
        return rows
    def printed(y):
        """Rounded to the five significant digits native prints, so it reads back exactly."""
        return float(f"{y:.5g}")
    level = [("c", "categorical")]
    upper = {"kind": "quantile", "probability": 0.75}
    dual = {"kind": "dual_quantile", "lower": 0.25, "upper": 0.75}
    poisson = {"kind": "poisson"}

    # Quantile trees sort levels by their weighted quantiles; missing is a level.
    data = groups(14)
    rows = [[None if rng.random() < 0.1 else a] for a, _ in data]
    add("quantile-levels-weights-missing", level, rows, [printed(y) for _, y in data], upper,
        weights=[round(rng.uniform(1, 50), 2) for _ in data])
    data = groups(14)
    add("quantile-levels-tied", level, [[a] for a, _ in data], [round(y) for _, y in data], upper)
    data = groups(8)
    add("quantile-levels-depth-3", level, [[a] for a, _ in data], [round(y, 4) for _, y in data],
        {"kind": "quantile", "probability": 0.5}, depth=3)

    # Two-quantile trees cut on the low class's Gini; classes also drive selection.
    data = groups(14)
    add("dual-levels", level, [[a] for a, _ in data], [printed(y) for _, y in data], dual)
    data = groups(14)
    rows = [[None if rng.random() < 0.1 else a] for a, _ in data]
    add("dual-levels-weights-missing", level, rows, [printed(y) for _, y in data], dual,
        weights=[round(rng.uniform(1, 50), 2) for _ in data])
    data = groups(10)
    add("dual-levels-tied", level, [[a] for a, _ in data], [round(y) for _, y in data], dual)
    data = groups(10)
    add("dual-levels-asymmetric", level, [[a] for a, _ in data], [round(y) for _, y in data],
        {"kind": "dual_quantile", "lower": 0.1, "upper": 0.6})

    # Poisson selection uses the bias-corrected Anscombe residual, tied rates follow
    # GUIDE's sort, and deep nodes stop unless interaction tests ran.
    rows, targets = [], []
    for a in "PQR":
        for b in "ABCDE":
            for c in "XY":
                for _ in range(5):
                    rate = 0.8 + ("PQR".index(a)) + 0.5 * ("ABCDE".index(b) % 3) + (0.6 if c == "X" else 0)
                    rows.append([a, b, c])
                    targets.append(sum(1 for _ in range(20) if rng.random() < rate / 20))
    add("poisson-factorial-depth-6", [("a", "categorical"), ("b", "categorical"), ("c", "categorical")],
        rows, targets, poisson, depth=6)
    data = groups(9)
    add("poisson-levels-offset", level, [[a] for a, _ in data],
        [sum(1 for _ in range(30) if rng.random() < min(y, 25) / 30) for _, y in data], poisson,
        offsets=[round(rng.uniform(0.5, 4), 3) for _ in data])

    # Exactly tied variables end up in the order of GUIDE's unstable sort.
    signal = [rng.random() for _ in range(160)]
    rows = [[round(rng.random(), 4), round(s, 4), "PQ"[int(rng.random() < 0.5)], round(s, 4),
             7, round(s, 4), "A" if s > 0.5 else "B"] for s in signal]
    targets = [round((2 if s > 0.5 else 0) + rng.gauss(0, 0.3), 4) for s in signal]
    add("selection-tied-variables",
        [("a", "numeric"), ("s1", "numeric"), ("c", "categorical"), ("s2", "numeric"),
         ("k", "numeric"), ("s3", "numeric"), ("d", "categorical")],
        rows, targets, {"kind": "quantile", "probability": 0.5}, depth=1)

    # Seeds below were chosen so that these fail without the rule they name.
    # The threshold of the bias-corrected Anscombe residual.
    seeded = random.Random(3)
    rows, targets = [], []
    for _ in range(48):
        a, b = seeded.choice("PQ"), seeded.choice("XY")
        rate = 1.4 + 0.5 * "PQ".index(a) + 0.5 * "XY".index(b)
        rows.append([a, b])
        targets.append(sum(1 for _ in range(20) if seeded.random() < rate / 20))
    add("poisson-anscombe-threshold", [("a", "categorical"), ("b", "categorical")], rows, targets,
        poisson)
    # Deep nodes stop where interaction tests did not run; a sole variable with a zero
    # statistic also stops, and node sizes of exactly 2s do not split.
    seeded = random.Random(1)
    rows, targets = [], []
    for a in "PQR":
        for b in "ABCD":
            for c in "XY":
                for d in "UV":
                    for _ in range(3):
                        rate = (1 + "PQR".index(a) + 0.5 * "ABCD".index(b) + 0.7 * (c == "X")
                                + 0.4 * (d == "U"))
                        rows.append([a, b, c, d])
                        targets.append(sum(1 for _ in range(30) if seeded.random() < rate / 30))
    add("poisson-deep-stop", [(name, "categorical") for name in "abcd"], rows, targets, poisson,
        depth=6)
    # Three tied variables among twelve, where the sort's winner is not the first.
    seeded = random.Random(1)
    signal = [seeded.random() for _ in range(160)]
    rows = [[round(s, 4) if j in (3, 4, 9) else round(seeded.random(), 4) for j in range(12)]
            for s in signal]
    targets = [round((2 if s > 0.5 else 0) + seeded.gauss(0, 0.3), 4) for s in signal]
    add("selection-tied-twelve-variables", [(f"x{j}", "numeric") for j in range(12)], rows, targets,
        {"kind": "quantile", "probability": 0.5}, depth=1)

    # Polynomial trees search every subset through 11 levels.
    polynomial = {"kind": "polynomial", "degree": 1, "alpha": 0.05}
    def lines(k):
        rows, targets = [], []
        for j in range(k):
            intercept, slope = rng.gauss(0, 2), rng.gauss(0, 2)
            for _ in range(rng.randint(10, 35)):
                x = round(rng.gauss(0, 1), 4)
                rows.append([f"L{j:02d}", x])
                targets.append(round(intercept + slope * x + rng.gauss(0, 1), 4))
        return rows, targets
    with_x = [("c", "categorical"), ("x", "numeric", "fit")]
    rows, targets = lines(6)
    add("polynomial-subsets", with_x, rows, targets, node_model=polynomial, depth=1)
    rows, targets = lines(9)
    add("polynomial-subsets-depth-2", with_x, rows, targets, node_model=polynomial, depth=2)
    return result


def all_cases():
    return {**cases(), **pruning_cases(), **glm_cases(), **pair_cases(), **categorical_search_cases()}


def data_files(value):
    data = value["dataset"]
    names = [f["name"] for f in data["schema"]] + ["y"]
    codes = [{"fit": "f", "both": "n"}.get(f["role"], "s") if f["feature_type"]["kind"] == "numeric"
             else "c" for f in data["schema"]] + ["d"]
    records = [row + [y] for row, y in zip(data["rows"], data["targets"])]
    if data["weights"]:
        names.append("weight")
        codes.append("w")
        records = [r + [w] for r, w in zip(records, data["weights"])]
    if data["offsets"]:
        # GUIDE's Poisson offset is the log exposure.
        names.append("offset")
        codes.append("z")
        records = [r + [repr(math.log(o))] for r, o in zip(records, data["offsets"])]
    records = [["NA" if v is None else v for v in r] for r in records]
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerows([names] + records)
    return {
        "data.dsc": "data.txt\nNA\n2\n" + "".join(
            f"{i} {n} {c}\n" for i, (n, c) in enumerate(zip(names, codes), 1)),
        "data.txt": " ".join(names) + "\n" + "".join(
            " ".join(map(str, r)) + "\n" for r in records),
        "data.csv": csv_text.getvalue(),
    }
