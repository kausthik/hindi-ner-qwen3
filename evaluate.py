EVALUATE_VERSION = 1
print("evaluate version", EVALUATE_VERSION, "loaded")

import json
import random


def read_raw(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rows.sort(key=lambda r: r["idx"])
    return [r["raw"] for r in rows]


def per_sentence_counts(golds, raws):
    """For each test sentence: {type: {"correct", "predicted", "gold"}} (same rules as the scorer)."""
    out = []
    for g, raw in zip(golds, raws):
        pred, _ = parse_output(raw)
        out.append(count_sentence(g, pred))
    return out


def f1_from(counts, idx, types=TYPES):
    c = p = g = 0
    for i in idx:
        for t in types:
            c += counts[i][t]["correct"]; p += counts[i][t]["predicted"]; g += counts[i][t]["gold"]
    return prf(c, p, g)[2]


def bootstrap(golds, raws_by_name, n=1000, seed=0):
    """Paired bootstrap over test sentences: every resample draws the same sentences for every model.
    Returns 95% intervals of F1 (overall and per type) and of the F1 difference against the baseline."""
    names = list(raws_by_name)
    counts = {k: per_sentence_counts(golds, v) for k, v in raws_by_name.items()}
    rng = random.Random(seed)
    N = len(golds)
    samples = {k: {t: [] for t in TYPES + ["overall"]} for k in names}
    diffs = {k: [] for k in names if k != "baseline"}
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        overall = {}
        for k in names:
            for t in TYPES:
                samples[k][t].append(f1_from(counts[k], idx, [t]))
            overall[k] = f1_from(counts[k], idx)
            samples[k]["overall"].append(overall[k])
        for k in diffs:
            diffs[k].append(overall[k] - overall["baseline"])

    def ci(xs):
        xs = sorted(xs)
        return [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]]

    result = {"n_resamples": n, "seed": seed, "f1_ci95": {}, "diff_vs_baseline_ci95": {}}
    full = list(range(N))
    for k in names:
        result["f1_ci95"][k] = {t: {"point": f1_from(counts[k], full, [t] if t != "overall" else TYPES),
                                    "ci": ci(samples[k][t])} for t in TYPES + ["overall"]}
    for k, d in diffs.items():
        lo, hi = ci(d)
        result["diff_vs_baseline_ci95"][k] = {
            "point": f1_from(counts[k], full) - f1_from(counts["baseline"], full),
            "ci": [lo, hi], "share_of_resamples_better": sum(x > 0 for x in d) / n}
    return result


def print_bootstrap(res):
    for k, v in res["f1_ci95"].items():
        print(f"== {k}")
        for t, x in v.items():
            print(f"   {t:8s} F1 {x['point']:.3f}  95% CI [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]")
    for k, x in res["diff_vs_baseline_ci95"].items():
        print(f"{k} - baseline: {x['point']:+.3f}  95% CI [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]  "
              f"(better in {x['share_of_resamples_better']:.1%} of resamples)")


def list_mistakes(sentences, golds, raws, k=40, seed=0, path="mistakes_to_read.txt"):
    """Writes k random test sentences where the model was not exactly right, for reading by hand."""
    wrong = []
    for i, (s, g, raw) in enumerate(zip(sentences, golds, raws)):
        pred, valid = parse_output(raw)
        if to_map(g) != to_map(pred):
            wrong.append(i)
    pick = sorted(random.Random(seed).sample(wrong, min(k, len(wrong))))
    with open(path, "w", encoding="utf-8") as f:
        for i in pick:
            pred, valid = parse_output(raws[i])
            gold_set, pred_set = to_map(golds[i]), to_map(pred)
            f.write(f"### test row {i}\n{sentences[i]}\n")
            f.write(f"GOLD   : {[(t, ty) for (t, ty) in gold_set]}\n")
            f.write(f"MODEL  : {[(t, ty) for (t, ty) in pred_set]}" + ("" if valid else "   [INVALID JSON]") + "\n")
            f.write(f"missed : {[(t, ty) for (t, ty) in gold_set - pred_set]}\n")
            f.write(f"wrong  : {[(t, ty) for (t, ty) in pred_set - gold_set]}\n")
            f.write("KIND   : \n\n")
    print(f"{len(wrong)} of {len(golds)} test sentences have a mistake; wrote {len(pick)} to {path}")
    return pick
