import json
import re
import unicodedata
from collections import Counter

TYPES = ["PER", "ORG", "LOC"]


def bio_to_entities(tokens, tags):
    entities = []
    current_words = []
    current_type = None

    def save_current():
        if current_words:
            entities.append({"text": " ".join(current_words), "type": current_type})

    for word, tag in zip(tokens, tags):
        if tag == "O":
            save_current()
            current_words, current_type = [], None
            continue

        prefix, etype = tag.split("-", 1)

        if prefix == "B" or etype != current_type:
            save_current()
            current_words, current_type = [word], etype
        else:
            current_words.append(word)

    save_current()
    return entities


def parse_output(raw):
    try:
        data = json.loads(raw.strip())
    except (json.JSONDecodeError, AttributeError):
        return [], False

    if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
        return [], False

    for item in data["entities"]:
        if (not isinstance(item, dict)
                or not isinstance(item.get("text"), str)
                or item.get("type") not in TYPES):
            return [], False

    return data["entities"], True


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def to_map(entities):
    return Counter((normalize(e["text"]), e["type"]) for e in entities)


def count_sentence(gold_entities, pred_entities):
    gold = to_map(gold_entities)
    pred = to_map(pred_entities)
    counts = {t: {"correct": 0, "predicted": 0, "gold": 0} for t in TYPES}

    for (text, t), n in pred.items():
        counts[t]["predicted"] += n
        counts[t]["correct"] += min(n, gold.get((text, t), 0))

    for (text, t), n in gold.items():
        counts[t]["gold"] += n

    return counts


def safe_div(a, b):
    return a / b if b else 0.0


def prf(correct, predicted, gold):
    p = safe_div(correct, predicted)
    r = safe_div(correct, gold)
    f1 = safe_div(2 * p * r, p + r)
    return p, r, f1


def score(gold_list, raw_outputs):
    totals = {t: {"correct": 0, "predicted": 0, "gold": 0} for t in TYPES}
    broken = 0

    for gold_entities, raw in zip(gold_list, raw_outputs):
        pred_entities, valid = parse_output(raw)
        if not valid:
            broken += 1
        counts = count_sentence(gold_entities, pred_entities)
        for t in TYPES:
            for k in ("correct", "predicted", "gold"):
                totals[t][k] += counts[t][k]

    results = {}
    for t in TYPES:
        c = totals[t]
        p, r, f1 = prf(c["correct"], c["predicted"], c["gold"])
        results[t] = {"precision": p, "recall": r, "f1": f1, **c}

    overall = {k: sum(totals[t][k] for t in TYPES)
               for k in ("correct", "predicted", "gold")}
    p, r, f1 = prf(overall["correct"], overall["predicted"], overall["gold"])
    results["overall"] = {"precision": p, "recall": r, "f1": f1, **overall}

    results["broken_outputs"] = {"count": broken, "total": len(raw_outputs),
                                 "share": safe_div(broken, len(raw_outputs))}
    return results


def load_naamapadam(split):
    from datasets import load_dataset
    from huggingface_hub import list_repo_files
    files = [f for f in list_repo_files("ai4bharat/naamapadam", repo_type="dataset",
                                        revision="refs/convert/parquet")
             if f.startswith("hi/") and split in f and f.endswith(".parquet")]
    return load_dataset("ai4bharat/naamapadam", revision="refs/convert/parquet",
                        data_files={split: files}, split=split)


def load_test_gold():
    test = load_naamapadam("test")
    tag_names = test.features["ner_tags"].feature.names
    return test, [bio_to_entities(row["tokens"], [tag_names[i] for i in row["ner_tags"]])
                  for row in test]


def print_table(results):
    print(f"{'type':8s} {'P':>6s} {'R':>6s} {'F1':>6s}   correct/predicted/gold")
    for k in TYPES + ["overall"]:
        v = results[k]
        print(f"{k:8s} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f}   "
              f"{v['correct']}/{v['predicted']}/{v['gold']}")
    b = results["broken_outputs"]
    print(f"broken outputs: {b['count']}/{b['total']} ({b['share']:.1%})")
