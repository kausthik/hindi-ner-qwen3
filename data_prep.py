DATA_PREP_VERSION = 3
print("data_prep version", DATA_PREP_VERSION, "loaded")

import json
from collections import Counter, defaultdict


def sentence_key(tokens):
    return normalize(" ".join(tokens))


def count_internal_duplicates(keys):
    counts = Counter(keys)
    return sum(n - 1 for n in counts.values() if n > 1)


def dedup_and_remove_overlap(train_keys, train_tags, val_keys, test_keys):
    """train_tags: list of tag tuples, one per train row.
    Returns (kept_train_idx, kept_val_idx, stats, conflict_examples)."""
    stats = {}
    test_set, val_set = set(test_keys), set(val_keys)

    stats["duplicates_inside_test"] = count_internal_duplicates(test_keys)
    stats["duplicates_inside_validation"] = count_internal_duplicates(val_keys)
    stats["duplicates_inside_train"] = count_internal_duplicates(train_keys)
    train_set = set(train_keys)
    stats["unique_overlap_train_test"] = len(train_set & test_set)
    stats["unique_overlap_train_validation"] = len(train_set & val_set)
    stats["unique_overlap_validation_test"] = len(val_set & test_set)

    kept_val = [i for i, k in enumerate(val_keys) if k not in test_set]
    stats["validation_rows_removed_in_test"] = len(val_keys) - len(kept_val)

    in_test = [i for i, k in enumerate(train_keys) if k in test_set]
    stats["train_rows_removed_in_test"] = len(in_test)
    in_val = [i for i, k in enumerate(train_keys) if k not in test_set and k in val_set]
    stats["train_rows_removed_in_validation"] = len(in_val)
    remaining = [i for i, k in enumerate(train_keys) if k not in test_set and k not in val_set]

    groups = defaultdict(list)
    for i in remaining:
        groups[train_keys[i]].append(i)

    kept_train, exact_copies, conflict_resolved, conflict_tie = [], 0, 0, 0
    conflict_examples = []
    for key, rows in groups.items():
        versions = Counter(train_tags[i] for i in rows)
        if len(versions) == 1:
            kept_train.append(rows[0])
            exact_copies += len(rows) - 1
            continue
        ranked = versions.most_common()
        if len(conflict_examples) < 20:
            conflict_examples.append({"sentence": key,
                                      "versions": [[list(t), n] for t, n in ranked]})
        if ranked[0][1] > ranked[1][1]:
            winner = ranked[0][0]
            kept_train.append(next(i for i in rows if train_tags[i] == winner))
            conflict_resolved += len(rows) - 1
        else:
            conflict_tie += len(rows)

    kept_train.sort()
    stats["train_rows_removed_exact_copies"] = exact_copies
    stats["train_rows_removed_conflict_majority_kept"] = conflict_resolved
    stats["train_rows_removed_conflict_tie"] = conflict_tie
    stats["train_rows_before"] = len(train_keys)
    stats["train_rows_after"] = len(kept_train)
    stats["validation_rows_before"] = len(val_keys)
    stats["validation_rows_after"] = len(kept_val)
    return kept_train, kept_val, stats, conflict_examples


def run_step1():
    train = load_naamapadam("train")
    val = load_naamapadam("validation")
    test = load_naamapadam("test")

    train_keys = [sentence_key(t) for t in train["tokens"]]
    train_tags = [tuple(t) for t in train["ner_tags"]]
    val_keys = [sentence_key(t) for t in val["tokens"]]
    test_keys = [sentence_key(t) for t in test["tokens"]]

    kept_train, kept_val, stats, conflicts = dedup_and_remove_overlap(
        train_keys, train_tags, val_keys, test_keys)

    for k, v in stats.items():
        print(f"{k:40s} {v:>10,}")

    with open("step1_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    with open("step1_conflict_examples.json", "w", encoding="utf-8") as f:
        json.dump(conflicts, f, ensure_ascii=False, indent=2)
    with open("kept_train_idx.json", "w") as f:
        json.dump(kept_train, f)
    with open("kept_val_idx.json", "w") as f:
        json.dump(kept_val, f)
    return train, val, test, kept_train, kept_val


import os
import random
import re

FUNCTION_WORDS = {"ने", "में", "का", "की", "के", "को", "से", "पर", "और", "है", "हैं",
                  "था", "थी", "थे", "एक", "यह", "वह", "इस", "उस", "तो", "भी", "ही",
                  "कि", "लिए", "तक", "द्वारा"}
MIN_TOKENS, MAX_TOKENS, MAX_ENTITY_WORDS = 4, 60, 6
TRAIN_SIZE = 10_000
VAL_SIZE = 500
SEED = 42


def has_letter(word):
    return any(ch.isalpha() for ch in word)


def broken_order(tags):
    prev = "O"
    for tag in tags:
        if tag.startswith("I-") and prev[2:] != tag[2:]:
            return True
        prev = tag
    return False


def first_failed_rule(tokens, tags):
    if not (MIN_TOKENS <= len(tokens) <= MAX_TOKENS):
        return "sentence_length"
    if broken_order(tags):
        return "broken_tag_order"
    entities = bio_to_entities(tokens, tags)
    for e in entities:
        words = e["text"].split(" ")
        if words[0] in FUNCTION_WORDS or words[-1] in FUNCTION_WORDS:
            return "function_word_at_name_edge"
    for e in entities:
        words = e["text"].split(" ")
        for k, w in enumerate(words):
            if has_letter(w):
                continue
            if w == "." and 0 < k < len(words) - 1:
                continue
            return "punctuation_or_digit_in_name"
    for e in entities:
        if len(e["text"].split(" ")) > MAX_ENTITY_WORDS:
            return "name_too_long"
    return None


def to_record(idx, tokens, tags):
    return {"source_row": idx, "sentence": " ".join(tokens), "tokens": tokens, "tags": tags,
            "output": json.dumps({"entities": bio_to_entities(tokens, tags)}, ensure_ascii=False)}


def run_step2(train, val, kept_train, kept_val, out_dir="processed"):
    os.makedirs(out_dir, exist_ok=True)
    import time
    t0 = time.time()
    names = train.features["ner_tags"].feature.names
    print(f"run_step2 (data_prep version {DATA_PREP_VERSION}) reading columns ...", flush=True)
    all_tokens = train.data.column("tokens").to_pylist()
    all_tags = train.data.column("ner_tags").to_pylist()
    val_tokens = val.data.column("tokens").to_pylist()
    val_tags = val.data.column("ner_tags").to_pylist()
    print(f"columns read in {time.time() - t0:.0f} s; checking rows ...", flush=True)

    removed = Counter()
    examples = defaultdict(list)
    clean_pool = []
    for n, i in enumerate(kept_train):
        if n % 100_000 == 0:
            print(f"  {n:,}/{len(kept_train):,} rows checked ({time.time() - t0:.0f} s)", flush=True)
        tokens = all_tokens[i]
        tags = [names[t] for t in all_tags[i]]
        rule = first_failed_rule(tokens, tags)
        if rule is None:
            clean_pool.append(i)
        else:
            removed[rule] += 1
            if len(examples[rule]) < 5:
                examples[rule].append({"sentence": " ".join(tokens),
                                       "entities": bio_to_entities(tokens, tags)})

    rng = random.Random(SEED)
    clean_sample = sorted(rng.sample(clean_pool, TRAIN_SIZE))
    unfiltered_sample = sorted(random.Random(SEED).sample(kept_train, TRAIN_SIZE))
    val_sample = sorted(random.Random(SEED).sample(kept_val, VAL_SIZE))

    def write(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write(f"{out_dir}/train_clean.jsonl",
          [to_record(i, all_tokens[i], [names[t] for t in all_tags[i]]) for i in clean_sample])
    write(f"{out_dir}/train_unfiltered.jsonl",
          [to_record(i, all_tokens[i], [names[t] for t in all_tags[i]]) for i in unfiltered_sample])
    write(f"{out_dir}/validation_500.jsonl",
          [to_record(i, val_tokens[i], [names[t] for t in val_tags[i]]) for i in val_sample])

    stats = {"rows_in": len(kept_train), "removed_by_rule": dict(removed),
             "clean_pool": len(clean_pool), "train_clean": TRAIN_SIZE,
             "train_unfiltered": TRAIN_SIZE, "validation_sample": VAL_SIZE, "seed": SEED}
    with open(f"{out_dir}/cleaning_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    with open("cleaning_examples.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)

    print(f"rows in (after step 1): {len(kept_train):,}")
    for rule, n in removed.most_common():
        print(f"  removed by {rule:32s} {n:>9,}")
    print(f"clean pool: {len(clean_pool):,} -> sampled {TRAIN_SIZE:,}")
    return stats


def write_card(stats, step1, out_dir="processed"):
    rules = "\n".join(f"| {k} | {v:,} |" for k, v in stats["removed_by_rule"].items())
    card = f"""---
license: cc0-1.0
language: [hi]
task_categories: [token-classification]
tags: [ner, hindi, naamapadam]
---

# Hindi NER as JSON: cleaned training sample from Naamapadam

Built from [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam), config `hi`
(CC0). Train and validation labels there are machine-generated (an English NER model's labels projected
onto Hindi through word alignment), so they are noisy.

## Files

| File | Rows | Use |
|---|---|---|
| `train_clean.jsonl` | {stats["train_clean"]:,} | Fine-tuning set (filtered) |
| `train_unfiltered.jsonl` | {stats["train_unfiltered"]:,} | Ablation: same size, no label filters |
| `validation_500.jsonl` | {stats["validation_sample"]:,} | Checkpoint selection (validation loss) |

Each row: `sentence`, `tokens`, `tags` (BIO), `source_row` (row in the original split), and
`output`, the target JSON: `{{"entities": [{{"text": ..., "type": "PER|ORG|LOC"}}]}}`.

## How it was built

1. **Overlap and duplicates.** Sentences compared by words after Unicode NFC and whitespace
   normalisation. Removed from validation: {step1["validation_rows_removed_in_test"]:,} rows also in test.
   Removed from train: {step1["train_rows_removed_in_test"]:,} rows in test,
   {step1["train_rows_removed_in_validation"]:,} rows in validation, {step1["train_rows_removed_exact_copies"]:,}
   exact copies, {step1["train_rows_removed_conflict_majority_kept"] + step1["train_rows_removed_conflict_tie"]:,}
   rows with conflicting labels (majority version kept; ties dropped). No test sentence is in any file.
2. **Label-error filters** on the remaining {stats["rows_in"]:,} train rows (first failing rule removes the row):

| Rule | Rows removed |
|---|---|
{rules}

   Rules: sentence length outside {MIN_TOKENS}-{MAX_TOKENS} tokens; an I- tag with no matching tag before it;
   a name starting or ending with a Hindi function word (ने, में, का, ...); a name containing a token with
   no letters; a name longer than {MAX_ENTITY_WORDS} words.
3. **Sampling.** {stats["train_clean"]:,} rows drawn uniformly at random (seed {stats["seed"]}) from the
   {stats["clean_pool"]:,} rows that passed. The unfiltered ablation set is drawn the same way from the
   rows after step 1 only. The validation sample is drawn from validation after removing test overlaps.
4. **BIO to JSON.** B- starts a name, I- of the same type continues it, O or the end closes it;
   words joined with single spaces.

Not fixed: missed names and names missing a word cannot be detected by rules, so some label noise remains.
"""
    with open(f"{out_dir}/README.md", "w", encoding="utf-8") as f:
        f.write(card)


def publish_dataset(repo_id, token, out_dir="processed"):
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=out_dir, repo_id=repo_id, repo_type="dataset")
    print("Published: https://huggingface.co/datasets/" + repo_id)
