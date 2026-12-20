BASELINE_VERSION = 2
print("baseline version", BASELINE_VERSION, "loaded")

import json

BASELINE_INSTRUCTION = (
    "Extract named entities from the Hindi sentence. "
    "Entity types: PER (person), ORG (organisation), LOC (location). "
    "Write each entity exactly as it appears in the sentence. "
    'Follow the format of the examples. If there are no entities, answer {"entities": []}. '
    "Reply with only the JSON, nothing else."
)

FEW_SHOT = [
    ("सुनील कुमार कल नई दिल्ली से मुंबई गए ।",
     {"entities": [{"text": "सुनील कुमार", "type": "PER"},
                   {"text": "नई दिल्ली", "type": "LOC"},
                   {"text": "मुंबई", "type": "LOC"}]}),
    ("भारतीय रिजर्व बैंक ने ब्याज दरों में कोई बदलाव नहीं किया ।",
     {"entities": [{"text": "भारतीय रिजर्व बैंक", "type": "ORG"}]}),
    ("बारिश के कारण आज स्कूल बंद रहे ।",
     {"entities": []}),
]


def build_messages(sentence):
    messages = [{"role": "system", "content": BASELINE_INSTRUCTION}]
    for example_sentence, example_answer in FEW_SHOT:
        messages.append({"role": "user", "content": example_sentence})
        messages.append({"role": "assistant",
                         "content": json.dumps(example_answer, ensure_ascii=False)})
    messages.append({"role": "user", "content": sentence})
    return messages


def check_examples_not_in_test(test_sentences):
    test_set = {normalize(s) for s in test_sentences}
    for example_sentence, _ in FEW_SHOT:
        assert normalize(example_sentence) not in test_set, f"in test: {example_sentence}"
    print("OK: no few-shot example appears in test")


import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASELINE_MODEL_ID = "Qwen/Qwen3-1.7B"
BASELINE_BATCH_SIZE = 32
BASELINE_MAX_NEW_TOKENS = 256


def run_baseline():
    tokens, tags = load_test_with_pandas()
    test = [{"tokens": t} for t in tokens]
    golds = [bio_to_entities(t, g) for t, g in zip(tokens, tags)]
    test_sentences = [" ".join(row["tokens"]) for row in test]
    check_examples_not_in_test(test_sentences)

    tokenizer = AutoTokenizer.from_pretrained(BASELINE_MODEL_ID)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(BASELINE_MODEL_ID, dtype=torch.float16, device_map="cuda")
    model.eval()
    gpu = torch.cuda.get_device_name(0)
    print("GPU:", gpu)

    prompts = [tokenizer.apply_chat_template(build_messages(s), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
               for s in test_sentences]

    outputs, hit_limit = [], 0
    torch.cuda.synchronize()
    start = time.time()
    for b in range(0, len(prompts), BASELINE_BATCH_SIZE):
        group = tokenizer(prompts[b:b + BASELINE_BATCH_SIZE], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            generated = model.generate(**group, max_new_tokens=BASELINE_MAX_NEW_TOKENS, do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id)
        new_tokens = generated[:, group["input_ids"].shape[1]:]
        for row in new_tokens:
            if (row != tokenizer.pad_token_id).sum().item() >= BASELINE_MAX_NEW_TOKENS:
                hit_limit += 1
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        print(f"{len(outputs)}/{len(prompts)}")
    torch.cuda.synchronize()
    seconds = time.time() - start

    with open("baseline_raw.jsonl", "w", encoding="utf-8") as f:
        for i, raw in enumerate(outputs):
            f.write(json.dumps({"idx": i, "raw": raw}, ensure_ascii=False) + "\n")

    with open("baseline_run_info.json", "w", encoding="utf-8") as f:
        json.dump({"model": BASELINE_MODEL_ID, "gpu": gpu, "batch_size": BASELINE_BATCH_SIZE,
                   "max_new_tokens": BASELINE_MAX_NEW_TOKENS, "greedy": True, "dtype": "float16",
                   "inference_seconds": seconds, "answers_hit_limit": hit_limit,
                   "instruction": BASELINE_INSTRUCTION, "few_shot": FEW_SHOT},
                  f, ensure_ascii=False, indent=2)

    print(f"Done in {seconds:.0f} s. Answers that hit the length limit: {hit_limit}")
    results = score(golds, outputs)
    print_table(results)
    with open("baseline_scores.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    upload_results(["baseline_raw.jsonl", "baseline_run_info.json", "baseline_scores.json"])
    return outputs
