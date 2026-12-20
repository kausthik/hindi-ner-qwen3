REPRODUCE_VERSION = 2
print("reproduce version", REPRODUCE_VERSION, "loaded")

import json
import time
import torch


def reproduce(adapter_repo, name="clean", batch_size=32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(adapter_repo, token=get_token())
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, adapter_repo).merge_and_unload().eval()

    tokens, tags = load_test_with_pandas()
    sentences = [" ".join(t) for t in tokens]
    golds = [bio_to_entities(t, g) for t, g in zip(tokens, tags)]
    prompts = [build_prompt(tok, s) for s in sentences]

    outputs = []
    torch.cuda.synchronize(); t0 = time.time()
    for b in range(0, len(prompts), batch_size):
        enc = tok(prompts[b:b + batch_size], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        outputs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        print(f"{len(outputs)}/{len(prompts)}", flush=True)
    torch.cuda.synchronize(); seconds = time.time() - t0

    results = score(golds, outputs)
    print_table(results)
    print(f"inference time: {seconds:.0f} s on {torch.cuda.get_device_name(0)}")
    with open(f"predictions_{name}.jsonl", "w", encoding="utf-8") as f:
        for o in outputs:
            f.write(o.strip().replace("\n", " ") + "\n")
    with open(f"raw_{name}.jsonl", "w", encoding="utf-8") as f:
        for i, o in enumerate(outputs):
            f.write(json.dumps({"idx": i, "raw": o}, ensure_ascii=False) + "\n")
    with open(f"reproduced_scores_{name}.json", "w", encoding="utf-8") as f:
        json.dump({"scores": results, "inference_seconds_test": seconds,
                   "gpu": torch.cuda.get_device_name(0)}, f, ensure_ascii=False, indent=2)
    upload_results([f"predictions_{name}.jsonl", f"raw_{name}.jsonl", f"reproduced_scores_{name}.json"])
    return results
