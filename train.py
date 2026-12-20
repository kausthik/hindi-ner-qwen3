TRAIN_VERSION = 6
print("train version", TRAIN_VERSION, "loaded")

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import gc, json, random, time
import torch

HF_USER = "kausthik"
DATA_REPO = f"{HF_USER}/naamapadam-hi-ner-json"
MODEL_ID = "Qwen/Qwen3-1.7B"
SEED = 42
MAX_LEN = 512
INSTRUCTION = (
    "Extract named entities from the Hindi sentence. "
    "Entity types: PER (person), ORG (organisation), LOC (location). "
    "Write each entity exactly as it appears in the sentence. "
    'If there are no entities, answer {"entities": []}. '
    "Reply with only the JSON, nothing else."
)
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])
TRAIN_ARGS = dict(per_device_train_batch_size=2, gradient_accumulation_steps=8,
                  num_train_epochs=1, learning_rate=2e-4, lr_scheduler_type="cosine",
                  warmup_ratio=0.03, eval_steps=100, save_steps=100)


RESULTS_REPO = f"{HF_USER}/qwen3-1.7b-hindi-ner-lora"


def upload_results(paths):
    """Copy result files to the model repo (folder results/) so they survive a lost Kaggle session."""
    from huggingface_hub import HfApi
    api = HfApi(token=get_token())
    for p in paths:
        try:
            api.upload_file(path_or_fileobj=p, path_in_repo=f"results/{os.path.basename(p)}",
                            repo_id=RESULTS_REPO)
            print("saved to Hugging Face:", p)
        except Exception as e:
            print("could not upload", p, e)


def get_token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")


def read_jsonl_from_hub(filename, token):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(DATA_REPO, filename, repo_type="dataset", token=token)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_test_with_pandas():
    """Test split read from the parquet copy, with tag names from the parquet metadata."""
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    rev = "refs/convert/parquet"
    files = sorted(f for f in list_repo_files("ai4bharat/naamapadam", repo_type="dataset", revision=rev)
                   if f.startswith("hi/") and "test" in f and f.endswith(".parquet"))
    paths = [hf_hub_download("ai4bharat/naamapadam", f, repo_type="dataset", revision=rev) for f in files]
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    meta = json.loads(pq.read_schema(paths[0]).metadata[b"huggingface"])

    def find_names(obj):
        if isinstance(obj, dict):
            if "names" in obj:
                return obj["names"]
            for v in obj.values():
                r = find_names(v)
                if r:
                    return r
        return None
    names = find_names(meta["info"]["features"]["ner_tags"])
    tokens = [list(t) for t in df["tokens"]]
    tags = [[names[i] for i in t] for t in df["ner_tags"]]
    print("test rows:", len(tokens), "| tag names:", names)
    return tokens, tags


def build_prompt(tok, sentence):
    msgs = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": sentence}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def encode(tok, rows):
    """Prompt tokens get label -100 so the model is trained only on the JSON answer."""
    out, skipped = [], 0
    for r in rows:
        p = tok(build_prompt(tok, r["sentence"]), add_special_tokens=False)["input_ids"]
        a = tok(r["output"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if len(p) + len(a) > MAX_LEN:
            skipped += 1
            continue
        out.append({"input_ids": p + a, "labels": [-100] * len(p) + a})
    print(f"encoded {len(out)} rows, skipped {skipped} longer than {MAX_LEN} tokens")
    return out


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = [b["input_ids"] + [pad_id] * (n - len(b["input_ids"])) for b in batch]
    lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
    att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab),
            "attention_mask": torch.tensor(att)}


def run(variant, train_file, model_repo_name):
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model
    random.seed(SEED); set_seed(SEED)
    token = get_token()
    if not token:
        raise RuntimeError("HF_TOKEN secret not found: Add-ons -> Secrets, add HF_TOKEN and tick it for this notebook")
    from huggingface_hub import whoami
    print("Hugging Face login OK:", whoami(token=token)["name"])
    gpu = torch.cuda.get_device_name(0)
    print(f"===== {variant} | GPU: {gpu} =====")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
    train_rows = read_jsonl_from_hub(train_file, token)
    val_rows = read_jsonl_from_hub("validation_500.jsonl", token)
    train_ds, val_ds = encode(tok, train_rows), encode(tok, val_rows)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map={"": 0}, token=token)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    print(f"GPU memory after loading model: {torch.cuda.memory_allocated() / 1e9:.1f} GB "
          f"(must be about 3.5 GB; if much higher, restart the notebook)")

    out_dir = f"out_{variant}"
    import inspect, math
    allowed = set(inspect.signature(TrainingArguments.__init__).parameters)
    kw = dict(output_dir=out_dir, seed=SEED, fp16=True, logging_steps=20,
              eval_strategy="steps", save_strategy="steps", save_total_limit=2,
              load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
              per_device_eval_batch_size=2, gradient_checkpointing=True,
              gradient_checkpointing_kwargs={"use_reentrant": False},
              remove_unused_columns=False, report_to="none", **TRAIN_ARGS)
    if "eval_strategy" not in allowed and "evaluation_strategy" in allowed:
        kw["evaluation_strategy"] = kw.pop("eval_strategy")
    if "warmup_ratio" not in allowed and "warmup_steps" in allowed:
        steps = math.ceil(len(train_ds) / (TRAIN_ARGS["per_device_train_batch_size"]
                                           * TRAIN_ARGS["gradient_accumulation_steps"]))
        kw["warmup_steps"] = int(kw.pop("warmup_ratio") * steps)
    dropped = [k for k in kw if k not in allowed]
    print("settings skipped (not supported by this transformers version):", dropped or "none")
    args = TrainingArguments(**{k: v for k, v in kw.items() if k in allowed})
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    start = time.time()
    trainer.train()
    train_seconds = time.time() - start
    best = trainer.state.best_model_checkpoint
    print(f"training done in {train_seconds/60:.1f} min; best checkpoint (lowest val loss): {best}")

    repo_id = f"{HF_USER}/{model_repo_name}"
    model.save_pretrained(f"adapter_{variant}")
    tok.save_pretrained(f"adapter_{variant}")
    try:
        model.push_to_hub(repo_id, token=token)
        tok.push_to_hub(repo_id, token=token)
        print("adapter published: https://huggingface.co/" + repo_id)
    except Exception as e:
        print("UPLOAD FAILED (adapter is saved locally in adapter_" + variant + "):", e)

    model = model.merge_and_unload().eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    tokens, tags = load_test_with_pandas()
    sentences = [" ".join(t) for t in tokens]
    golds = [bio_to_entities(t, g) for t, g in zip(tokens, tags)]
    prompts = [build_prompt(tok, s) for s in sentences]
    outputs = []
    torch.cuda.synchronize(); t0 = time.time()
    for b in range(0, len(prompts), 32):
        enc = tok(prompts[b:b + 32], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        outputs.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    torch.cuda.synchronize(); infer_seconds = time.time() - t0

    results = score(golds, outputs)
    print_table(results)
    with open(f"predictions_{variant}.jsonl", "w", encoding="utf-8") as f:
        for o in outputs:
            f.write(o.strip().replace("\n", " ") + "\n")
    with open(f"raw_{variant}.jsonl", "w", encoding="utf-8") as f:
        for i, o in enumerate(outputs):
            f.write(json.dumps({"idx": i, "raw": o}, ensure_ascii=False) + "\n")
    avg_tokens = sum(len(tok(s, add_special_tokens=False)["input_ids"]) for s in sentences) / len(sentences)
    info = {"variant": variant, "train_file": train_file, "model_repo": repo_id, "gpu": gpu,
            "seed": SEED, "lora": LORA, "train_args": TRAIN_ARGS, "max_len": MAX_LEN,
            "precision": "fp16 base, fp32 LoRA weights, fp16 mixed-precision training",
            "train_rows_used": len(train_ds), "train_minutes": train_seconds / 60,
            "best_checkpoint": best, "inference_seconds_test": infer_seconds,
            "avg_tokens_per_test_sentence": avg_tokens, "scores": results,
            "log_history": trainer.state.log_history}
    with open(f"run_info_{variant}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    upload_results([f"predictions_{variant}.jsonl", f"raw_{variant}.jsonl", f"run_info_{variant}.json"])
    del model, trainer
    gc.collect(); torch.cuda.empty_cache()
    return results
