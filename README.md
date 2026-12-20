# Hindi Named Entity Extraction as JSON with a Small Open Model

> **Draft.** Every `TODO` needs a real decision or a measured number. Remove this line before submitting.

**Author:** Kaushal Kumar
**Resume:** https://drive.google.com/file/d/1QSmgNfpfBi6I0woWgsyWanGUI3Oap9Qt/view?usp=sharing
**Model repo:** https://huggingface.co/kausthik/qwen3-1.7b-hindi-ner-lora (ablation: https://huggingface.co/kausthik/qwen3-1.7b-hindi-ner-lora-unfiltered)
**Code:** https://github.com/kausthik/hindi-ner-qwen3
**Dataset repo:** https://huggingface.co/datasets/kausthik/naamapadam-hi-ner-json

## 1. Summary

TODO: write this last, in 3 to 4 sentences: the task, the main result with its confidence interval, and whether the gain is larger than the noise.

## 2. Task

Fine-tune an open-weight model with fewer than 2B parameters to extract person (PER), organisation (ORG) and location (LOC) names from Hindi sentences. The model returns JSON in this form:

```json
{"entities": [{"text": "...", "type": "LOC"}]}
```

A sentence with no entities returns `{"entities": []}`.

## 3. Dataset

Source: [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam), config `hi`, licence CC0.

| Split | Rows (assignment) | Rows (my count) | Labels |
|---|---|---|---|
| train | 985,787 | 985,787 | Machine-generated, projected from English |
| validation | 13,460 | 13,460 | Machine-generated, projected from English |
| test | 867 | 867 | Hand-labelled by native speakers |

Gold entities in the test split, from the scorer: 790 PER, 525 ORG, 614 LOC, 1,929 in total.

### 3.1 Dataset card compared with the actual data

TODO: list anything that does not match, with evidence.

### 3.2 Label errors found

The train labels were made by running an English NER model on the English side of a parallel corpus and copying its labels onto the Hindi words through word alignment. Each kind of error below follows from a step in that process. Examples are real rows from the train split (from `cleaning_examples.json`); counts are rows caught by each rule in section 3.4, out of 962,612 rows after step 1.

| Error type | Cause | Example (wrong label in bold) | Rows caught |
|---|---|---|---|
| Hindi function word attached to a name | Alignment links an English word ("the", "of") or a neighbouring word to a Hindi postposition | **एंटनी ने** as PER; **के गौटिंगेन विश्वविद्यालय** as ORG; **के राष्ट्रीय कार्य** as ORG | 16,294 |
| Punctuation, digits or other-script text inside a name | Alignment puts a label on brackets, commas or untranslated text | **النبطية ) , जिसे** as LOC | 30,332 |
| Label spread over many words | Alignment stretches one English name across a long Hindi phrase | **प्रजनन अनुसंधान संस्थान में प्रजनन हारमोनों पर** as ORG; a whole clause marked LOC | 8,856 |
| Broken tag order | Hindi word order differs from English ("Reserve Bank of **India**" vs "**भारतीय** रिजर्व बैंक"), so an `I-` tag lands with no `B-` before it | `I-ORG B-ORG I-ORG` | 3,102 |
| Very short or very long sentences | Fragments and run-on sentences from the parallel corpus; long ones also carry many doubtful labels (केंद्र and राज्य tagged ORG in a 70-word sentence) | | 33,531 |
| Missed names and names missing a word | The English model missed the name, or alignment skipped a Hindi word | (cannot be detected by rules) | not measured |

**Rule I corrected after reading its output.** The first version of the punctuation rule removed any name containing a token without letters. Reading the removed rows showed that it also removed correct names written with initials, such as **डी . बी . भोसले** (D. B. Bhosale), which are common in Indian news. I changed the rule to allow a "." inside a name (not at its start or end). This kept 6,699 more rows (clean pool 863,798 → 870,497); a few hundred long names with initials are now removed by the length rule instead (8,188 → 8,856).

**Known false alarm.** In **सिवान के .** (K. Sivan), "के" is the initial K., not the postposition, but the function-word rule removes the row. This case is rare and was left as a limitation.

### 3.3 Duplicates and overlap

Code: `data_prep.py` (`run_step1()`). Counts are from `step1_stats.json`.

**How two sentences were judged to be the same:** the words are joined with single spaces and normalised (Unicode NFC, whitespace collapsed, ends trimmed), and the resulting texts must be equal. Tags are ignored for overlap between splits, because a test sentence in training is leakage whatever its labels. Inside train, the tags are also compared, to tell exact copies apart from conflicting labels.

| Check | Found | Action taken |
|---|---|---|
| Extra copies inside train | 22,615 rows | Exact copies (same words, same tags): one copy kept |
| Extra copies inside validation | 5 rows | None (reported only) |
| Extra copies inside test | 3 rows | None; test is never changed. These sentences are scored more than once |
| Train and test overlap | 16 unique sentences (20 train rows) | All 20 rows removed from train |
| Train and validation overlap | 559 unique sentences (670 train rows) | All 670 rows removed from train |
| Validation and test overlap | **357 unique sentences** | All 357 rows removed from validation |

**Main finding:** 357 of the 864 unique test sentences (about 41%) also appear in the validation split. Selecting a checkpoint on the original validation set would therefore have partly selected it on test sentences. These rows were removed from validation before training.

**Priority between splits:** test is never changed; validation loses its test overlaps; train loses its test and validation overlaps. Validation sentences were removed from train rather than the other way round because train is large (and only a small sample is used), while validation is needed intact for checkpoint selection.

**Repeated sentences inside train with different tags** (after removing overlaps):

| Case | Rule | Rows removed |
|---|---|---|
| Same words, same tags | Keep one copy | 22,479 |
| Same words, different tags, one version more common | Keep one copy of the majority version | 4 |
| Same words, different tags, tie | Remove all copies, since there is no way to tell which is right | 2 |

Conflicting labels for the same sentence were rare: only 6 rows were involved. A majority vote can still keep a wrong label if the labelling model made the same mistake more than once; this is a limitation.

**Result of step 1:**

| Split | Rows before | Removed | Rows after |
|---|---|---|---|
| train | 985,787 | 23,175 (20 test + 670 validation + 22,479 copies + 4 + 2 conflicts) | 962,612 |
| validation | 13,460 | 357 | 13,103 |
| test | 867 | 0 | 867 |

### 3.4 Cleaning rules

Code: `data_prep.py` (`run_step2()`), version 3. Rules are checked in this order on the 962,612 train rows left after step 1; the first rule a row fails removes it, so each removed row is counted once. Rows are removed, not fixed or re-weighted: with 870,497 rows passing, there is far more clean data than a free GPU can train on, so removing a doubtful row costs nothing.

| # | Rule: remove the row if... | Why | Rows removed | Rows left |
|---|---|---|---|---|
| 1 | the sentence has fewer than 4 or more than 60 tokens | Fragments and run-ons from the parallel corpus; long rows are also slow to train | 33,531 | 929,081 |
| 2 | an `I-X` tag follows anything other than `B-X` or `I-X` | Broken tag order from alignment | 3,102 | 925,979 |
| 3 | a name starts or ends with a Hindi function word (ने, में, का, की, के, को, से, पर, और, है, ... 26 words) | Function word wrongly included in the name | 16,294 | 909,685 |
| 4 | a name contains a token with no letters (a "." between other words is allowed) | Punctuation, digits or brackets labelled as part of a name | 30,332 | 879,353 |
| 5 | a name is longer than 6 words | Label spread over a phrase | 8,856 | 870,497 |
| | **Total removed** | | **92,115** | **870,497** |

### 3.5 Final training set

- **Number of rows:** 10,000 for training. A free T4 GPU cannot train on 870,000 rows in the time available, and a small model learns the output format and the common patterns from a few thousand clean examples; more rows mainly add training time. 10,000 rows is about one epoch in roughly an hour on one T4.
- **How rows were sampled:** uniformly at random, seed 42, from the 870,497 rows that passed every rule.
- **Ablation set:** 10,000 rows drawn the same way (seed 42) from the 962,612 rows after step 1, **without** the label rules. Overlap with test and validation is still removed, so only the label filtering differs.
- **Validation set for checkpoint selection:** 500 rows drawn at random (seed 42) from the 13,103 validation rows left after removing the test overlap. Used for validation loss only.
- How BIO tags were converted to JSON: with the same rules as the scorer (section 7.1): `B-` starts a name, `I-` of the same type continues it, `O` or the end of the sentence closes it, and an `I-` of a different type starts a new name. Words are joined with a single space.

## 4. Model

- Model id: `Qwen/Qwen3-1.7B`
- Parameter count, from the model card: 1.7B (TODO: confirm the exact wording on the card)
- Licence: Apache 2.0, which allows research use
- Why I chose it:
  - **No access approval needed.** I limited the choice to models without gated licences so that no time was lost waiting for approval. This ruled out Gemma 3 and Llama 3.2.
  - **Largest of the remaining options.** Among Qwen3-0.6B, Qwen2.5-1.5B-Instruct, Qwen3.5-0.8B and Qwen3-1.7B, it is the biggest and newest standard model, so I expect the best Hindi understanding.
  - **Strong at following instructions and producing JSON.** This matters most for the baseline, where any broken JSON counts as a miss.
  - **Stable.** Qwen3.5-0.8B has a larger vocabulary that may handle Hindi more efficiently, but its new hybrid design is less tested with free-GPU training libraries. With a short deadline I chose the well-tested option.
  - **Accepted trade-off.** It is the slowest of the four to train and run on a free T4 GPU, but it fits in memory with LoRA.
  - **Tokenizer.** Qwen3-1.7B shares its tokenizer with Qwen3-0.6B and Qwen2.5, so choosing among those three does not change Hindi token efficiency. TODO: add the measured numbers below and compare with Qwen3.5-0.8B.
  - **Thinking mode.** Qwen3 can write its reasoning before answering. I turn this off (`enable_thinking=False`) so that the output is only the JSON.

Tokenizer comparison on the same Hindi sentences:

| Model | Average tokens per sentence |
|---|---|
| TODO | TODO |

## 5. Baseline

Code: `baseline.py` (`run_baseline()`), scored with `scorer.py`.

- **Prompt type:** few-shot, with an instruction followed by 3 solved examples. Small models follow an output format much better when they see it, so a few-shot prompt gives a fair baseline rather than one that fails only on format.
- **Number of examples:** at most 5 was the limit, because every example is added to every prompt and makes each of the 867 runs longer. 3 were enough to cover every rule.
- **What the examples cover:** one example for each rule the model must learn:

| # | Sentence | Answer | Covers |
|---|---|---|---|
| 1 | सुनील कुमार कल नई दिल्ली से मुंबई गए । | सुनील कुमार/PER, नई दिल्ली/LOC, मुंबई/LOC | PER and LOC, multi-word names |
| 2 | भारतीय रिजर्व बैंक ने ब्याज दरों में कोई बदलाव नहीं किया । | भारतीय रिजर्व बैंक/ORG | ORG, multi-word name |
| 3 | बारिश के कारण आज स्कूल बंद रहे । | `{"entities": []}` | sentence with no entities |

- **Where the examples come from:** written by hand, not taken from the dataset. The train labels are machine-generated and can be wrong, and a wrong label in the prompt would teach the model a wrong rule. Hand-written examples have correct labels. The code checks that none of them appears in the test split.
- **Instruction:**

  > Extract named entities from the Hindi sentence. Entity types: PER (person), ORG (organisation), LOC (location). Write each entity exactly as it appears in the sentence. Follow the format of the examples. If there are no entities, answer {"entities": []}. Reply with only the JSON, nothing else.

- **Prompt layout:** a chat with the instruction as the system message, each example as a user message (sentence) followed by an assistant message (JSON answer), and the test sentence as the last user message.
- **Generation settings:**

| Setting | Value | Reason |
|---|---|---|
| Decoding | Greedy (`do_sample=False`) | Same input gives the same output, so the score is reproducible; each sentence has one correct answer, so randomness adds noise and more broken JSON without benefit |
| Maximum answer length | 256 new tokens | Fits about 12 entities; 8 of 867 baseline answers hit the limit |
| Group (batch) size | 32 sentences | Speed only; it does not change the answers. Drop to 16 if the GPU runs out of memory |
| Thinking mode | Off (`enable_thinking=False`) | The model writes only the JSON |
| Numeric precision | fp16 | The free T4 GPU does not support bf16 |
| GPU | NVIDIA Tesla T4, 16 GB (Kaggle "GPU T4 x2"; the code uses one of the two GPUs) | |
| Inference time, whole test split | 818 s (about 13.6 min) at batch size 32 | |
- Saving outputs: the raw model output is saved exactly as generated and is only tidied inside the scorer. This keeps the invalid-output rate honest, keeps the model's real answers in `predictions.jsonl` for re-scoring with another scorer, and keeps the real mistakes available for error analysis.

## 6. Fine-tuning

Code: `train.py` (version 5), function `run()`. The same code trains the main model (`train_clean.jsonl`) and the ablation model (`train_unfiltered.jsonl`).

| Setting | Value | Reason |
|---|---|---|
| Method | LoRA (PEFT), base weights frozen | Full fine-tuning of 1.7B parameters does not fit a 16 GB T4 with optimizer states; LoRA trains 17,432,576 parameters (1.00% of 1,738,007,552) |
| LoRA rank, alpha, dropout | r = 16, alpha = 32, dropout = 0.05 | A common starting point; the task (copying names and labelling three types) is narrow, so a small rank is enough |
| Target modules | q, k, v, o, gate, up, down projections | Adapting attention and MLP layers lets the model change both what it attends to and what it outputs |
| Learning rate and schedule | 2e-4, cosine decay, 3% warmup | Usual range for LoRA; warmup avoids large early updates |
| Batch size | 2 sentences per step x 8 accumulation steps = 16 per update | 8 and then 4 per step ran out of GPU memory (see section 8) |
| Epochs and steps | 1 epoch, 623 updates over 9,958 rows | One pass over 10,000 clean rows fits the time budget; more passes risk memorising noisy labels |
| What the loss is computed on | Only the JSON answer tokens; prompt tokens are masked (label -100) | The model should learn to produce the answer, not to repeat the prompt |
| Maximum length | 512 tokens (prompt + answer) | 42 of 10,000 training rows and 9 of 500 validation rows were longer and were skipped |
| Prompt | Zero-shot: the baseline instruction without the few-shot examples, Qwen chat format, thinking mode off | After fine-tuning the format is learned, so examples are not needed; the same prompt is used at test time |
| Numeric precision | Base model in fp16; LoRA weights in fp32; fp16 mixed-precision training with loss scaling | The T4 has no bf16 support; keeping the small trainable weights in fp32 avoids fp16 rounding in the optimizer |
| Memory savers | Gradient checkpointing, one GPU of the two | Checkpointing recomputes activations instead of storing them; one GPU keeps the setup simple |
| Seed | 42 | |
| GPU | NVIDIA Tesla T4 (16 GB), Kaggle | |
| Training time | Clean run: 55.1 min for 623 updates (about 0.19 updates per second). Ablation run: TODO | |

**Checkpoint selection (validation data only):** validation loss is measured every 100 updates on the 500-row validation sample (test overlaps removed beforehand); checkpoints are saved at the same steps, and the checkpoint with the lowest validation loss is loaded at the end. The test split is not used until the chosen model is final.

**Training and validation loss:**

| Step | Training loss | Validation loss |
|---|---|---|
| 100 | 0.0697 | 0.0837 |
| 200 | 0.0580 | 0.0729 |
| 300 | 0.0579 | 0.0761 |
| 400 | 0.0489 | 0.0697 |
| 500 | 0.0478 | 0.0663 |
| 600 | 0.0483 | 0.0656 |
| 623 (end) | 0.0534 | **0.0656** (lowest; chosen) |

## 7. Evaluation

### 7.1 Scoring rules

All scores come from `scorer.py`. The same scorer is used for the baseline and the fine-tuned model.

- **Gold entities:** built from the hand-made BIO tags. `B-` starts a name, `I-` of the same type continues it, and `O` or the end of the sentence closes it. An `I-` tag whose type differs from the open name starts a new name.
- **What counts as a match:** a prediction is correct only when both the text and the type equal a gold entity after normalisation. There is no partial credit.
- **Text normalisation:** applied to both gold and predicted text. Unicode NFC (so Hindi letters that look the same are stored the same way), any run of whitespace collapsed to one space, and spaces at the ends removed. Nothing else.
- **Repeated entities in one sentence:** each sentence becomes a map of (text, type) to count. Correct = the smaller of the predicted count and the gold count. For example, if gold has भारत/LOC twice and the model predicts it once, that is 1 correct and 1 missed.
- **Invalid outputs:** an output is valid only if, after removing spaces at the ends, it parses as JSON of the form `{"entities": [...]}`, where every item has a string `text` and a `type` of exactly PER, ORG or LOC. Anything else is invalid, including extra text around the JSON, code fences, or an unknown type such as `PERSON`. If even one item is wrong, the whole output is invalid. An invalid output counts as predicting nothing, so all of that sentence's gold entities count as missed. The share of invalid outputs is reported separately.
- **Totals:** correct, predicted and gold counts are added over all test sentences first, and precision, recall and F1 are calculated once from the totals. I did not average per-sentence scores, because that gives a sentence with one entity the same weight as a sentence with ten, and sentences with no entities would give 0 ÷ 0.
- **Overall score:** the counts for PER, ORG and LOC are added, then precision, recall and F1 are calculated (micro average).
- **Division by zero:** any 0 ÷ 0 (for example, precision for a type the model never predicts) is set to 0.
- **Partial matches:** a prediction such as टाटा for the gold entity टाटा कंपनी is counted twice against the model, once as a wrong prediction (lowering precision) and once as a missed entity (lowering recall). This is standard for exact-match scoring.
- **Variance method:** TODO (to be decided).

### 7.2 Results on the test split

| Type | Baseline P | Baseline R | Baseline F1 | Fine-tuned P | Fine-tuned R | Fine-tuned F1 |
|---|---|---|---|---|---|---|
| PER | 0.573 | 0.537 | 0.554 | 0.806 | 0.776 | 0.790 |
| ORG | 0.464 | 0.408 | 0.434 | 0.666 | 0.733 | 0.698 |
| LOC | 0.422 | 0.528 | 0.469 | 0.757 | 0.806 | 0.781 |
| Overall | 0.489 | 0.499 | 0.494 | 0.749 | 0.774 | **0.761** |

Counts behind the scores (correct / predicted / gold). Baseline: PER 424 / 740 / 790, ORG 214 / 461 / 525, LOC 324 / 768 / 614, overall 962 / 1,969 / 1,929. Fine-tuned: PER 613 / 761 / 790, ORG 385 / 578 / 525, LOC 495 / 654 / 614, overall 1,493 / 1,993 / 1,929.

| | Baseline | Fine-tuned |
|---|---|---|
| Invalid JSON outputs | 146 / 867 (16.8%) | 9 / 867 (1.0%) |
| Answers that hit the 256-token limit | 8 / 867 | not counted in the fine-tuned run |

First observations from the baseline outputs (to be checked in the error analysis):
- Common nouns labelled as people, such as एक गवाह ("a witness") and वकील ("lawyer") as PER.
- Ordinary words labelled as locations, such as दर्शक ("audience") and फिल्म ("film") as LOC.
- Long phrases returned as one entity, such as a whole clause about a 2017 election labelled LOC.
- The baseline predicts more LOC entities than exist (768 predicted against 614 gold), which explains its low LOC precision.

### 7.3 Variance

- Method: TODO
- Intervals or per-seed scores: TODO
- Is the gain larger than the noise? TODO

### 7.4 Ablation

- The one thing changed: TODO
- What stayed the same: TODO

| Version | Overall F1 |
|---|---|
| TODO | TODO |

What it shows: TODO

### 7.5 Error analysis

Number of mistakes read (minimum 30): TODO

| Kind of mistake | Count | Example | Likely fix |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

### 7.6 Cost

- Average tokens per Hindi test sentence: TODO
- Inference time over the whole test split: TODO
- GPU used: TODO

## 8. What did not work

- **Dataset loading script no longer supported.** `load_dataset("ai4bharat/naamapadam", "hi")` failed with `RuntimeError: Dataset scripts are no longer supported, but found naamapadam.py`, because recent versions of the `datasets` library no longer run loading scripts. Loading the `refs/convert/parquet` revision with config `hi` also failed (`BuilderConfig 'hi' not found`), because the parquet copy stores each language as a folder. Fix: list the files in `refs/convert/parquet` and load the `hi/` parquet files for each split directly (`load_naamapadam()` in `scorer.py`).
- **Library version clash on Kaggle.** Importing `datasets` failed inside `pyarrow`. After `pip install -U datasets` (which also updated `pyarrow`), the error `pyarrow.lib.Array size changed, may indicate binary incompatibility` appeared because the old `pyarrow` was still loaded. Fix: restart the kernel after installing, and do not re-run the install.
- **Workspace without dataset access.** The assistant's workspace could not reach Hugging Face, so all data loading and model runs were done on Kaggle.
- **peft and torchao clash.** The newest `peft` refused to load with Kaggle's preinstalled `torchao` 0.10.0 (`ImportError: Found an incompatible version of torchao`). `torchao` is not needed here, so it was uninstalled.
- **TrainingArguments names differ between transformers versions.** The training call failed on an unexpected keyword. The script now checks which settings the installed version accepts and renames or reports them.
- **Out of GPU memory.** With 8 and then 4 sentences per step, training stopped with `CUDA out of memory`: the loss is computed on the full vocabulary (about 152,000 tokens) for every position, which for 8 sentences of 512 tokens needs about 2.3 GB at once. Fix: 2 sentences per step with 8 accumulation steps (still 16 per update), gradient checkpointing switched on directly on the model, and `expandable_segments` to reduce fragmentation.
- **Slow row access with the new `datasets` library.** The first version of the cleaning step read rows one at a time from the dataset object and did not finish in 20 minutes; reading the columns straight from Arrow into Python lists made the whole step take about 20 seconds.
- TODO: anything else from training and evaluation.

## 9. What I would do next

- With one more week: TODO
- With a bigger GPU: TODO

## 10. How to reproduce

TODO: exact commands to get the test scores from the published adapter.

## 11. Resources used

- Dataset: [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam)
- AI assistance: Claude (Anthropic), used for planning and for structuring and drafting this report. TODO: add any other use, such as code.
- TODO: tutorials, notebooks, papers and libraries

## Decision log (working notes)

| Date | Decision | Reason |
|---|---|---|
| 18 Dec | Model: `Qwen/Qwen3-1.7B` (tokenizer numbers still to be added) | Apache 2.0; stable in fp16 on T4; good at following instructions and producing JSON |
| 19 Dec | Baseline: few-shot with 3 hand-written examples (PER+LOC multi-word, ORG multi-word, no entities), checked not in test | Covers every type, multi-word names and the empty answer; hand-written labels are correct, unlike train labels; using test examples would be leakage |
| 19 Dec | Baseline decoding: greedy, max 256 new tokens, batch 32, thinking off, fp16 | Reproducible scores; enough room for long answers; batch size affects speed only; T4 has no bf16 |
| 19 Dec | Load the dataset from the parquet copy (`refs/convert/parquet`, `hi/` files) | Newer `datasets` no longer runs the dataset's loading script |
| 19 Dec | Score with exact match on text and type, after NFC and whitespace normalisation | Clear rule that is easy to state and reproduce |
| 19 Dec | Duplicates: per-sentence counts, correct = smaller count | A name repeated in gold can be matched at most as many times as it appears |
| 19 Dec | Any malformed output = whole output invalid = no predictions; invalid share reported | The assignment requires exactly this JSON; strict and simple to defend |
| 19 Dec | Add counts over all sentences, then compute P/R/F1; overall = micro average | Per-sentence averaging weights sentences unequally and creates 0 ÷ 0 cases |
| 19 Dec | Division by zero gives 0 | Avoids crashes; a type the model never predicts gets 0 |
| 19 Dec | Save raw outputs unchanged; normalise only in the scorer | Honest invalid rate, re-scorable predictions, real mistakes for error analysis |
| 19 Dec | Overlap = same words after normalisation; tags ignored between splits | A test sentence in training is leakage whatever its labels |
| 19 Dec | Remove test overlaps from validation; remove test and validation overlaps from train; never change test | Keeps each evaluation split untouched by the split it checks; train is large, so the loss is negligible |
| 19 Dec | Inside train: keep one exact copy; keep the majority version of conflicting labels; drop ties | Same input with two answers gives contradictory training signal; ties cannot be resolved automatically |
| 20 Dec | Five label-error rules; rows removed, not fixed | 870,497 rows still pass, far more than can be trained on, so removing doubtful rows is cheap |
| 20 Dec | Allow "." inside names in the punctuation rule (version 3) | Reading the removed rows showed correct names with initials (डी . बी . भोसले) being removed; the fix kept 6,699 rows |
| 20 Dec | Train on 10,000 rows; ablation on 10,000 unfiltered rows; validate on 500 rows | Fits the free GPU and the deadline; same size isolates the effect of filtering |
| 20 Dec | LoRA r=16, alpha=32 on all projections, lr 2e-4, 1 epoch, fp16 with fp32 LoRA weights | Fits a T4; T4 has no bf16; narrow task |
| 20 Dec | Batch 2 x 8 accumulation after out-of-memory at 8 and 4 | Same 16 rows per update with a much lower memory peak |
| 20 Dec | Choose checkpoint by lowest validation loss on 500 validation rows | Test must not be used for selection |
