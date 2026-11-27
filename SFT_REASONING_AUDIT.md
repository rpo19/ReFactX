# Audit of SFT_REASONING_EVAL.md

Scope: check the claims in `SFT_REASONING_EVAL.md` against the raw logs and the
training data, and note what the 30-sample numbers can and cannot support.
Datasets of interest: KQA Pro, 2Wiki, WebQSP, CWQ (GrailQA dropped from focus).

## 1. Table numbers vs raw logs

The four reasoning rows match their logs (`logs/reason30_*.out.0`):

| Model | KQA | GrailQA | WebQSP | CWQ |
|---|---:|---:|---:|---:|
| think_inside | 23.3 | 6.7 | 6.7 | 20.0 |
| think_outside | 20.0 | 20.0 | 10.0 | 26.7 |
| nothink | 20.0 | 3.3 | 13.3 | 20.0 |

The **baseline row does not come from one controlled run**:

| Column | Source in doc | Actual log | Adapter used |
|---|---|---|---|
| KQA 33.3 | `think_small_maskobject_kqa` | 33.3 | `kg_trace_maskobjects/ckpt-100`, thinking on |
| GrailQA 20.0 | `maskabl_maskobjects_grail` | 20.0 | `kg_trace_maskobjects/ckpt-100`, greedy |
| WebQSP 16.7 | `think_small_maskobject_webqsp` | 16.7 | `kg_trace_maskobjects/ckpt-100`, thinking on |
| CWQ 30.0 | `maskabl_maskobjects_cwq` | 30.0 | `kg_trace_maskobjects/ckpt-100`, greedy |

Problems this creates:

- The baseline mixes greedy and thinking-sampled runs (KQA/WebQSP thinking,
  GrailQA/CWQ greedy). Thinking-sampled GrailQA is 13.3 and CWQ is 20.0 for the
  same adapter, not 20.0 and 30.0.
- The baseline adapter is `kg_trace_maskobjects/ckpt-100`, but the reasoning
  adapters were trained from `sft_output_08b_combined/checkpoint-100`
  (`configs/sft_config_qwen35_08b_reason_*.json`, `adapter` field). So the
  comparison is **not** parent-matched. "Reasoning does not help" is therefore
  not a controlled conclusion.
- Decoding: reasoning runs use thinking + sampling (T=0.6, top_p 0.95, top_k 20).
  Thinking is only one factor; the sampled-vs-greedy difference is not isolated.

## 2. Sample size

All comparisons use 30 questions. With p≈0.2, the standard error is ≈7 points,
so differences of 3–10 points (the size of most gaps in the table) are noise.
Example: GrailQA "20.0 vs 3.3" is 6 vs 1 correct answers.

## 3. Training data defects (reasoning templates)

Source: `logs/reasoning_templates_v2/*.jsonl`, built by
`utils/build_reasoning_traces_v2.py`.

1. **Plan sentence bug (think_tools_outside):** plan text is built as
   `", then ".join(["retrieve ...", "then retrieve ..."])`, producing
   "then then retrieve". 905 / 1,869 traces contain it.
2. **Content-free plan:** the thinking block says only
   "The question asks for the answer. I'll first retrieve …". It contains no
   question-specific reasoning. The "reasoning" is a relation list, not reasoning.
3. **Answer not supported by the trace:** in all three files, about 18% of traces
   (≈280–330 each) give an answer string that does not appear in the facts or
   counts the same trace retrieves. Example (nothink, `base` question
   "duration of The Brothers Bloom"): the trace retrieves `113 minute`, then
   answers `"The Chronicles of Narnia: The Voyage of the Dawn Treader"`. The model
   is trained to emit answers it never retrieved.
4. **Teacher scratch notes leak into `full_trace`:** the `api_reasoning` field is
   the DeepSeek notes ("Need output JSON only. … Could include instance …"). The
   templated targets do not use it, but the `full_trace` fields do, and any
   reuse of those fields is contaminated.
5. **Tool-type mismatch:** `full_trace` has `Called relations(...)` /
   `Called search(...)` text from the old teacher; the template targets use
   `<fact>`/`<count>` only. Inconsistent with the tool syntax the model sees.

Defects 1 and 3 mean some of the training signal is wrong, not merely weak.

## 4. What this implies

- The reasoning experiment as run does not test "does reasoning help". It tests
  "does training on noisy, partly-wrong templated reasoning hurt", with a
  non-matched baseline and n=30.
- Reasoning SFT should be redone only after the data is fixed (filter
  answer-consistent traces, remove the "then then" bug, drop the content-free
  plan) and with a parent-matched control.

## 5. Next steps (see main report)

- 100-question evals per dataset with one adapter lineage (in progress:
  `configs/eval100_*.json`, logs in `logs/eval100/`).
- Fixed reasoning data + matched control, then evaluate on the same 100 IDs.
- Bigger lever: gold-program traces from KQA Pro (KoPL) and gold graphs from
  RoG (already used by `utils/build_path_sft.py`) give verified supervision with
  no API cost.

## 6. Results after fixing the templates (n=100, greedy, same IDs)

Parent-matched ablation (`scripts/run_reason3_ablation.sh`), both adapters
trained from `sft_output_08b_combined/checkpoint-100`, 100 steps, mask-objects:

| Dataset | Plain control (no narration) | No-think reasoning |
|---|---:|---:|
| KQA Pro | 40% | 32% |
| 2Wiki | 43% | 22% |
| WebQSP | 15% | 7% |
| CWQ | 15% | 10% |

Reference points on the same sets (different parents, so not matched):
combined ckpt-100 gives 2Wiki 49%, CWQ 16%; clean ckpt-200 gives WebQSP 16%;
the mask-object adapter gives KQA 43%.

Conclusion: the narration hurts on all four datasets. The fixed templates
did not change that.

## 7. Gold-program KQA traces (`utils/kqa_gold_traces.py`)

Each KQA train program is executed over `kb.json`; a trace is kept only if its
answer matches gold. Only single linear chains from one `Find` are supported,
which is 2,332 of 94,376 train programs (about 2.5%). Main blockers: multi-`Find`
programs and `FindAll`/`Filter`.

Adapter from `combined/checkpoint-100` on these 2,332 traces, 100 steps,
mask-objects (`scripts/run_kqa_gold.sh`): KQA 100-question accuracy **34%**,
below the plain control (40%) and the mask-object adapter (43%). Training loss
fell to 0.08, so the model mainly memorised the narrow pattern.

## 8. Model selection: vanilla Qwen3.5 4B and 9B (100-ID sets)

No adapter, greedy, 1024 tokens, same prompts and budgets as the HPC runs
(angular prompt, budget 12; KQA teacher prompt, budget 8). Configs
`configs/sel100_{4b,9b}_*.json`, script `scripts/run_model_selection.sh`.

| model | KQA | 2Wiki | WebQSP | CWQ |
|---|---:|---:|---:|---:|
| 0.8B SFT (eval100 baseline) | 43 | 49 | 16 | 16 |
| 4B vanilla | **49** | 51 | **27** | **29** |
| 9B vanilla | 45 | **54** | 21 | 22 |

Paired on the same questions (only-4B correct / only-9B correct): WebQSP 10/4,
CWQ 11/4, KQA 12/8, 2Wiki 8/11. None of these is significant at n=100 (the
largest, CWQ, is p≈0.12 on a sign test), so 9B is not better than 4B here.
Union of the two models: WebQSP 31, CWQ 33, KQA 57, 2Wiki 62.

Error classes (`utils/analyze_eval100_errors.py`): on WebQSP/CWQ about 60% of
failures are missing_gold for both sizes (the right fact is never retrieved),
so a larger model does not fix retrieval. On KQA, no_answer is 39% (4B) and
47% (9B): the model gives up with "I don't know" on qualifier and attribute
questions (cost, start time of an award, visa numbers) after using the budget
of 8 on neighbouring facts.

Recommendation: train the 4B. It is as good as or better than 9B, fits on one
T4, and runs about 1.4x faster per question.

## 9. KQA index: statement qualifiers and rule-derived inverses (Qwen3.5-4B, greedy)

Flat qualifier triples `<S> <r (q)> <v>` lose which statement a qualifier
belongs to for about 90% of qualified statements. The statement format
`<S | r | O> <q> <v>` keeps it (`utils/prep_kqa_pro.py --qualifier-format
statement`). Inverse relations `<O> <is r of> <S>` are derived in memory at
load time from `configs/rules/kqa_inverse.yaml` (`refactx/rules.py`, 278
relations with average fan-in <= 2, 136k facts, nothing stored).

| setup | 100-ID KQA | named entity (Find) | described entity (FindAll) | 200 qualifier q. |
|---|---:|---:|---:|---:|
| prompt v1, flat index | 49 | 39/72 | 10/28 | |
| prompt v2, flat index | 46 | | | 36.5 |
| prompt v3, statement index | 47 | 36/72 | 11/28 | 41.0 |
| prompt v3, statement, synthetic SFT 300 steps | 47 | 35/72 | 12/28 | (pending) |
| **prompt v4, statement + inverse rules** | **56** | 37/72 | **19/28** | |

The inverse relations are used in 68 of 100 traces. The 200 qualifier
questions (`configs/samples/kqapro_val_qual200_seed42.jsonl`, disjoint from
the 100) show +4.5 for the statement format. Synthetic SFT (21k
memreason-style traces, `utils/gen_kqa_synth.py`) teaches the format but not
accuracy: its questions always name the subject, while the failures are
mostly about reaching an entity described by its values.

Beam search with the own implementation (4 beams, 4B) does not help: WebQSP
28 vs 27 greedy, CWQ 22 vs 29.
