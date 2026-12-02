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

## 10. Model families: 7-9B zero-shot and small-size SFT learnability (KQA val 100)

Setup for every run: prompt v4, statement-qualifier index built with the
model's own tokenizer, rule-derived inverses (`configs/rules/kqa_inverse.yaml`),
greedy decoding. Script: `scripts/run_family_night.sh`, logs in `logs/fam/`.

### 7-9B, no training (both T4s)

| family | model | KQA | "I don't know" | notes |
|---|---|---:|---:|---|
| Granite 4.1 | granite-4.1-8b | **64** | 12 | |
| Llama 3 | Llama-3.1-8B-Instruct | **64** | 12 | |
| Qwen3 | Qwen3-8B (thinking off) | 63 | 9 | |
| Qwen3.5 | Qwen3.5-9B | 56 | 29 | same as the 4B: size does not help |
| Qwen2.5 | Qwen2.5-7B-Instruct | 45 | 14 | skips the index on 22 questions |
| LFM2.5 | LFM2.5-8B-A1B | 3 | 29 | calls its native tool syntax instead of `<fact>` |

### ~3-4B, before and after the same SFT

Same 3,600 synthetic traces for every family (`utils/gen_kqa_synth.py`,
9 kinds incl. `inverse` / `inverse_hop`; only the chat template differs),
fresh LoRA r16 on all linear layers, 200 steps x 8, lr 1e-4, mask objects.

| model | zero-shot | SFT 200 | delta | Find (70) | FindAll (30) | no-fact answers | facts/q | train s/step |
|---|---:|---:|---:|---|---|---|---|---:|
| Qwen3.5-4B | 56 | 57 | +1 | 37 -> 40 | 19 -> 17 | 2 -> 3 | 4.6 -> 2.1 | 37 |
| Qwen3-4B-2507 | 48 | 57 | +9 | 34 -> 42 | 14 -> 15 | 18 -> 1 | 3.4 -> 2.6 | 16 |
| Qwen2.5-3B | 20 | 57 | +37 | 14 -> 38 | 6 -> 19 | 63 -> 2 | 1.5 -> 3.4 || 13 |
| Granite-4.1-3B | 47 | 53 | +6 | 34 -> 36 | 13 -> 17 | 66 -> 5 | 1.3 -> 2.1 || 13 |
| Llama-3.2-3B | 43 | 47 | +4 | 28 -> 33 | 15 -> 14 | 0 -> 0 | 4.2 -> 3.0 || 12 |
| LFM2.5-2.6B | 0 | 54 | +54 | 0 -> 39 | 0 -> 15 | 100 -> 3 | 0.0 -> 3.2 || 10 |

Reading (n=100, one standard error is about 5 points):

- After SFT the families end within 53-57: the comparison does not separate
  them. The zero-shot score does not predict the post-SFT one (Qwen2.5-3B 20 -> 57,
  LFM 0 -> 54).
- The synthetic data is the ceiling, not the model. Traces have 1-3 facts, and
  models that retrieved more zero-shot learn to retrieve less (Qwen3.5-4B
  4.6 -> 2.1 facts/question); FindAll questions do not improve for anyone.
- Granite-3B's zero-shot 47 is mostly choice guessing: 66 answers with no fact.
- LFM2.5 (both sizes) ignores the prompt format zero-shot but learns it fully
  in 200 steps.
- The LoRA module list used before (`q_proj ... down_proj`) covered 5% of
  LFM2.5's linear layers and 65% of Qwen3.5-4B's (no Gated DeltaNet
  projections). All runs here use `all-linear`.
- Dense models train 2.3x faster than Qwen3.5-4B on a T4 (16 vs 37 s/step) because
  Gated DeltaNet runs on the torch fallback.

Consequences: the next gain has to come from data (longer multi-step traces,
FindAll-style filtered questions, gold-program traces), and the family choice
can rest on the 8B ceiling plus training cost: Granite 4.1, Llama 3 and Qwen3
(dense) over Qwen3.5.

## 11. In-domain transfer of mix v3, counts, sentinel

### Mix v3 (27B correct traces) in-domain, Qwen3.5-4B, 100 questions each

| dataset | vanilla | mix v3 SFT 200 |
|---|---:|---:|
| KQA val | 56 | 72 |
| 2Wiki | 51 | 62 |
| Mintaka test | 47 | 45 (8 don't know) |
| WebQSP | 27 | 23 |
| CWQ | 29 | 26 (26 don't know) |

Gains only on Wikidata multi-hop. Mintaka is half of mix v3 and still does
not move: the model keeps reading ~9 facts/q and hitting the sentinel on 70/100,
consistent with Mintaka answers not being reachable by fact retrieval alone.

### KQA Count questions (`configs/samples/kqapro_val_count100_seed42.jsonl`)

6 choices per question, so chance is ~17%.

| model | acc | uses `<count>` | acc with / without `<count>` |
|---|---:|---:|---|
| Qwen3.5-4B zero-shot | 23 | 49 | 31 / 16 |
| Qwen3.5-4B synth | 20 | 70 | 21 / 17 |
| Qwen3.5-4B mix v3 | 20 | 79 | 22 / 14 |
| Qwen3-4B zero-shot | 21 | 59 | 24 / 17 |
| Qwen3-4B synth | 29 | 38 | 26 / 31 |
| Qwen3-4B mix v3 | 24 | 91 | 24 / 22 |

All near chance. The tool is used (mix v3 teaches "count directly", up to 91%),
but on the wrong (S, r): `<count> <video game> <instance of>`,
`<count> <ISNI> <is ISNI of>`. KQA counts are compositional (52/100 contain
and/or/comparison filters; "How many X are Y or Z"), while `<count>` returns
the fan-out of one (S, r). Class membership needs `<C> <has instance>`, which
the rules exclude. Counts need either set traces (enumerate, filter, count)
or a count over an inverse class relation; mix v3 count traces (Mintaka style,
single-relation) do not transfer.

### Sentinel (`<no further records>`) on KQA val 100

Fires in 31-52 questions per run; 100% of occurrences are re-requests of an
already retrieved (S, r) prefix, often mid-relation. After it the trained
model mostly moves to a new fact (mix v3 Qwen3-4B: 84 new fact / 22 answer /
25 sentinel again). Accuracy with a sentinel ~0.60 vs ~0.82 without. The
intended use (enumerate all objects, then sentinel) appears 0-2 times per run.

## 12. Qwen3-4B on Freebase (`qwen3fbwikiprops`) and SFT without Mintaka

New Freebase table for the Qwen3 vocabulary (same triples and parameters as
`qwen36fbwikiprops`). 100 questions per set, greedy, prompt_compact (KQA: v4 + inverses).

| model | KQA | WebQSP | CWQ |
|---|---:|---:|---:|
| Qwen3.5-4B zero-shot | 56 | 27 | 29 |
| Qwen3.5-4B mix v3 (200 steps) | 72 | 23 | 26 |
| Qwen3-4B-2507 zero-shot | 48 | 9 | 14 |
| Qwen3-4B mix v3 (200 steps) | 71 | 26 | 20 |
| Qwen3-4B no-Mintaka (2,813 rows, 1 epoch, 345 steps) | 63 | 25 | 24 |
| Qwen3-4B mix v3 full epoch (5,561 rows, 681 steps) | 70 | 27 | 24 |

Zero-shot Qwen3 under-retrieves on Freebase (WebQSP 3.1 facts/q, 100 tokens/q,
14 answers without facts; Qwen3.5 9.9 facts/q, 415 tokens/q). After SFT it
matches Qwen3.5 (6.5-7.5 facts/q). Dropping Mintaka costs 8 points on KQA and
leaves Freebase within noise (+4 CWQ, -1 WebQSP; ±~9 at n=100): Mintaka traces
help Wikidata-style questions even though Mintaka itself does not improve.

Full epoch on mix v3 (681 steps vs 200) gives KQA 70 / WebQSP 27 / CWQ 24:
within noise of the 200-step adapter (71 / 26 / 20). More of the same traces
does not lift Freebase; the bottleneck is data coverage, not training length.

## 13. WebQSP / CWQ error analysis (Qwen3-4B, mix v3 full epoch, 100 each)

Metric note: `correct` is exact set match. Hits (any predicted answer in gold):
WebQSP 55 (exact 27), CWQ 31 (exact 24). Stripping parenthetical title
suffixes changes nothing (naming mismatch is not a factor).

| category | WebQSP | CWQ |
|---|---:|---:|
| correct | 27 | 24 |
| partial (subset/mixed of gold) | 28 | 7 |
| gold never retrieved (incl. don't know) | 22 | 47 |
| gold retrieved, wrong answer picked | 11 | 10 |
| question entity never reached | 6 | 4 |
| no answer (max tokens) | 6 | 6 |

Causes seen in the traces:
- Ambiguous entity: when the first subject is a shared title (`Saint Michael (m/04b83lx)`),
  the model takes the first mid offered by the trie and never backtracks.
  CWQ 34 such questions, 27 wrong; WebQSP 10, all wrong.
- Junk relations: `type`, `name`, `notable for`, statistical CVTs (`trade balance`,
  `time required to start a business`, `g.*` values) are 16-27% of retrieved facts and
  cause the max-token cases.
- Answer granularity (WebQSP): year instead of the event entity (1995 vs
  1995 World Series), nationality instead of birthplace, CVT without the time
  qualifier (team in 2012), one object instead of the whole relation (WebQSP gold
  is usually all objects of one relation).
- Conjunctions (CWQ): "country bordering France in WET", "film with Idi Amin that
  Kim Richards appeared in" need enumerate-then-filter; the model takes the first
  object (same failure as KQA counts, section 11).
- The old gold-path traces (SFT_08B_EXPERIMENTS.md section 6) teach none of this:
  one fact per hop, then answer.

Planned fixes, cheapest first:
1. Decode-time relation blocklist (no training): wrap the Freebase index so
   `type`, `name`, `notable for` and statistical-series relations cannot be
   generated; re-evaluate the current adapter. Measures the budget lost to them.
2. Verified Freebase traces v2 from the RoG graphs, unlike the old path traces:
   disambiguation (probe wrong candidate, switch), full enumeration to the
   sentinel with all objects answered, enumerate-then-filter for conjunctions
   (same format also fixes KQA counts). 3-5k added to mix v3, retrain Qwen3-4B.
3. Index (longer term): readable disambiguation suffix instead of `(m/...)`,
   e.g. `Saint Michael (parish, Barbados)`; needs a table rebuild (~16 h each).
4. Paper: report Hits@1 and F1 next to exact match.

## 14. Entity disambiguation and entity tagging

### Question entities vs KB subjects (RoG q_entity, 100-question test samples, `qwen3fbwikiprops`)

| | WebQSP (100 entities) | CWQ (156 entities) |
|---|---:|---:|
| exact KB subject, unique | 28 | 77 |
| exact subject + same-title variants `(...)` / `(m/...)` | 62 | 64 |
| ...of which the bare title exists | 58 | 45 |
| only as a prefix of longer titles | 9 | 7 |
| not found | 10 | 15 |

- Most question entities exist; the bare Wikipedia title is usually the
  intended one, while the `(m/...)` variants are secondary Freebase topics
  (recordings, editions, duplicates). The model nevertheless often decodes an
  `(m/...)` variant first (section 13: CWQ 34 questions, 27 wrong).
- Not found = mention/label differs from the title: `United States of America` vs
  `United States`, `Portuguese Language` vs `Portuguese language`,
  `Saint Michael Parish`, `Allahu Akbar` (the anthem is `Allahu Akbar (anthem)`),
  `United States Dollar`. This is entity linking, not retrieval.
- Bug found and fixed: `KBResolver.text_path` (utils/build_path_sft.py) walked
  the trie greedily with the longest matching token and no backtracking, so it
  missed existing subjects (`Vienna` is `Vi`+`enna`, `Keyshia Cole`). With
  backtracking, found entities go from 69 to 90 (WebQSP) and 95 to 141 (CWQ).
  The old path-trace yields (39.5% / 34.7%) were partly this bug.

### Entity tagging as an SFT task

Gold entity links exist for every dataset in the mix:
- KQA Pro: program arguments (`Find(entity)`) are KB names, exact.
- WebQSP / CWQ: RoG `q_entity` names; link to the KB subject by checking which
  candidate (bare title, `(...)`, `(m/...)` variants, case variants) has facts
  matching the RoG `graph` edges of that entity. No MIDs needed (the original
  MID-annotated releases on HF need remote code; not used).
- 2Wiki: entities of the evidence triples; Mintaka: `questionEntity` with
  Wikidata ids and names.

Proposed formats (to test in this order):
1. Auxiliary task, no new tool: question -> `<entity> <KB subject> </entity>` per
   entity, constrained by the subject trie (the same trie, cut at the closing
   `>`). Mixed into SFT (e.g. 20%), then the trace starts from the tagged
   subjects. Cheap: thousands of examples from the train splits, no teacher.
2. Disambiguation step inside traces when a title is shared: read the
   `description` of the bare title, and if it does not fit, the next variant;
   built from the RoG graph (correct candidate known).
3. Optional tool `<candidates> Saint Michael` returning the variants with the
   first words of each description, if 1-2 are not enough.
Evaluation: entity accuracy (tagged subject == gold link) and the section 13
"ambiguous first entity" error count, before/after.

## 15. Qwen3-4B on 2Wiki with the Qwen3 Wikidata index

The Wikidata index for the Qwen3 vocabulary (table `qwen3`, about 233M rows, 100 GB, built from the same Wikidata facts file as `qwen36`) is complete. 2Wiki validation, the same 100 seed-42 questions as before, `prompt_compact`, greedy decoding:

| run | correct | don't know |
|---|---:|---:|
| Qwen3-4B zero-shot | 39 | 24 |
| Qwen3-4B mix v3, 200 steps | 62 | 5 |
| Qwen3-4B mix v3, full epoch | 60 | 6 |
| Qwen3-4B no-Mintaka, 1 epoch | 64 | 6 |
| Qwen3.5-4B zero-shot (reference) | 51 | – |
| Qwen3.5-4B mix v3, 200 steps (reference) | 62 | 7 |

As on Freebase, zero-shot Qwen3 is weaker than Qwen3.5 (it answers "don't know" often), but after SFT the two families are on par. Removing Mintaka from the mix does not hurt 2Wiki.

Configs: `configs/q3_2wiki_qwen3_4b_*.json`. Script: `scripts/run_qwen3_2wiki.sh`.

## 16. Freebase index clean-up: statistics

One pass over `ReFactX_freebase_facts.bz2` (`utils/kb_stats.py`, 48 min) plus the raw FastRDFStore dump.

- 921M facts, 80.4M subjects: 4.4M plain Wikipedia titles (153M facts), 46.7M `label (m/id)` (646M facts), 29.3M bare `m/id` (122M facts).
- About 55% of the facts (504M) come from Freebase meta and infrastructure properties: `type` (224M), `topic equivalent webpage` (60M), `name` (51M), `notable for` (31M, always pointing to an unnamed `g.` id), `prominent type` (31M), `authority.*` external ids (MusicBrainz, IMDb, Discogs, …, about 42M), `en` keys (6M), `type.content*`, `common.document`, `common.webpage`, `freebase.valuenotation`/`object_hints`, `common.image`, `common.licensed_object`.
- Nameless subjects (sample of 400): most are CVT/mediator nodes (`film.performance`, `music.track_contribution`, `education.education`, `award_nomination`, `place_lived`, `employment_tenure`, …) and must be kept; they are on many gold paths (`utils/gold_relation_usage.py`). The rest are infrastructure (`common.document` text blobs, `common.webpage`, `type.content`, `common.resource`).
- Notable types: 30.6M entities have one, 591 have two (e.g. Canonical Version + Musical Recording, Musical Artist + Musician). There are 1,447 distinct notable types, with readable names (Musical Recording 10.8M, ISBN 2.7M, Book 1.9M, TV Episode 1.4M, …).
- Richard Nixon: notable type `US President`; his 35+ `type` facts include `music.artist`, `film.actor`, `book.author` and many `base.*`/`user.*` types.
- Verbalization bug: names containing `>` break the `<S> <r> <O> .` format (251 relation names in the stats are fragments of such names).
