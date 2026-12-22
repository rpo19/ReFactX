# llama.cpp backend (GPU + system RAM)

Runs ReFactX constrained generation on GGUF models through llama-cpp-python, so
models bigger than the total VRAM can run with part of the weights in system RAM.
The constraint logic is unchanged: `refactx/llamacpp_backend.py` calls the same
`ConstrainedLogitsProcessor` as the HF path at every decode step.

## Setup

```bash
bash scripts/setup_llamacpp_env.sh          # conda env `refactx_llama`, CUDA build of llama-cpp-python
# CUDA_ARCH=80 for A100, 90 for H100; CUDA_VERSION must not exceed the driver's (nvidia-smi)
```

The script sets `LD_LIBRARY_PATH=$CONDA_PREFIX/lib` for the env (otherwise the
system libstdc++ is picked up and `import llama_cpp` fails). When calling the
env's python directly, export it yourself:

```bash
E=/opt/conda/envs/refactx_llama; export LD_LIBRARY_PATH=$E/lib
```

The Postgres index is read from `.env` (`BASE_INDEX_PATH`) like the HF path.

## Run

Eval harness: add `"backend": "llama_cpp"` and a `llama_cpp` block to any eval config.
`model_name` is still needed: it provides the HF tokenizer and chat template.

```json
"backend": "llama_cpp",
"llama_cpp": {
  "model_path": "hf://ggml-org/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q8_0.gguf",
  "n_gpu_layers": -1,
  "tensor_split": [1, 1],
  "n_cpu_moe": 10,
  "cpu_moe_placement": "spread",
  "n_ctx": 8192
}
```

```bash
$E/bin/python utils/eval.py --config configs/llamacpp_prelim100_mintaka_qwen36_35b3_q8.json --flush
```

Single question: `examples/llamacpp_offline.py --gguf ... --tokenizer ... --tablename qwen36 --question ...`.

## Tokenizer-independent index (byte walk)

Set `"index_tokenizer"` in the config to the tokenizer the index was built with, or
`"auto"` to read it from the `.pkl` metadata. If it differs from the model's
tokenizer, the index (and `index_rules`) are built with it and wrapped in
`refactx.bytewalk.ByteWalkIndex`, which walks the trie in bytes with the model's tokens.
No re-indexing per model is needed. Example: `configs/llamacpp_kqa100_qwen36_35b3_q8_bytewalk.json`
(Qwen3-built KQA index, Qwen3.6 model). `utils/verify_bytewalk.py --base qwen3_4b_2507 --native qwen36`:
100% of native tokens allowed, counts equal on 90% of steps, 1.1 ms per step vs 0.02 ms native.

KQA Pro val (`kqapro_val_100_seed42`, prompt `teacher_v4`, inverse rules, max 8 tool calls,
greedy), Qwen3.6-35B-A3B Q8_0 via llama.cpp on 2x T4 + RAM:

| index | correct | don't know | answered acc. | s/question |
|---|---:|---:|---:|---:|
| Qwen3-4B-built index, byte walk* | 64 | 21 | 81% | 16.1 |
| native Qwen3.6 index | 65 | 21 | 82% | 15.5 |

70/100 outputs identical; 63 questions correct in both. Same set, same prompt, HF zero-shot:
Qwen3-8B 63, Llama-3.1-8B 64, Qwen3.5-9B 56. Best SFT 4B: 72.

Other ~30B models, same set and settings (Q8_0, llama.cpp, 2x T4 + RAM):

| model | type | correct | don't know | answered acc. | s/question |
|---|---|---:|---:|---:|---:|
| Llama-3.3-70B-Instruct (Q4_K_M, 46/80 layers on GPU) | dense | 77 | 13 | 89% | 123 |
| Qwen3-Next-80B-A3B-Instruct (Q4_K_M, `n_cpu_moe` 28) | MoE, 3B active | 65 | 17 | 78% | 17 |
| Nemotron-3.5-Bolt-74B-A9B (UD-Q3_K_XL, byte walk)* | MoE, 9B active | 61 | 25 | 81% | 16 |
| Llama-3.3-Nemotron-Super-49B-v1.5 (Q4_K_M, 64/80 layers on GPU, `/no_think`) | dense (pruned 70B) | 52 | 25 | 69% | 110 |
| Qwen3.6-35B-A3B | MoE, 3B active | 65 | 21 | 82% | 15 |
| Qwen3.6-27B | dense | 65 | 27 | 89% | 55 |
| Qwen3.8-27B | dense | 63 | 30 | 90% | 60 |
| Qwen3-30B-A3B-Instruct-2507 | MoE, 3B active | 62 | 23 | 81% | 9 |
| granite-4.1-30b | dense | 54 | 32 | 79% | 37 |
| Muse-Glimmer-30B (low reasoning, `stop_only_after`, `thinking_end_pattern`, byte walk) | dense | 56 | 39 | 92% | 89 |
| gemma-4-26B-A4B-it (byte walk)* | MoE, 4B active | 31 | 25 | 41% | 24 |

Gemma does not follow the prompt format zero-shot (its own tool-call markup, 33/100 hit
`max_new_tokens`, 27 never open a `<fact>`). Its config sets `"not_stop_tokens": ["<|tool_response>"]`:
the llama.cpp path stops on the tokenizer eos plus the `generation_config` eos list, minus these.

Muse-Glimmer-30B is not run like the others. With reasoning skipped (`assistant_prefix` ` to=user<|message|>`)
it never retrieves a fact (0/100 correct). With `Reasoning strength: low` it ends its turn after the first
`<fact>`, as if waiting for a tool result; `"stop_only_after": "</answer>"` masks the stop tokens until then.
It also retrieves facts while reasoning (9/100 questions) and retrieves them again in the answer;
`"thinking_end_pattern": "<|eom|><|start|>assistant to=user<|message|>"` clears the duplicate cache at
that switch (the decoder default is `</think>`). Without it, deduplication made Muse loop and give up (52).
Before the byte-walk fix below it scored 55, helped by the duplicates.
**Fixed: duplicate facts with the byte walk.** Visited facts were matched on model tokens, but the walk allows
every token split of a text, so a fact already generated could be generated again with another split.
`ByteWalkIndex.visited_counts` now matches them on bytes (`tests/test_bytewalk.py`).
Runs marked * used the bug. Answers (of 100) with a repeated fact: Muse 22, Qwen3.6-35B (byte walk) 12, Gemma 9,
Bolt 9; 0 in every native-index run. Repeats use up `max_tool_calls`: 18 of Muse's 40 "don't know" contain one.


## Placement options (`llama_cpp` block)

| key | meaning |
|---|---|
| `model_path` | local GGUF, or `hf://org/repo/file.gguf` (downloaded to the HF cache) |
| `n_gpu_layers` | layers on GPU (-1 = all); the rest run on CPU from RAM. Use this for dense models |
| `tensor_split` | share of offloaded layers per GPU, e.g. `[1, 1]` |
| `n_cpu_moe`, `cpu_moe_placement` | MoE: keep the expert tensors of N layers in RAM. `"spread"` picks N evenly spaced layers (keeps multi-GPU layer splits balanced); `"first"` is llama.cpp's `--n-cpu-moe` |
| `cpu_moe` | all experts in RAM (`--cpu-moe`) |
| `override_tensor` | raw llama.cpp `-ot` rules, e.g. `["blk\\.(3[0-9])\\.ffn_.*_exps=CPU"]`; devices: `CPU`, `CUDA0`, `CUDA1`, … |
| `n_ctx`, `n_batch`, `n_ubatch`, `flash_attn`, `type_k`/`type_v`, `n_threads`, `lora_path` | passed to `llama_cpp.Llama` |

For MoE models, keeping experts in RAM and everything else on the GPUs works
better than splitting whole layers, because each token reads only the active experts.
Start with `cpu_moe: true`, then lower `n_cpu_moe` until the GPUs are almost full.
The loader prints per-device buffer sizes with `"verbose": true`.

## Limits

- `batch_size` 1, `num_beams` 1 (greedy or sampling). `own_beam` and `adapter_path` are HF-only.
  For a LoRA, convert it to GGUF (`convert_lora_to_gguf.py`) and set `lora_path`.
- The GGUF must share the HF tokenizer's vocabulary. This is checked at load time (`check_tokenizer`).
- Hybrid/recurrent models (Qwen3.5/3.6) re-evaluate the whole prompt per question.
  Attention-only models reuse the KV cache of the common prompt prefix.
- Quantized weights change close-call tokens. Qwen3.5-0.8B Q8_0 vs HF fp16 gave identical
  outputs on 3/5 smoke questions; the other 2 diverged at a near-tie token.

## Measured (2x T4 15 GB, 94 GB RAM)

| model | placement | VRAM per GPU | speed |
|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | all on GPU | <1 GB | ~100 tok/s (HF fp16 on the same questions: 3-4x slower) |
| Qwen3.6-35B-A3B Q8_0 (36.9 GB) | `n_cpu_moe` 16 spread | 10.6 / 11.0 GB | 14.6 tok/s constrained |
| Qwen3.6-35B-A3B Q8_0 | `n_cpu_moe` 12 spread | 12.2 / 12.7 GB | 15.1 constrained, 16.0 free |
| Qwen3.6-35B-A3B Q8_0 | `n_cpu_moe` 10 spread | 13.0 / 13.5 GB | 16.0 constrained, 16.6 free |

With sampling (T 0.7, top-p 0.8, top-k 20) the 35B runs at 13-17 tok/s. The sampler sorts only the
top-k candidates; HF's warpers sort the full 248k vocabulary on CPU (33 ms/step) and halved throughput.

Behaviour (not a backend issue): on 3 of 5 Mintaka smoke questions the vanilla 35B kept
enumerating valid facts (60-80 cast-member facts) until `max_new_tokens`. `max_tool_calls`
in the config bounds this.

`n_cpu_moe: 20` with `placement: first` runs out of memory on CUDA1: all expert-bearing layers land on the second GPU.
