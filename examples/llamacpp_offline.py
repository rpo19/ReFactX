"""ReFactX constrained generation with a GGUF model through llama.cpp.

The model is split between the GPUs and system RAM, so models larger than the
total VRAM run (e.g. Qwen3.6-35B-A3B Q8_0 on 2x T4 with ``--n-cpu-moe``).

Prerequisites: llama-cpp-python built with CUDA, e.g.::

    CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75" pip install llama-cpp-python

Run::

    python examples/llamacpp_offline.py \
        --gguf hf://ggml-org/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q8_0.gguf \
        --tokenizer Qwen/Qwen3.6-35B-A3B --n-cpu-moe 16 \
        --tablename qwen36 \
        --question "Who directed Slumdog Millionaire?"

The index defaults to ``BASE_INDEX_PATH`` from ``.env`` (postgres) plus ``--tablename``;
``--index`` also accepts a triples text file (e.g. indexes/simple_index.txt.gz).
"""
import argparse
import os
import time

from dotenv import load_dotenv
from transformers import AutoTokenizer

import refactx
from refactx.llamacpp_backend import LlamaCppModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", required=True, help="GGUF path or hf://org/repo/file.gguf")
    parser.add_argument("--tokenizer", required=True, help="HF tokenizer with the same vocabulary")
    parser.add_argument("--index", default=None, help="index file / postgres URL (default: BASE_INDEX_PATH)")
    parser.add_argument("--tablename", default=None, help="index table, e.g. qwen36")
    parser.add_argument("--question", default="Who directed Slumdog Millionaire?")
    parser.add_argument("--prompt-template", default="prompts/prompt_compact.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--tensor-split", default=None, help="e.g. 1,1")
    parser.add_argument("--n-cpu-moe", type=int, default=None)
    parser.add_argument("--cpu-moe-placement", default="spread", choices=["first", "spread"])
    parser.add_argument("--cpu-moe", action="store_true")
    parser.add_argument("-ot", "--override-tensor", action="append", default=[])
    parser.add_argument("--n-ctx", type=int, default=8192)
    parser.add_argument("--unconstrained", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    t0 = time.perf_counter()
    model = LlamaCppModel(
        args.gguf, n_gpu_layers=args.n_gpu_layers, n_ctx=args.n_ctx,
        tensor_split=[float(x) for x in args.tensor_split.split(",")] if args.tensor_split else None,
        n_cpu_moe=args.n_cpu_moe, cpu_moe=args.cpu_moe,
        cpu_moe_placement=args.cpu_moe_placement,
        override_tensor=args.override_tensor, verbose=args.verbose,
    )
    model.check_tokenizer(tokenizer)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    processor = None
    if not args.unconstrained:
        index_path = args.index or os.environ["BASE_INDEX_PATH"]
        if args.tablename:
            index_path += ("&" if "?" in index_path else "?") + f"tablename={args.tablename}"
        kwargs = {} if index_path.startswith(("postgres://", "postgresql://")) else {"tokenizer": tokenizer}
        index = refactx.load_index(index_path, **kwargs)
        index.set_tokenizer(tokenizer)
        processor = refactx.get_constrained_logits_processor(
            tokenizer, index, return_list=False, eot="</fact>\n")

    template = refactx.load_prompt(args.prompt_template)
    prompt = refactx.apply_prompt_template(tokenizer, template, args.question,
                                           enable_thinking=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    t0 = time.perf_counter()
    new_ids = model.generate(prompt_ids, logits_processor=processor,
                             max_new_tokens=args.max_new_tokens,
                             eos_token_id=tokenizer.eos_token_id)
    seconds = time.perf_counter() - t0
    print(tokenizer.decode(new_ids, skip_special_tokens=True))
    print(f"--- {len(new_ids)} tokens in {seconds:.1f}s ({len(new_ids) / seconds:.1f} tok/s)")
    if processor is not None:
        state = refactx.get_constrained_states()[0, 0]
        print("facts:", [tokenizer.decode(t) for t in state.generated_triples])


if __name__ == "__main__":
    main()
