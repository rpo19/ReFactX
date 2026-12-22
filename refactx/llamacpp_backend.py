"""llama.cpp backend for ReFactX constrained generation (via llama-cpp-python).

Runs GGUF models with layers split across the GPUs and system RAM, and applies
the same :class:`~refactx.generate.ConstrainedLogitsProcessor` used by the
HuggingFace path at every decode step.

Token ids are taken from the HuggingFace tokenizer (the prompt is tokenized with
it and the processor works on its ids), so the GGUF must share its vocabulary.
GGUFs converted from the same HF checkpoint do; :meth:`LlamaCppModel.check_tokenizer`
verifies it.

Placement (what does not fit on the GPUs stays in system RAM):

* ``n_gpu_layers``: number of layers on the GPUs (-1 = all); the rest run on CPU.
* ``tensor_split``: share of the offloaded part per GPU, e.g. ``[1, 1]``.
* ``override_tensor``: ``["regex=CPU", "regex=CUDA1", ...]``, like llama.cpp's
  ``-ot``; matching tensors are kept in that device's memory.
* ``cpu_moe`` / ``n_cpu_moe``: keep all MoE expert tensors (or those of N
  layers) in RAM, like ``--cpu-moe`` / ``--n-cpu-moe``.  With several GPUs use
  ``cpu_moe_placement="spread"`` (N layers evenly spaced) so that each GPU
  keeps a similar share of experts.  For MoE models this
  is usually the best split: attention and shared weights run on GPU and only
  the few active experts are read from RAM per token.

Usage::

    model = LlamaCppModel("Qwen3.6-35B-A3B-Q8_0.gguf", n_gpu_layers=-1,
                          n_cpu_moe=20, n_ctx=8192)
    processor = get_constrained_logits_processor(tokenizer, index, return_list=False)
    new_ids = model.generate(prompt_ids, logits_processor=processor,
                             max_new_tokens=1024, eos_token_id=tokenizer.eos_token_id)
"""
from __future__ import annotations

import ctypes
import os
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

import llama_cpp
from llama_cpp import Llama
from llama_cpp import _internals as _llama_internals

_SPLIT_MODES = {
    "none": llama_cpp.LLAMA_SPLIT_MODE_NONE,
    "layer": llama_cpp.LLAMA_SPLIT_MODE_LAYER,
    "row": llama_cpp.LLAMA_SPLIT_MODE_ROW,
}

_GGML_BACKEND_DEVICE_TYPE_CPU = 0


class _BuftOverride(ctypes.Structure):
    _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]


def _ggml_lib():
    lib_dir = os.path.join(os.path.dirname(llama_cpp.__file__), "lib")
    for name in ("libggml.so", "libggml.dylib", "ggml.dll"):
        path = os.path.join(lib_dir, name)
        if os.path.exists(path):
            lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            break
    else:
        raise RuntimeError(f"libggml not found in {lib_dir}")
    lib.ggml_backend_dev_by_name.argtypes = [ctypes.c_char_p]
    lib.ggml_backend_dev_by_name.restype = ctypes.c_void_p
    lib.ggml_backend_dev_by_type.argtypes = [ctypes.c_int]
    lib.ggml_backend_dev_by_type.restype = ctypes.c_void_p
    lib.ggml_backend_dev_buffer_type.argtypes = [ctypes.c_void_p]
    lib.ggml_backend_dev_buffer_type.restype = ctypes.c_void_p
    lib.ggml_backend_dev_count.argtypes = []
    lib.ggml_backend_dev_count.restype = ctypes.c_size_t
    lib.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
    lib.ggml_backend_dev_get.restype = ctypes.c_void_p
    lib.ggml_backend_dev_name.argtypes = [ctypes.c_void_p]
    lib.ggml_backend_dev_name.restype = ctypes.c_char_p
    return lib


def list_devices() -> list[str]:
    """Names of the ggml backend devices (e.g. ``['CUDA0', 'CUDA1', 'CPU']``)."""
    llama_cpp.llama_backend_init()
    lib = _ggml_lib()
    return [lib.ggml_backend_dev_name(lib.ggml_backend_dev_get(i)).decode()
            for i in range(lib.ggml_backend_dev_count())]


def moe_override_patterns(n_cpu_moe: Optional[int] = None, cpu_moe: bool = False,
                          placement: str = "first", n_layer: Optional[int] = None) -> list[str]:
    """``-ot`` patterns keeping MoE expert tensors in RAM.

    ``cpu_moe``: all layers (``--cpu-moe``).  ``n_cpu_moe=N``: N layers, either
    the first N (``placement="first"``, llama.cpp's ``--n-cpu-moe``) or N layers
    evenly spaced over ``n_layer`` (``placement="spread"``).  With a layer split
    over several GPUs, "first" leaves the GPU holding the last layers with all
    of their experts; "spread" keeps the GPUs balanced.
    """
    exps = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"
    if cpu_moe:
        return [exps + "=CPU"]
    if not n_cpu_moe:
        return []
    n_cpu_moe = int(n_cpu_moe)
    if placement == "first":
        layers = range(n_cpu_moe)
    elif placement == "spread":
        if not n_layer:
            raise ValueError("placement='spread' needs n_layer")
        n_cpu_moe = min(n_cpu_moe, n_layer)
        layers = sorted({int(i * n_layer / n_cpu_moe) for i in range(n_cpu_moe)})
    else:
        raise ValueError(f"unknown placement {placement!r} (first|spread)")
    return [rf"blk\.{i}{exps}=CPU" for i in layers]


def gguf_block_count(model_path: str) -> int:
    """``<arch>.block_count`` from a GGUF header (no weights are read)."""
    from gguf import GGUFReader  # pip install gguf
    reader = GGUFReader(model_path)
    for field in reader.fields.values():
        if field.name.endswith(".block_count"):
            return int(field.parts[field.data[0]][0])
    raise ValueError(f"no block_count in {model_path}")


def _build_overrides(specs: Iterable[str]):
    """``["regex=DEVICE", ...]`` -> NULL-terminated ``llama_model_tensor_buft_override`` array."""
    specs = list(specs)
    if not specs:
        return None
    llama_cpp.llama_backend_init()
    lib = _ggml_lib()
    entries = []
    for spec in specs:
        pattern, sep, device = spec.rpartition("=")
        if not sep or not pattern:
            raise ValueError(f"override_tensor entry must be 'regex=DEVICE', got {spec!r}")
        if device.upper() == "CPU":
            dev = lib.ggml_backend_dev_by_type(_GGML_BACKEND_DEVICE_TYPE_CPU)
        else:
            dev = lib.ggml_backend_dev_by_name(device.encode())
        if not dev:
            raise ValueError(f"unknown device {device!r}; available: {list_devices()}")
        buft = lib.ggml_backend_dev_buffer_type(dev)
        entries.append((pattern.encode(), buft))
    array = (_BuftOverride * (len(entries) + 1))()
    for i, (pattern, buft) in enumerate(entries):
        array[i].pattern = pattern
        array[i].buft = buft
    array[len(entries)].pattern = None
    array[len(entries)].buft = None
    # keep the pattern bytes alive with the array
    return array, [p for p, _ in entries]


class StopOnlyAfter:
    """Mask the stop tokens until ``text`` has been generated (e.g. ``</answer>``).

    For agentic models that end their turn after a ``<fact>``, waiting for a tool
    result: in ReFactX the retrieved fact is already in the text.  If a constraint
    leaves only stop tokens, the scores are returned unchanged.
    """

    def __init__(self, tokenizer, text: str, stop_ids, prompt_length: int):
        self.tokenizer, self.text = tokenizer, text
        self.stop_ids, self.prompt_length = sorted(stop_ids), prompt_length

    def __call__(self, input_ids, scores):
        if self.text in self.tokenizer.decode(input_ids[0, self.prompt_length:]):
            return scores
        masked = scores.clone()
        masked[:, self.stop_ids] = float("-inf")
        return masked if torch.isfinite(masked).any() else scores


class LlamaCppModel:
    """A GGUF model run by llama.cpp, generating with ReFactX logits processors."""

    def __init__(self, model_path: str, n_gpu_layers: int = -1, n_ctx: int = 8192,
                 n_batch: int = 512, n_ubatch: int = 512,
                 tensor_split: Optional[Sequence[float]] = None, main_gpu: int = 0,
                 split_mode: str = "layer", flash_attn: Optional[bool] = None,
                 n_threads: Optional[int] = None, n_threads_batch: Optional[int] = None,
                 override_tensor: Optional[Sequence[str]] = None,
                 cpu_moe: bool = False, n_cpu_moe: Optional[int] = None,
                 cpu_moe_placement: str = "first",
                 type_k: Optional[int] = None, type_v: Optional[int] = None,
                 use_mmap: bool = True, use_mlock: bool = False,
                 lora_path: Optional[str] = None, seed: int = 0,
                 verbose: bool = False, **llama_kwargs):
        model_path = os.path.expanduser(os.path.expandvars(model_path))
        if model_path.startswith("hf://"):
            # hf://<org>/<repo>/<file.gguf>: fetched into the HF hub cache
            from huggingface_hub import hf_hub_download
            org, repo, filename = model_path[len("hf://"):].split("/", 2)
            model_path = hf_hub_download(f"{org}/{repo}", filename)
        n_layer = (gguf_block_count(model_path)
                   if n_cpu_moe and cpu_moe_placement == "spread" else None)
        specs = list(override_tensor or []) + moe_override_patterns(
            n_cpu_moe, cpu_moe, cpu_moe_placement, n_layer)
        overrides = _build_overrides(specs)
        if n_threads is None:
            # physical cores are usually best for the CPU-side matmuls
            n_threads = max(1, (os.cpu_count() or 2) // 2)

        kwargs = dict(
            model_path=model_path, n_gpu_layers=n_gpu_layers, n_ctx=n_ctx,
            n_batch=n_batch, n_ubatch=n_ubatch, main_gpu=main_gpu,
            split_mode=_SPLIT_MODES[split_mode], n_threads=n_threads,
            n_threads_batch=n_threads_batch or n_threads, use_mmap=use_mmap,
            use_mlock=use_mlock, lora_path=lora_path, seed=seed, verbose=verbose,
            logits_all=False, **llama_kwargs,
        )
        if tensor_split is not None:
            kwargs["tensor_split"] = list(tensor_split)
        if flash_attn is not None:
            kwargs["flash_attn"] = flash_attn
        if type_k is not None:
            kwargs["type_k"] = type_k
        if type_v is not None:
            kwargs["type_v"] = type_v

        # llama-cpp-python does not expose tensor_buft_overrides: set the field
        # on the params struct right before the model is loaded.
        original_init = _llama_internals.LlamaModel.__init__

        def _init_with_overrides(model_self, *args, **kw):
            params = kw.get("params")
            if overrides is not None and params is not None:
                params.tensor_buft_overrides = ctypes.cast(overrides[0], ctypes.c_void_p)
            original_init(model_self, *args, **kw)

        _llama_internals.LlamaModel.__init__ = _init_with_overrides
        try:
            self.llm = Llama(**kwargs)
        finally:
            _llama_internals.LlamaModel.__init__ = original_init
        self._overrides = overrides  # must outlive the model
        self.override_tensor = specs
        self.n_vocab = self.llm.n_vocab()
        self.device = torch.device("cpu")  # where prompts/scores live for the processor
        self._generator = torch.Generator().manual_seed(seed)
        self._needs_full_reset = bool(getattr(self.llm, "_is_recurrent", False)
                                      or getattr(self.llm, "_is_hybrid", False))

    def eval(self):
        """No-op, for code written against HF models (``model.eval()``)."""
        return self

    # ------------------------------------------------------------------

    def check_tokenizer(self, tokenizer, texts: Optional[Sequence[str]] = None) -> None:
        """Raise if the HF tokenizer and the GGUF vocabulary disagree on ids."""
        texts = texts or [
            "<fact> Barack Obama | spouse | Michelle Obama </fact>\n",
            "Who wrote 'Pride and Prejudice'? <answer>\n[\"Jane Austen\"]",
            " Città, naïve café — 東京 ✓",
        ]
        for text in texts:
            hf_ids = tokenizer.encode(text, add_special_tokens=False)
            gg_ids = self.llm.tokenize(text.encode(), add_bos=False, special=True)
            if hf_ids != gg_ids:
                raise ValueError(
                    "HF tokenizer and GGUF vocabulary disagree on "
                    f"{text!r}: {hf_ids[:12]} vs {gg_ids[:12]}")
        max_id = max(tokenizer.get_vocab().values())
        if max_id >= self.n_vocab:
            raise ValueError(f"tokenizer id {max_id} >= GGUF n_vocab {self.n_vocab}")

    def _eval_prompt(self, prompt_ids: list[int]) -> None:
        llm = self.llm
        if self._needs_full_reset or llm.n_tokens == 0:
            llm.reset()
            llm.eval(prompt_ids)
            return
        # attention-only models: reuse the KV cache of the common prefix
        cached = llm.input_ids[: llm.n_tokens].tolist()
        keep = 0
        for a, b in zip(cached, prompt_ids):
            if a != b:
                break
            keep += 1
        keep = min(keep, len(prompt_ids) - 1)  # re-eval >= 1 token to get logits
        llm.n_tokens = keep
        llm.eval(prompt_ids[keep:])

    def _last_logits(self) -> np.ndarray:
        ptr = llama_cpp.llama_get_logits_ith(self.llm._ctx.ctx, -1)
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()

    def _sample(self, row: torch.Tensor, temperature, top_k, top_p, min_p) -> int:
        """HF-equivalent temperature -> top-k -> top-p -> min-p sampling.

        Only the top-k (or the finite) candidates are sorted: sorting the full
        vocabulary every step (as HF's warpers do) costs tens of ms on CPU.
        """
        row = row.float()
        if top_k and top_k < row.numel():
            vals, idx = torch.topk(row, top_k)
        else:
            finite = torch.isfinite(row).nonzero().squeeze(1)
            vals, order = torch.sort(row[finite], descending=True)
            idx = finite[order]
        keep = torch.isfinite(vals)
        vals, idx = vals[keep], idx[keep]
        if vals.numel() == 0:
            raise RuntimeError("all tokens were masked by the logits processors")
        if temperature and temperature != 1.0:
            vals = vals / temperature
        probs = torch.softmax(vals, dim=-1)
        if top_p is not None and top_p < 1.0:
            before = torch.cumsum(probs, 0) - probs
            probs = torch.where(before < top_p, probs, torch.zeros_like(probs))
            probs = probs / probs.sum()
        if min_p:
            probs = torch.where(probs >= min_p * probs[0], probs, torch.zeros_like(probs))
            probs = probs / probs.sum()
        choice = int(torch.multinomial(probs, 1, generator=self._generator))
        return int(idx[choice])

    def generate(self, prompt_ids: Sequence[int], logits_processor=None,
                 max_new_tokens: int = 1024, eos_token_id=None,
                 do_sample: bool = False, temperature: float = 1.0, top_k: int = 0,
                 top_p: float = 1.0, min_p: float = 0.0,
                 repetition_penalty: float = 1.0, **_ignored) -> list[int]:
        """Generate token ids after ``prompt_ids`` (the EOS token is included if hit).

        ``logits_processor`` is a HF-style callable (or list of them) taking
        ``(input_ids[1, seq], scores[1, vocab])``, e.g. ReFactX's
        ``ConstrainedLogitsProcessor``.  Extra HF generation keys
        (``pad_token_id``, ``use_cache``, ...) are accepted and ignored.
        """
        prompt_ids = [int(t) for t in prompt_ids]
        if eos_token_id is None:
            eos = {self.llm.token_eos()}
        elif isinstance(eos_token_id, int):
            eos = {eos_token_id}
        else:
            eos = set(eos_token_id)
        if logits_processor is None:
            processors = []
        elif callable(logits_processor) and not isinstance(logits_processor, list):
            processors = [logits_processor]
        else:
            processors = list(logits_processor)
        if repetition_penalty and repetition_penalty != 1.0:
            from transformers import RepetitionPenaltyLogitsProcessor
            processors = [RepetitionPenaltyLogitsProcessor(repetition_penalty)] + processors

        n_ctx = self.llm.n_ctx()
        if len(prompt_ids) >= n_ctx:
            raise ValueError(f"prompt ({len(prompt_ids)} tokens) does not fit n_ctx={n_ctx}")
        max_new_tokens = min(max_new_tokens, n_ctx - len(prompt_ids))

        self._eval_prompt(prompt_ids)
        sequence = list(prompt_ids)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            scores = torch.from_numpy(self._last_logits()).unsqueeze(0)
            if processors:
                input_ids = torch.tensor([sequence], dtype=torch.long)
                for proc in processors:
                    scores = proc(input_ids, scores)
            row = scores[0]
            if do_sample:
                token = self._sample(row, temperature, top_k, top_p, min_p)
            else:
                token = int(torch.argmax(row))
                if not torch.isfinite(row[token]):
                    raise RuntimeError("all tokens were masked by the logits processors")
            sequence.append(token)
            generated.append(token)
            if token in eos:
                break
            self.llm.eval([token])
        return generated
