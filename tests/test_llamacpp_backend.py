"""llama.cpp backend: generation loop and placement options, without a GGUF file."""
import math

import numpy as np
import pytest
import torch

pytest.importorskip("llama_cpp")

from refactx.llamacpp_backend import LlamaCppModel, StopOnlyAfter, moe_override_patterns  # noqa: E402


class _FakeLlama:
    """Minimal stand-in for llama_cpp.Llama: logits favour token (last + 1) % V."""

    def __init__(self, n_vocab=8, n_ctx=64):
        self._n_vocab, self._n_ctx = n_vocab, n_ctx
        self.tokens = []
        self.n_tokens = 0
        self.input_ids = np.zeros(n_ctx, dtype=np.intc)

    def n_ctx(self):
        return self._n_ctx

    def token_eos(self):
        return self._n_vocab - 1

    def reset(self):
        self.tokens, self.n_tokens = [], 0

    def eval(self, tokens):
        self.tokens = self.tokens[: self.n_tokens] + list(tokens)
        self.input_ids[: len(self.tokens)] = self.tokens
        self.n_tokens = len(self.tokens)


def _model(n_vocab=8, recurrent=True):
    model = LlamaCppModel.__new__(LlamaCppModel)
    model.llm = _FakeLlama(n_vocab)
    model.n_vocab = n_vocab
    model._generator = torch.Generator().manual_seed(0)
    model._needs_full_reset = recurrent

    def _last_logits():
        logits = np.zeros(n_vocab, dtype=np.float32)
        logits[(model.llm.tokens[-1] + 1) % n_vocab] = 5.0
        return logits

    model._last_logits = _last_logits
    return model


def test_greedy_stops_at_eos():
    model = _model()
    assert model.generate([3], max_new_tokens=10, eos_token_id=7) == [4, 5, 6, 7]


def test_stops_on_any_of_several_eos_tokens():
    model = _model()  # e.g. Gemma: <eos> and <turn|>
    assert model.generate([3], max_new_tokens=10, eos_token_id=[7, 5]) == [4, 5]


def test_processor_masks_are_applied():
    model = _model()
    seen = []

    def only_token_2(input_ids, scores):
        seen.append(input_ids[0].tolist())
        mask = torch.full_like(scores, -math.inf)
        mask[:, 2] = 0
        return scores + mask

    out = model.generate([0], logits_processor=only_token_2, max_new_tokens=3, eos_token_id=7)
    assert out == [2, 2, 2]
    # the processor sees the full sequence (prompt + generated) every step
    assert seen == [[0], [0, 2], [0, 2, 2]]


def test_fully_masked_row_raises():
    model = _model()

    def nothing(input_ids, scores):
        return torch.full_like(scores, -math.inf)

    with pytest.raises(RuntimeError):
        model.generate([0], logits_processor=nothing, max_new_tokens=2)


def test_prefix_reuse_for_attention_models():
    model = _model(recurrent=False)
    model.generate([1, 2, 3], max_new_tokens=1, eos_token_id=7)
    model.generate([1, 2, 5], max_new_tokens=1, eos_token_id=7)
    assert model.llm.tokens[:3] == [1, 2, 5]


def test_moe_patterns():
    assert moe_override_patterns(cpu_moe=True) == [r"\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"]
    pats = moe_override_patterns(n_cpu_moe=2)
    assert len(pats) == 2 and pats[1].startswith(r"blk\.1\.")
    assert moe_override_patterns() == []
    spread = moe_override_patterns(n_cpu_moe=4, placement="spread", n_layer=40)
    assert [p.split("\\.")[1] for p in spread] == ["0", "10", "20", "30"]


def test_sampling_respects_mask_and_filters():
    model = _model(n_vocab=50)
    row = torch.randn(50)
    row[::2] = -math.inf  # masked by a constraint
    allowed = set(range(1, 50, 2))
    for _ in range(200):
        assert model._sample(row.clone(), 0.7, 0, 1.0, 0.0) in allowed
        assert model._sample(row.clone(), 0.7, 5, 0.8, 0.0) in allowed
    best = int(torch.argmax(row))
    assert model._sample(row.clone(), 0.7, 1, 1.0, 0.0) == best        # top_k=1 is greedy
    assert model._sample(row.clone(), 1.0, 0, 1e-6, 0.0) == best       # tiny top_p is greedy
    single = torch.full((50,), -math.inf)
    single[7] = 0.0
    assert model._sample(single, 0.7, 20, 0.8, 0.0) == 7
    with pytest.raises(RuntimeError):
        model._sample(torch.full((50,), -math.inf), 0.7, 20, 0.8, 0.0)


def test_stop_only_after_text():
    class Tok:
        def decode(self, ids):
            return "".join(chr(97 + int(i)) for i in ids)

    model = _model()
    # the prompt contains the text ("d"), which must not count: only generated tokens do
    proc = StopOnlyAfter(Tok(), "d", {7}, prompt_length=2)
    out = model.generate([3, 6], logits_processor=proc, max_new_tokens=12, eos_token_id=7)
    assert out == [0, 1, 2, 3, 4, 5, 6, 7]  # 7 masked right after 6, allowed after "d"
    only_stop = torch.full((1, 8), -math.inf)
    only_stop[0, 7] = 0.0
    assert torch.equal(proc(torch.tensor([[3, 6]]), only_stop), only_stop)
