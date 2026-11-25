"""Constrained beam search with one state per beam (no HF state reordering).

Hugging Face beam search reorders the batch and then calls our logits processor,
which then has to permute every per-beam state at every step. Here the beam loop
owns the beams: each beam keeps its own ReFactX state, a state is copied only when
its parent is extended by more than one child, and only the KV cache is reordered
(``DynamicCache.reorder_cache``, a GPU index select).

Batch size 1 (one question). Returns the best finished hypothesis.
"""
from __future__ import annotations

import math

import torch


def constrained_beam_search(model, processor, prompt_ids, num_beams, max_new_tokens,
                            eos_id, length_penalty=1.0):
    """Return ``(generated_ids, state, hit_max)`` for the best beam.

    ``processor`` is a constrained processor built with ``num_beams=1``; its root
    state (``processor.states[0][0]``) is consumed by this search.
    """
    device = next(model.parameters()).device
    prompt = list(prompt_ids)
    root = processor.states[0][0]
    if root.first_call():
        root.input_ids = list(prompt)

    # Pass an explicit attention mask like generate() does: without it the attention
    # kernel differs slightly in fp16 and near-tie tokens can flip.
    attn = torch.ones((1, len(prompt)), dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prompt], device=device),
                    attention_mask=attn, use_cache=True)
    cache = out.past_key_values
    logits = out.logits[:, -1, :].float()
    vocab = logits.shape[-1]

    beams = [{'gen': [], 'score': 0.0, 'state': root}]
    finished = []  # (normalised score, generated ids, state snapshot)

    for _step in range(max_new_tokens):
        rows = logits.clone()
        for b, beam in enumerate(beams):
            processor.apply_row(beam['state'], prompt + beam['gen'], rows[b])
        logp = torch.log_softmax(rows, dim=-1)
        base = torch.tensor([beam['score'] for beam in beams], device=device,
                            dtype=logp.dtype).unsqueeze(1)
        totals = (logp + base).reshape(-1)
        # Stable descending sort: on ties the lower index comes first, as argmax does
        # in generate(). torch.topk does not guarantee this for fp16 logits.
        order = torch.sort(totals, descending=True, stable=True).indices[:2 * num_beams]
        top_idx = order.tolist()
        top_val = totals[order].tolist()

        chosen = []  # (parent index, token, score)
        for rank, (val, idx) in enumerate(zip(top_val, top_idx)):
            if not math.isfinite(val):
                continue
            b, t = divmod(idx, vocab)
            if t == eos_id:
                # As in Hugging Face beam search: an eos only finishes a hypothesis
                # when it ranks among the top num_beams candidates.
                if rank >= num_beams:
                    continue
                gen = beams[b]['gen']
                norm = val / (max(1, len(gen) + 1) ** length_penalty)
                # Snapshot: the parent state may still be extended in place below.
                finished.append((norm, list(gen), beams[b]['state'].dump()))
            elif len(chosen) < num_beams:
                chosen.append((b, t, val))
            if len(finished) >= num_beams and len(chosen) >= num_beams:
                break
        if len(finished) >= num_beams or not chosen:
            break

        parents = [b for b, _t, _v in chosen]
        remaining = {}
        for b in parents:
            remaining[b] = remaining.get(b, 0) + 1
        new_beams = []
        for b, t, val in chosen:
            parent = beams[b]
            remaining[b] -= 1
            # Copy while other children still need the parent; the last child takes it.
            state = parent['state'].dump() if remaining[b] > 0 else parent['state']
            state.update(t)
            new_beams.append({'gen': parent['gen'] + [t], 'score': val, 'state': state})
        beams = new_beams

        cache.reorder_cache(torch.tensor(parents, device=device))
        nxt = torch.tensor([[beam['gen'][-1]] for beam in beams], device=device)
        attn = torch.cat([attn[parents], torch.ones((len(beams), 1), dtype=torch.long, device=device)], dim=1)
        with torch.no_grad():
            out = model(input_ids=nxt, attention_mask=attn, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :].float()

    if not finished:
        for beam in beams:
            norm = beam['score'] / (max(1, len(beam['gen'])) ** length_penalty)
            finished.append((norm, list(beam['gen']), beam['state']))
    best = max(finished, key=lambda item: item[0])
    _norm, gen, state = best
    return gen, state, len(gen) >= max_new_tokens
