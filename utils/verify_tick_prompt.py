import math, re, sys, yaml, torch
sys.path.insert(0, '.')
from transformers import AutoTokenizer
import refactx
from refactx.rules import build_rules_index
from refactx.tick import TickSpanGeneration, tick_label_index, tick_qualifier_index
from refactx.generate import PatternConstrainedState
from refactx.index import DictIndex

tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B-Instruct-2507')
T = '/workspace/data/kqa_pro/tick/kqa_pro_triples_tick.txt.gz'
index = refactx.load_index('/workspace/data/kqa_pro/kqapro_qwen3_4b_2507_tick.pkl', tokenizer=tok)
index.set_tokenizer(tok)
index = build_rules_index(index, T, 'configs/rules/kqa_inverse.yaml', tok, fact_format='tick')
labels, _ = tick_label_index(T, tok)
qual = tick_qualifier_index(T, tok)
V = len(tok)

def new_state():
    st = PatternConstrainedState(tokenizer=tok, cache_index=DictIndex(), subtree_cache=DictIndex())
    return st

def run_span(state, span):
    gen = TickSpanGeneration(state, tok, 0, index, labels, qual_index=qual)
    seq, produced = [], ''
    # feed the span as the decoder would: greedy over the target text, token by token
    target = span
    while not gen.done:
        mask = torch.full((1, V), -math.inf)
        gen.constrain(seq, mask, 0)
        if gen.done:
            break
        ok = [int(i) for i in (mask[0] == 0).nonzero()]
        cur = tok.decode(seq)
        rest = target[len(cur):]
        # follow the natural tokenization of the rest when it is allowed
        best = None
        nat = tok.encode(rest, add_special_tokens=False)
        if nat and nat[0] in ok:
            best = nat[0]
        for t in ([] if best is not None else ok):
            s = tok.decode([t])
            if s and rest.startswith(s) and (best is None or len(s) > len(tok.decode([best]))):
                best = t
        if best is None:
            if len(ok) == 1:  # forced text (sentinel, count)
                best = ok[0]
            else:
                return False, cur, [tok.decode([t]) for t in ok[:15]]
        seq.append(best)
    return True, tok.decode(seq), None

for name in sys.argv[1:]:
    content = yaml.safe_load(open(name))[0]['content']
    for ex in content.split('## Example')[1:]:
        state = new_state()
        for span in re.findall(r'`([^`\n]+)`', ex):
            ok, out, alts = run_span(state, span + '`')
            flag = 'OK ' if ok and out == span + '`' else 'BAD'
            print(flag, span[:100], '' if flag == 'OK ' else f'=> {out!r} {alts}')
