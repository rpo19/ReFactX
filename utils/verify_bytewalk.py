"""Compare a ByteWalkIndex (index built with tokenizer A, walked with tokenizer B)
against the index built natively with B, along the native B tokenization of
random facts: allowed tokens and counts at every step.

    python utils/verify_bytewalk.py --base qwen3_4b_2507 --native llama31_8b --n 300
"""
import argparse, gzip, random, sys, time
sys.path.insert(0, '.')
import refactx
from transformers import AutoTokenizer
from refactx.bytewalk import ByteWalkIndex

P = '/workspace/data/kqa_pro/kqapro_{}_qualifiers_statement.pkl'
ap = argparse.ArgumentParser()
ap.add_argument('--base', default='qwen3_4b_2507')
ap.add_argument('--native', default='llama31_8b')
ap.add_argument('--n', type=int, default=300)
ap.add_argument('--triples', default='/workspace/data/kqa_pro/qualifiers_statement/kqa_pro_triples_qualifiers_statement.txt.gz')
a = ap.parse_args()

def load(name):
    import pickle
    meta = pickle.load(open(P.format(name), 'rb'))['tokenizer_name']
    tok = AutoTokenizer.from_pretrained(meta)
    idx = refactx.load_index(P.format(name), tokenizer=tok)
    return idx, tok

base, tok_a = load(a.base)
native, tok_b = load(a.native)
t0 = time.time()
walk = ByteWalkIndex(base, tok_a, tok_b)
print(f'byte tables + vocab trie: {time.time()-t0:.1f}s')
lines = [l.rstrip('\n') for l in gzip.open(a.triples, 'rt')]
random.seed(0)
steps = same = superset = count_ok = 0
extra_examples = []
t_walk = t_native = 0.0
for line in random.sample(lines, a.n):
    ids = tok_b.encode(' ' + line, add_special_tokens=False)
    for i in range(len(ids) + 1):
        seq = ids[:i]
        t = time.time(); nat, _ = native.next_tokens(seq); t_native += time.time() - t
        t = time.time(); got, _ = walk.next_tokens(seq); t_walk += time.time() - t
        steps += 1
        same += set(nat) == set(got)
        if set(nat) <= set(got):
            superset += 1
            count_ok += all(nat[k] == got[k] for k in nat)
        if set(got) - set(nat) and len(extra_examples) < 5:
            extra_examples.append((tok_b.decode(seq)[-40:], [tok_b.decode([k]) for k in list(set(got) - set(nat))[:5]]))
print(f'{a.base} walked with {a.native} tokens vs native {a.native}: {steps} steps')
print(f'  native allowed tokens all allowed by the walk: {superset/steps:.2%}')
print(f'  with the same counts:                          {count_ok/steps:.2%}')
print(f'  identical allowed sets:                        {same/steps:.2%}')
print(f'  time per step: walk {1000*t_walk/steps:.2f} ms, native {1000*t_native/steps:.3f} ms')
for e in extra_examples:
    print('  extra (non-canonical) after', repr(e[0]), '->', e[1])
