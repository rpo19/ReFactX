# KQA Pro: trie mass vs accuracy (label/rule fixes)

Tools: `utils/trie_mass.py`, `utils/trie_mass_report.py`, `utils/trie_mass_causes.py`.
"Forced" = the trie keeps < 0.1 of the model's next-token mass.
Models: mix v3 = Qwen3-4B-2507 + SFT adapter `sft_output_mixv3ep1_qwen3_4b`
(trained on v1 / QID labels), 100 val questions; few-shot = Qwen3-4B-2507,
300 val questions (seed 42).

| variant | labels | rules | prompt | mix v3 acc | few-shot acc | facts forced (mix / fs) |
|---|---|---|---|---|---|---|
| v1 | `Name (Q123)` | inverse v1 | v4 | 70 | 54.7 | 55.1% / 72.8% |
| eot only | v1 + `" </fact>"` | v1 | v4 | 70 (+2/−2) | – | – |
| v2 | descriptive suffix for all homonyms | inverse v2 | v5 | 70 (+7/−7) | 52.3 (+17/−24) | 46.5% / 72.6% |
| v3 | v2, dominant homonym bare (ratio 1.5) | inverse v2 | v6 | 65 (+4/−9), don't know 7% | 52.0 (+21/−29) | 41.6% / 70.7% |

The targeted causes go to ~0 (QID suffix 11–16% → 0.2%, literal subjects
5–8% → 0.3%, ungrammatical inverses → 0), and median log P(stay in trie)
improves (−4.8 → −2.6 mix v3), but accuracy does not move; few-shot
differences are within noise (SE ≈ 2.9 pts).

Why v3 loses: KQA often asks about the *less* known homonym ("Milan ...
distributed by Star Cinema", "Bones, the comedy-drama", "The Three Musketeers
(the one whose duration is 73 minute)"). With a bare dominant label the model
closes the name with high mass and never sees that alternatives exist; the
forced ` (Q` / ` (` in v1/v2 was a low-perplexity *cost* but also an
ambiguity *signal*. Low trie mass correlates with errors, but removing
format-induced forcing is not by itself a fix.

Next: make ambiguity visible without forcing — candidate entity cards
(homonyms + type/year/description) for question mentions in the context.
