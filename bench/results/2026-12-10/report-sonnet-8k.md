> After-the-fact experiment on the already-used 10 December set, not a fresh benchmark: the first run's 39 answers plus math-02 and none-04 asked again with the writer's output limit raised from 4000 to 8000 tokens.

# ours (claude-sonnet-5.5, 8000 tokens) against other app

41 questions from bench/questions.json, graded blind by anthropic/claude-haiku-5.5 on 2026-12-10. Answers: eval/runs/bench-8k/ours.json (ours (claude-sonnet-5.5, 8000 tokens)), eval/runs/bench/other.json (other app).

Correct is the judge's; right file means the answer cites every file that holds the answer; not found is correct on the questions no document answers. Seconds are each answer's, end to end.

| App | Questions | n | Correct | Right file | Not found | Median s | 90th pct s | Average cost |
|---|---|---|---|---|---|---|---|---|
| ours (claude-sonnet-5.5, 8000 tokens) | exact | 5 | 100% (5/5) | 100% (5/5) | — | 10.8 | 16.9 | $0.0354 |
| ours (claude-sonnet-5.5, 8000 tokens) | paraphrase | 6 | 100% (6/6) | 100% (6/6) | — | 13.3 | 18.1 | $0.0373 |
| ours (claude-sonnet-5.5, 8000 tokens) | two_files | 5 | 100% (5/5) | 100% (5/5) | — | 14.0 | 18.4 | $0.0389 |
| ours (claude-sonnet-5.5, 8000 tokens) | multi_hop | 5 | 100% (5/5) | 100% (5/5) | — | 19.2 | 24.5 | $0.0564 |
| ours (claude-sonnet-5.5, 8000 tokens) | table_math | 6 | 100% (6/6) | 100% (6/6) | — | 13.7 | 25.1 | $0.0315 |
| ours (claude-sonnet-5.5, 8000 tokens) | arabic | 4 | 100% (4/4) | 100% (4/4) | — | 23.1 | 32.5 | $0.0603 |
| ours (claude-sonnet-5.5, 8000 tokens) | long_document | 3 | 100% (3/3) | 100% (3/3) | — | 15.2 | 19.5 | $0.0285 |
| ours (claude-sonnet-5.5, 8000 tokens) | not_found | 7 | 86% (6/7) | — | 86% (6/7) | 14.2 | 21.0 | $0.0554 |
| ours (claude-sonnet-5.5, 8000 tokens) | **all** | 41 | 98% (40/41) | 100% (34/34) | 86% (6/7) | 14.9 | 21.0 | $0.0431 |
| other app | exact | 5 | 100% (5/5) | 100% (5/5) | — | 13.6 | 24.7 | not measured |
| other app | paraphrase | 6 | 100% (6/6) | 100% (6/6) | — | 25.2 | 39.5 | not measured |
| other app | two_files | 5 | 100% (5/5) | 100% (5/5) | — | 23.6 | 35.1 | not measured |
| other app | multi_hop | 5 | 100% (5/5) | 100% (5/5) | — | 30.5 | 36.7 | not measured |
| other app | table_math | 6 | 50% (3/6) | 100% (6/6) | — | 70.1 | 99.8 | not measured |
| other app | arabic | 4 | 100% (4/4) | 100% (4/4) | — | 37.0 | 79.9 | not measured |
| other app | long_document | 3 | 100% (3/3) | 100% (3/3) | — | 35.7 | 38.1 | not measured |
| other app | not_found | 7 | 100% (7/7) | — | 100% (7/7) | 23.8 | 46.2 | not measured |
| other app | **all** | 41 | 93% (38/41) | 100% (34/34) | 100% (7/7) | 26.1 | 56.9 | not measured |

## Question by question

| Only ours (claude-sonnet-5.5, 8000 tokens) right | Only other app right | Both right | Neither |
|---|---|---|---|
| 3 | 1 | 37 | 0 |

Only ours (claude-sonnet-5.5, 8000 tokens): math-01, math-03, math-05. Only other app: none-04. Neither: none.

Sign test on the 4 questions only one app got right: p = 0.625 (exact, two-sided). Under 0.05, a split this uneven is unlikely to be chance.

## Why ours (claude-sonnet-5.5, 8000 tokens) got these wrong

- **none-04** (not_found; other app right): no trace: the run failed
