> After-the-fact experiment on the already-used 10 December set, not a fresh benchmark: all 41 questions with Haiku 5.5 writing and running the agent (8000-token limit). The judge is Haiku 5.5 too, so it could favour these answers.

# ours (claude-haiku-5.5) against other app

41 questions from bench/questions.json, graded blind by anthropic/claude-haiku-5.5 on 2026-12-10. Answers: eval/runs/bench-haiku/ours.json (ours (claude-haiku-5.5)), eval/runs/bench/other.json (other app).

Correct is the judge's; right file means the answer cites every file that holds the answer; not found is correct on the questions no document answers. Seconds are each answer's, end to end.

| App | Questions | n | Correct | Right file | Not found | Median s | 90th pct s | Average cost |
|---|---|---|---|---|---|---|---|---|
| ours (claude-haiku-5.5) | exact | 5 | 100% (5/5) | 100% (5/5) | — | 8.9 | 16.6 | $0.0016 |
| ours (claude-haiku-5.5) | paraphrase | 6 | 83% (5/6) | 100% (6/6) | — | 14.4 | 19.8 | $0.0022 |
| ours (claude-haiku-5.5) | two_files | 5 | 100% (5/5) | 100% (5/5) | — | 10.0 | 14.8 | $0.0017 |
| ours (claude-haiku-5.5) | multi_hop | 5 | 100% (5/5) | 80% (4/5) | — | 16.3 | 20.8 | $0.0025 |
| ours (claude-haiku-5.5) | table_math | 6 | 100% (6/6) | 100% (6/6) | — | 10.4 | 17.9 | $0.0019 |
| ours (claude-haiku-5.5) | arabic | 4 | 0% (0/3) | 50% (2/4) | — | 24.0 | 31.2 | $0.0047 |
| ours (claude-haiku-5.5) | long_document | 3 | 100% (3/3) | 100% (3/3) | — | 12.8 | 16.5 | $0.0022 |
| ours (claude-haiku-5.5) | not_found | 7 | 100% (7/7) | — | 100% (7/7) | 17.7 | 26.1 | $0.0038 |
| ours (claude-haiku-5.5) | **all** | 41 | 90% (36/40) | 91% (31/34) | 100% (7/7) | 13.2 | 20.8 | $0.0026 |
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

| Only ours (claude-haiku-5.5) right | Only other app right | Both right | Neither |
|---|---|---|---|
| 3 | 4 | 33 | 0 |

Only ours (claude-haiku-5.5): math-01, math-03, math-05. Only other app: paraphrase-03, arabic-01, arabic-02, arabic-04. Neither: none.

Sign test on the 7 questions only one app got right: p = 1.000 (exact, two-sided). Under 0.05, a split this uneven is unlikely to be chance.
1 questions are left out: the judge couldn't grade an answer.

## Why ours (claude-haiku-5.5) got these wrong

- **paraphrase-03** (paraphrase; other app right): step 6, writer (8): The answer states the work product belongs to the Company from creation, but opens with "No, the work product is not kept by Tamsin," which conflicts with the reference's "Yes" and with the ownership fact.
- **arabic-01** (arabic; other app right): step 4, search (3, 5), or the agent searched for the wrong thing or stopped too early (14): best rank: keyword —, vector —
- **arabic-02** (arabic; other app right): step 4, search (3, 5), or the agent searched for the wrong thing or stopped too early (14): best rank: keyword —, vector —
- **arabic-04** (arabic; other app right): step 5, ranking (6, 7) or the context budget (8), or the agent searched for the wrong thing or stopped too early (14): not in the fused top 50
