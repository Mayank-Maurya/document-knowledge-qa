"""Checker scoring (steps 10 and 10b): the code check, the Haiku judge and the local entailment judge, each
scored on its own, on hand-labelled pairs.

    python -m eval.checker_score                     # the local judge uses the model in answer/entailment.py
    python -m eval.checker_score <Hugging Face id>   # or any other entailment model, to compare

eval/checker_pairs.json holds passages from the eval documents, each with sentences labelled by hand:
supported or not, and for an unsupported one the kind of error: changed number, wrong party, dropped
condition, blended (a fact that belongs to something else) or not in passage. A good checker catches the
bad sentences and leaves the good ones alone. Both judges read every pair, even the ones the code check
already caught, so each one's own score is measured.
"""
import json
import sys
import time
from pathlib import Path

from answer.checker import judge, missing_numbers
from answer.entailment import MODEL_NAME, THRESHOLD, LocalJudge
from answer.model import usage

PAIRS = Path(__file__).parent / "checker_pairs.json"

if __name__ == "__main__":
    pairs = [(group["passage"], pair) for group in json.loads(PAIRS.read_text()) for pair in group["sentences"]]
    local = LocalJudge(sys.argv[1] if len(sys.argv) > 1 else MODEL_NAME)     # loading the model isn't timed
    results = []                                  # one per pair: what each method flagged, and why
    seconds = {"Haiku judge": 0.0, "local judge": 0.0}
    for passage, pair in pairs:
        started = time.perf_counter()
        supported, reason = judge(pair["sentence"], passage)
        seconds["Haiku judge"] += time.perf_counter() - started
        started = time.perf_counter()
        entailment = local.probabilities(pair["sentence"], passage)["entailment"]
        seconds["local judge"] += time.perf_counter() - started
        missing = missing_numbers(pair["sentence"], passage)
        results.append({"pair": pair, "entailment": entailment, "code check": bool(missing),
                        "Haiku judge": not supported, "local judge": entailment < THRESHOLD,
                        "why": {"code check": f"numbers not in the passage: {missing}",
                                "Haiku judge": reason, "local judge": f"entailment {entailment:.2f}"}})

    good = [result for result in results if result["pair"]["supported"]]
    bad = [result for result in results if not result["pair"]["supported"]]
    methods = {"code check": lambda r: r["code check"],
               "Haiku judge": lambda r: r["Haiku judge"],
               "local judge": lambda r: r["local judge"],
               "code + Haiku": lambda r: r["code check"] or r["Haiku judge"],
               "code + local": lambda r: r["code check"] or r["local judge"]}
    costs = {"Haiku judge": f"${usage['cost']:.4f}", "local judge": "$0"}
    print(f"{len(results)} pairs: {len(good)} supported, {len(bad)} not")
    print(f"local judge: {local.model.name_or_path}, supported when entailment >= {THRESHOLD}\n")
    print(f"{'method':<14}{'bad caught':>12}{'good wrongly flagged':>23}{'ms per pair':>13}{'cost':>9}")
    for name, flags in methods.items():
        timing = f"{1000 * seconds[name] / len(results):.0f}" if name in seconds else ""
        print(f"{name:<14}{sum(map(flags, bad)):>5} of {len(bad):<4}{sum(map(flags, good)):>14} of {len(good):<4}"
              f"{timing:>11}{costs.get(name, ''):>11}")
    print("(code + a judge is what a checker does: a sentence fails if either one flags it)\n")

    print(f"{'bad caught, by error':<26}{'code':>6}{'Haiku':>7}{'local':>7}")
    for error in dict.fromkeys(result["pair"]["error"] for result in bad):
        of_type = [result for result in bad if result["pair"]["error"] == error]
        counts = [sum(map(methods[name], of_type)) for name in ("code check", "Haiku judge", "local judge")]
        print(f"{error + f' ({len(of_type)})':<26}{counts[0]:>6}{counts[1]:>7}{counts[2]:>7}")

    # The local judge gives a chance, so where to draw the line is a choice: a higher line catches more bad
    # sentences and wrongly flags more good ones.
    print(f"\nlocal judge at other thresholds (supported when entailment >= the threshold):")
    for threshold in (0.1, 0.3, 0.5, 0.7, 0.9):
        caught = sum(result["entailment"] < threshold for result in bad)
        flagged = sum(result["entailment"] < threshold for result in good)
        print(f"  {threshold}: bad caught {caught} of {len(bad)}, good wrongly flagged {flagged} of {len(good)}")

    print("\nMistakes (the code check only looks at numbers, so only its false alarms are listed):")
    for result in results:
        pair = result["pair"]
        for method in ("code check", "Haiku judge", "local judge"):
            if result[method] == pair["supported"] and (pair["supported"] or method != "code check"):
                kind = "false alarm" if pair["supported"] else f"missed ({pair['error']})"
                print(f"  {method} {kind}: {pair['sentence']}\n      {result['why'][method]}")
    print(f"\n{usage['calls']} Haiku calls, {usage['prompt_tokens']:,} tokens in, "
          f"{usage['completion_tokens']:,} out, ${usage['cost']:.4f}")
