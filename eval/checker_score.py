"""Checker scoring (step 10): the code check and the judge, each scored on its own, on hand-labelled pairs.

    python -m eval.checker_score

eval/checker_pairs.json holds passages from the eval documents, each with sentences labelled by hand:
supported or not, and for an unsupported one the kind of error: changed number, wrong party, dropped
condition, blended (a fact that belongs to something else) or not in passage. A good checker catches the
bad sentences and leaves the good ones alone. The judge reads every pair, even the ones the code check
already caught, so its own score is measured.
"""
import json
from pathlib import Path

from answer.checker import judge, missing_numbers
from answer.model import usage

PAIRS = Path(__file__).parent / "checker_pairs.json"

if __name__ == "__main__":
    pairs = [(group["passage"], pair) for group in json.loads(PAIRS.read_text()) for pair in group["sentences"]]
    results = []          # (pair, flagged by the code check, flagged by the judge, why)
    for passage, pair in pairs:
        missing = missing_numbers(pair["sentence"], passage)
        supported, reason = judge(pair["sentence"], passage)
        results.append((pair, bool(missing), not supported, f"numbers {missing}; judge: {reason}"))

    good = [result for result in results if result[0]["supported"]]
    bad = [result for result in results if not result[0]["supported"]]
    methods = {"code check": lambda r: r[1], "judge": lambda r: r[2], "code + judge": lambda r: r[1] or r[2]}
    print(f"{len(results)} pairs: {len(good)} supported, {len(bad)} not\n")
    print(f"{'method':<14}{'bad caught':>12}{'good wrongly flagged':>23}")
    for name, flags in methods.items():
        print(f"{name:<14}{sum(map(flags, bad)):>5} of {len(bad):<4}{sum(map(flags, good)):>14} of {len(good)}")
    print("(code + judge is what check() does: a sentence fails if either one flags it)\n")

    print(f"{'bad caught, by error':<26}{'code':>6}{'judge':>7}{'either':>8}")
    for error in dict.fromkeys(result[0]["error"] for result in bad):
        of_type = [result for result in bad if result[0]["error"] == error]
        counts = [sum(map(flags, of_type)) for flags in methods.values()]
        print(f"{error + f' ({len(of_type)})':<26}{counts[0]:>6}{counts[1]:>7}{counts[2]:>8}")

    print("\nMistakes:")
    for pair, by_code, by_judge, why in results:
        for method, flagged in (("code check", by_code), ("judge", by_judge)):
            if flagged == pair["supported"]:
                kind = "false alarm" if pair["supported"] else f"missed ({pair['error']})"
                print(f"  {method} {kind}: {pair['sentence']}\n      {why}")
    print(f"\n{usage['calls']} judge calls, {usage['prompt_tokens']:,} tokens in, "
          f"{usage['completion_tokens']:,} out, ${usage['cost']:.4f}")
