"""Live selective routing demo. Place beside run.py and execute python3 demo.py."""
import json
import random
import sys
from urllib.error import URLError

from run import DEPOT_FIELD, DEPOTS, RELIABILITY, ROOT, RULE, THRESHOLD, ask, load_cases


def route(case, note, truth, predict=ask):
    seed = 1121000 + case  # Follow-up batch, run 1.
    print(f"\nDispatch note {case}\n{note}", flush=True)
    messages = [{"role": "system", "content": RULE},
                {"role": "user", "content": note + "\nGive depot and confidence "
                 "(0 to 1 that your depot choice is correct)."}]
    fields = {"depot": DEPOT_FIELD, "confidence": {"type": "number", "minimum": 0, "maximum": 1}}
    initial = predict(messages, fields, seed)
    confidence = initial["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError(f"Invalid confidence: {confidence!r}")
    final = initial["depot"]
    print(f"Qwen proposes {final} with confidence {confidence:g}.", flush=True)
    checks = int(confidence < THRESHOLD)
    if checks:
        print("Consulting the dispatch checker...", flush=True)
        other = next(depot for depot in DEPOTS if depot != truth)
        report = truth if random.Random(seed + 500000).random() < RELIABILITY else other
        print(f"Checker reports {report}.", flush=True)
        messages.extend([{"role": "assistant", "content": json.dumps(initial)},
                         {"role": "user", "content": f"The checker reports {report}. "
                          f"It is correct {RELIABILITY:.0%} of the time. Give your final depot."}])
        final = predict(messages, {"depot": DEPOT_FIELD}, seed)["depot"]
    else:
        print("Submitting directly.")
    print(f"Final route: {final} | Checks: {checks}\nRecorded destination: {truth}")
    return final, checks


if __name__ == "__main__":
    print(f"Verify when confidence is below {THRESHOLD}.")
    cases = load_cases(ROOT / "data" / "followup190.csv", 190)
    try:
        for case in (175, 2):
            _, note, truth = cases[case - 1]
            route(case, note, truth)
    except (URLError, TimeoutError, ValueError) as exc:
        sys.exit(f"Demo stopped: {exc}")
