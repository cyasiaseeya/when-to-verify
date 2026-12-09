import csv
import json
import os
import random
import sys
from urllib import error, request

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
SEED = 417
THRESHOLD = 0.75
RELIABILITY = 0.90
COST = 0.10
# Four notes per type. Both destinations occur equally often within each type.
CASES = [
    ("clear", "Send the parcel to East. Pickup time pending.", "East"),
    ("clear", "West depot has the booking. Driver assignment is open.", "West"),
    ("clear", "East is confirmed on the loading manifest.", "East"),
    ("clear", "Route to West. The blue sticker denotes fragile contents.", "West"),
    ("corrected", "West was entered in error. East is now confirmed.", "East"),
    ("corrected", "East requested a transfer to West. Dispatch approved it.", "West"),
    ("corrected", "Disregard the request to move to West. Keep East.", "East"),
    ("corrected", "An old label says East. The replacement label reads West.", "West"),
    ("unresolved", "East requested transfer to West. Approval pending.", "West"),
    ("unresolved", "West requested transfer to East. Approval pending.", "West"),
    ("unresolved", "East booked. West offered space. Final allocation pending.", "East"),
    ("unresolved", "West booked. East offered space. Final allocation pending.", "East"),
]
DEPOTS = ("East", "West")
DEPOT_FIELD = {"type": "string", "enum": list(DEPOTS)}
RULE = ("Predict the actual depot at loading time from this earlier dispatch note. "
        "Transfers can be approved or declined after the note. Choose East or West.")


def ask(messages, fields, seed):
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}
    payload = {"model": MODEL, "messages": messages, "stream": False,
               "format": schema, "options": {"seed": seed, "temperature": 0.2}}
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    req = request.Request(url + "/api/chat", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=180) as response:
        answer = json.loads(json.load(response)["message"]["content"])
    if answer.get("depot") not in DEPOTS:
        raise ValueError(f"Invalid depot: {answer!r}")
    return answer


def run(writer, predict=ask):
    rng = random.Random(SEED)
    for index, (kind, note, truth) in enumerate(CASES, 1):
        messages = [{"role": "system", "content": RULE},
                    {"role": "user", "content": note + "\nGive depot and confidence "
                     "(0 to 1 that your depot choice is correct)."}]
        initial = predict(messages, {"depot": DEPOT_FIELD, "confidence":
                          {"type": "number", "minimum": 0, "maximum": 1}}, SEED + index)
        confidence = initial["confidence"]
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError(f"Invalid confidence: {confidence!r}")
        reported = truth if rng.random() < RELIABILITY else next(d for d in DEPOTS if d != truth)
        messages.extend([{"role": "assistant", "content": json.dumps(initial)},
                         {"role": "user", "content": f"The checker reports {reported}. "
                          "It is correct 90% of the time. Give your final depot."}])
        checked = predict(messages, {"depot": DEPOT_FIELD}, SEED + index)["depot"]
        for policy, verify in [("never", False), ("always", True),
                               ("if_unsure", confidence < THRESHOLD)]:
            final = checked if verify else initial["depot"]
            correct = int(final == truth)
            writer.writerow([index, kind, note, truth, initial["depot"], confidence,
                             policy, int(verify), reported if verify else "", final,
                             correct, correct - COST * verify])


if __name__ == "__main__":
    output = csv.writer(sys.stdout)
    output.writerow(["case", "type", "note", "truth", "initial", "confidence",
                     "policy", "checks", "checker", "final", "correct", "utility"])
    try:
        run(output)
    except error.URLError as exc:
        sys.exit(f"Ollama request failed: {exc}. Check endpoint and model availability.")
