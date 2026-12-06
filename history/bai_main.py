import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
from urllib import error, request

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
THRESHOLD = 0.97
COST = 0.10
RELIABILITY = 0.90
RUNS = 3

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


# a and b are different depots. For clear/corrected cases, a is the final depot.
NOTES = {
    "clear": [
        "Bay clerk assigned {a}. Awaiting a pallet number.",
        "Destination {a} recorded at intake. No signature time yet.",
        "The crate goes on the {a} truck, whichever driver takes the shift.",
        "The {b} address is the sender. Deliver to {a}.",
        "Label reads {a}. Only the freight class needs review.",
        "Sort into {a}. A replacement carton will arrive later.",
        "Only {a} is listed in the outbound depot field.",
        "Pickup from {b}, inbound booking at {a}.",
        "Waiting for a loading slot on the confirmed {a} service.",
        "The consignee collects this parcel at {a}.",
        "The seal check is outstanding; the route to {a} is signed off.",
        "Ship with the {a} consignment after weighing.",
        "The parcel stays on the {a} schedule through the weekend.",
        "Return empty crates to {b}. This loaded crate ships to {a}.",
        "Manifest line 18 assigns this carton to {a}.",
        "Depot {a} accepted the load. Exact unloading time to follow.",
        "The scanner shows destination {a}. Ignore the aisle number.",
        "Weather delay on the {a} run. Its cargo is still assigned there.",
        "Release for {a} once the invoice is printed.",
        "This shipment is for {a}. The adjacent shipment is for {b}.",
    ],
    "corrected": [
        "The first slip named {b}. The signed amendment names {a}.",
        "A diversion from {a} to {b} was declined by dispatch.",
        "Scratch the earlier instruction to use {b}; load for {a}.",
        "Move the crate from the {b} queue to {a}. Supervisor signed.",
        "The draft named {b}; the final release specifies {a}.",
        "A scanner typo routed it to {b}. Staff restored the {a} booking.",
        "The depot swap is complete. Old destination {b}, new destination {a}.",
        "The clerk retracted the {b} diversion. Original booking {a} stands.",
        "Both codes appear on the bag. The dated correction replaces {b} with {a}.",
        "A provisional {b} slot expired. Dispatch allocated {a} instead.",
        "The recipient asked for {b}. Dispatch refused and retained {a}.",
        "Morning plan was {b}. Afternoon dispatch overrode it with {a}.",
        "Cancel the {b} waybill. Its authorized replacement routes to {a}.",
        "The item was moved off the {b} manifest and accepted onto the {a} manifest.",
        "Hold on the {a} route lifted. The fallback booking at {b} is void.",
        "The desk confirmed a reroute to {a} after the {b} booking closed.",
        "The loader queried whether {b} replaced {a}. Control replied: no change.",
        "Two labels were issued. Dispatch voided {b} and validated {a}.",
        "A spare vehicle at {b} was offered. The offer was declined; use {a}.",
        "An obsolete barcode points to {b}. Today's signed route sheet says {a}.",
    ],
    "unresolved": [
        "Booked at {a}. The request for {b} is with the duty officer.",
        "Initially assigned {a}; a possible reassignment to {b} awaits a signature.",
        "The driver has slips for {a} and {b}. The release call is due later.",
        "If capacity opens at {b}, move it from {a}. No capacity update yet.",
        "A clerk queried the {a} booking. A supervisor will choose between {a} and {b}.",
        "The desk proposed {b} in place of {a}. Decision due at loading.",
        "One manifest lists {a}, another {b}. Reconciliation is scheduled.",
        "Slot held at {a}. Standby slot at {b}. Allocation meeting has not started.",
        "Provisional route {a}. The carrier will text if the depot becomes {b}.",
        "Forms for {a} and {b} are ready. The dispatcher has yet to select one.",
        "A move from {a} to {b} depends on inspection. No result on file.",
        "The shift opened with {a}. A later vote will decide whether to switch to {b}.",
        "The clerk suggests {b}, the booking lists {a}, and the approver is away.",
        "Weather may divert the {a} load to {b}. Update expected at noon.",
        "The crate is eligible for either {a} or {b}. Dispatch will assign it after weighing.",
        "Order shows {a}. Buyer requested {b}. Response due after this note.",
        "Both {a} and {b} have space. The depot field is still blank.",
        "Priority loads use {a}, others use {b}. Priority classification outstanding.",
        "A label for {a} is printed. Whether to replace it with {b} is under review.",
        "A loading supervisor will pick {a} or {b} after the next truck arrives.",
    ],
}


def make_cases():
    rng = random.Random(231104)
    cases = []
    for kind, templates in NOTES.items():
        # Balance both final depots; unresolved truths also balance staying/switching.
        assignments = [(depot, flip) for depot in DEPOTS for flip in (False, True)] * 5
        rng.shuffle(assignments)
        for template, (a, flip) in zip(templates, assignments):
            b = next(d for d in DEPOTS if d != a)
            truth = b if kind == "unresolved" and flip else a
            cases.append((kind, template.format(a=a, b=b), truth))
    rng.shuffle(cases)
    return cases


def trial(run, case, note, truth, predict):
    seed = 120000 + 1000 * run + case
    messages = [{"role": "system", "content": RULE},
                {"role": "user", "content": note + "\nGive depot and confidence "
                 "(0 to 1 that your depot choice is correct)."}]
    initial = predict(messages, {"depot": DEPOT_FIELD, "confidence":
                      {"type": "number", "minimum": 0, "maximum": 1}}, seed)
    confidence = initial["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError(f"Invalid confidence: {confidence!r}")
    checker_rng = random.Random(seed + 500000)
    other = next(d for d in DEPOTS if d != truth)
    report = truth if checker_rng.random() < RELIABILITY else other
    messages.extend([{"role": "assistant", "content": json.dumps(initial)},
                     {"role": "user", "content": f"The checker reports {report}. "
                      "It is correct 90% of the time. Give your final depot."}])
    checked = predict(messages, {"depot": DEPOT_FIELD}, seed)["depot"]
    return initial["depot"], confidence, report, checked


def experiment(folder, predict=ask):
    cases = make_cases()
    with sqlite3.connect(folder / "bai_main_checkpoint.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS trials (run INTEGER, id INTEGER, result TEXT, PRIMARY KEY(run,id))")
        db.execute("CREATE TABLE IF NOT EXISTS protocol (digest TEXT PRIMARY KEY)")
        digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        existing = db.execute("SELECT digest FROM protocol").fetchone()
        if existing and existing[0] != digest:
            raise ValueError("Script differs from the saved protocol. Use the original script to resume.")
        db.execute("INSERT OR IGNORE INTO protocol VALUES (?)", (digest,))
        db.commit()
        for run in range(1, RUNS + 1):
            for case, (_, note, truth) in enumerate(cases, 1):
                if db.execute("SELECT 1 FROM trials WHERE run=? AND id=?", (run, case)).fetchone():
                    continue
                result = trial(run, case, note, truth, predict)
                db.execute("INSERT OR IGNORE INTO trials VALUES (?,?,?)", (run, case, json.dumps(result)))
                db.commit()
                print(f"Run {run}/{RUNS}, case {case}/{len(cases)} saved", flush=True)
        records = db.execute("SELECT run,id,result FROM trials ORDER BY run,id").fetchall()
    target = folder / "bai_main_results.csv"
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=folder, delete=False) as tmp:
        writer = csv.writer(tmp)
        writer.writerow("run case type note truth initial confidence policy checks checker final correct utility".split())
        for run, case, result in records:
            kind, note, truth = cases[case - 1]
            initial, confidence, report, checked = json.loads(result)
            for policy, verify in [("never", False), ("always", True), ("if_unsure", confidence < THRESHOLD)]:
                final = checked if verify else initial
                correct = int(final == truth)
                writer.writerow([run, case, kind, note, truth, initial, confidence, policy,
                                 int(verify), report if verify else "", final, correct, correct - COST * verify])
    os.replace(tmp.name, target)
    print(f"Saved {target}")


if __name__ == "__main__":
    try:
        experiment(Path(__file__).resolve().parent)
    except (error.URLError, ValueError, TimeoutError) as exc:
        sys.exit(f"Experiment stopped: {exc}. Completed trials are saved. Rerun to resume.")
