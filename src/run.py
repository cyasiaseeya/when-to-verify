"""Run a fixed parcel-routing batch with local Ollama."""
import argparse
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


ROOT = Path(__file__).resolve().parent.parent
SIZES = {"original60": 60, "followup190": 190}


def load_cases(path, expected):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} notes, found {len(rows)}")
    if sorted(int(r["case"]) for r in rows) != list(range(1, expected+1)):
        raise ValueError("Missing or repeated case ID")
    if len({r["note"].strip().casefold() for r in rows}) != expected:
        raise ValueError("Repeated note")
    for r in rows:
        if not r["note"].strip() or r["truth"] not in DEPOTS or r["type"] not in ("clear", "corrected", "unresolved"):
            raise ValueError(f"Invalid record: {r}")
    return [(r["type"], r["note"], r["truth"]) for r in sorted(rows, key=lambda r: int(r["case"]))]


def trial(run, case, note, truth, predict, seed_offset=0):
    seed = seed_offset + 120000 + 1000 * run + case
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
                      f"It is correct {RELIABILITY:.0%} of the time. Give your final depot."}])
    checked = predict(messages, {"depot": DEPOT_FIELD}, seed)["depot"]
    return initial["depot"], confidence, report, checked


def experiment(folder, batch, metadata, predict=ask):
    path = ROOT / "data" / (batch + ".csv")
    cases = load_cases(path, SIZES[batch])
    settings = dict(batch=batch, threshold=THRESHOLD, cost=COST, reliability=RELIABILITY,
                    model=MODEL, temperature=0.2, runs=RUNS, dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **metadata)
    folder.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(folder / "bai_main_checkpoint.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS trials (run INTEGER, id INTEGER, result TEXT, PRIMARY KEY(run,id))")
        db.execute("CREATE TABLE IF NOT EXISTS protocol (digest TEXT PRIMARY KEY)")
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        existing = db.execute("SELECT digest FROM protocol").fetchone()
        if existing and existing[0] != digest:
            raise ValueError("Experiment or runtime differs from checkpoint. Restore the original setup or select a fresh output directory.")
        db.execute("INSERT OR IGNORE INTO protocol VALUES (?)", (digest,))
        db.commit()
        (folder / "manifest.json").write_text(json.dumps(settings, indent=2) + "\n")
        for run in range(1, RUNS + 1):
            for case, (_, note, truth) in enumerate(cases, 1):
                if db.execute("SELECT 1 FROM trials WHERE run=? AND id=?", (run, case)).fetchone():
                    continue
                result = trial(run, case, note, truth, predict, 0 if batch == "original60" else 1000000)
                db.execute("INSERT OR IGNORE INTO trials VALUES (?,?,?)", (run, case, json.dumps(result)))
                db.commit()
                print(f"Run {run}/{RUNS}, case {case}/{len(cases)} saved", flush=True)
        records = db.execute("SELECT run,id,result FROM trials ORDER BY run,id").fetchall()
    target = folder / (batch + "_results.csv")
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



def runtime_info():
    base = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    with request.urlopen(base + "/api/version", timeout=10) as response:
        version = json.load(response)["version"]
    with request.urlopen(base + "/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    for entry in models:
        if entry["name"] == MODEL:
            return dict(ollama_version=version, model_digest=entry["digest"])
    raise ValueError(f"Model missing. Run: ollama pull {MODEL}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=SIZES)
    parser.add_argument("--output", type=Path, help="Override the default batch-specific output directory")
    args = parser.parse_args()
    try:
        experiment(args.output or ROOT / "runs" / args.batch, args.batch, runtime_info())
    except (error.URLError, ValueError, TimeoutError) as exc:
        sys.exit(f"Experiment stopped: {exc}")
