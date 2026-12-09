"""Run once per note, then replay each decision on its three recorded trials."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from urllib import request, error

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "followup190"
PROMPT = ("Based only on this dispatch note, has the loading depot been settled? "
          "Answer settled or unresolved.")
STATES = ("settled", "unresolved")
BASE = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load():
    notes_path = DATA / "followup190.csv"
    manifest = json.loads((OUT / "followup190_manifest.json").read_text())
    assert_hash = hashlib.sha256(notes_path.read_bytes()).hexdigest()
    if assert_hash != manifest["dataset_sha256"] or manifest["model"] != MODEL:
        raise ValueError("Follow-up inputs differ from the original protocol")
    notes = {int(r["case"]): r for r in read_csv(notes_path)}
    trials = {}
    for r in read_csv(OUT / "followup190_results.csv"):
        key = int(r["case"]), int(r["run"])
        note = notes[key[0]]
        if any(r[k] != note[k] for k in ("note", "truth", "type")):
            raise ValueError(f"Trial does not match note {key}")
        group = trials.setdefault(key, {})
        if r["policy"] in group:
            raise ValueError(f"Duplicate record {key}")
        group[r["policy"]] = r
    if set(notes) != set(range(1, 191)) or set(trials) != {(c,r) for c in notes for r in (1,2,3)}:
        raise ValueError("Expected 190 notes and three trials per note")
    for group in trials.values():
        if set(group) != {"never","always","if_unsure"}:
            raise ValueError("Incomplete paired outcomes")
    return notes, trials, manifest


def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = request.Request(BASE + path, data=data, headers={"Content-Type":"application/json"})
    with request.urlopen(req, timeout=180) as response:
        return json.load(response)


def classify(note, seed):
    field = {"type":"string", "enum":list(STATES)}
    schema = {"type":"object", "properties":{"status":field}, "required":["status"],
              "additionalProperties":False}
    result = api("/api/chat", {"model":MODEL, "messages":[{"role":"system","content":PROMPT},
                 {"role":"user","content":note}], "stream":False, "format":schema,
                 "options":{"temperature":0.2,"seed":seed}})
    status = json.loads(result["message"]["content"])["status"]
    if status not in STATES:
        raise ValueError("Invalid classification")
    return status


def decisions(notes, manifest):
    models = api("/api/tags")["models"]
    if not any(m["name"] == MODEL and m["digest"] == manifest["model_digest"] for m in models):
        raise ValueError(f"Original model digest unavailable. Required Ollama model: {MODEL}")
    version = api("/api/version")["version"]
    protocol = json.dumps(dict(prompt=PROMPT, model=MODEL, digest=manifest["model_digest"],
                          temperature=0.2, seed_base=2300000, ollama_version=version,
                          dataset=manifest["dataset_sha256"]), sort_keys=True)
    with sqlite3.connect(OUT / "classifications.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS protocol (id INTEGER PRIMARY KEY, settings TEXT)")
        db.execute("INSERT OR IGNORE INTO protocol VALUES (1, ?)", (protocol,))
        if db.execute("SELECT settings FROM protocol WHERE id=1").fetchone()[0] != protocol:
            raise ValueError("Checkpoint belongs to another protocol or runtime")
        db.execute("CREATE TABLE IF NOT EXISTS decisions (id INTEGER PRIMARY KEY, status TEXT)")
        db.commit()
        result = dict(db.execute("SELECT id,status FROM decisions"))
        for case in sorted(notes):
            if case not in result:
                status = classify(notes[case]["note"], 2300000 + case)
                db.execute("INSERT INTO decisions VALUES (?,?)", (case,status))
                db.commit()
                result[case] = status
                print(f"Saved {len(result)}/190", flush=True)
    if set(result) != set(notes) or any(v not in STATES for v in result.values()):
        raise ValueError("Invalid checkpoint")
    return result


def summarize(trials, statuses=None):
    totals = {}
    for (case, run), group in trials.items():
        rows = dict(group)
        kind = group["never"]["type"]
        rows["recorded_label"] = group["always" if kind == "unresolved" else "never"]
        if statuses is not None:
            rows["text_rule"] = group["always" if statuses[case] == "unresolved" else "never"]
        for policy, row in rows.items():
            for subset in ("all", kind):
                counts = totals.setdefault((policy, subset), [0,0,0])
                counts[0] += 1
                counts[1] += int(row["final"] == row["truth"])
                counts[2] += int(row["checks"])
    return [(policy, subset, n, correct, checks, round(correct - 0.1*checks, 2))
            for (policy, subset), (n,correct,checks) in sorted(totals.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Verify existing baselines offline")
    args = parser.parse_args()
    notes, trials, manifest = load()
    baselines = summarize(trials)
    expected = {"never":(466,0), "always":(517,570), "if_unsure":(527,396),
                "recorded_label":(526,189)}
    if {r[0]:r[3:5] for r in baselines if r[1]=="all"} != expected:
        raise ValueError("Existing totals differ from the study")
    print("Validated 190 notes, 570 paired trials and four baseline totals.", flush=True)
    if args.validate:
        return
    statuses = decisions(notes, manifest)
    summary = summarize(trials, statuses)
    for name, header, rows in [
        ("decisions.csv", ["case","note_type","predicted_status"],
         [(c,notes[c]["type"],statuses[c]) for c in sorted(notes)]),
        ("comparison.csv", ["policy","note_type","trials","correct","checks","utility"], summary)]:
        path = OUT / name
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
        temp.replace(path)
    print("Policy / subset / trials / correct / checker calls / utility")
    for row in summary:
        if row[1]=="all" or row[0]=="text_rule":
            print(*row)
    print("Classifier used one additional model call per note; utility prices checker calls only.")


if __name__ == "__main__":
    try:
        main()
    except (error.URLError, TimeoutError, ValueError, KeyError) as exc:
        sys.exit(f"Experiment stopped: {exc}")
