# When Is Verification Worth the Cost?

Code and Data for *Confidence-Guided Information Seeking in a Language Model*.

A dispatch note lists the East depot, but a transfer to West is still pending. Should the model choose a depot from the note, or ask for a second opinion? We used this routing task to study when checking an answer is worth the cost.

## The experiment

Qwen3-4B reads a synthetic dispatch note, chooses East or West, and reports how confident it is. A simulated checker gives the correct depot with probability 0.90. If Qwen gets a report, it can keep its answer or change it.

We compared three rules: never check, always check, and check when confidence is below 0.97. We chose the threshold in a separate 12-note pilot, then ran each of the 250 evaluation notes three times. For every trial, we saved both the direct answer and the answer after checking. This lets us see which errors a check fixed and which ones it introduced.

## Repository layout

```
data/       dispatch notes and their final depots (original60.csv, followup190.csv)
src/        run.py (experiment), demo.py (two-note demo), classify_settled.py ("settled" test)
analysis/   analyze_results.py (policy totals), extra_analysis.py (calibration, error analysis)
results/    saved outputs, one folder per batch
archive/    pilot scripts and outputs
```

## Run the analysis

From the repository folder, run:

```bash
python3 analysis/analyze_results.py
python3 analysis/extra_analysis.py results/followup190/followup190_results.csv
python3 src/classify_settled.py --validate
```

The first command prints a table for each batch. The second prints calibration, errors fixed and introduced by checking, and random baselines for one batch. The third checks offline that the saved follow-up results match the reported totals. Python 3.9 or later is enough. Ollama is only needed for live model runs.

On the 570 follow-up trials, a correct route earned one point and each check cost 0.10 points.

| Policy | Correct routes | Checks | Total utility |
|---|---:|---:|---:|
| Never check | 466 | 0 | 466.0 |
| Always check | 517 | 570 | 460.0 |
| Check below 0.97 | 527 | 396 | 487.4 |

Of the 61 extra correct routes over never checking, 60 came from notes that left the destination unresolved. The script also compares the confidence rule with random checking. Given the same number of checks within each note type and run, random selection would average 521.03 correct routes. The row labeled `unresolved label` uses the recorded note type, which the model cannot see.

## Try it locally

With Ollama running, download the model and try the two-note demo:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
python3 src/demo.py
```

To run the full experiment:

```bash
python3 src/run.py original60
python3 src/run.py followup190
```

New runs are saved under `runs/`. If a run stops, repeat the same command to resume it.

To rerun the "settled" classification (needs Ollama and the original model):

```bash
python3 src/classify_settled.py
```

## Data

`data/` contains the dispatch notes and their final depots. The two evaluation batches contain 60 and 190 distinct notes. Their primary results are in `results/original60/main_results.csv` and `results/followup190/followup190_results.csv`. The file `results/original60/original60_results.csv` is a repeat of the 60-note batch, so count that batch only once.

The pilot is in `archive/`. `pilot_threshold075.csv` is the pilot run at the first threshold of 0.75 (`bai_pilot.py`). `pilot_rescored_097.csv` is the same run scored again at 0.97. `bai_main.py` is the script that generated and ran the original 60-note batch.

The manifests record the script versions used for data collection. The scripts were moved into `src/` and `analysis/` afterwards and their file paths were updated, so their hashes no longer match the manifests. The experiment logic is unchanged.