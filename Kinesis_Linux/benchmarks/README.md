# CLAW EMG measurements on Raspberry Pi 5

Extract the archive at the root of `Pi-5-Stuff` to create `Kinesis_Linux/benchmarks/`.
Run the commands below from `Kinesis_Linux` on the Pi using its existing virtual environment.
The live runner finds the trainer and default Kinesis executable relative to its own file.
The scripts were checked against CLAW revision `67de7e9`. They reuse the repository's
Meta-band stream decoder, capture function, and feature extraction. They do not
send GPIO or motor commands.

## Live Meta Neural Band

Use your paired band address. Leave the band in the same position through training
and held-out testing. Follow the prompts and relax between trials.

```bash
.venv/bin/python benchmarks/benchmark_emg_pi.py live --address YOUR_BONDED_MAC
```

The run uses Random Forest with four one-second training trials per gesture,
then 30 fresh test trials (ten per gesture). Each test trial is scored once
using the mean of its usable window probabilities. Windows without enough
decoded batches contribute no features. A test trial without usable windows
counts as incorrect. An unusable training trial stops the run and preserves
captured trials for troubleshooting. Treat a run as complete only when
`run_metadata.json` says `complete`.

## Offline replay on the Pi

Use the original UCI and MUSED-I ZIPs so the split matches the slides.
Install openpyxl in the Pi virtual environment if needed for MUSED-I.

```bash
.venv/bin/python -m pip install openpyxl
.venv/bin/python benchmarks/benchmark_emg_pi.py offline ~/Downloads/emg+data+for+gestures.zip
.venv/bin/python benchmarks/benchmark_emg_pi.py mused ~/Downloads/MUSED-1-main.zip
```

UCI trains separately per participant/date on series 1 and tests on series 2.
MUSED-I exports healthy within-recording, Participant 1 same-day, and Participant 1
cross-day results in separate directories. MUSED-I reports workbook label IDs 0, 1 and 5 and uses a nominal 200 Hz sample rate.
Interpret its accuracy as discrimination among these three IDs. UCI and MUSED-I collection time is
reconstructed from the selected segment duration. Only processing is newly measured
on the Pi in these offline modes.

## Files to share for the slides

Send the complete run folders printed by the scripts, or all CSVs plus
`summary.json` and `run_metadata.json` from each folder. The default output is
`~/wrist_emg_runs`, outside the repository.

| File | Slide data |
|---|---|
| `accuracy_by_gesture.csv` | Class and overall scores by participant/day and pooled (MUSED-I uses numeric label IDs) |
| `accuracy_by_session.csv` | Overall scores by participant/day |
| `training_times.csv` | Capture, feature extraction, model fitting, and time to model readiness |
| `test_trials.csv` | Trial labels, predictions, and separated timing stages |
| `timing_summary.csv` | Median, p95, and maximum per stage, in seconds |
| `confusion_matrix.csv` | Gesture confusions and no-decisions |
| `run_metadata.json` | Board, software versions, timing basis, and completion status |
| `live_captures.csv`, `*.npz` | Live EMG raw arrays, packet sequences, and capture diagnostics |

The <30 s target uses collection plus feature extraction. Model fitting is
reported separately. Live time to readiness includes settling and writing
calibration files. The <2 s target uses test collection plus feature extraction
and prediction. On-screen preparation time and disk writes fall outside the
classification interval. Accuracy must be strictly above 80%, or at least
25 correct out of 30 in a default live run.
