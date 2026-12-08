# Phone calibration → live Meta EMG → Pi training → prediction → phone

This corrected version records and trains through the HTML calibration buttons. It uses an enrolled Meta Neural Band and creates a new model from the live samples you record. Protocol version 3 replaces the earlier inference-only package.

## Copy the updated files

Copy BOTH `Kinesis_Linux/meta_ble_worker.py` and `Kinesis_Linux/meta_calibration.py` into `~/Pi-5-Stuff/Kinesis_Linux/`.

Copy the entire `CLAW_Link/pi/meta_bridge/` folder into `~/Pi-5-Stuff/CLAW_Link/pi/`, replacing the previous bridge files.

Replace the separate `Rice-CLAW/claw-link` repository's root `index.html` with `claw-link/index.html` from this archive. Open the updated version in your Bluetooth-capable phone browser or save it locally.

The existing Kinesis files must remain alongside the worker. It reuses `Stream`, `feature_matrix`, `RollingWindows`, and your existing classifier implementations from `train_wrist_rf.py`, `predict_wrist_live.py`, and `wrist_models.py`. Four-class training also uses `timothy_models.py`.

## Install once

The bridge and Kinesis use separate Python environments because they need different Bleak versions. If you already installed the bridge environment, keep it.

```bash
cd ~/Pi-5-Stuff/CLAW_Link/pi
python3 -m venv meta_bridge/.venv
meta_bridge/.venv/bin/python -m pip install -r meta_bridge/requirements.txt
```

Your existing Kinesis environment needs its normal ML packages. If missing, install them there.

```bash
cd ~/Pi-5-Stuff/Kinesis_Linux
.venv/bin/python -m pip install numpy scipy scikit-learn joblib
```

## Start

Stop the previous CLAW BLE server and any other band listeners or predictors. Run this as the Pi user who enrolled the band. Replace the example MAC address with your Meta band's address.

```bash
cd ~/Pi-5-Stuff/CLAW_Link/pi
meta_bridge/.venv/bin/python meta_bridge/server.py \
  --address AA:BB:CC:DD:EE:FF \
  --debug
```

There is no saved-model argument. The phone starts model training after collecting trials. Defaults are random forest, Base features, two seconds of recording per trial, one second of settling before recording, and three trials per gesture. Models and recordings are saved under `~/wrist_emg_runs/meta-TIMESTAMP-ID/`.

For Rest 1 (arm up, relaxed), Rest 2 (arm at side), extension, and flexion, add `--four-class`. Those run folders begin `timothy-meta-`. You may also set `--output-dir ~/timothy_emg_data`.

Optional settings are `--classifier rf|lda|svm|cnn`, `--features base|hudgins|tdar`, `--seconds 2`, `--settle 1`, `--threshold 0.80`, and `--seed 42`. Three-class or four-class training uses the corresponding existing model implementation. Worker paths default to the repository's `Kinesis_Linux/.venv/bin/python` and `.venv/bin/kinesis-linux`. Override with `--worker-python` or `--kinesis` if your paths differ.

Pi-side automatic pairing approval is enabled by default. Look for `Pi-side automatic pairing enabled`. Phone permissions may still appear. Run one controlling phone/tab at a time.

## Calibrate from the phone

1. Connect to CLAW-Pi and open Calibration & live EMG.
2. Choose 3–10 trials per gesture and press Start calibration.
3. The Pi prompts for rest, wrist extension, and wrist flexion, or the four-class set selected at startup. Press Record for each trial, hold the prompted gesture, and wait for the Pi to finish.
4. The last trial of every gesture is held out for testing. Earlier trials train the classifier. At the default three trials, that is two training trials and one test trial per class.
5. Too little usable EMG leaves the current trial incomplete and lets you retry it. A missing band stream disables recording until fresh data arrives.
6. After every trial finishes, the Pi reports Calibration done / Training started. It fits and evaluates the classifier and saves the model and report.
7. The phone then shows Training Finished / Inference mode, live gesture scores, and eight EMG RMS previews. Press Calibrate again to record a new session.

Cancel is available while waiting for a trial or recording one. After training starts, wait for it to finish. Completed trial recordings remain saved even if a session is canceled or a later step fails.

The hand drawing reflects accepted predicted wrist intent. This package provides training, prediction, and preview. Motor output and position feedback require their own integration.

## Data and reconnect behavior

Every successful trial saves its received eight-channel raw data, sequences, timestamps, label, and split as an NPZ file. Saved model metadata matches the existing wrist prediction loaders. A `report.json` records the held-out accuracy and training settings. Held-out data stays separate from fitting.

Windows retain the existing 2048 Hz, 512-sample window, 256-sample hop, and at least 24 of 32 batches rule. A short capture must contain at least one usable window, otherwise the same trial is offered again.

The phone reads durable state and sends commands with request IDs. Duplicate requests are remembered by the worker. Reconnecting the phone recovers the current trial or inference state. Disconnecting the phone does not interrupt an active recording or training operation.

If the Meta process exits, the bridge clears live data and restarts it after five seconds. Worker restart changes the session boot ID, and a new calibration is required. Completed NPZ files remain available. Authentication/enrollment failures must be fixed through the existing Kinesis workflow.

EMG preview values are DC-centered RMS in raw ADC counts with automatic graph scales. Preview/prediction samples expire after 0.5 seconds on the Pi. The phone marks status stale after 1.5 seconds without a successful read. Model scores express the classifier's output, while measured held-out accuracy is saved in the report.

## Validation

A complete test with generated decoded EMG batches passed nine real captures, RF training, held-out evaluation, model saving, and live predictions. A separate four-class test passed twelve captures and training. Duplicate recording commands did not create extra trials. The bridge's command parsing, subprocess stdin relay, worker events, and 20-byte BLE snapshots were exercised together. HTML/BLE mocks passed trial prompts, waiting for capture completion, stale-EMG recording lockout, reconnect during capture, automatic training/inference, eight previews, recalibration, and cancellation. Python compilation and JavaScript syntax passed.

Hardware validation remains on your Pi with the real Meta band and phone connected simultaneously. This was unavailable in the development environment.
