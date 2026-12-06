# Meta band → Pi prediction → CLAW Link

This connects an already-enrolled Meta Neural Band and an already-trained wrist model to the phone interface. The Pi receives raw band EMG through Kinesis, reuses the existing model preprocessing and classifier, and exposes predictions plus eight RMS channel previews over BLE. Run it as the same Pi user who enrolled the band.

## Copy the files

Copy the archive's `Kinesis_Linux/meta_ble_worker.py` into `~/Pi-5-Stuff/Kinesis_Linux/`.

Copy `CLAW_Link/pi/meta_bridge/` into `~/Pi-5-Stuff/CLAW_Link/pi/`.

Replace the root `index.html` in the separate `Rice-CLAW/claw-link` repository with the archive's `claw-link/index.html`. Open that updated HTML in the Bluetooth-capable phone browser you already use, either as a saved local file or from your HTTPS site. The page needs the new bridge, and the bridge needs this new page.

## One-time installation on the Pi

Keep the Kinesis environment and phone-server environment separate. Kinesis requires modern Bleak, while this Bless server uses Bleak 0.22.3. Installing both in one environment creates a dependency conflict.

From the Pi terminal, install the phone bridge in its own environment.

```bash
cd ~/Pi-5-Stuff/CLAW_Link/pi
python3 -m venv meta_bridge/.venv
meta_bridge/.venv/bin/python -m pip install -r meta_bridge/requirements.txt
```

The existing Kinesis environment must already be able to run your trained model. Ensure its ML dependencies are installed, if needed.

```bash
cd ~/Pi-5-Stuff/Kinesis_Linux
.venv/bin/python -m pip install numpy scipy scikit-learn joblib
```

The bridge imports the repository's existing `predict_wrist_live.py`, `train_wrist_rf.py`, and `wrist_models.py`. Timothy models additionally use `timothy_inference.py`, `train_wrist_timothy.py`, and `timothy_models.py`. Keep these scripts alongside the new worker. Reuse the model's original ML package versions if unpickling reports a version mismatch.

## Start the complete pipeline

Stop the old calibration BLE server and any existing Kinesis listener/predictor with Ctrl+C. This command starts both the phone server and a single Meta listener/inference worker automatically.

Replace `AA:BB:CC:DD:EE:FF` with the enrolled band's MAC address and `/full/path/to/saved/run` with your actual model run folder. You can also supply the full `wrist_rf.joblib` or `wrist_model.joblib` path.

```bash
cd ~/Pi-5-Stuff/CLAW_Link/pi
meta_bridge/.venv/bin/python meta_bridge/server.py \
  --address AA:BB:CC:DD:EE:FF \
  --model /full/path/to/saved/run \
  --debug
```

The default worker interpreter and listener are `~/Pi-5-Stuff/Kinesis_Linux/.venv/bin/python` and `.venv/bin/kinesis-linux`. If yours differ, pass `--worker-python /path/to/python` and `--kinesis /path/to/kinesis-linux`. The paths are calculated relative to the installed repository, and work when the repo is elsewhere too.

The terminal should show `Pi-side automatic pairing enabled` and `CLAW-Pi advertising; live Meta prediction protocol v2`. On the phone, press Connect to Pi, select CLAW-Pi, then open Live EMG & predictions. The phone may still request Bluetooth access. Pi-side confirmations are accepted automatically. The server does not restrict pairing by user identity.

Use Ctrl+C to stop. It shuts down the listener and unregisters the phone service. Keep the page foregrounded for live Bluetooth reads.

## What the phone shows

- Rest, wrist flexion, or wrist extension, with the loaded model's score. Four-class models also display Rest 1 and Rest 2 separately.
- Accepted intent when the score reaches 80%. Change the threshold with `--threshold 0.85`, for example. A model score is not measured classification accuracy.
- Eight DC-centered RMS channel previews, in raw ADC-count units, calculated over the available prediction window. Each graph scales automatically and keeps up to 30 seconds. Traces show activity summaries, rather than every raw sample.
- The number of batches in a 250 ms window and model computation time. The computation time excludes acquisition and Bluetooth delivery.
- A waiting state when EMG or usable predictions are missing. Data expires after 0.5 seconds on the Pi. The phone marks its own connection stale after 1.5 seconds without status reads.

The hand drawing displays accepted predicted wrist intent. Motor position and motor output are not provided by this bridge. The movement and training controls are disabled. Use the existing Pi training scripts to make a model before starting this inference bridge.

The worker supports RF, LDA, SVM and CNN bundles accepted by your current three-class or Timothy loaders. It retains their feature selection and metadata validation. It uses 512-sample windows at 2048 Hz, a 256-sample hop, and at least 24 of 32 EMG batches per usable window. Sequence resets, malformed batches and stale samples clear the rolling history.

## Reconnect and errors

Disconnecting the phone leaves Meta inference running. Reconnect the phone to resume reading the latest state. If the Meta listener exits, the bridge clears the prediction, displays an error and restarts the worker after five seconds. Authentication or enrollment failures still require fixing the band connection using your existing Kinesis setup.

If you see `handle invalid`, close older connected CLAW tabs. Forget CLAW-Pi in phone Bluetooth settings if present, toggle phone Bluetooth in Settings, then reconnect with only this bridge running. Avoid restarting the Pi Bluetooth service while other band processes are active.

The phone uses sequential reads of short 20-byte values, so it does not rely on notification subscriptions. The original service and characteristic UUIDs are retained. Protocol version 2 distinguishes live predictions from the earlier calibration format. Both read characteristics remain available when the band is disconnected.

## Validation and hardware check

Development tests passed with generated decoded EMG batches driving a real saved-model loader and classifier, including ten predictions, eight RMS outputs, stale-stream clearing and process-end error reporting. Separate metadata checks passed for Timothy's four-class loader. Phone DOM/BLE mocks passed prediction labels and scores, eight plots, low-score behavior, EMG dropout, worker errors, phone reconnect, stale-link recovery and serialized GATT operations. Python compilation and JavaScript syntax passed.

A real Meta band and iPhone were unavailable here. The remaining check is the Pi's simultaneous BLE roles as Meta client and phone peripheral. With the band streaming, verify flexion/extension/rest appear on the phone. Turn the band off and confirm waiting appears. Disconnect/reconnect the phone and verify predictions resume. Confirm the Pi log retains automatic pairing approval.
