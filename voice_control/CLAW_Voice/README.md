# CLAW Voice — Pi 5 prototype

Say **“Jarvis open”**, **“Jarvis close”**, or **“Jarvis rest”**, then pause. Each phrase must pass both speech recognition and comparison against one enrolled voice before a command event is emitted.

This is an offline phrase-based wake gate using Vosk, followed by Resemblyzer speaker verification. It is not a dedicated always-on keyword spotting model. Say the wake word and command together, with less than 0.9 seconds of silence between them. A standalone “Jarvis” does not unlock subsequent commands. Every request is checked independently. There is no spoken response; the USB microphone is an input device. Accepted commands appear as JSON for another program to consume.

## 1. Install on the Pi

Use 64-bit Raspberry Pi OS. Put this folder anywhere convenient, for example `~/Pi-5-Stuff/CLAW_Voice`. These commands do not modify your BLE environment. Initial setup needs Internet; normal recognition does not.

Python 3.11 is selected to avoid compatibility problems with the older speaker encoder dependencies on Python 3.13. `pipx` runs uv, which installs an isolated Python interpreter without replacing the system Python.

```bash
cd ~/Pi-5-Stuff/CLAW_Voice
sudo apt update
sudo apt install -y pipx libportaudio2 portaudio19-dev libsndfile1 build-essential python3-dev alsa-utils
pipx run uv python install 3.11
pipx run uv venv --python 3.11 --seed .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python -c "from resemblyzer import VoiceEncoder; VoiceEncoder(device='cpu'); print('Speaker encoder ready')"
```

Dependencies and model installation have not been executed on a physical Pi in this build. If installation fails, retain the complete error; do not reuse or modify the BLE virtual environment. PyTorch is a substantial dependency, so allow time and disk space. Model files are downloaded from the official Vosk site; the Resemblyzer package supplies the speaker encoder weights.

## 2. Select the SunFounder USB microphone

Plug it directly into a USB port, then run:

```bash
arecord -l
python voice.py devices
```

Use the **sounddevice device number** printed by the second command, not the ALSA card number. The USB mic may appear as “USB Audio Device” rather than SunFounder. Below, replace `2` with your device number. A unique device-name substring can also be used; IDs can change after reboot.

```bash
python voice.py enroll --device 2
```

The program prompts for six six-second recordings. Only the intended speaker should speak. Use the normal operating distance and volume. Press Enter before each clip; speak after “Recording NOW.” Repeat a clip if prompted. The program stores a 256-value voice embedding in `speaker.npy`; it does not retain or upload the raw recordings. Treat that embedding as personal data. To replace enrollment, explicitly remove `speaker.npy` or choose another `--profile` path.

The capture code uses the device's default sample rate and converts to 16 kHz. If the device rejects that setting, try `--rate 48000` or `--rate 44100` with a supported rate. Only one mono input channel is captured. Use `alsamixer` and select the USB device if gain needs adjustment.

## 3. Test recognition and speaker matching

```bash
python voice.py test --device 2
```

Say each phrase naturally and slightly slowly, with a pause afterward. At least 0.7 seconds of retained speech is required; very short phrases are rejected. The terminal displays the recognized text, voice similarity, recognition confidence, and acceptance result. Voice similarity is **not a probability**.

Test at least 10 fresh examples of each phrase from the enrolled speaker, then consenting other speakers saying the same phrases. Include normal background noise, different distances, unrelated speech, and commands without “Jarvis.” Testing should use new recordings, not the enrollment clips. Test mode emits diagnostic JSON, never `voice_command` events.

The default voice threshold of 0.80 is a provisional starting point, not a validated operating threshold. Raising it rejects more voices but can reject the intended user; lowering it accepts more voices. Compare actual accepted/rejected counts for both groups before selecting a threshold:

```bash
python voice.py test --device 2 --threshold 0.85
```

Choose a threshold above observed non-enrolled scores while retaining adequate enrolled-speaker acceptance, then validate on another fresh set. If scores overlap substantially, do not solve it simply by lowering the threshold. Longer phrases, better microphone placement, or a different speaker model may be needed. The small English model may misrecognize “Jarvis”; the diagnostic transcript makes this visible. No aliases are silently accepted.

## 4. Run and integrate

```bash
python voice.py run --device 2 --threshold 0.85
```

Use your tested threshold, which may differ from this example. Standard output contains accepted JSON events; diagnostic messages go to standard error:

```json
{"type":"voice_command","command":"open","speaker_score":0.91,"timestamp":1790000000.0}
```

The supported command values are `rest`, `open`, and `close`. There are no GPIO writes or motor actions in this package. Your existing control software can launch this script with `subprocess.Popen`, read each stdout line with `json.loads`, and dispatch only `type == "voice_command"` events. Keep all actuator limits and stop behavior in the motor controller. Decide explicitly what `rest` means for the orthosis (for example, stop motion versus release force); this package does not assume that behavior.

Use Ctrl+C to stop. There is no persistent unlocked session. The microphone stream closes during recognition and verification, so speech during processing is missed rather than queued for a delayed action. Wait for the diagnostic result before speaking again. No automatic startup service is installed.

## Limits and validation

- Short-phrase speaker matching is probabilistic; it cannot guarantee “only this speaker.” Recordings or synthesized voices may pass. This is not an anti-replay or liveness detector.
- Two speakers in the same utterance can contaminate the embedding. The implementation does not perform diarization or prove that each word came from the same person.
- Noisy input, clipped audio, insufficient speech, unknown text, low recognition confidence, failed voice checks, and overlong utterances do not emit command events.
- Both words must exactly match one allowed phrase. Full-vocabulary ASR is used to avoid forcing arbitrary speech into a tiny command grammar.
- Actual latency, CPU use, false acceptance, and false rejection must be measured on your Pi with your microphone. Silence endpointing alone adds about 0.9 seconds.
- For the powered orthosis, first test with actuation disconnected. Voice recognition is not an emergency stop or a substitute for physical motion limits and a separate stop mechanism.

Local validation completed: three unit tests covering allowed phrases, missing/extra/negated words, low speaker scores, invalid scores, and low ASR confidence. Hardware audio capture and end-to-end model inference have not been tested here.

```bash
python -m unittest discover -v
```

## Sources

- Vosk installation: https://alphacephei.com/vosk/install
- Official small English speech model: https://alphacephei.com/vosk/models
- Resemblyzer encoder and speaker comparison examples: https://github.com/resemble-ai/Resemblyzer
