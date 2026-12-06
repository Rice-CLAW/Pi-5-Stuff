"""Display four-class wrist predictions, with optional bench motor output."""
from contextlib import nullcontext
import signal
import time
from timothy_inference import parser_for, inputs, predictions, MAX_SAMPLE_AGE

def main():
    parser = parser_for(__doc__)
    parser.add_argument("--motor", action="store_true", help="enable existing two-channel bench motor driver")
    args = parser.parse_args()
    model, command = inputs(parser, args)
    ctx = nullcontext()
    if args.motor:
        from predict_wrist_motor import open_motor, stop_on_sigterm
        signal.signal(signal.SIGTERM, stop_on_sigterm)
        ctx = open_motor()
    with ctx as motor:
        for label, score, received in predictions(model, command, lambda: False):
            fresh = time.monotonic() - received < MAX_SAMPLE_AGE
            if motor is not None:
                if fresh and score > .80 and label in ("wrist_extension", "wrist_flexion"):
                    motor.update(label, received)
                else:
                    motor.standby()
            print(f"{label:16} {score:5.1%}" + (f"  Motor: {motor.state}" if motor else ""), flush=True)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
