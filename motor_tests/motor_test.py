from contextlib import ExitStack
from math import isfinite
from time import sleep

from gpiozero import DigitalOutputDevice, PWMOutputDevice

DEFAULT_DUTY_CYCLE = 0.15
REVERSAL_PAUSE = 0.2

# BCM GPIO numbers: IN1, IN2, PWM
MOTOR_PINS = (
    (23, 24, 18),  # Motor 1: Board 1, channel A
    (16, 20, 12),  # Motor 2: Board 1, channel B
    (19, 26, 13),  # Motor 3: Board 2, channel A
)


def parse_pwm(command):
    parts = command.split()

    if len(parts) < 3:
        raise ValueError("Usage: pwm <motor(s)> <duty_cycle>")

    try:
        duty = float(parts[-1])
    except ValueError:
        raise ValueError("Duty cycle must be a number from 0.0 to 1.0.") from None

    if not isfinite(duty) or not 0 <= duty <= 1:
        raise ValueError("Duty cycle must be between 0.0 and 1.0.")

    selection = " ".join(parts[1:-1]).replace(",", " ").split()

    if selection == ["all"]:
        return [0, 1, 2], duty

    if not selection or any(item not in ("1", "2", "3") for item in selection):
        raise ValueError("Choose motors 1, 2, 3, or all.")

    indexes = sorted({int(item) - 1 for item in selection})
    return indexes, duty


def main():
    with ExitStack() as stack:
        standby_1 = stack.enter_context(
            DigitalOutputDevice(25, initial_value=False)
        )
        standby_2 = stack.enter_context(
            DigitalOutputDevice(6, initial_value=False)
        )

        motors = []
        for in1_pin, in2_pin, pwm_pin in MOTOR_PINS:
            in1 = stack.enter_context(
                DigitalOutputDevice(in1_pin, initial_value=False)
            )
            in2 = stack.enter_context(
                DigitalOutputDevice(in2_pin, initial_value=False)
            )
            pwm = stack.enter_context(
                PWMOutputDevice(
                    pwm_pin,
                    initial_value=0,
                    frequency=500,
                )
            )
            motors.append((in1, in2, pwm))

        enabled = [True, True, True]
        duties = [DEFAULT_DUTY_CYCLE] * 3
        direction = None

        def standby():
            standby_1.off()
            standby_2.off()
            for _, _, pwm in motors:
                pwm.value = 0

        def apply_outputs():
            standby()

            running = [
                enabled[index]
                and direction is not None
                and duties[index] > 0
                for index in range(3)
            ]

            for index, (in1, in2, pwm) in enumerate(motors):
                if running[index]:
                    in1.value = direction == "f"
                    in2.value = direction == "r"
                    pwm.value = duties[index]
                else:
                    # Coast an inactive channel when its board is enabled.
                    in1.off()
                    in2.off()
                    pwm.value = 1

            if running[0] or running[1]:
                standby_1.on()
            if running[2]:
                standby_2.on()

        def show_status():
            state = {
                None: "standby",
                "f": "forward",
                "r": "backward",
            }[direction]
            print(f"Direction: {state}")
            for index in range(3):
                selected = "ON" if enabled[index] else "OFF"
                print(
                    f"  Motor {index + 1}: {selected}, "
                    f"PWM {duties[index]:.1%}"
                )

        print("f/r = direction, s = standby")
        print("1/2/3 = toggle motor, all/none = enable/disable all")
        print("pwm <motor(s)> <duty_cycle> = set PWM from 0.0 to 1.0")
        print("Examples: pwm 1 0.20 | pwm 1,3 0.15 | pwm all 0.15")
        print("status = show settings, q = quit")
        show_status()

        try:
            while True:
                command = input("Motor> ").strip().lower()

                if not command:
                    continue

                if command == "q":
                    break

                if command.split()[0] == "pwm":
                    try:
                        indexes, duty = parse_pwm(command)
                    except ValueError as error:
                        print(error)
                        continue

                    for index in indexes:
                        duties[index] = duty
                    apply_outputs()

                elif command in ("f", "r"):
                    if direction is not None and direction != command:
                        standby()
                        sleep(REVERSAL_PAUSE)
                    direction = command
                    apply_outputs()

                elif command == "s":
                    direction = None
                    standby()

                elif command in ("1", "2", "3"):
                    index = int(command) - 1
                    enabled[index] = not enabled[index]
                    apply_outputs()

                elif command == "all":
                    enabled[:] = [True, True, True]
                    apply_outputs()

                elif command == "none":
                    enabled[:] = [False, False, False]
                    apply_outputs()

                elif command != "status":
                    print("Unknown command.")
                    continue

                show_status()

        except (KeyboardInterrupt, EOFError):
            print("\nStopped.")
        finally:
            standby()


if __name__ == "__main__":
    main()
