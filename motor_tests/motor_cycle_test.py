from time import sleep

from gpiozero import DigitalOutputDevice, PWMOutputDevice

DUTY_CYCLE = 0.2
RUN_SECONDS = 1.8
REVERSAL_PAUSE = 0.2

with (
    DigitalOutputDevice(25, initial_value=False) as standby_1,
    DigitalOutputDevice(6, initial_value=False) as standby_2,

    # Motor 1: Board 1, channel A
    DigitalOutputDevice(23, initial_value=False) as ain1,
    DigitalOutputDevice(24, initial_value=False) as ain2,
    PWMOutputDevice(18, initial_value=0, frequency=500) as pwm_a,

    # Motor 2: Board 1, channel B
    DigitalOutputDevice(16, initial_value=False) as bin1,
    DigitalOutputDevice(20, initial_value=False) as bin2,
    PWMOutputDevice(12, initial_value=0, frequency=500) as pwm_b,

    # Motor 3: Board 2, channel A
    DigitalOutputDevice(19, initial_value=False) as cin1,
    DigitalOutputDevice(26, initial_value=False) as cin2,
    PWMOutputDevice(13, initial_value=0, frequency=500) as pwm_c,
):
    try:
        print("Cycling all three motors. Press Ctrl+C to stop.")

        while True:
            for forward in (True, False):
                ain1.value = forward
                ain2.value = not forward
                bin1.value = forward
                bin2.value = not forward
                cin1.value = forward
                cin2.value = not forward

                pwm_a.value = DUTY_CYCLE
                pwm_b.value = DUTY_CYCLE
                pwm_c.value = DUTY_CYCLE
                standby_1.on()
                standby_2.on()

                print("Forward" if forward else "Backward")
                sleep(RUN_SECONDS)

                standby_1.off()
                standby_2.off()
                pwm_a.value = 0
                pwm_b.value = 0
                pwm_c.value = 0
                sleep(REVERSAL_PAUSE)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        standby_1.off()
        standby_2.off()
        pwm_a.value = 0
        pwm_b.value = 0
        pwm_c.value = 0
