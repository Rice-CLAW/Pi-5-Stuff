"""Play Pong against the computer with the four-class wrist model."""

from threading import Event, Thread
from time import monotonic

from timothy_inference import MAX_SAMPLE_AGE, inputs, parser_for, predictions

SERVE_SPEED = 450
MAX_SPEED = 800
SPEED_PER_HIT = 12


def play(model, command):
    import pygame as pg

    pg.init()
    screen = pg.display.set_mode((800, 500))
    pg.display.set_caption("Wrist Pong")
    font = pg.font.Font(None, 28)
    clock = pg.time.Clock()
    stop = Event()
    latest = ("Waiting for EMG", 0.0, 0.0)
    error = None

    def listen():
        nonlocal latest, error
        try:
            for sample in predictions(model, command, stop.is_set):
                latest = sample
        except Exception as exc:
            error = str(exc)

    worker = Thread(target=listen)
    worker.start()

    left = right = 250.0
    x, y = 400.0, 250.0
    vx, vy = -SERVE_SPEED, 85.0
    scores = [0, 0]
    paused = False

    try:
        while not stop.is_set():
            dt = min(clock.tick(60) / 1000, 0.05)

            for event in pg.event.get():
                if event.type == pg.QUIT:
                    stop.set()
                elif event.type == pg.KEYDOWN:
                    if event.key == pg.K_ESCAPE:
                        stop.set()
                    elif event.key == pg.K_SPACE:
                        paused = not paused

            if error:
                raise RuntimeError(error)

            label, confidence, stamp = latest
            fresh = monotonic() - stamp < MAX_SAMPLE_AGE and label != "waiting"

            if fresh and not paused:
                direction = {
                    "wrist_extension": -1,
                    "wrist_flexion": 1,
                }.get(label, 0)

                if confidence > 0.80:
                    left = max(90, min(450, left + direction * 320 * dt))

                right += max(-125 * dt, min(125 * dt, y - right))
                right = max(90, min(450, right))

                previous_x, previous_y = x, y
                x += vx * dt
                y += vy * dt

                if y <= 46 or y >= 494:
                    y = max(46, min(494, y))
                    vy = -vy

                for paddle_x, paddle_y, sign in [(38, left, 1), (762, right, -1)]:
                    contact_x = paddle_x + sign * 11

                    if vx * sign >= 0:
                        continue
                    if not min(previous_x, x) <= contact_x <= max(previous_x, x):
                        continue

                    fraction = (contact_x - previous_x) / (x - previous_x)
                    contact_y = previous_y + fraction * (y - previous_y)
                    if abs(contact_y - paddle_y) > 55:
                        continue

                    vx = sign * min(MAX_SPEED, abs(vx) + SPEED_PER_HIT)
                    vy = 3.1 * (contact_y - paddle_y)
                    x, y = contact_x, contact_y
                    break

                if x < 0 or x > 800:
                    scores[int(x < 0)] += 1
                    vx = SERVE_SPEED if x < 0 else -SERVE_SPEED
                    x, y, vy = 400.0, 250.0, 85.0

            screen.fill((20, 35, 48))
            for paddle_x, paddle_y in [(38, left), (762, right)]:
                pg.draw.rect(
                    screen,
                    (111, 207, 227),
                    (paddle_x - 5, int(paddle_y) - 50, 10, 100),
                )

            pg.draw.circle(screen, (255, 224, 132), (int(x), int(y)), 6)

            status = "Paused" if paused else (label if fresh else "Waiting for EMG")
            message = (
                f"You  {scores[0]}   |   {scores[1]}  CPU     "
                f"{status}     Space: pause   Esc: exit"
            )
            screen.blit(font.render(message, True, "white"), (14, 10))
            pg.display.flip()
    finally:
        stop.set()
        worker.join()
        pg.quit()


if __name__ == "__main__":
    parser = parser_for(__doc__)
    try:
        play(*inputs(parser, parser.parse_args()))
    except KeyboardInterrupt:
        pass
