#!/usr/bin/env python3
"""Phone BLE peripheral and supervisor for the existing Meta inference process."""
import argparse
import asyncio
import json
import logging
from pathlib import Path
import re
import signal
import sys

from protocol import Snapshot

SERVICE = '802b1000-6a92-4a6f-9b2b-769c88951a01'
COMMAND = '802b1001-6a92-4a6f-9b2b-769c88951a01'
STATUS = '802b1002-6a92-4a6f-9b2b-769c88951a01'
DATA = '802b1003-6a92-4a6f-9b2b-769c88951a01'


async def supervise(args, snapshot, commands):
    command = [str(args.worker_python), '-u', str(args.worker), '--address', args.address,
               '--output-dir', str(args.output_dir), '--kinesis', str(args.kinesis),
               '--classifier', args.classifier, '--features', args.features,
               '--seconds', str(args.seconds), '--settle', str(args.settle), '--seed', str(args.seed)]
    if args.four_class:
        command.append('--four-class')
    while True:
        process = None
        tasks = []
        snapshot.online = False
        snapshot.reset()
        snapshot.state['four_class'] = args.four_class
        while not commands.empty():
            commands.get_nowait()
        try:
            logging.info('Starting phone-guided Meta calibration worker')
            process = await asyncio.create_subprocess_exec(
                *command, cwd=str(args.worker.parent), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, limit=65536)

            async def read_events():
                while True:
                    line = await process.stdout.readline()
                    if not line:
                        raise RuntimeError('Meta worker exited')
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        logging.debug('Worker: %s', line.decode(errors='replace').strip())
                        continue
                    if isinstance(event, dict):
                        snapshot.accept(event)
                        if event.get('event') == 'state':
                            snapshot.online = True
                        if event.get('event') == 'error':
                            logging.error('Meta worker: %s', event.get('message'))

            async def write_commands():
                while True:
                    request = await commands.get()
                    process.stdin.write((json.dumps(request) + '\n').encode())
                    await process.stdin.drain()

            tasks = [asyncio.create_task(read_events()), asyncio.create_task(write_commands())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except asyncio.CancelledError:
            raise
        except Exception:
            snapshot.accept({'event': 'error'})
            logging.exception('Meta worker stopped; retrying in 5 seconds. Restart calibration after reconnect.')
        finally:
            snapshot.online = False
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if process is not None and process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 15)
                except asyncio.TimeoutExpired:
                    process.kill()
                    await process.wait()
        await asyncio.sleep(5)


async def run(args):
    from bless import BlessServer, GATTCharacteristicProperties as P, GATTAttributePermissions as A
    from dbus_next.service import ServiceInterface, method
    from dbus_next import DBusError
    class Agent(ServiceInterface):
        def __init__(self):
            super().__init__('org.bluez.Agent1')
        @method()
        def Release(self): pass
        @method()
        def Cancel(self): logging.info('Pairing canceled')
        @method()
        def RequestConfirmation(self, device: 'o', passkey: 'u'):
            logging.info('Automatically accepting pairing confirmation for %s', device)
        @method()
        def RequestAuthorization(self, device: 'o'): pass
        @method()
        def AuthorizeService(self, device: 'o', uuid: 's'): pass
        @method()
        def DisplayPinCode(self, device: 'o', pincode: 's'): pass
        @method()
        def DisplayPasskey(self, device: 'o', passkey: 'u', entered: 'q'): pass
        @method()
        def RequestPinCode(self, device: 'o') -> 's':
            raise DBusError('org.bluez.Error.Rejected', 'Legacy PIN entry is not supported')
        @method()
        def RequestPasskey(self, device: 'o') -> 'u':
            raise DBusError('org.bluez.Error.Rejected', 'Passkey entry is not supported')

    snapshot = Snapshot(args.threshold)
    snapshot.online = False
    commands = asyncio.Queue(maxsize=32)
    server = BlessServer(name='CLAW-Pi', loop=asyncio.get_running_loop())
    manager = None
    agent_path = '/org/claw/meta/agent'
    worker_task = None
    started = False
    try:
        await server.setup_task
        if not args.no_auto_pair:
            intro = await server.bus.introspect('org.bluez', '/org/bluez')
            manager = server.bus.get_proxy_object('org.bluez', '/org/bluez', intro).get_interface('org.bluez.AgentManager1')
            server.bus.export(agent_path, Agent())
            await manager.call_register_agent(agent_path, 'NoInputNoOutput')
            await manager.call_request_default_agent(agent_path)
            logging.info('Pi-side automatic pairing enabled')
        await server.add_new_service(SERVICE)
        await server.add_new_characteristic(SERVICE, COMMAND, P.write, bytearray(), A.writeable)
        await server.add_new_characteristic(SERVICE, STATUS, P.read, bytearray(snapshot.status()), A.readable)
        await server.add_new_characteristic(SERVICE, DATA, P.read, bytearray(20), A.readable)

        def read(characteristic, **kwargs):
            return bytearray(snapshot.status() if characteristic.uuid.lower() == STATUS else snapshot.telemetry())

        def write(characteristic, value, **kwargs):
            request = snapshot.command(bytes(value))
            if request and snapshot.online and not commands.full():
                commands.put_nowait(request)
            else:
                logging.warning('Phone command unavailable, invalid or queue full')

        server.read_request_func = read
        server.write_request_func = write
        await server.start()
        started = True
        logging.info('CLAW-Pi advertising; phone calibration + live prediction protocol v3')
        worker_task = asyncio.create_task(supervise(args, snapshot, commands))
        await worker_task
    finally:
        if worker_task:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        if started:
            await server.stop()
        if manager:
            try:
                await manager.call_unregister_agent(agent_path)
            except Exception:
                logging.debug('Agent cleanup', exc_info=True)
        server.bus.disconnect()


def main():
    repo = Path(__file__).resolve().parents[3]
    kinesis_dir = repo / 'Kinesis_Linux'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True, help='Enrolled Meta band Bluetooth address')
    parser.add_argument('--output-dir', type=Path, default=Path.home() / 'wrist_emg_runs')
    parser.add_argument('--classifier', choices=['rf', 'lda', 'svm', 'cnn'], default='rf')
    parser.add_argument('--features', choices=['base', 'hudgins', 'tdar'], default='base')
    parser.add_argument('--four-class', action='store_true', help='Rest 1, Rest 2, extension, flexion')
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--settle', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--worker-python', type=Path, default=kinesis_dir / '.venv/bin/python')
    parser.add_argument('--worker', type=Path, default=kinesis_dir / 'meta_ble_worker.py')
    parser.add_argument('--kinesis', type=Path, default=kinesis_dir / '.venv/bin/kinesis-linux')
    parser.add_argument('--threshold', type=float, default=.80, help='Minimum score to show accepted intent')
    parser.add_argument('--no-auto-pair', action='store_true')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}', args.address):
        parser.error('Invalid Meta band Bluetooth address')
    if not 0 <= args.threshold <= 1:
        parser.error('threshold must be between 0 and 1')
    if not .5 <= args.seconds <= 30 or not 0 <= args.settle <= 10:
        parser.error('seconds must be .5–30 and settle 0–10')
    args.output_dir = args.output_dir.expanduser().absolute()
    for name in ('worker_python', 'worker', 'kinesis'):
        path = getattr(args, name).expanduser().absolute()
        if not path.exists():
            parser.error(f'{name} missing: {path}')
        setattr(args, name, path)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    # Cancellation closes the band worker before unregistering the phone server.
    async def entry():
        task = asyncio.current_task()
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        await run(args)
    try:
        asyncio.run(entry())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass


if __name__ == '__main__':
    main()
