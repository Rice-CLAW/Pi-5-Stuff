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


async def supervise(args, snapshot):
    command = [str(args.worker_python), '-u', str(args.worker), '--address', args.address,
               '--model', str(args.model), '--kinesis', str(args.kinesis)]
    while True:
        process = None
        snapshot.accept({'event': 'waiting'})
        try:
            logging.info('Starting Meta inference worker')
            process = await asyncio.create_subprocess_exec(
                *command, cwd=str(args.worker.parent), stdout=asyncio.subprocess.PIPE,
                limit=65536)
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    logging.debug('Worker: %s', line.decode(errors='replace').strip())
                    continue
                if not isinstance(event, dict):
                    continue
                snapshot.accept(event)
                if event.get('event') == 'error':
                    logging.error('Meta worker: %s', event.get('message'))
            await process.wait()
            raise RuntimeError(f'Worker exited with code {process.returncode}')
        except asyncio.CancelledError:
            raise
        except Exception:
            snapshot.accept({'event': 'error'})
            logging.exception('Meta stream stopped; retrying in 5 seconds')
        finally:
            if process is not None and process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 10)
                except asyncio.TimeoutError:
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
            logging.warning('This inference endpoint is read-only; received command ignored')

        server.read_request_func = read
        server.write_request_func = write
        await server.start()
        started = True
        logging.info('CLAW-Pi advertising; live Meta prediction protocol v2')
        worker_task = asyncio.create_task(supervise(args, snapshot))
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
    parser.add_argument('--model', type=Path, required=True, help='Existing wrist or Timothy run directory/joblib')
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
    for name in ('worker_python', 'worker', 'kinesis', 'model'):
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
