"""Fail-closed stdio regressions; synthetic child, no model or GPU."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from workload_client import Service
import diagnostic_transport


class DiagnosticWrites(unittest.TestCase):
    def test_partial_write_poison_wakes_pending_and_write_waiter(self):
        self.blocked_write()

    def test_partial_write_error_poison(self):
        self.blocked_write(inject_error=True)

    def blocked_write(self, inject_error=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root / 'child'
            child.write_text('#!' + sys.executable + '\n' + '''import json, sys, time
print(json.dumps({'event': 'diagnostic_ready'}), file=sys.stderr, flush=True)
for body in ({'operational_test_service': True, 'model_loaded': False},
             {'generator': 'diagnostic_test_generator', 'runtime_ready': False}):
    command = json.loads(sys.stdin.buffer.readline())
    print(json.dumps({'id': command['id'], 'status': 200, 'stream': False, 'body': body}), flush=True)
time.sleep(60)
''')
            child.chmod(0o700)
            service = Service(child, root / 'evidence')
            transport = service.transport
            results = {}
            threads = []
            wrote = threading.Event()
            original_write = os.write
            writes = []

            def observed_write(fd, data):
                result = original_write(fd, data)
                writes.append(result)
                if len(data) > 100000:
                    wrote.set()
                    if inject_error:
                        raise OSError('synthetic partial write failure')
                return result

            def call(name, command, timeout):
                try:
                    transport.send(command, timeout)
                except BaseException as error:
                    results[name] = error

            def start(name, command, timeout):
                thread = threading.Thread(target=call, args=(name, command, timeout), daemon=True)
                threads.append(thread)
                thread.start()

            try:
                # This request is fully written but can never receive a reply.
                start('pending', {'command': 'health'}, 8)
                deadline = time.monotonic() + 2
                while not transport.pending and time.monotonic() < deadline:
                    time.sleep(.001)
                self.assertTrue(transport.pending)
                with patch.object(diagnostic_transport.os, 'write', side_effect=observed_write):
                    start('partial', {'command': 'message', 'body': 'x' * 500000}, .3)
                    self.assertTrue(wrote.wait(2), 'no partial pipe write')
                    start('waiter', {'command': 'health'}, 8)
                    for thread in threads:
                        thread.join(2)
                    self.assertFalse(any(t.is_alive() for t in threads), 'poison did not wake callers')
                    self.assertEqual(set(results), {'pending', 'partial', 'waiter'})
                    expected = OSError if inject_error else TimeoutError
                    self.assertTrue(all(isinstance(e, expected) for e in results.values()), results)
                    count = len(writes)
                    with self.assertRaises(expected):
                        transport.send({'command': 'health'}, .05)
                    self.assertEqual(len(writes), count, 'write after stream poisoning')
                    self.assertIsNotNone(transport.error)
            finally:
                started = time.monotonic()
                service.close()
                self.assertLess(time.monotonic() - started, 4)
                self.assertIsNotNone(service.process.poll())
                for thread in threads:
                    thread.join(2)
                self.assertFalse(any(t.is_alive() for t in threads))


if __name__ == '__main__':
    unittest.main()
