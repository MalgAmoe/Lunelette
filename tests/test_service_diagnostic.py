"""Explicit stdio transport regressions, no weights or GPU. Active under -O."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from workload_client import Service


def check(value, detail='diagnostic protocol check failed'):
    if not value:
        raise RuntimeError(detail)


def raw(binary):
    child = subprocess.Popen([binary, '--tick-ms', '0'], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        check(select.select([child.stderr], [], [], 3)[0])
        check(json.loads(child.stderr.readline())['event'] == 'diagnostic_ready')
        for command in [dict(id=1, command='health'),
                        dict(id=2, command='GET', path='/health'),
                        dict(id=3, command='health', method='GET')]:
            child.stdin.write(json.dumps(command).encode() + b'\n')
            child.stdin.flush()
            check(select.select([child.stdout], [], [], 3)[0])
            reply = json.loads(child.stdout.readline())
            check(reply['id'] == command['id'])
            check(reply['status'] == (200 if command['id'] == 1 else 400), reply)
        child.stdin.write(b'{"id":4,"id":5,"command":"health"}\n')
        child.stdin.flush()
        check(select.select([child.stdout], [], [], 3)[0])
        check(json.loads(child.stdout.readline())['status'] == 400)
        child.stdin.close()
        check(child.wait(timeout=3) == 0)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)
        for stream in (child.stdin, child.stdout, child.stderr):
            stream.close()
    # Input bounds, NUL and broken output terminate without hanging a worker.
    for data in [b'x' * 524289, b'\0', b'{\"id\":1']:
        child = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            child.communicate(data, timeout=5)
            check(child.returncode != 0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=3)
    child = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        child.stdout.close()
        child.communicate(b'{"id":1,"command":"health"}\n', timeout=3)
        check(child.returncode != 0)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)


def blocked_output(binary):
    child = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        os.set_blocking(child.stdin.fileno(), False)
        data = b'{"id":1,"command":"health"}\n' * 10000
        offset = 0
        deadline = time.monotonic() + 6
        while offset < len(data) and child.poll() is None and time.monotonic() < deadline:
            if select.select([], [child.stdin], [], .05)[1]:
                try:
                    offset += os.write(child.stdin.fileno(), data[offset:offset + 4096])
                except BlockingIOError:
                    pass
                except BrokenPipeError:
                    break
        check(child.wait(timeout=3) != 0, 'blocked stdout did not fail closed')
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)
        for stream in (child.stdin, child.stdout, child.stderr):
            stream.close()


def main():
    binary = str(Path(sys.argv[1]).resolve())
    if len(sys.argv) > 2:
        # A stalled shared destructor must terminate the process, never free
        # worker-owned state or wait indefinitely on EOF.
        started = time.monotonic()
        result = subprocess.run([sys.argv[2]], input=b"", capture_output=True, timeout=5)
        check(result.returncode == 1 and time.monotonic() - started < 5)
    raw(binary)
    blocked_output(binary)
    with tempfile.TemporaryDirectory() as directory:
        service = Service(binary, Path(directory) / 'evidence', tick_ms=30)
        try:
            check(service.request('POST', '/sessions', {})[0] == 200)
            check(service.request('POST', '/sessions/1/messages', {'role': 'user', 'content': 'hi'})[0] == 200)
            result = service.generate(1, 'one', 10)
            check(result['text'] == 'A€😀Z' and result['event'] == 'completed', result)
            check(service.request('POST', '/sessions/1/reset', {})[0] == 200)
            check(service.request('POST', '/sessions/1/messages', {'role': 'user', 'content': 'hi'})[0] == 200)
            check(service.generate(1, 'cancel', 10, cancel=True)['event'] == 'cancelled')
            service.request('POST', '/sessions/1/reset', {})
            service.request('POST', '/sessions/1/messages', {'role': 'user', 'content': 'hi'})
            duplicates = []
            def duplicate_callback(event):
                if not duplicates:
                    duplicates.append(True)
                    try:
                        service.generate(1, 'original', 10)
                    except ValueError as error:
                        check('duplicate diagnostic stream identity' in str(error), error)
                    else:
                        raise RuntimeError('duplicate generation accepted')
            result = service.generate(1, 'original', 10, on_event=duplicate_callback)
            check(duplicates and result['text'] == 'A€😀Z' and result['event'] == 'completed', result)
            check(service.request('GET', '/health')[0] == 200)
            service.request('POST', '/sessions/1/reset', {})
            service.request('POST', '/sessions/1/messages', {'role': 'user', 'content': 'hi'})
            check(service.generate(1, 'after-duplicate', 10)['text'] == 'A€😀Z')
            service.request('POST', '/sessions/1/reset', {})
            service.request('POST', '/sessions/1/messages', {'role': 'user', 'content': 'hi'})
            def callback(event):
                check(service.request('GET', '/info')[0] == 200)
                if event['event'] == 'text_delta':
                    raise ValueError('callback abort')
            try:
                service.generate(1, 'abandon', 10, on_event=callback)
            except ValueError as error:
                check(str(error) == 'callback abort')
            else:
                raise RuntimeError('callback did not abort')
            check(service.request('GET', '/requests/abandon')[1]['status'] == 'cancelled')
            check(service.request('GET', '/health')[0] == 200)
        finally:
            check(service.close())
    print('stdio explicit commands/identity/cancel/callback/EOF/bounds/broken-pipe PASS')


if __name__ == '__main__':
    main()
