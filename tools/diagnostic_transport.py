"""Bounded explicit-command stdio transport for internal diagnostics only.

HTTP-shaped caller methods are a local compatibility API, never a wire envelope.
The sole reader demultiplexes bytes; callbacks execute on the caller thread.
"""
import json
import queue
import os
import select
import time
import threading


class Transport:
    def __init__(self, process):
        self.process = process
        self.lock = threading.Lock()
        self.pending = {}
        self.events = {}
        self.serial = 0
        self.error = None
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            while True:
                raw = self.process.stdout.readline(65537)
                if not raw:
                    raise EOFError("diagnostic child closed stdout")
                if len(raw) > 65536 or not raw.endswith(b"\n"):
                    raise ValueError("diagnostic reply exceeds bounds")
                value = json.loads(raw)
                with self.lock:
                    if "event" in value:
                        event = value["event"]
                        target = self.events.get(event["id"])
                    else:
                        target = self.pending.get(value["id"])
                    if target is None:
                        raise ValueError("unexpected diagnostic identity")
                    target.put_nowait(value)
        except BaseException as error:
            self.fail(error)

    def fail(self, error):
        """Poison the shared stream and wake callers; Service owns child cleanup."""
        with self.lock:
            if self.error is None:
                self.error = error
            for target in list(self.pending.values()) + list(self.events.values()):
                try:
                    target.put_nowait(self.error)
                except queue.Full:
                    # A full event queue must still deliver the fatal condition.
                    try:
                        target.get_nowait()
                    except queue.Empty:
                        pass
                    target.put_nowait(self.error)

    def connection(self, timeout):
        return Connection(self, timeout)

    def send(self, command, timeout, event_id=None, event_queue=None):
        deadline = time.monotonic() + timeout
        with self.lock:
            if self.error:
                raise self.error
            if len(self.pending) >= 16 or len(self.events) >= 16 or self.serial >= 0xffffffff:
                raise ValueError("diagnostic pending-command limit")
            if event_id is not None and event_id in self.events:
                raise ValueError("duplicate diagnostic stream identity")
            self.serial += 1
            identity = self.serial
            command["id"] = identity
            target = queue.Queue(2)
            self.pending[identity] = target
            if event_id is not None:
                self.events[event_id] = event_queue if event_queue is not None else queue.Queue(128)
        try:
            raw = json.dumps(command).encode() + b"\n"
            if len(raw) > 524288:
                raise ValueError("diagnostic command exceeds 524288 bytes")
            # A separate write lock preserves frames without blocking demultiplexing.
            if not self.write_lock.acquire(timeout=max(0, deadline - time.monotonic())):
                raise TimeoutError("diagnostic write serialization deadline")
            try:
                # A previous writer may have poisoned the stream while we waited.
                with self.lock:
                    if self.error is not None:
                        raise self.error
                offset = 0
                while offset < len(raw):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([], [self.process.stdin], [], remaining)[1]:
                        raise TimeoutError("diagnostic write deadline")
                    try:
                        offset += os.write(self.process.stdin.fileno(), raw[offset:])
                    except BlockingIOError:
                        continue
            except BaseException as error:
                # Never append a new frame after an incomplete write. Publish
                # failure before releasing ownership to the next waiting writer.
                self.fail(error)
                raise
            finally:
                self.write_lock.release()
            reply = receive(target, max(0, deadline - time.monotonic()))
            return reply
        finally:
            with self.lock:
                self.pending.pop(identity, None)

    def start_writes(self):
        os.set_blocking(self.process.stdin.fileno(), False)
        self.write_lock = threading.Lock()


def receive(target, timeout):
    try:
        value = target.get(timeout=timeout)
    except queue.Empty as error:
        raise TimeoutError("diagnostic reply deadline") from error
    if isinstance(value, BaseException):
        raise value
    return value


def operation(method, path, payload):
    parts = path.strip("/").split("/")
    command = {"body": payload.decode() if isinstance(payload, bytes) else payload or ""}
    if method == "GET" and parts in (["health"], ["info"]):
        name = parts[0]
    elif parts == ["sessions"] and method == "POST":
        name = "session_create"
    elif len(parts) in (2, 3) and parts[0] == "sessions":
        command["session"] = int(parts[1])
        if len(parts) == 2:
            name = {"GET": "session_get", "DELETE": "session_close"}[method]
        elif method == "POST":
            name = {"messages": "message", "generate": "generate", "reset": "reset",
                    "checkpoint": "checkpoint", "restore": "restore"}[parts[2]]
        else:
            raise ValueError("unsupported diagnostic operation")
    elif len(parts) in (2, 3) and parts[0] == "requests":
        command["request"] = parts[1]
        if len(parts) == 2 and method == "GET":
            name = "request_get"
        elif len(parts) == 3 and parts[2] == "cancel" and method == "POST":
            name = "cancel"
        else:
            raise ValueError("unsupported diagnostic operation")
    else:
        raise ValueError("unsupported diagnostic operation")
    command["command"] = name
    return command


class Connection:
    def __init__(self, transport, timeout):
        self.transport = transport
        self.timeout = timeout
        self.sock = self
        self.event_id = None
        self.event_queue = None
        self.response = None

    def settimeout(self, timeout):
        self.timeout = timeout

    def request(self, method, path, body=b"", headers=None):
        command = operation(method, path, body)
        if command["command"] == "generate":
            self.event_id = json.loads(command["body"])["id"]
            self.event_queue = queue.Queue(128)
        reply = self.transport.send(command, self.timeout, self.event_id, self.event_queue)
        self.response = Response(self, reply)
        if self.event_id is not None and not reply["stream"]:
            with self.transport.lock:
                if self.transport.events.get(self.event_id) is self.event_queue:
                    self.transport.events.pop(self.event_id)
            self.event_id = None
            self.event_queue = None

    def getresponse(self):
        return self.response

    def close(self):
        if self.event_id is not None:
            with self.transport.lock:
                owned = self.transport.events.get(self.event_id) is self.event_queue
            if not owned:
                self.event_id = None
                self.event_queue = None
                return
            try:
                if self.response is None or not self.response.terminal:
                    self.transport.send({"command": "cancel", "request": self.event_id, "body": "{}"},
                                        min(self.timeout, 2))
                    deadline = time.monotonic() + 2
                    while True:
                        event = receive(self.event_queue,
                                        max(0.001, deadline - time.monotonic()))["event"]
                        if event["event"] in {"completed", "cancelled", "error"}:
                            break
                        if time.monotonic() >= deadline:
                            raise TimeoutError("diagnostic cancel drain deadline")
            finally:
                with self.transport.lock:
                    if self.transport.events.get(self.event_id) is self.event_queue:
                        self.transport.events.pop(self.event_id)
                self.event_id = None
                self.event_queue = None


class Response:
    def __init__(self, connection, reply):
        self.connection = connection
        self.status = reply["status"]
        self.stream = reply["stream"]
        self.data = json.dumps(reply["body"]).encode()
        self.closed = False
        self.terminal = False

    def getheader(self, name):
        return "application/x-ndjson" if self.stream else "application/json"

    def isclosed(self):
        return self.closed

    def close(self):
        self.connection.close()

    def read(self, size=65536):
        result = bytearray()
        while not self.closed:
            chunk = self.read1(size)
            if not chunk:
                break
            result.extend(chunk)
            if len(result) > size:
                raise ValueError("diagnostic response exceeds read bound")
        return bytes(result)

    def read1(self, size):
        if self.closed:
            return b""
        if not self.stream:
            result, self.data = self.data[:size], self.data[size:]
            self.closed = not self.data
            return result
        if self.terminal:
            self.closed = True
            return b""
        connection = self.connection
        value = receive(connection.event_queue, connection.timeout)["event"]
        self.terminal = value["event"] in {"completed", "cancelled", "error"}
        # A whole bounded event is returned as one available-data chunk.
        return json.dumps(value).encode() + b"\n"
