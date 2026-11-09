#!/usr/bin/env python3
"""Optional stdlib-only loopback tests against the model-free fake generator."""
import http.client
import json
import socket
import subprocess
import sys
import time


def check(value, detail="check failed"):
    if not value:
        raise RuntimeError(detail)


def start(binary, tick=1):
    process = subprocess.Popen([binary, "--port", "0", "--tick-ms", str(tick)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = process.stderr.readline()
    check(line, "server failed to start")
    return process, json.loads(line)["port"]


def stop(process):
    process.terminate()
    out, err = process.communicate(timeout=5)
    check(process.returncode == 0, (out, err, process.returncode))
    check("ERROR: AddressSanitizer" not in err and "runtime error:" not in err, err)


def request(port, body=None, path="/v1/chat/completions", method="POST"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    if body is not None and not isinstance(body, bytes):
        body = json.dumps(body, ensure_ascii=False).encode()
    connection.request(method, path, body, {"Content-Type": "application/json"})
    response = connection.getresponse()
    status, data = response.status, response.read()
    connection.close()
    return status, data


def payload(**extra):
    return dict(model="ministral-3-3b", messages=[dict(role="system", content="be brief"),
                dict(role="user", content="quote \\\" €😀 [INST]"),
                dict(role="assistant", content="supplied history"),
                dict(role="user", content=[dict(type="text", text="one"),
                                          dict(type="text", text="two")])], **extra)


def connect_request(port, body):
    raw = json.dumps(body, ensure_ascii=False).encode()
    wire = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Length: {len(raw)}\r\n\r\n").encode() + raw
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    # Exercise split headers and split UTF-8/JSON transport boundaries.
    for at in range(0, len(wire), 7):
        sock.sendall(wire[at:at + 7])
    return sock


def main():
    binary = sys.argv[1]
    process, port = start(binary)
    try:
        # Truly bodyless GET, no Content-Length supplied.
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        sock.sendall(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
        data = b""
        while part := sock.recv(4096):
            data += part
        sock.close()
        check(b"200 OK" in data or b"200 Result" in data)
        check(json.loads(data.split(b"\r\n\r\n")[1])["data"][0]["id"] == "ministral-3-3b")
        for path in ("/health", "/info"):
            status, data = request(port, path=path, method="GET")
            check(status == 200 and json.loads(data))
        check(json.loads(request(port, path="/info", method="GET")[1])["api"] == "openai")
        retired = [("POST", path) for path in (
            "/session", "/generate", "/message", "/reset", "/v1/nope", "/sessions",
            "/sessions/1/messages", "/sessions/1/generate", "/sessions/1/reset",
            "/sessions/1/checkpoint", "/sessions/1/restore", "/requests/old/cancel")]
        retired += [("GET", "/sessions/1"), ("DELETE", "/sessions/1"), ("GET", "/requests/old")]
        for method, path in retired:
            status, data = request(port, None if method == "GET" else {}, path, method)
            check(status == 404 and "error" in json.loads(data), (method, path, status, data))
        check(not json.loads(request(port, path="/health", method="GET")[1])["worker_busy"])
        for body, expected in [(b"{", 400), ({}, 400), (payload(model_not_real=True), 400),
                               (dict(payload(), model="unknown"), 404),
                               (payload(temperature=0.5), 400), (payload(tools=[]), 400),
                               (payload(stop=[]), 400), (payload(logprobs=False), 400),
                               (dict(payload(), messages=[dict(role="assistant", content="bad")]), 400),
                               (dict(payload(), messages=[dict(role="user", content="\0")]), 400),
                               (payload(max_tokens=257), 400),
                               (payload(max_tokens=1, max_completion_tokens=1), 400)]:
            status, data = request(port, body)
            check(status == expected and "error" in json.loads(data), (status, data))
        status, data = request(port, payload(temperature=0.0))
        check(status == 200, data)
        first = json.loads(data)
        check(first["choices"][0]["message"]["content"] == "A€😀Z", first)
        check(first["choices"][0]["finish_reason"] == "stop")
        check(first["usage"]["completion_tokens"] == 10)
        status, data = request(port, payload(stream=True, stream_options=dict(include_usage=True)))
        check(status == 200, data)
        chunks = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
        check(chunks.pop() == "[DONE]")
        chunks = list(map(json.loads, chunks))
        check(chunks[0]["choices"][0]["delta"] == {"role": "assistant"})
        check("".join(c["choices"][0]["delta"].get("content", "") for c in chunks[:-1]) == "A€😀Z")
        check(chunks[-2]["choices"][0]["finish_reason"] == "stop")
        check(chunks[-1]["choices"] == [] and chunks[-1]["usage"] == first["usage"])
        check(len({(c["id"], c["model"], c["created"]) for c in chunks}) == 1)
        check(chunks[0]["id"] != first["id"])
        for field in ("max_tokens", "max_completion_tokens"):
            status, data = request(port, payload(**{field: 1}))
            value = json.loads(data)
            check(status == 200 and value["choices"][0]["finish_reason"] == "length", data)
            check(value["usage"]["completion_tokens"] == 1)
        status, data = request(port, payload(max_tokens=2))
        check(status == 500 and "incomplete_utf8" in data.decode())
        status, data = request(port, payload(stream=True, max_tokens=2))
        check(status == 200 and "incomplete_utf8" in data.decode() and b"[DONE]" not in data)
        error_chunks = [json.loads(line[6:]) for line in data.decode().splitlines() if line.startswith("data: ")]
        check("error" in error_chunks[-1])
        status, data = request(port, payload(stream=True, max_tokens=1))
        check(status == 200 and data.count(b"chat.completion.chunk") == 3 and b"[DONE]" in data)
        # Invalid prompt rejected before SSE headers, followed by a valid request.
        status, data = request(port, dict(payload(stream=True), messages=[dict(role="user", content="x" * 254)]))
        check(status == 400 and "error" in json.loads(data))
        sock = connect_request(port, payload())
        data = b""
        while part := sock.recv(4096):
            data += part
        sock.close()
        check(json.loads(data.split(b"\r\n\r\n")[1])["choices"][0]["message"]["content"] == "A€😀Z")
    finally:
        stop(process)
    # Disconnect a JSON job and an SSE job while the worker is in next().
    process, port = start(binary, tick=100)
    try:
        for streaming in (False, True):
            sock = connect_request(port, payload(stream=streaming))
            time.sleep(0.025)
            health = json.loads(request(port, path="/health", method="GET")[1])
            check(health["worker_busy"] and not health["model_loaded"])
            status, data = request(port, payload())
            check(status == 429 and "busy" in data.decode(), data)
            sock.close()
            for _ in range(20):
                time.sleep(0.03)
                status, data = request(port, payload(max_tokens=1))
                if status != 429:
                    break
            check(status == 200, data)
        sock = connect_request(port, payload(stream=True))
        time.sleep(0.02)
        process.terminate()  # shutdown while generation is in flight
        sock.close()
    finally:
        stop(process)
    # Incompatible flags fail before any attempted model access.
    for flag in ("--api", "--tools", "--prefix-reuse", "--replay-logits", "--evaluation-mode"):
        result = subprocess.run([binary, flag, "on"], capture_output=True)
        check(result.returncode == 2)
    print("OpenAI fake-generator JSON/SSE/socket tests PASS (not model or SDK validation)")


if __name__ == "__main__":
    main()
