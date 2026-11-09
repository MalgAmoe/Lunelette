#!/usr/bin/env python3
"""Optional SDK smoke against the local fake server; absence is a skip, not compatibility."""
import importlib.metadata
import json
import subprocess
import sys


def main():
    try:
        version = importlib.metadata.version("openai")
    except importlib.metadata.PackageNotFoundError:
        print("SKIP: OpenAI SDK is not installed; no SDK compatibility claim")
        return 77
    from openai import OpenAI, BadRequestError, NotFoundError
    process = subprocess.Popen([sys.argv[1], "--port", "0", "--tick-ms", "1"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        port = json.loads(process.stderr.readline())["port"]
        with OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local-only", max_retries=0) as client:
            model = client.models.list().data[0].id
            messages = [dict(role="user", content="hi")]
            result = client.chat.completions.create(model=model, messages=messages, temperature=0.0)
            if result.choices[0].message.content != "A€😀Z" or result.usage.completion_tokens != 10:
                raise RuntimeError(result)
            chunks = list(client.chat.completions.create(model=model, messages=messages,
                          stream=True, stream_options=dict(include_usage=True)))
            if "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) != "A€😀Z":
                raise RuntimeError(chunks)
            if chunks[-1].choices or chunks[-1].usage.completion_tokens != 10:
                raise RuntimeError(chunks[-1])
            for kwargs, exception in [(dict(model="unknown", messages=messages), NotFoundError),
                                      (dict(model=model, messages=messages, temperature=1), BadRequestError)]:
                try:
                    client.chat.completions.create(**kwargs)
                except exception:
                    pass
                else:
                    raise RuntimeError("Expected SDK error")
        print(f"SDK {version} local fake-generator smoke PASS; not full API/model compatibility")
    finally:
        process.terminate()
        try:
            process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=3)
            raise RuntimeError("SDK fixture shutdown timed out; killed")
        if process.returncode:
            raise RuntimeError(f"Server exit {process.returncode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
