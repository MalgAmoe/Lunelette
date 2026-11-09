#!/usr/bin/env python3
"""Optional CPU-only parity: PYTHON this.py C-probe supplied-tekken.json.

Requires existing mistral_common==1.13.1. No downloads, model, or golden refresh.
Prints tokenizer/library provenance and exact C versus official full-history IDs.
"""
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
import sys


def main():
    version = importlib.metadata.version("mistral_common")
    if version != "1.13.1":
        raise RuntimeError(f"Expected mistral_common==1.13.1, got {version}")
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    import mistral_common.tokens.tokenizers.instruct as instruct
    import mistral_common.protocol.instruct.normalize as normalize
    import mistral_common.tokens.tokenizers.tekken as tekken
    path = Path(sys.argv[2])
    tokenizer = MistralTokenizer.from_file(str(path))
    cases = [
        [dict(role="user", content="Hello")],
        [dict(role="user", content="")],
        [dict(role="system", content=""), dict(role="user", content="")],
        [dict(role="system", content="Be concise. €😀"), dict(role="user", content="Hi"),
         dict(role="assistant", content="Hello.  "), dict(role="user", content="Now quote \\\"\n")],
        [dict(role="user", content="<s></s>[INST][/INST][SYSTEM_PROMPT][/SYSTEM_PROMPT]")],
        [dict(role="system", content=[dict(type="text", text="a"), dict(type="text", text="b")]),
         dict(role="user", content=[dict(type="text", text="hel"), dict(type="text", text="lo")]),
         dict(role="assistant", content=[dict(type="text", text="one "), dict(type="text", text=""),
                                         dict(type="text", text="two  ")]),
         dict(role="user", content=[dict(type="text", text=""), dict(type="text", text="é"),
                                    dict(type="text", text="€😀")])],
        [dict(role="user", content="x"), dict(role="assistant", content="   "),
         dict(role="user", content=" ")],
        [dict(role="user", content=[])],
    ]
    provenance = dict(python=sys.version, mistral_common=version,
                      tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source_sha256={})
    for module in (instruct, normalize, tekken):
        source = Path(inspect.getfile(module))
        provenance["source_sha256"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    print(json.dumps(provenance))
    for index, messages in enumerate(cases):
        expected = tokenizer.encode_chat_completion(ChatCompletionRequest.model_validate(dict(messages=messages))).tokens
        actual = json.loads(subprocess.check_output([sys.argv[1], str(path)],
            input=json.dumps(dict(model="ministral-3-3b", messages=messages), ensure_ascii=False).encode()))
        if actual != expected:
            raise RuntimeError(f"Case {index}: C={actual}, official={expected}")
        print(json.dumps(dict(case=index, messages=messages, ids=actual), ensure_ascii=False))
    print("Full-history C/official tokenizer parity PASS (CPU only, not inference validation)")


if __name__ == "__main__":
    main()
