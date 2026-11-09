# Lunelette

A learning-first Ministral 3 3B **text-only** inference engine in C, with one resident Metal/MPS runtime on Apple Silicon. It provides a persistent local service, streamed multi-turn sessions, fixed tool profiles, checkpoints and a single-turn CLI.

See [supported scope and limitations](docs/limitations.md) for capabilities and source-bound validation evidence.

## Quickstart

Requires macOS 15+, supported Apple Silicon, Make and Command Line Tools/macOS SDK. Development validation used M5/32 GiB. Python 3 is needed for this optional client, not the native engine. Supply the official mixed FP8/BF16 single-file checkpoint and Tekken 13 `tekken.json`; the ignored paths below are placeholders, not bundled resources. Nothing is downloaded automatically.

Run from the repository root:

```sh
make server
./build/lunelette-server \
  --model models/Ministral-3-3B-Instruct-2512-FP8/model.safetensors \
  --tokenizer models/tekken.json \
  --strategy compact-fp8-arithmetic --prefill mps --port 8080
```

In another terminal, use `node tools/openai_chat.mjs --base-url http://127.0.0.1:8080/v1` with an installed OpenAI JS SDK, or any client implementing the [supported Chat Completions subset](docs/guides/openai.md). No API selector is needed or accepted. The server exposes only Chat Completions, models and read-only health/info on loopback.

Internal ledger/checkpoint/replay/tool diagnostics use a separate `make diagnostic` stdio executable (`build/lunelette-diagnostic`), never public HTTP. See [interactive diagnostics](docs/guides/interactive.md) and [workloads](docs/guides/workloads.md). No model is downloaded automatically.

## Learn and develop

- [Documentation](docs/README.md): task-oriented guide to the engine.
- [OpenAI-compatible text chat](docs/guides/openai.md): the public JSON/SSE interface and supported histories.
- [Interactive commands](docs/guides/interactive.md) and [repeatable workloads/scoring](docs/guides/workloads.md).
- [Engine design](docs/reference/engine.md), [service contract](docs/reference/service.md), [fixed tools](docs/reference/tools.md) and [tokenizer](docs/reference/tokenizer.md).
- [Testing](docs/development/testing.md) and [validation contracts](docs/development/validation.md).

`make host-test` runs host/protocol tests without GPU, weights or Python. **`make test` uses the GPU**, although it is model-free and Python-free. Optional `make dev-check` also uses Python and loopback sockets. Choose the appropriate tier from the testing guide; use fresh build directories when changing flags. `make clean` removes all of `build/`, including retained evidence builds.

Source is organized as `include/` and `src/` for C contracts/runtime, `service/` for HTTP/session logic, `tests/` for maintained regression coverage and `tools/` for optional clients/validation. [Project standards](AGENTS.md) govern changes. Weights, environments and generated run evidence do not belong in Git.

## Attribution and distribution

Inspired by antirez's [DwarfStar](https://github.com/antirez/ds4): tensor descriptors, data-base offsets and lazy shard access informed the design. The parser and reader are original; no DwarfStar code was reused or modified, and no upstream checkout is required. Transformers YaRN adaptations and Unicode-table notices are retained in [NOTICE](NOTICE) and its referenced license files. Adapted code must retain the required attribution and licenses.

The project's own distribution license has not yet been selected.
