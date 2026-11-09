# Local text Chat Completions

The public C server provides only a bounded OpenAI-shaped text Chat Completions frontend. This is an explicit subset, not full OpenAI API or SDK compatibility; the optional SDK smoke is separate from the dependency-free tests. One model load, one existing worker and one KV state serve chat requests. No proxy, Python runtime, sampling, tools, Responses API, authentication, TLS or CORS is provided. Binding remains loopback.

## Start and migrate

Build with `make server`. Supply explicit model/tokenizer/strategy/prefill/port arguments, for example:

```sh
./build/lunelette-server \
  --model models/Ministral-3-3B-Instruct-2512-FP8/model.safetensors \
  --tokenizer models/Ministral-3-3B-Instruct-2512-FP8/tekken.json \
  --strategy compact-fp8-arithmetic --prefill mps --port 8080

curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ministral-3-3b","messages":[{"role":"user","content":"Hello"}],"max_completion_tokens":32}'
```

All existing strategies, including the shared BF16 embedding/head, remain available unchanged. Context/prefill-chunk limits remain unchanged. No model is downloaded automatically. No `--api` selector is accepted. Native mutation/history/NDJSON routes are not public; unknown routes return 404. Ordinary clients supply the complete supported conversation on each request.

The public server rejects `--api`, `--tools`, `--evaluation-mode`, `--replay-logits` and `--prefix-reuse` before model access. Each chat job frames and validates full history before checked reset/KV mutation; weights remain resident, with no cross-request prefix cache. Internal ledger/checkpoint/replay/tool consumers instead use `make diagnostic` and the explicit-command stdio executable `build/lunelette-diagnostic`; see [internal service contract](../reference/service.md). Legacy HTTP exists only in test support for retained HTTP coverage/frozen drivers, never as a diagnostic fallback.

## Ordinary SDK client

With an already installed OpenAI JavaScript SDK, run:

```sh
node tools/openai_chat.mjs --base-url http://127.0.0.1:8080/v1 --budget 32
```

If the package is not resolvable by Node from this repository, supply `OPENAI_SDK_PATH=/path/to/installed/openai` or `--sdk-path /path/to/installed/openai`. This optional client dependency is not installed automatically and is not needed to build/run the C engine. The tested SDK version is 7.19.0; this does not claim compatibility with every SDK release or the full OpenAI API.

Type a message per line, `/reset` to clear local history (retaining optional `--system "Be brief."`), or `/quit` to exit. Ctrl-C aborts an active request; when idle it exits. The client sends full history, uses a dummy credential, accepts only loopback HTTP, and sets greedy generation, zero retries and a 10-second deadline (`--timeout-ms` can change it). Failed/cancelled turns are discarded, including any partially displayed text. Completed budget-limited answers are retained; empty assistant answers are explicitly refused because the supported history schema cannot replay an empty assistant turn. Context overflow is reported without silent trimming. Server context defaults to 256; select `--context 4352 --prefill-chunk 256` on server startup for larger histories, without changing the 256-output-token cap.

For an ordinary workload, `node tools/openai_workload.mjs http://127.0.0.1:8080/v1` reuses the exact three recorded-sensor prompts/budgets and exact text/EOS scoring from `tools/scenarios/recorded-sensors-v1.json`. It prints task results and exits unsuccessfully on protocol or scoring failure; it is not a performance benchmark. Native continuation, checkpoints, replay and fixed-tool scenarios remain diagnostics, not simulated Chat Completions features.

## Supported request

`GET /v1/models` returns the single stable ID `ministral-3-3b`. `POST /v1/chat/completions` requires that exact `model` and a nonempty `messages` array. Optional one leading `system` is followed by alternating `user`/`assistant` messages ending in `user`. Message objects contain only `role` and `content`. Developer roles, tool messages, assistant-prefix continuation and other message fields are rejected. Empty user/system content is allowed; assistant content must contain at least one nonempty text part before tokenizer normalization.

Content is a UTF-8 string or an array of objects containing exactly `{"type":"text","text":"..."}`. Empty arrays are allowed for user/system. Embedded NUL is rejected. V13 normalization skips empty text parts, joins the remaining parts with two newlines, then encodes the normalized text; assistant encoding additionally strips trailing ASCII spaces. This is not plain concatenation or independent encoding of text parts. Actual BOS/system/instruction/EOS controls frame turns, while special-token spellings inside supplied text are ordinary text. Supplied assistant turns are encoded, never regenerated.

| Field | Omitted/null | Accepted non-null value |
|---|---|---|
| `temperature` | Local greedy default **0**, not OpenAI's sampling default | Numeric zero, including `0.0` |
| `top_p`, `n` | Neutral default 1 | Numeric exactly 1 |
| `presence_penalty`, `frequency_penalty` | Neutral default 0 | Numeric exactly 0 |
| `stream` | False | Boolean |
| `stream_options` | None | Object with optional boolean `include_usage`, only with `stream:true`; that boolean cannot be null |
| `response_format` | Text | Object containing only `"type":"text"` |
| `max_completion_tokens` or deprecated `max_tokens` | Omitted: `min(256, remaining context)`; explicit null rejected | Positive integer ≤256 fitting remaining context; both aliases together rejected |

All other parameters are rejected, including `tools`, `tool_choice`, `stop` (even an empty list), `logprobs`, seed, structured output, metadata and storage flags. Nothing behavior-changing is silently ignored. Neutral numeric values are checked exactly from bounded JSON number spellings, not by floating-point rounding or underflow. Unknown model returns 404; malformed, unsupported or over-budget input returns 400 with an error object (`message`, `type`, `param`, `code`). Schema errors identify unsupported parameter names when available.

Limits remain context 256 (opt-in 4352), at most 256 generated IDs, 4096 retained UTF-8 output bytes, and transport bodies 8192/262144 bytes respectively. Normalized text per message is bounded to 4096/32768 bytes. The parser permits 128 messages, 256 total text parts, 4096 JSON nodes and depth 8. Framing must leave at least one generation slot; explicit budgets are never silently clamped. Histories are never truncated. These parser limits do not enlarge context or output limits.

## Responses and ownership

Buffered JSON returns one assistant choice and usage. SSE (`stream:true`) emits assistant role, raw UTF-8 content deltas escaped once as JSON, a terminal empty delta with finish reason, optional `choices:[]` usage, then `data: [DONE]`. ID, model and creation timestamp stay immutable across all chunks. `stop` means EOS; `length` means budget exhaustion. Prompt usage counts the entire framed prompt; completion usage counts selected IDs, including EOS even though EOS has no text. Partial UTF-8 at the budget boundary is an execution failure, not truncated successful text.

There is one active lease, with no hidden queue. Other valid chat requests receive 429 (`busy`, no server-side retry) until worker acknowledgment and final transport delivery/abandonment. Clients should disable automatic retries during testing (SDK `max_retries=0`); application retries can duplicate requests, and no exactly-once guarantee is implied. A slow or disconnected reader can cancel the owned job. Late disconnects cannot cancel a newer identity. Completed chat records are reclaimed after release and do not consume native `history[256]` slots.

Preparation errors arrive as ordinary JSON before streaming headers. Generation/reset, queue overflow, retained-result overflow and UTF-8 failures are explicit errors (normally 500). After SSE headers, failure emits an SSE error object and closes without a success finish or `[DONE]`. Connection-close HTTP/1.1 is supported; GET may omit Content-Length. Ambiguous lengths, transfer-coded requests, pipelining and oversized bodies are rejected. Read-only `/health` and `/info` remain available; `/info` advertises the selected frontend, greedy default, limits, statelessness and loaded runtime metadata. The fake test server explicitly reports `test_only:true` and `model_loaded:false`.

## Verification tiers

`make host-test` includes the pure C parser/conversation/reclaimable-worker tests without Python, tokenizer assets, network or GPU. `make openai-socket-test` adds stdlib Python loopback JSON/SSE/disconnect checks against the fake generator. `make service-test` retains test-only legacy native HTTP coverage separately from production transport checks; current diagnostics use stdio. These do not validate model quality or GPU inference.

Optional supplied-tokenizer parity uses no model and no package installation:

```sh
make openai-tokenizer-test PYTHON=/path/to/existing/python \
  TOKENIZER=/path/to/tekken.json
# Preferred JS SDK and ordinary-client checks (existing installed package):
make openai-js-sdk-test openai-js-client-test OPENAI_SDK_PATH=/path/to/installed/openai
# Optional additional Python SDK check:
make openai-sdk-test PYTHON=/path/to/existing/python
```

`make openai-native-stub-test TOKENIZER=/path/to/tekken.json` separately exercises the actual native adapter and chat worker with CPU runtime stubs for all three strategies and both context profiles.

Tokenizer parity requires existing `mistral_common==1.13.1` and prints tokenizer/source hashes plus full-history IDs. SDK smoke requires an already installed OpenAI SDK; absence prints an explicit skip, exits 77 (Make reports a failed recipe), and makes no compatibility claim. It uses only the local fake server and a dummy local credential. Neither optional test downloads anything. Real-engine validation is a separate supplied-model tier, not implicit in any host test.
