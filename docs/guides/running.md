# Build and run

Run every command below from the engine repository root. Native execution requires macOS 15+, supported Apple Silicon, Make and Command Line Tools/macOS SDK; it links Foundation, Metal and MetalPerformanceShaders. Python 3 is optional client tooling, not an engine runtime dependency. Nothing is downloaded automatically.

Supply the official HF-layout `Ministral-3-3B-Instruct-2512-FP8/model.safetensors` and its Tekken 13 `tekken.json`. Examples use ignored local `models/` placeholders; HF tokenizer JSON is not a substitute. Only the mixed FP8/BF16 single-file checkpoint is supported, not shards or BF16 fallback. See [limitations](../limitations.md) for supported scope.

The public service is OpenAI-only: follow [text Chat Completions](openai.md) for startup and ordinary clients. `--api` is obsolete and rejected, including `--api openai` and `--api native`.

## Internal diagnostics

Build with `make diagnostic`, then supply `--server build/lunelette-diagnostic` to `tools/interactive_workload.py` or `tools/real_workload.py`. These are bounded diagnostic launchers, not chat clients. Supply native model/tokenizer arguments as documented in [interactive](interactive.md) and [workloads](workloads.md); they own an explicit-command stdio child, with no network port. Ledger, replay, checkpoints and fixed tool profiles remain diagnostic capabilities.

## Configuration choices and omission

| Interface | Storage / prefill omission | Capacity / chunk omission | Prefix omission |
|---|---|---|---|
| CLI | compact arithmetic / MPS | fixed total context 256 | single turn |
| Python native clients | compact arithmetic / MPS | 256 / 256 | legacy |
| C constructors, NULL options or default macro | compact arithmetic / MPS | 256 / 256 | service-owned policy |
| Zero-initialized C options | resident FP32 / MPS (enum-zero compatibility) | NULL limits: 256 / 256 | service-owned policy |
| Direct server | strategy and prefill required explicitly | 256 / 256 | legacy |
| Numerical/native comparators | resident FP32 compatibility default | interface-specific | not client defaults |

Storage choices are `resident-fp32`, `compact-fp8-arithmetic`, `compact-fp8-lookup`. Compact arithmetic is the default memory-conscious starting point; both compact strategies share the vectorized fast path (exact FP8→FP16 staging for MPS with FP32 output/scaling, FP16 KV cache with FP32 attention math, and transparent KV prefix reuse). Resident expands projections to FP32 and keeps frozen safe-math kernels. See [engine](../reference/engine.md) for math, compact admission and memory ownership.

`mps` and `custom` are independent prefill selectors. MPS is the default for multi-token projections; decode/head use custom arithmetic. FP32 storage does not specify MPS internal accumulation precision. Unsupported compact inputs, allocation failures or the 24 GiB estimated peak guard cause refusal, not fallback. Admission refusal means that configuration is unavailable for the run, not a failed model answer or a throughput measurement. Named allocations and sampled footprint are not exact process/driver peaks; do not add unified-memory categories together.

Supported service/runtime context/chunk pairs are 256/256, 4352/256 and 4352/128. Context includes frames, input and generated IDs; chunk bounds one materialization call, not history. Capacity is fixed at construction; no silent truncation or resizing. Context 4352/chunk 256 with reuse ON is a useful explicit document/history profile, not a default promotion, speed guarantee or long-context correctness claim. The CLI remains 256 even though the runtime supports long context. Whole-document single-call prefill is not required for document workloads; longer input is partitioned into supported blocks, never silently admitted beyond the call-size bound.

## Direct server flags

```sh
build/lunelette-server \
  --model models/Ministral-3-3B-Instruct-2512-FP8/model.safetensors \
  --tokenizer models/tekken.json \
  --strategy compact-fp8-arithmetic --prefill mps --port 8081 \
  --context 4352 --prefill-chunk 256
```

Required flags are `--model`, `--tokenizer`, `--strategy`, `--prefill`, `--port`. Port is decimal 0–65535; 0 selects an ephemeral port announced in stderr. The service binds only 127.0.0.1. Unknown/duplicate options and missing values fail startup.

Public optional selectors are `--context 256|4352` and `--prefill-chunk 256|128`. The public server rejects `--tools`, `--evaluation-mode`, `--replay-logits` and `--prefix-reuse` before model access. The internal diagnostic executable accepts these diagnostic controls (but rejects `--port` and `--api`); prefix omission is legacy, explicit on/off enables checkpoint policy. Python diagnostic clients retain their `--native-*` settings. See [service](../reference/service.md) for internal command/state contracts.

## Single-turn CLI

```sh
make
./build/lunelette --help
./build/lunelette \
  --weights models/Ministral-3-3B-Instruct-2512-FP8/model.safetensors \
  --tokenizer models/tekken.json \
  --metal-strategy compact-fp8-arithmetic --metal-prefill mps \
  --system 'Be concise.' --prompt 'What is 17 + 25?' \
  --max-new-tokens 32 --dump-output-ids
```

`make` builds the CLI by default; `make server` builds the service without inference. CLI flags are `--weights`, `--tokenizer`, `--prompt`, optional `--system`, `--raw`, `--max-new-tokens`, `--metal-prefill`, `--metal-strategy`, `--dump-prompt-ids`, `--dump-output-ids`; `--help` and `--version` are standalone modes. Unknown/duplicate arguments fail. Retired `--backend` and `--uncached` fail explicitly.

Tokenizer and prompt are required; weights are required except with `--dump-prompt-ids`, which prints IDs without opening weights. Text fields are strict UTF-8, each at most 4096 bytes. Chat framing is BOS, optional system block, then `[INST]user[/INST]`, with no implicit system. `--raw` means BOS plus ordinary text and forbids `--system`.

`--max-new-tokens` is decimal digits only, 0–256, default 32; execution never exceeds total context 256. Greedy ties choose the lowest ID. Output is buffered, EOS omitted, other generated special IDs fail; a budget cutoff can leave incomplete UTF-8. `--dump-output-ids` writes generated IDs including EOS to stderr. No streaming or multi-turn state is exposed by this CLI.

## Execution boundaries

Builds are not inference. Model-free tests can still execute the GPU; consult [testing](../development/testing.md) before choosing targets. Optional assets must be supplied explicitly. Use fresh build directories for different compiler flags, and new output roots for client evidence. `make clean` removes all of `build/`, regardless of `BUILD`; do not use it on retained evidence.
