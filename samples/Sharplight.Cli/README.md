# Sharplight.Cli (`sharplight`)

Loads a model (GGUF file, `.slm` package, Hugging Face checkpoint directory, a stored model or a Hugging Face repository
that is pulled first) and generates text, describes images, dumps logits or benchmarks it on a Vulkan GPU or the CPU. Run
`--help` for every option.

It also serves models over HTTP (`serve`, see [Serving](#serving)), chats in the terminal (`run`) and manages the model store
(`pull`, `search`, `list`, `show`, `rm`, `store`, `storage`; see [docs/model-hub.md](../../docs/model-hub.md)):

```bash
sharplight pull Qwen/Qwen3-0.6B-GGUF:Q8_0
sharplight qwen3-0.6b:q8_0 --chat -p "Say hi" -n 32       # stored name
sharplight Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M -p "Hi"  # pulled when not stored; --no-pull fails instead
sharplight list
sharplight run qwen3-0.6b:q8_0                  # chat in the terminal (Ctrl+C stops an answer, /clear, /bye); -p "..." answers once
                                                # --audio FILE / "/audio FILE" attach a recording (MiniCPM-o 4.5)
                                                # --video FILE / "/video FILE" attach a video (Qwen2.5-Omni, 2 frames per second + its sound)
sharplight serve qwen3-0.6b:q8_0 --listen http://127.0.0.1:8080
```

```bash
M=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf

# List providers, devices and device features
dotnet run -c Release --project samples/Sharplight.Cli -- --devices

# Generate text (greedy by default; --temp enables sampling)
dotnet run -c Release --project samples/Sharplight.Cli -- $M -p "The capital of France is" -n 32

# Use the model's chat template
dotnet run -c Release --project samples/Sharplight.Cli -- $M --chat -p "Say hi" -n 64 --temp 0.7

# Benchmark: warm prefill of 512 synthetic tokens, then 64 decode steps
# (set SHARPLIGHT_VK_PROFILE=1 for per-kernel profiles, SHARPLIGHT_PROFILE_TOP=n for more than 30 entries, SHARPLIGHT_DUMP_SCHEDULE=1 for the dispatch schedule;
#  SHARPLIGHT_BENCH_PREFILL_REPEATS=N times 1 + N prefills (default 4), SHARPLIGHT_BENCH_DECODE_RUNS=R times R decode runs of
#  64 steps after the prompt (default 1); the summary's "per run" part is llama-bench's mean ± sd of the per-run tok/s;
#  SHARPLIGHT_BENCH_PROMPT=vocab draws the prompt from the whole vocabulary, as llama-bench does, instead of ids 1000-49999;
#  on Vulkan 1 s of untimed decode steps raises the GPU's clocks first, SHARPLIGHT_BENCH_WARMUP_MS=N changes that (0 = none);
#  SHARPLIGHT_BENCH_STEPS=1 prints every decode step's GPU time)
dotnet run -c Release --project samples/Sharplight.Cli -- $M --bench 512

# Describe an image with a vision model
dotnet run -c Release --project samples/Sharplight.Cli -- model.gguf --mmproj mmproj.gguf --image photo.png -p "What is this?"

# Ask about a recording with a chat audio model (MiniCPM-o 4.5: the audio GGUF in audio/ beside the text GGUF, or --audio-tower FILE).
# Runs through the serving engine (chat template, audio placeholder rows) like input_audio parts on /v1/chat/completions.
dotnet run -c Release --project samples/Sharplight.Cli -- MiniCPM-o-4_5-Q8_0.gguf --audio jfk.wav -p "Please listen to the audio snippet carefully and transcribe the content."

# Save the built model with this device's compiled artifacts as one package (see also samples/Sharplight.Convert)
dotnet run -c Release --project samples/Sharplight.Cli -- $M --save qwen3-0.6b.slm
```

| Option | Meaning |
| --- | --- |
| `--cpu`, `--device N` | Provider and device index, as `--devices` lists them (default: the first discrete GPU, else the first GPU). |
| `--ctx`, `--batch` | Context length (4096) and rows per forward pass (512). |
| `--split a,b`, `--gpu-mem GiB` | Open the device once per weight and cap each slot's memory (multi-device pipeline testing). |
| `--cpu-offload` | Run layers that do not fit, and unsupported ops, on the CPU. |
| `--experts-on-disk` | With `--cpu-offload`: routed experts that fit neither the GPU nor host memory stay in the model file and are read on demand (MoE models larger than RAM + VRAM; see docs/hardware.md). With `--cpu`, `--gpu-mem` caps the CPU's own share and the rest of the experts go to disk. |
| `--expert-cache <size>` | With `--experts-on-disk`: host memory for the cache of experts read from disk (default: from the free host memory). |
| `--expert-read-depth N`, `--expert-predict 0\|1\|2` | With `--experts-on-disk`: reads of experts in flight at most (default: the reader's own, widened up to 64 on high-latency storage); routed layers whose experts are predicted and read ahead (0 none, 1 default, 2 for slow drives). The `SHARPLIGHT_EXPERT_READ_DEPTH` / `SHARPLIGHT_EXPERT_PREDICT(_AHEAD)` toggles override them. |
| `--matrix-precision strict\|fast\|full\|reduced` | Precision of f32-weight matmul, conv and attention products: `strict` (default, f32-accurate), `fast` (TF32-class, opt-in), `full` (f32-accurate activations on f16 / bf16 weights too), `reduced` (opt-in: faster kernels at f16 precision where `strict` keeps near-f32 accuracy; replaces the former `--reduced-precision`). `SHARPLIGHT_MATRIX_PRECISION` overrides it. |
| `--package-graphs auto\|stored\|rebuild` | What loading an `.slm` package does with its stored graphs: `auto` (default; rebuilt from the package's weights and metadata when the load needs it, e.g. a `--kv-type` other than f16 the package was not built with, or an older builder made them), `stored` (always the stored graphs; what they cannot honour is logged and ignored), `rebuild` (always rebuilt; fails when the package cannot be). Other model files ignore it; see docs/model-format.md "Rebuilding packages". |
| `--audio-features auto\|host\|graph` | Where speech recognizers with a log-mel front end (served with `serve --model NAME=PATH,task=speech-recognition`) compute their features: `auto` (default; as a graph on the GPU when it is a CUDA device, otherwise on the host), `host` (on the CPU in double precision) or `graph` (on the model's devices). Other models ignore it; `SHARPLIGHT_AUDIO_FEATURES` overrides it. `sharplight-transcribe` takes the same option. |
| `--threads N` | Threads of the CPU kernels (`--cpu`, `--cpu-offload`; default one per logical processor). |
| `--expert-reader auto\|io_uring\|threads`, `--expert-cache-policy frequency\|slru`, `--expert-host-reserve GiB` | With `--experts-on-disk`: how experts are read (`auto`: io_uring on Linux, threads elsewhere); which experts the cache keeps (`frequency` default, or segmented LRU); host memory kept free from the cache (default 4). The `SHARPLIGHT_EXPERT_READER` / `_CACHE_POLICY` / `_HOST_RESERVE_MIB` toggles override them. |
| `--split-experts on\|off` | Experts of the first layers go to the CPU when the model does not fit (`on`, default) or whole layers move (`off`). `SHARPLIGHT_SPLIT_EXPERTS` overrides it. |
| `--load-timing`, `--weight-warmup on\|off`, `--fragmentation-check on\|off` | Timing and memory lines of the load phases in the log; reading memory-mapped weights ahead of the upload (default `on`); warning about fragmented model files (default `on`). The `SHARPLIGHT_LOAD_TIMING` / `_WEIGHT_WARMUP` / `_FRAGMENTATION_CHECK` toggles override them. |
| `--segment-timing` | Time every segment's runs; `--bench` prints them per step (as `SHARPLIGHT_SEGMENT_TIMING=1`). |
| `--disable-features a,b` | Never use these device features (e.g. `matrix_f16`); for fallback testing. |
| `--toggle NAME=VALUE` | Sets an engine feature toggle (a `SHARPLIGHT_*` switch, prefix optional); repeatable, wins over the environment variable and a `--config` file. Also on `run`, `serve`, `segment-worker` and `pull`. |
| `--fp8-block-scaled on\|off` | Block-scaled FP8 (default `on`): models with block-scaled E4M3 weights run their prompt-sized products on the block-scaled MMA with power-of-two scales where the device has it (CUDA, compute capability 12.x; about 2 % more serving throughput, perplexity +0.3 to +0.8 %, vLLM's default form). `off` keeps the checkpoints' f32 scales ([docs/cuda.md](../../docs/cuda.md)). |
| `-p`, `-n`, `--temp`, `--chat`, `--think` | Prompt, token limit, temperature (0 = greedy), chat template, thinking mode. |
| `--image`, `--mmproj`, `--image-min-tokens`, `--image-max-tokens` | Image input. |
| `--audio FILE`, `--audio-tower FILE` | Chat audio input (WAV; repeatable) for models with a chat audio tower (MiniCPM-o 4.5), put after the prompt in one user message and run through the serving engine; `--audio-tower` names the tower file (auxiliary `audio`) when it is not found beside the model. `run` takes both too, and `/audio FILE` in its chat attaches a recording to the next message. |
| `--video FILE` | Chat video input (MP4, WebM, MOV, MKV, ...; repeatable) for models with video input (Qwen2.5-Omni, which also hears the audio track): decoded with the bundled FFmpeg and sampled as qwen-omni-utils does (2 frames per second, `ChatVideoSampling`), put before the prompt in one user message and run through the serving engine. `run` takes it too, and `/video FILE` in its chat attaches a video to the next message. |
| `--bench N`, `--logits FILE`, `--save FILE` | Benchmark, logits dump (raw float32), package export. |
| `--trace FILE` | Greedy decoding token by token, written as JSON (prompt ids, generated ids, each step's runner-up and logit gap, the rendered prompt) in the form `tests/Sharplight.Families.Tests/tools/llamacpp_greedy.c` prints, for comparisons with llama.cpp. |
| `--models-dir DIR`, `--no-pull`, `--revision`, `--keep-source`, `--no-precompile` | Model store and how missing models are pulled. |
| `--workers host:port,...`, `--remote-only` | Run the later pipeline stages on segment workers on other machines (see below); `--remote-only` places no layers here. |

### Several machines

A model too large for one machine runs pipeline parallel over segment workers ([docs/multinode.md](../../docs/multinode.md)). Every
worker serves its own copy of the same model and loads only the layers placed on it:

```bash
# On each worker node (GPU 0 by default; --cpu, --provider cuda, --cpu-offload, --experts-on-disk as usual)
sharplight segment-worker ~/models/qwen3-8b-q4_k_m.gguf --listen 0.0.0.0:7070

# On the coordinator: the first stage here, then the workers in order
sharplight ~/models/qwen3-8b-q4_k_m.gguf --workers 10.0.0.2:7070,10.0.0.3:7070 -p "The capital of France is"
sharplight serve ~/models/qwen3-8b-q4_k_m.gguf --workers 10.0.0.2:7070,10.0.0.3:7070
```

`segment-worker` options: `--listen host:port` (port 0 picks a free one and prints it), `--advertise host:port` (the address neighbouring
workers use), `--gpus N`, `--memory SIZE` (memory offered per device; coordinators weight their split by it).

Code layout (#1198): generation runs on the public serving API, a one-slot `InferenceEngine` (`LlmModel.CreateEngine`; text in
`TextGenerator.cs`, images / recordings / videos through a `ModelService` chat in `MediaChat.cs`). `--bench`, `--logits` and `--trace` must
step a single-sequence session token by token to match llama-bench / llama.cpp, so they live in
[Sharplight.Cli.Diagnostics](../Sharplight.Cli.Diagnostics), the only CLI assembly with `InternalsVisibleTo` access to Sharplight.Core.

Exit codes: `0` success, `1` invalid command line, `2` runtime error (message on stderr), `130` cancelled with Ctrl+C.

## Serving

```bash
# One model (positional); any "model" name sent by clients is accepted
dotnet run -c Release --project samples/Sharplight.Cli -- serve ~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf --listen http://127.0.0.1:8080

# Several models, loaded on first request, keeping 4 GiB of VRAM free for other applications
dotnet run -c Release --project samples/Sharplight.Cli -- serve \
    --model qwen=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf,slots=4 \
    --model smol=~/models/gguf/SmolLM2-360M-Instruct/smollm2-360m-instruct-q8_0.gguf,ctx=2048 \
    --vram-reserve 4G --lazy

# Models and limits from a file
dotnet run -c Release --project samples/Sharplight.Cli -- serve --config hosting.json
```

```bash
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
     -d '{"model":"qwen","messages":[{"role":"user","content":"Say hi"}],"max_tokens":32}'
curl -N localhost:8080/v1/chat/completions -H 'content-type: application/json' \
     -d '{"model":"smol","stream":true,"messages":[{"role":"user","content":"Count to 5"}]}'
curl localhost:8080/v1/messages -H 'content-type: application/json' -H 'x-api-key: KEY' -H 'anthropic-version: 2023-06-01' \
     -d '{"model":"qwen","max_tokens":64,"messages":[{"role":"user","content":"Say hi"}]}'
curl localhost:8080/admin/models
curl -X POST localhost:8080/admin/models/smol/unload
```

Python: `openai.OpenAI(base_url="http://localhost:8080/v1", api_key="x")` or `anthropic.Anthropic(base_url="http://localhost:8080", api_key="x")`.

### `serve` options

| Option | Meaning |
| --- | --- |
| `<model>...`, `--model-name` | Models to serve: file paths, stored names or Hugging Face names (pulled if missing); `--model-name` sets the id the API reports for a single model (default: file name, or the name as given). |
| `--model NAME=PATH[,key=value...]` | Another model; keys: `ctx`, `slots`, `batch`, `device` (`auto`, `cpu`, an index, a device id such as `vulkan:1`, several joined with `+` to split), `mmproj`, `audio` (chat audio tower file), `template`, `lazy`, `pin`, `idle` (seconds), `offload`, `precision` (`strict`, `fast`, `full`, `reduced`), `package-graphs` (`auto`, `stored`, `rebuild`), `audio-features` (`auto`, `host`, `graph`), `own-voice` (`true` default, `false`: a chat model's own-voice speech models, e.g. MiniCPM-o 4.5's, are not looked for and take no memory), `expert-read-depth`, `expert-predict` (`0`, `1`, `2`), `kind` (`chat`, `embedding`, `reranker`), `task` (a task kind, e.g. `time-series`: served on `/v1/timeseries/forecast`). Repeatable. |
| `--config FILE` | Hosting JSON ([docs/hosting.md](../../docs/hosting.md)). Command-line options win over file values. |
| `--listen URL` (`--urls`), `--api openai\|anthropic\|both`, `--api-key K`, `--cors ORIGIN` | HTTP surface; keys also protect `/admin`. |
| `--cpu`, `--device N`, `--ctx`, `--batch`, `--cpu-offload`, `--experts-on-disk`, `--expert-read-depth`, `--expert-predict`, `--expert-reader`, `--expert-cache-policy`, `--expert-host-reserve`, `--split-experts`, `--matrix-precision`, `--package-graphs`, `--audio-features`, `--disable-features`, `--fp8-block-scaled` | Defaults for models without their own setting (`--threads` sets the host's `cpuThreads`). |
| `--step-tokens N`, `--min-step-tokens N` | Token budget of an engine step (default: the model's batch size); the floor of the load-adaptive budget while few sequences run (768; 0: always the whole budget). The floor policy and the prompt rows per sequence are feature toggles: `--toggle SHARPLIGHT_STEP_FLOOR_WAVES=1\|0\|full`, `--toggle SHARPLIGHT_STEP_ROWS_PER_SEQUENCE=N`. |
| `--max-itl-ms MS` | Latency-bounded steps (default off): while some sequence decodes, a step carries no more rows than the engine's measured step prices fit into MS milliseconds, so prompts arriving under load stall the running streams less (lower ITL p99) and wait longer for their first token. Set it above the decode-only step time of the expected load. Which setting for chat streaming or batch throughput: docs/hosting.md "Streaming latency or throughput". |
| `--max-step-stretch X` | Relative step bound (default off, #1685): while some sequence decodes, a step that carries prompt rows runs at most X times the measured decode-only step, so a prompt arriving under load enters in chunks beside the running streams instead of one long step. The same trade as `--max-itl-ms` without picking milliseconds per model and load; `--max-itl-ms` replaces it. 3-4 on CUDA (docs/benchmarks/1685.md). |
| `--max-wave-hold-ms MS` | Wave hold (default off, #1763): prompts arriving together at an idle engine stream their first token at once but decode only when the whole wave is prefilled, so the wave's streams stay in step (vLLM-like closed-loop ITL p99); each request gets one gap of at most MS between token 1 and 2. 0: off. |
| `--slots N`, `--max-queue N`, `--prefill-chunk N` | Concurrent sequences per model (4), waiting requests before HTTP 429 (64), prompt rows per step (512). |
| `--kv-tokens N`, `--kv-type T` | Paged KV cache: one pool of N tokens (K/M suffixes) shared by all slots, each growing to `--ctx` as needed, so many short chats fit in the memory of a few long ones; requests are admitted by free cache blocks, the newest running sequences are preempted and recomputed when the pool runs out, and common prompt prefixes are shared between requests. Default: each slot reserves `--ctx` tokens. KV element type f16 (default), f32, q8_0 or q4_0. See [docs/kv-cache.md](../../docs/kv-cache.md). |
| `--vram-reserve SIZE`, `--vram-budget SIZE`, `--max-loaded N` | Memory kept free (1G), total cap, resident model limit with LRU eviction. |
| `--lazy`, `--idle-timeout SECONDS` | Load on first request; unload idle models (they reload on demand). |
| `--on-demand` | Also serve every model of the model store by name (ollama-style): listed in `/v1/models`, loaded on its first request; combine with `--idle-timeout`, `--max-loaded` and `--vram-reserve` for TTL and LRU eviction. |
| `--chat-template FILE`, `--temp T`, `--mmproj FILE` | Template override, default temperature (0.7), vision projector. |
| `--audio-tower FILE` | Chat audio tower (auxiliary `audio`) of the positional model; recordings come as OpenAI `input_audio` parts. |

Models that do not fit in free device memory are refused with a clear error (or, with `--cpu-offload`, partly run on the CPU);
idle models are evicted least-recently-used first to make room for the one requested.

### Configuration file

`--config` takes the JSON form of `Sharplight.Hosting`'s options (comments and trailing commas allowed), the same keys a server binds
with `services.AddSharplightHosting(configuration)`; see [docs/hosting.md](../../docs/hosting.md):

```json
{
  "reserve": "2G",
  "maxLoadedModels": 2,
  "defaults": { "device": "auto", "contextLength": 4096, "slots": 4, "lazy": true, "idleTimeout": "10m" },
  "models": [
    { "name": "qwen", "path": "/models/Qwen3-0.6B-Q8_0.gguf", "device": 0, "lazy": false, "pinned": true, "cpuOffload": true },
    { "name": "bge", "path": "/models/bge-small-en-v1.5.gguf", "kind": "embedding" }
  ]
}
```
