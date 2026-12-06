# Hosting models (`Sharplight.Hosting`)

`Sharplight.Hosting` turns a list of models and a memory policy into a running `ModelHost` that servers and apps share: chat,
embedding, reranker and task models (speech, image generation, vision, ...) on the same devices, loaded at startup or on the
first request, unloaded when idle, and evicted least recently used first when another model needs the room. It adds device
placement, fit planning and a status snapshot that health checks, dashboards and external cluster coordinators can read. The
`sharplight serve` command (`samples/Sharplight.Cli`) and the HTTP endpoints of `Sharplight.AspNetCore` are built on it.

## Registration

```csharp
builder.Services.AddSharplight();                       // formats, architectures, execution providers, task layer
builder.Services.AddSharplightHosting(options =>
{
    options.ReserveBytes = 2L << 30;                     // keep 2 GiB free on every device
    options.MaxLoadedModels = 3;                         // LRU eviction beyond three resident models
    options.Defaults.IdleTimeout = TimeSpan.FromMinutes(10);
    options.Models.Add(new HostedModelOptions { Name = "qwen3", Path = "/models/qwen3-4b.slm", Pinned = true });
    options.Models.Add(new HostedModelOptions { Name = "bge", Path = "/models/bge-small.slm", Kind = HostedModelKind.Embedding, Lazy = true });
    options.Models.Add(new HostedModelOptions { Name = "rerank", Path = "/models/bge-reranker.slm", Kind = HostedModelKind.Reranker, Lazy = true });
});
builder.Services.AddSharplightServer();                 // optional: the OpenAI / Anthropic endpoints over the same host
```

Or from configuration, in the JSON form below (the keys of a `hosting` section of appsettings.json, environment variables such as
`hosting__reserve=2G`, or a file of its own):

```csharp
builder.Services.AddSharplightHosting(builder.Configuration.GetSection("hosting"), options => options.Log = ...);
builder.Services.AddSharplightHosting(new ConfigurationBuilder().AddJsonFile("hosting.json").Build());
```

The section is read when the options are first built (not at registration); its values keep their JSON meaning (`"2G"`, `"10m"`, enum names), a
key it does not name keeps the value earlier configurations set, and an unknown key is an error naming it (so a key removed in 0.6 does not
pass silently). `ModelHostingJson.Load/Parse/Serialize` read and write the same form for tools.

| Service | What it is |
|---|---|
| `IModelHostManager` | owns the `ModelHost`; `Register`, `LoadAsync`, `UnloadAsync`, `UnregisterAsync`, `GetStatus`, `PlanFit` |
| `ModelHost` | the host itself: `AcquireAsync(name, kind)` returns a lease that keeps the model loaded while a request uses it |
| `DeviceInventory` | the devices of the available execution providers (GPUs first), each opened once with the host's budget and disabled features |
| `IModelPlacementPolicy` (`DefaultModelPlacementPolicy`) | picks the devices of a model each time it loads; replace it for other placement rules |
| `IHostedModelLoaderFactory` (chat, embedding, reranker, task) | creates the loader of a model by kind; register another one to add a kind or override a built-in one (the last registered is asked first) |
| `IHostedModelResolver` (optional) | on-demand models (`OnDemand = true`): names that are not registered are looked up here, e.g. every model of a local store |
| hosted service | loads the models that are not `lazy` when the application starts (`ModelHost.LoadStartupModelsAsync`) |

The manager is a singleton: the container disposes it (unloading every model) before the device inventory (closing the devices).

## Using a model

```csharp
var host = services.GetRequiredService<ModelHost>();
using (var lease = await host.AcquireAsync("qwen3", HostedModelKind.Chat, cancellationToken))     // loads it if needed
{
    var chat = lease.As<IChatModel>().Service;                                             // ModelService
}

using (var lease = await host.AcquireAsync("bge", HostedModelKind.Embedding, cancellationToken))
{
    var embedder = lease.As<ITaskClientModel>().FindClient<ITextEmbedder>();               // ITextEmbedder
}
```

Embedding and reranking models load through the task loader like every other task model (`TaskModelLoaderFactory`, as kinds
`text-embedding` and `text-reranking` with the encoder defaults of `TaskLoadOptions.ForKind`). An `embedding` model without a `task` gets the client of what it
is (`TaskKindClients.DetectEmbeddingTask`: ColBERT → `IMultiVectorEmbedder`, SPLADE → `ISparseEmbedder`, else `ITextEmbedder`); `task`
can name it (`text-embedding`, `multi-vector-embedding`, `sparse-embedding`). A `reranker` takes cross-encoders and ColBERT models
(MaxSim; `task` `text-reranking` or `multi-vector-embedding`). `task` models of the two new kinds are hosted as `Embedding` too. To serve
one ColBERT file both as embedder and reranker, register it twice (an `embedding` and a `reranker` entry). A lease on any of them is an `ITaskClientModel`
(`FindClient<ITextReranker>()`, `FindClient<ISpeechRecognizer>()` and the like). `TaskClientInstance` registers clients an application
created itself. `task` models of kind `text-classification`, `zero-shot-classification` and `token-classification` (`ITextClassifier`,
`IZeroShotTextClassifier`, `ITokenClassifier`) stay `TaskModel` models and load with the same encoder defaults; the server serves them on
`/v1/classify`, `/v1/classify/zero-shot` and `/v1/classify/tokens` (a model hosts one kind: register an NLI checkpoint twice to use it for
both `text-classification` and `zero-shot-classification`); `entity-extraction` (GLiNER, `IEntityExtractor`) likewise on `/v1/classify/entities`. Decision models (`span-scoring`, `ISpanScorer`: Clef, vLLM Decision 2.0) are `TaskModel` models with the
same defaults too; a `task` model without a `task` whose graphs show a span scoring head is detected as one; the server serves them on `/v1/score/spans` and `/v1/systemone`.
Biological sequence models (`bio-sequence`, `IBioSequenceModel`: ESM-2) are `TaskModel` models too, detected from their `predict_masked` graph; the server
serves them on `/v1/bio/embeddings`, `/v1/bio/predict`, `/v1/bio/variants`, `/v1/bio/contacts` and, for causal DNA models (Evo, `task: "bio-sequence"`),
`/v1/bio/likelihood` (#1832, #1847, #1865, docs/api-overview.md "Biological sequences").
Protein structure predictors (`protein-structure`, `IProteinStructurePredictor`: ESMFold) are `TaskModel` models detected from their `predict_structure` graph,
served on `/v1/bio/structure` (#1871).
A `task` model without a `task` gets the kind its graphs prove (`TaskKindClients.DetectTaskKind`, #833): `entity-extraction` for a model with
the `extract_entities` graph, `token-classification` for one with `classify_tokens`, with the encoder defaults; any other model fails its load
and has to name its kind (text and zero-shot classifiers share the `classify` graph with rerankers and language models).
Image generators (`IImageGenerator`) are `TaskModel` models served on `/v1/images/generations` and `/v1/images/edits` (image, mask, reference and
control image inputs); once loaded, their defaults and capabilities (native size, steps, guidance, sampler, ControlNets, inpainting ControlNet,
reference images, tiny autoencoder) appear as `image_generation` in `/v1/models` (`sharplight` extension) and `/admin/models`
(docs/api-overview.md, "Image generation").

## Options and the JSON form

`SharplightHostingOptions` binds from code, from configuration (above) or from JSON (`ModelHostingJson.Load/Parse/Serialize`: camelCase
names, comments and trailing commas allowed, sizes as bytes or `"2G"`, spans as seconds or `"90s"` / `"10m"` / `"1h"` / `"00:10:00"`, unknown
keys are errors):

```json
{
  "reserve": "2G",
  "budget": null,
  "maxLoadedModels": 3,
  "onDemand": false,
  "disabledFeatures": [],
  "defaults": {
    "device": "auto",
    "contextLength": 4096,
    "batchTokens": 0,
    "slots": 4,
    "kvCacheTokens": null,
    "kvCacheType": null,
    "cpuOffload": false,
    "lazy": false,
    "idleTimeout": "10m",
    "experts": { "onDisk": false, "readDepth": null, "predictionLayers": 1 },
    "maxInterTokenLatency": null,
    "maxStepStretch": null,
    "maxWaveHold": null,
    "kvAdmission": "queue",
    "maxQueue": 64
  },
  "models": [
    { "name": "qwen3", "path": "/models/qwen3-4b.slm", "device": 0, "pinned": true },
    { "name": "bge", "path": "/models/bge-small.slm", "kind": "embedding", "lazy": true },
    { "name": "rerank", "path": "/models/bge-reranker.slm", "kind": "reranker", "device": "cpu", "lazy": true },
    { "name": "whisper", "path": "/models/whisper-small.slm", "kind": "task", "task": "speech-recognition", "lazy": true }
  ]
}
```

| Host setting | Meaning |
|---|---|
| `reserve` | memory kept free on every device for other applications (`ReserveBytes`); a model loads only when it fits with this to spare. Unset (default): each device's own figure (`DeviceInfo.PlacementReserveBytes`: 512 MiB on unified-memory Metal), else 1 GiB, the same reserve the engine's loads keep (#1297, #1333) |
| `budget` | cap on what the host uses of each GPU (`BudgetBytes`, default: what the driver reports as available) |
| `fitMemory` | which memory `PlanFit` counts as usable when the call gives no mode: `Installed` (default: the device's capacity, the whole RAM / VRAM where nothing else is known) or `Available` (only what is free now) |
| `maxLoadedModels` | resident model limit (0 = none); loading another evicts the least recently used idle, unpinned model |
| `onDemand` | also serve the models of the registered `IHostedModelResolver` |
| `restartExitCode` | exit the process with this code a few seconds (`restartExitDelay`, seconds or a span, default 3 s) after a device loss that needs a process restart (CUDA sticky errors, below; default: keep serving) |
| `clearBuffersOnReturn` | wipe pooled buffers when they go back to the pool (#1517): `AddSharplightHosting` registers the `BufferPool` that hosted models (`TaskLoadOptions.BufferPool`), the audio file encoders and the HTTP endpoints' per-request buffers rent from, a clearing `ArrayBufferPool` when true, `BufferPool.Shared` otherwise (default false; an application's own `BufferPool` registration wins). For multi-tenant servers that want no request data left in returned memory; costs a memset per returned buffer |
| `disabledFeatures` | device features no model may use (fallback testing, broken drivers) |
| `cpuThreads` | threads of the CPU kernels (`DeviceOptions.Threads` of the CPU device the host opens, shared by its models and CPU offload; default one per logical processor or `SHARPLIGHT_CPU_THREADS`) |
| `defaults` | the tuning keys of the models that do not set their own (every key of a model entry except `name`, `path`, `kind`, `task`, `auxiliary`, `workers`, `description`, `disabledFeatures`; `HostedModelTuning`): load on the first request (`lazy`), idle unload (`idleTimeout`: seconds or a span, unset or 0 = never), `pinned`, device, context, batch rows, slots, paged KV cache (`kvCacheTokens`), KV type (`kvCacheType`; unset = the model's: f16, or `f8e4m3_b32` for checkpoints that declare an FP8 KV cache, docs/kv-cache.md), CPU offload, routed experts (`experts`, below; a model's `experts` overrides the defaults' member by member), matrix precision (`matrixPrecision`, below; `reduced` is the old `reducedPrecision`), package graphs (`packageGraphs`, below), speech recognizers' log-mel front end (`audioFeatureExtraction`, below), task clients prepared at load (`warmUp`, below), a chat model's own voice (`ownVoice`, below), queue limit, prefill chunk, step tokens (`stepTokens`, `minStepTokens`, below), latency-bounded steps (`maxInterTokenLatency`, `maxStepStretch`, `maxWaveHold`, "Streaming latency or throughput" below), KV admission when the paged cache runs short (`kvAdmission`: `queue` or `preempt`, below), n-gram and MTP speculation, projector, chat template, JSON format hint (`responseFormatHint`, below) |

Per model (`HostedModelOptions`): `name`, `path`, `kind` (`chat` default, `embedding`, `reranker`, `task` (`HostedModelKind.TaskModel`) with `task` = the
task kind; optional for `embedding` / `reranker`, see above), `auxiliary` (files by role), `workers` (segment workers for the later pipeline stages),
`description`, `disabledFeatures` (device features this model must not use, on top of the host's; e.g. `block_scaled_fp8`, was `blockScaledFp8: false`), and every tuning key of `defaults` (one shape, `HostedModelTuning`: `device`, `contextLength`, `batchTokens`, `slots`, `microBatches`,
`kvCacheTokens`, `kvCacheType`, `projector`, `chatTemplate`, `responseFormatHint`, `lazy`, `pinned`, `cpuOffload`, `experts`, `matrixPrecision`, `batchInvariant`, `packageGraphs`, `audioFeatureExtraction`, `warmUp`, `ownVoice`, `idleTimeout`,
`maxQueue`, `prefillChunk`, `prefixCache`, `kvStateSnapshots`, `kvWindowSlots`, `stepTokens`, `minStepTokens`,
`kvAdmission`, `ngramDraftTokens`, `mtpDraftTokens`, `draftMinConfidence`, `speculationMaxBatch`). A model's unset key takes the
default's, an unset default the built-in value; `HostedModelSettings.Resolve` merges them into the resolved, read-only settings.

`slots` of a `task` model with `task` `speech-to-speech` (Moshi; #876) is its number of concurrent conversations: the model's `slots`, else the defaults' `slots`,
else 1: the loader creates that many `ISpeechConversation` clients over the one loaded model (shared weights; each holds its own temporal-transformer
state and codec graphs, so memory grows per slot). `/v1/audio/conversation` takes a free client per request and refuses
with 429 `model_busy` when none frees up within `AudioApiOptions.ConversationQueueTimeout` (default 30 s).

`slots` of a `task` model with `task` `speech-recognition` (#979) is likewise its number of concurrent live transcriptions (the model's `slots`, else
the defaults', else 1): that many `ISpeechRecognizer` clients over the one loaded model. They share the weights; each compiles its own graphs on its first
request (encoder, decoder with its KV caches, feature front end) and holds its own decoding state. The `/v1/audio/transcriptions` WebSocket (and OpenAI's Realtime transcription, `/v1/realtime`) takes a free
client per connection (429 `model_busy` after `AudioApiOptions.LiveTranscriptionQueueTimeout`); uploads take no client of their own but run on the least busy
one (no live transcription and the fewest uploads in flight; sequential uploads stay on the first client, so idle slots compile nothing). For both
kinds the file-size estimate of the footprint (weights plus a quarter for activations and state plus 256 MiB) counts the activation part once per slot.

`responseFormatHint` (defaults or per model, chat models, default `true`; #650): `false` leaves the JSON instruction of a
`response_format` / `output_format` out of the system prompt (`ModelServiceOptions.ResponseFormatHint`); the grammar still enforces
the format, and the prompt equals the one without a format, so prefix-cache warm-ups need not repeat the schema. Requests override it
with `response_format_hint`; see docs/api-overview.md "JSON response formats and the prompt" and docs/kv-cache.md 2.6.

Typed load options (#497, #1081; `TaskLoadOptions` properties of the same names, the toggles named stay process-wide overrides):

| Setting | Default | Meaning |
|---|---|---|
| `batchInvariant` (defaults or per model) | `false` | chat models (CUDA): serving steps choose their attention kernel per sequence instead of per step (runs under 16 rows on split-K decoding with key ranges from the row's own keys, longer runs on flash attention), so a sequence's logits depend less on the requests beside it; decode steps of 1-4 rows are 1.5-8 % slower at 2-4K keys, mixed decode + prompt steps 2-3 % (docs/benchmarks/1453.md). Dense matmuls take one form per format at every row count (#1471, #1472; FP8 checkpoints pay most: Qwen3-8B-FP8 decode +85 % at 1 row, prompt steps +36-46 %, docs/benchmarks/1472.md); prompt chunking / prefix-cache hits are not covered yet (#1473). `SHARPLIGHT_BATCH_INVARIANT=0\|1` overrides it |
| `matrixPrecision` (defaults or per model) | `strict` | products of f32-weight matmuls, convolutions and attention: `strict` as accurate as f32, `fast` TF32-class accuracy for speed (opt-in), `reduced` plain f16 products, quantized activations everywhere and 16-bit caches / recurrent states where models support them (opt-in; was `reducedPrecision: true`), `full` f32-accurate activations on f16 / bf16 weights too. `SHARPLIGHT_MATRIX_PRECISION` overrides it |
| `experts.onDisk` (defaults or per model; `TaskLoadOptions.Experts.OnDisk`) | `false` | with `cpuOffload`: routed experts that fit neither the GPU nor host memory stay in the model file and are read on demand (was `expertsOnDisk`) |
| `experts.cache` (defaults or per model; bytes or `"24G"`) | sized from free memory | with `experts.onDisk`: host memory for the expert cache (was the per-model `expertCacheGiB`, in GiB) |
| `experts.hostReserve` (defaults or per model; bytes or `"4G"`) | `4G` | with `experts.onDisk`: host memory kept free beside the cache. `SHARPLIGHT_EXPERT_HOST_RESERVE_MIB` overrides it |
| `experts.readDepth` (defaults or per model) | reader's own | with `experts.onDisk`: reads of experts in flight at most (32 with io_uring, 8 threads; the store widens it up to 64 on high-latency storage, a depth set here is kept; was `expertReadDepth`). `SHARPLIGHT_EXPERT_READ_DEPTH` overrides it |
| `experts.reader` (defaults or per model) | `auto` | with `experts.onDisk`: `auto` (io_uring on Linux, else threads), `ioUring` or `threads`. `SHARPLIGHT_EXPERT_READER` overrides it |
| `experts.cachePolicy` (defaults or per model) | `frequency` | with `experts.onDisk`: which cached expert is evicted, `frequency` or `segmentedLru`. `SHARPLIGHT_EXPERT_CACHE_POLICY` overrides it |
| `experts.prefillOnDevices` (defaults or per model) | `true` | with `experts.onDisk`: CUDA GPUs run the prefill of layers whose experts are on disk, copying them from the cache |
| `experts.splitFromLayers` (defaults or per model) | `true` | with `cpuOffload`: routed experts of the first layers go to the CPU before whole layers do (llama.cpp's `--n-cpu-moe`). `SHARPLIGHT_SPLIT_EXPERTS` overrides it |
| `experts.reproducibleDecode` (defaults or per model) | `false` | with `cpuOffload` on CUDA: decode steps give the GPU a fixed half of the experts they split between the CPU and the GPU, so greedy output repeats exactly; off, the share follows the measured step times (fastest, but the logits move slightly with the timing) |
| `packageGraphs` (defaults or per model; `TaskLoadOptions.Adapter.PackageGraphs`, #688) | `auto` | what loading an `.slm` package does with its stored graphs: `auto` keeps them unless the load cannot use them (a KV cache type other than f16 they were not built with, a context across a long-RoPE switch: rebuilt, failing when the package cannot be) or an older builder made them (rebuilt when possible), `stored` always the stored graphs (what they cannot honour is logged), `rebuild` always rebuilt from the package's weights and metadata (fails when it cannot be). Other model files ignore it; docs/model-format.md "Rebuilding packages" |
| `audioFeatureExtraction` (defaults or per model; `TaskLoadOptions.AudioFeatureExtraction`, #752 / #817 / #819 / #1170 / #1546) | `auto` | where speech recognizers with a log-mel front end (Whisper, Parakeet, GigaAM, Canary, ...) compute their features: `auto` the graph when the model's first device is a CUDA or Metal GPU or a discrete Vulkan GPU (faster there within the same parity bounds, docs/benchmarks.md §301.4, [benchmarks/1170.md](benchmarks/1170.md), [benchmarks/1546.md](benchmarks/1546.md)), otherwise the host; `host` always on the CPU in double precision; `graph` always as a graph on the model's devices. Other models ignore it; the toggle `SHARPLIGHT_AUDIO_FEATURES=auto\|host\|graph` overrides it |
| `warmUp` (defaults or per model; `TaskLoadOptions.WarmUp`, #1463) | `true` | prepare a task model's clients as part of its load: compile the graphs a request runs and run one short request through them (`ITaskClient.PrepareAsync`: a second of silence through speech recognizers and voice activity detectors, "Hello." through speech synthesizers, one tiny input through embedders, rerankers and classifiers; #1468), so the first request after loading runs at warm speed instead of compiling (canary-180m-flash on Metal: several seconds before, [benchmarks/1463.md](benchmarks/1463.md)); `false` leaves that to the first request and the load returns sooner. Chat models ignore it; the toggle `SHARPLIGHT_TASK_WARMUP=0\|1` overrides it |
| `ownVoice` (defaults or per model; `ChatModelOptions.OwnVoice`, #1058 / #1187) | `true` | a chat model speaks its spoken answers (`modalities: ["text","audio"]`) in its own voice when its speech models lie beside it (MiniCPM-o 4.5: `tts/MiniCPM-o-4_5-tts-*.gguf` and `token2wav-gguf/`). Their memory (weights read from the files' starts plus a quarter and 256 MiB per model for activations) is added to the model's requirement on its first device, so the host evicts or refuses as for the model itself; they load on the first spoken answer, on that device, or on the CPU fallback (`cpuOffload`) when other models took the room by then. `false`: the files are not looked for and take no memory. Other models ignore it |
| `experts.predictionLayers` (defaults or per model) | `1` | with `experts.onDisk`: routed layers ahead whose experts are predicted and read ahead: 0 none, 1 the next layer, 2 also the one after it (slow drives; was `expertPredictionLayers`). `SHARPLIGHT_EXPERT_PREDICT` / `_AHEAD` override it |

Engine defaults that changed on 2026-11-23 (all can be set back):

| Setting | Default | Meaning |
|---|---|---|
| block-scaled FP8 (device feature `block_scaled_fp8`; turn it off with the host's or a model's `disabledFeatures`, was `blockScaledFp8`) | on | models with block-scaled E4M3 weights run their prompt-sized products on the block-scaled MMA with power-of-two scales where the device has it (CUDA, compute capability 12.x): about 2 % more serving throughput at 64 streams, perplexity +0.3 to +0.8 % against the checkpoints' f32 scales, the form vLLM uses by default. Disabling the feature keeps the f32 scales. No effect on other models and devices (docs/cuda.md, "Block-scaled FP8 by default"). `SHARPLIGHT_FP8_BLOCK_SCALED=1\|0` overrides it for the process |
| `EngineOptions.PricedPromptChunks` (engine option, no hosting key yet) | on (2026-11-26) | while some sequence decodes, the engine prices the prompt rows of its own steps (their time over the decode-only step of the same decode rows, per row, measured per token-tile count of the step) and takes `EngineOptions.SmallChunkRowsPerSequence` (16, 256 rows at 16 slots) instead of the `SHARPLIGHT_STEP_ROWS_PER_SEQUENCE` rows per slot when those rows cost at least 10 % less per row in steps of the smaller budget's tile count than in steps of the larger one's (both measured; until then, and at 64 streams where both sizes are compute-bound, it stays at that size). Dense models, whose prompt rows ride the decode step's weight reads (Qwen3-8B-FP8: 33 µs per prompt row at 16 + 240 rows against 52 µs at 16 + 752), get shorter prompt-bearing steps: at 16 closed-loop streams ITL p99 ~48 → ~23 ms at equal throughput and lower TTFT (benchmarks.md §113). Mixture-of-experts models, whose larger chunks are as cheap or cheaper per row, keep that size |

`kvAdmission` (defaults; `EngineOptions.KvAdmission`, `serve --kv-admission`, `SHARPLIGHT_KV_ADMISSION=queue|preempt`): what a paged KV cache
does when it runs short. `queue` (default) admits a request only with room for its prompt and up to 64 tokens of growth, so new requests wait
while the pool is full; `preempt` admits on the prompt alone and preempts the newest running sequences (recomputed later) when the running ones
need blocks, as vLLM does: at KV saturation a lower time to first token for some throughput (Llama-3.1-8B bf16, 256 streams over a pool of
100,480 tokens: TTFT p50 1.9 against 3.9 s, -4 % tok/s; docs/kv-cache.md 2.5, benchmarks.md §109). Both admit the same requests while the pool
has room.

The step floor policy, the prompt rows per sequence and the shape buckets are not hosting keys; they are process-wide feature toggles (the `featureToggles` section, or `--toggle NAME=VALUE` on the CLI and bench tools): `SHARPLIGHT_STEP_FLOOR_WAVES=1|0|full` (`waves`, `always`, `full`; default `waves`), `SHARPLIGHT_STEP_ROWS_PER_SEQUENCE=n` (default 48) and `SHARPLIGHT_STEP_SHAPE_BUCKETS=0|1` (default on: prompt-bearing steps may be padded to 64-row shape buckets so that the device replays a recorded step; the pad rows are priced, `SHARPLIGHT_STEP_SHAPE_PRICED=0|1`). The step profile (`SHARPLIGHT_STEP_PROFILE`) shows each step's `pad_rows` and the price after it (`shape_row_ms` per row, `shape_record_ms` per recording; empty until both were measured).

### Streaming latency or throughput

Chat users watching a stream notice stalls (the inter-token latency tail, ITL p99) more than the time to the first token (TTFT); batch jobs
care about tokens per second only. The engine's defaults favour TTFT: a prompt that arrives while others stream is prefilled in the steps
the running streams decode in, so it streams its first token after a few tens of milliseconds, and those steps are longer for everyone.
Measured on the RTX PRO 6000 against vLLM 0.33 (Qwen3-8B-FP8 and Llama-3.1-8B bf16 at 16 and 64 streams, benchmarks.md §349):

| Traffic and goal | Setting | Effect (against vLLM) |
|---|---|---|
| Batch throughput, offline jobs | defaults | level tokens per second; TTFT p50 a third of vLLM's; ITL p99 up to 3x vLLM's when requests arrive in synchronized waves |
| Chat streaming, independent arrivals (a public endpoint, many users) | `maxInterTokenLatency` `"20ms"`-`"30ms"` (`serve --max-itl-ms`) | ITL p99 0.43-0.79x of vLLM's at 20 ms, throughput unchanged at the same arrival rate; TTFT p50 at or below vLLM's (pick the value above 1.5x the decode-only step at the expected load: Llama bf16 at 64 streams decodes in 16 ms, so 30 ms there) |
| Chat streaming with mixed models or loads, without picking milliseconds | `maxStepStretch` 3-4 (`serve --max-step-stretch`) | a step that carries prompt rows runs at most 3-4x the measured decode-only step: closed-loop ITL p99 of Qwen3.8-27B (CUDA) 0.26-0.68x the default's at 4-16 streams for 0-5 % throughput (Poisson at 16 streams: 62 ms against vLLM's 76); not for Vulkan K-quant models (-14-24 % throughput) or small models whose prompt steps are short anyway (Gemma 4 E4B: -4-9 %, tail unchanged; docs/benchmarks/1685.md) |
| Requests that arrive in waves (a client fanning out a batch, an evaluation harness) and need a smooth stream | `minStepTokens` 0 with `batchTokens` 8192 (`serve --min-step-tokens 0 --batch 8192`) | each wave is prefilled in one or two steps before anyone decodes, as vLLM does: ITL p99 0.33-1.03x of vLLM's, TTFT p50 0.78-1.04x, throughput level; nothing changes for independent arrivals (up to ~16 streams `minStepTokens` 0 alone does it: ITL p99 0.53-0.97x of vLLM's at TTFT p50 0.59-0.85x, benchmarks.md §350; the defaults keep a lower TTFT at the same throughput) |
| Requests that arrive in waves (an evaluation harness, a client fanning out a batch, closed-loop benchmarks), keeping the default's TTFT and throughput | `maxWaveHold` `"10s"` (`serve --max-wave-hold-ms 10000`) | a wave that arrives at an idle engine decodes in step once all its prompts are in: closed-loop ITL p99 of Qwen3.8-27B 0.07-0.21x the default's, at or below vLLM's / llama-server's, throughput 0.97-1.01x, TTFT p50 ~2x the default's (below the competitors'); each request has one gap of up to the wave's prefill between its first and second token (docs/benchmarks/1763.md) |

`maxInterTokenLatency` (defaults or per model, a span such as `"20ms"`; `EngineOptions.MaxInterTokenLatency`, off by default): while some sequence decodes, a step carries no more
rows than the engine's own measured step prices fit into the target (rounded down to whole 128-row token tiles), so arriving prompts take more,
shorter steps. A step always carries its decode rows and 16 prompt rows, so a target below the decode-only step time stops bounding and only
slows prompts down (Llama bf16, 64 streams in a closed loop at 12 ms: TTFT 12 s); a target near it costs throughput when the engine is
saturated (closed loop at 64 streams, 20 ms: -11 % Qwen3-8B-FP8, -20 % Llama bf16). Steps of an idle engine (nobody is streaming) and the
first steps after start, before the prices are measured, are not bounded. Without a GPU of the size measured here, start from twice the
decode step time a step profile or the scheduler trace (`SHARPLIGHT_STEP_PROFILE`, `SHARPLIGHT_SCHED_TRACE=1`; bounded steps are marked
`itl-bound`) shows at the expected load.

`maxStepStretch` (defaults or per model, a number; `EngineOptions.MaxStepStretch`, 0 / unset = off, #1685) is the same bound with a relative
target: X times the decode-only step of the step's decode rows, as the engine measured it, so one value fits every model and load. The waiting
prompt rows still enter within 1/16 of a generation, and a bounded prompt takes a short rest (at most half a chunk) with its last chunk.
`maxInterTokenLatency` replaces it where both are set. It does not close the closed-loop gap to vLLM: there vLLM's streams stay in step
because it prefills each wave whole, which `minStepTokens` 0 with `batchTokens` 8192 reproduces (row above).

`maxWaveHold` (defaults or per model, a span such as `"10s"`; `EngineOptions.MaxWaveHold`, 0 / unset = off, #1763) holds a wave together: prompts
arriving together at an idle engine stream their first token at once but decode only when the whole wave is prefilled, so the wave's streams
stay in step (vLLM-like closed-loop ITL p99); each request gets one gap of at most this long between its first and second token. It is off by
default and meant for wave-shaped traffic (a client fanning out a batch, an eval harness, closed-loop benchmarks). Real traffic with independent
arrivals is unaffected, except that a request arriving at an idle engine while another prompt is being prefilled waits for it (bounded by the hold). The hold also
ends early when the engine's measured step prices predict that the wave's remaining prompts would outlast it. Unlike `minStepTokens` 0 with
`batchTokens` 8192, it keeps the default's TTFT for the first prompts of a wave and its step sizes (docs/benchmarks/1763.md).

Delegates that are not part of the JSON form: `Log` (load, unload and eviction messages; default the manager's `ILogger`),
`ConfigureLoad` (adjust each model's load options: progress, logging, compilation artifacts) and `ConfigureChat` (adjust each chat
model's options: request callbacks, speculators, service defaults).

### Sampling of requests that give none

Many clients send no sampling fields: Claude Code (`/v1/messages`) and Codex CLI (`/v1/responses`) send neither `temperature` nor
`top_k` / `top_p`, OpenCode (`/v1/chat/completions`) no cut either. Sampling the whole vocabulary then lets rare tokens through every few
hundred tokens, which garbles tool-call arguments (a wrong path, a tool call inside the thinking block). So the HTTP endpoints fill each
field a request leaves out (#1407), first match wins:

1. the request context's `SharplightRequestDefaults.SamplingOverrides` (per endpoint or model alias, `IModelEndpointResolver`), field by
   field over everything below (#1409; the enterprise server's endpoint / model defaults go here, so an endpoint that only sets a
   temperature keeps the model's top-k / top-p / min-p);
2. the request context's `SharplightRequestDefaults.Sampling`, as a whole (fields it leaves at `SamplingOptions`' defaults sample the
   whole vocabulary; prefer `SamplingOverrides`);
3. `SharplightServerOptions.SamplingOverrides`, field by field (`sharplight serve --temp`, `--top-k`, `--top-p`, `--min-p`);
4. `SharplightServerOptions.DefaultSampling` as a whole, when set (the same defaults for every model);
5. the model's recommended sampling (`ModelService.RecommendedSampling`, from `LlmModel.RecommendedSampling`): the `generation_config.json`
   of a Hugging Face checkpoint (`temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`; skipped with `do_sample: false`) or the
   `general.sampling.*` keys llama.cpp's converter writes into GGUF files (`temp`, `top_k`, `top_p`, `min_p`, `penalty_repeat`); packages
   keep them. `ModelServiceOptions.RecommendedSampling` replaces it;
6. llama.cpp's defaults, `SamplingDefaults.Fallback`: temperature 0.8, top-k 40, top-p 0.95, min-p 0.05.

Qwen3, for example, recommends temperature 0.6, top-k 20, top-p 0.95, so a request without fields samples with those and min-p 0.05.
A request that sets a field keeps it (`"top_k": 0` turns the cut off), and temperature 0 stays greedy. The library's own
`SamplingOptions` defaults (temperature 1, no cuts) still apply to direct `ModelService.Submit` calls.

## Devices and placement

| `device` | Placement |
|---|---|
| `auto` (default) | the GPU with the most free memory beyond the reserve, preferring one where a file-size estimate fits; discrete GPUs first: an integrated GPU (whose memory is system memory) is taken only when no discrete one could hold the model even with the host's other models unloaded, and never with CPU offload while there is a discrete GPU; the CPU when there is no GPU |
| `gpu` | the preferred GPU (discrete first, then integrated) of the first available GPU provider |
| `vulkan`, `cuda`, ... | the preferred device of that provider |
| `cpu` | the CPU |
| `0`, `1`, ... | the n-th device of the first available GPU provider, in the provider's order (a Vulkan loader may list an integrated GPU first) |
| `vulkan:1` | a device id (`provider:index`, as `DeviceInventory.Devices` lists them) |
| `0,1` | the model is split over these devices in pipeline order, each weighted by its free memory beyond the reserve |

A model too large for this machine also takes **segment workers** on other machines (`workers`, `host:port` in pipeline order;
[multinode.md](multinode.md)): they follow the model's devices in pipeline order, each weighted by its free memory beyond the reserve, and
run the later layers on their own copy of the model (`"workers": ["10.0.0.2:7070", "10.0.0.3:7070"]`; `sharplight serve --workers`). The
workers' connections come from the `RemoteDevicePool` (`AddSharplightHosting()` registers it; `services.Configure<RemoteSegmentOptions>`
sets TLS and timeouts); a worker failure fails the model's requests with `SegmentWorkerException` until the model is loaded again.
Over workers, `"microBatches": 2` (or the defaults' `microBatches`, `sharplight serve --micro-batches 2`) splits a chat model's slots over two
scheduler lanes whose steps overlap on the stages (decode micro-batches, multinode.md; benchmarks §217). The default, 0, is automatic: one lane
per pipeline stage over workers or several local GPUs while each lane keeps at least 16 slots, else fewer (one on a single device; benchmarks
§274.1, §286); `1` forces one lane.

A model whose device was lost (`LoadedModel.DeviceLost`, #668) is unloaded by the host at its next request or idle sweep, pinned or not;
the manager then retires the lost device from the `DeviceInventory` (`ModelHostOptions.DeviceLost` → `DeviceInventory.Retire`), so the
reload opens a new one. The requests that ran on it ended with `DeviceLostException` (HTTP 503); the model's status keeps the loss as its
`error` until it loads again. Other models on the same device find out with their own next step, fail those requests and are reloaded the same
way. Adopted models (`ModelHost.Adopt`) cannot be reloaded by the host: they stay and keep rejecting requests with the loss until their owner
replaces them.

On CUDA the reload does not bring the GPU back (checked on an RTX PRO 6000, driver 610.57 / CUDA 13.3, #690): after a sticky error (illegal
address 700, trap 719, ...) the driver refuses every new context on that GPU for the rest of the process, also after
`cuDevicePrimaryCtxReset`, as NVIDIA documents ("the process must be terminated and relaunched"). The reopen then fails at once with
`DeviceLostException` ("restart the process to use the GPU again"), so every later request of the models on that GPU gets 503 `device_lost`
quickly and the model's status `error` says to restart; a supervisor should restart the server. Models on other devices and the CPU keep
working, and the status / metrics leave the lost device's memory out. Other processes are not affected.

Such a loss is machine-readable (#744): the exception has `DeviceLostException.RequiresRestart` set, and the host records it once per device
(`ModelHost.RestartRequired`: the losses, one per device, empty while none; `ModelHostOptions.RestartRequired` callback). The manager opens a retired device
again right after the loss, so the signal appears also when the idle sweep (not a request) unloaded the model. It shows in

- `HostStatus.RestartRequired` / `RestartReason` and `DeviceStatus.RestartRequired` (JSON `restartRequired`, `restartReason`);
- `GET /health/live`, `/health/ready` and `/health` of `sharplight serve` / `MapSharplightServer`: 503 with `"status": "restart_required"`,
  the `device` (`cuda:0`) and the `error`. Liveness fails on purpose, so that Kubernetes restarts the pod;
- the metric `sharplight_restart_required` (0 / 1).

With `"restartExitCode": 75` (`SharplightHostingOptions.RestartExitCode`, `serve --restart-exit-code 75`) the process exits with that code
`restartExitDelay` (seconds or a span, default 3 s) after the loss, so that systemd (`Restart=on-failure`) or another supervisor starts it again; the delay
lets the requests that failed with the loss be answered first. Without it (default) the server keeps serving the models of other devices.

The placement is decided each time a model loads, so `auto` follows the memory that is free at that moment. With `cpuOffload` a
GPU placement gets the CPU as fallback for layers that do not fit. Chat models are sized exactly (`LlmModel.EstimateFootprint`);
embedding, reranker and task models are sized from their files (weights plus a quarter plus 256 MiB).

## Status for health checks and coordinators

`IModelHostManager.GetStatus()` returns a `HostStatus` (serializable with `ToJson()` / `HostStatus.FromJson()`):

- `devices`: per device (and per memory pool a model was charged against) the total, used, free and available (free minus the
  reserve) bytes, the reserve kept free there (`reserveBytes`), the bytes held by this host's models, whether the figures are the driver's (`isExact`) and which models are on it;
  devices not opened yet report their total memory as free;
- `models`: per registered model the kind, state, devices, resident and estimated bytes, leases, and for chat models the queue
  depth, active sequences, slots, recent tokens per second, requests and token counts;
- totals: loaded models, queue depth, active sequences, tokens per second; the configured reserve (null when each device keeps its own) and the resident model limit.

`PlanFit(footprint, placement)` (`FitPlacement`: device, CPU offload, experts on disk, memory mode) answers whether a model of a given footprint would load on the named devices now, as the
host admits a load: fits, fits after unloading idle models (which ones), needs CPU offload (which share) or does not fit. It is the
same `FitPlanner` Studio uses for its fit badges.

Devices the host has not opened yet are read live through `IExecutionProvider.QueryMemory` (#642), without opening them: the CPU's
available memory (Linux: MemAvailable within the process's cgroup limit; macOS: free, inactive and purgeable pages; Windows: free physical
memory within the job object's limit), CUDA GPUs' free memory from NVML (no CUDA context), Vulkan's VK_EXT_memory_budget of the
largest device-local heap read through `vkGetPhysicalDeviceMemoryProperties2` without a logical device (checked in #667 on an RTX 4090,
NVIDIA 610: the heap budget equals `nvidia-smi`'s free memory and agrees with an opened device within 32 MiB; llvmpipe reports the host's
available memory; `QueryMemoryTests`), Metal the system `MTLDevice`'s working set (#684); remote providers return null, which falls back to
the installed memory. `FitPlacement.MemoryMode` /
`fitMemory` choose what `DeviceMemory.UsableBytes` (the "fits this machine" figure, also the `auto` GPU choice) counts:
`FitMemoryMode.Installed` the capacity once the host's own models are unloaded (the installed RAM / VRAM where nothing else is known),
`FitMemoryMode.Available` only the free memory, what other applications hold taken off. Where the free
memory is unknown (`DeviceMemory.IsFreeUnknown`, e.g. a Metal GPU that is not open), `Available` counts the installed memory too and
`PlanFit` logs that once per device. Studio has the same switch under *Settings >
Residency* ("Fit estimates count only free memory").

Unified memory (#1263): a Metal GPU's free memory is bounded by the host's free, inactive and purgeable pages, which come and go with
other applications and the file cache, while macOS reclaims file cache and inactive pages for a load that stays within the GPU's working
set (`recommendedMaxWorkingSetSize`), and the host admits loads against that working set. The provider reports it as
`DeviceMemoryInfo.StableAvailable` (the working set less this process's use), hosting carries it as `DeviceMemory.StableFreeBytes`, and
the planner counts `DeviceMemory.PlanningFreeBytes` (the larger of the two; the free memory where no provider reports a stable figure), so
the verdict does not flip between `Fits`, `NeedsOffload` and `DoesNotFit` with the moment's free memory. A part that fits the budget
but not the memory free right now is `DeviceFit.IsTight` / `FitReport.IsTight`: a warning beside the verdict (Studio: "Fits on the GPU
(tight)"), not a worse verdict.

`PlanFit(HostedModelOptions)` reads the footprint itself, with the settings the model would be hosted with, without opening a device or
registering anything. Of a GGUF model the start of the file is enough (metadata and tensor table, usually a few MB; the starts of every
shard and of the projector where there are any), so a partial download, or the first bytes of a file saved under its name, can be planned:
the footprint equals the complete file's. Rows per step chosen automatically (`batchTokens` 0) count at their minimum, as a load
shrinks to it before it fails. Without a file, plan the bytes of a range request (the GGUF importer's `Inspect` on
`ModelInspectionSource.FromFiles` reports no `WeightTypes` while a prefix is too short):

```csharp
var source = GgufImporter.OpenHeader([prefix]);   // the first bytes of every shard
var report = manager.PlanFit(new HostedModelOptions { Name = "m", Path = "m.gguf", Slots = 4, ContextLength = 8192, KvCacheType = "q8_0" },
    new ModelSourceSet { Primary = source });
```

`TaskModel.Load(loader, loader.OpenHeader(path), options)` (viewed with `new LlmModel(model)`) is the same for an incomplete file on disk. Such a model can be sized but not run. A start
that ends within the header fails with `InvalidDataException`. Other model kinds are sized from the weights the header lists (as their loads are
from the file sizes); other formats need their complete files.

### Recommending a model for a machine

`Sharplight.Hosting.Recommendation` (#662) decides before anything is downloaded which of several models suits a machine, e.g. a
smaller model on a weaker Windows or Linux PC. It is what Studio's welcome flow uses and works on provider-neutral figures only:

- `MachineProfile.Describe(devices, memory, freeDiskBytes)`: the GPU models would run on (a discrete one before a unified one, then the
  most free memory), its usable and free memory, the system memory within the process's memory limit and the free disk space
  (`MachineProfile.FreeDiskSpace(folder)`). Devices are `MachineDevice`s, one per physical device (`MachineDevice.From(HostDevice)` /
  `From(id, DeviceInfo)`); `memory` is optional live `DeviceMemory` matched by id.
- `ModelRecommender(RecommendationPreferences).Recommend(candidates, machine)`: candidates are `ModelCandidate`s (kind, tasks, family,
  download and memory bytes, required dependencies) and qualify for a `RecommendationRole` by kind and task, never by id; `Prefer`
  fragments rank families, then the largest that fits wins. The first role is sized to the GPU's free memory (`GpuMemoryFraction`) or the
  CPU allowance (`CpuMemoryFraction`, `CpuMaxMiB`), whichever is larger, and must be filled; further roles share what it left. Roles with
  `ContextHeadroom` add KV cache room to figures without a context part. The result lists the models with their device, memory, download
  (dependencies counted once) and time, a reason text, or why nothing fits (`DiskTooSmall`).
- `FootprintEstimate.Approximate(...)` turns a download size (and dimensions when known) into a conservative `ModelFootprint` for
  `PlanFit(footprint, new FitPlacement { Device = ..., CpuOffload = ... })`; `ContextSizer` searches the longest context that fits; `FitAdvice` reads expert offload and experts on disk
  out of a `FitReport`.
- `FitSuggestions(devices, residents, reserveBytes)` (#742) finds what makes a model fit. Devices are `FitDevice`s (id, GPU, split choice
  with its member ids, unified memory; the first is the default), residents `ResidentUsage`s; footprints come from the caller's estimator
  `Func<FitConfiguration, CancellationToken, Task<ModelFootprint>>` over a `FitConfiguration` (device, context, KV cache type, slots, CPU offload,
  experts on disk). `Query` / `Plan` / `PlanDownload` (single device or the split, whichever fits better) / `GpuBytes`; `SuggestAsync`
  returns `FitChange`s (CPU offload, experts on disk, the smallest shorter context, a smaller KV cache, one slot, the split; each the
  smallest change that fits, else the one that improves the verdict most), `SizeContextAsync` the longest contexts on the device and with
  offload (`ContextFit`), `SizingAsync` the rows that show them plus the other KV cache type. Each change carries its settings, verdict,
  footprint and plan; the wording is the caller's (Studio's `FitAdvisor` is the adapter).

```csharp
var fit = new FitSuggestions([new FitDevice("vulkan:0", IsGpu: true), new FitDevice("cpu:0", IsGpu: false)], reserveBytes: 512L << 20);
var settings = new FitConfiguration("vulkan:0", ContextLength: 32768, KvCacheType: "f16", Slots: 4);
// Options(s): the HostedModelOptions the model would be hosted with, with s's context, KV cache type and slots.
Func<FitConfiguration, CancellationToken, Task<ModelFootprint>> estimate = (s, ct) => Task.FromResult(manager.PlanFit(Options(s), ct).Footprint);
var report = fit.Plan(await estimate(settings, default), settings, memory);
foreach (var change in await fit.SuggestAsync(settings, report, memory, estimate, default))
    Console.WriteLine($"{change.Kind}: {change.Verdict}, {change.Footprint.Total >> 20} MiB");
```

```csharp
var devices = manager.Devices.Devices.Where(d => d.Provider.Name is "vulkan" or "cpu").Select(MachineDevice.From).ToList();
var machine = MachineProfile.Describe(devices, freeDiskBytes: MachineProfile.FreeDiskSpace(modelFolder));
var recommender = new ModelRecommender(new RecommendationPreferences
{
    Roles = [new RecommendationRole { Name = "chat", Kind = "text-generation", Prefer = ["qwen3"], ContextHeadroom = true }],
});
var pick = recommender.Recommend(
[
    new ModelCandidate("qwen3-8b", "text-generation") { DownloadBytes = 5_000_000_000 },
    new ModelCandidate("qwen3-1.7b", "text-generation") { DownloadBytes = 1_800_000_000 },
], machine);
```

Once a model is chosen and its file (or the start of it) is there, `PlanFit(HostedModelOptions)` gives the exact fit.

## Readiness

`GET /health/ready` (Sharplight.AspNetCore) answers 200 `{"status":"ready"}` only while the server is not draining and a model is
resident (state `loaded`). Lazy models (`Lazy`, or unloaded after their idle timeout) are not ready until a request or
`POST /admin/models/{name}/load` loads them: requests still load them on demand, but a probe no longer promises that the next request
is served without a load. Other answers are 503 with `status` `restart_required` (a device loss the driver keeps for the process, with
`device` and `error`; see "Devices and placement"), `draining`, `loading` (a load is running) or `not_loaded`.

The body lists every served model with `id`, `kind`, `state` (`unloaded`, `loading`, `loaded`, `unloading`, `failed`) and `resident`.
On a server with several models, `GET /health/ready?model=a,b` (or `?model=a&model=b`) is ready only when all named models are
resident; unknown names answer 404 `unknown_model` with the names in `unknown`.

An orchestrator that routes only to ready instances never sends the request that would load a lazy model. Either load the models at
startup (not lazy) or pinned, warm them through the admin endpoint, or set `SharplightServerOptions.ReadyWhenModelsLoadable` to count
unloaded models as ready (the rule before 0.5).

## Extending

- A new model kind: implement `IHostedModelLoaderFactory` (`CanLoad` by `HostedModelSettings.Kind` or path, `CreateLoader` returning an
  `IHostedModelLoader`; wrap it in `PlacedModelLoader` to get per-load placement) and register it with
  `services.TryAddEnumerable(ServiceDescriptor.Singleton<IHostedModelLoaderFactory, MyFactory>())`.
- Other placement rules (labels, anti-affinity, a coordinator's decision): implement `IModelPlacementPolicy` and register it before
  `AddSharplightHosting` (it uses `TryAdd`).
- Models from a registry or store: implement `IHostedModelResolver`, set `OnDemand = true`.
