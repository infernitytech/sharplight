# Multi-node inference (`Sharplight.Distributed`)

A model too large for one machine runs **pipeline parallel across several nodes**: the graph is split into per-device segments in
pipeline order exactly as over local GPUs ([hardware.md](hardware.md), `PlacementOptions.Devices`), and some of the devices are
**segment workers** on other machines. A worker loads only the layers placed on it from its own copy of the model, keeps the KV cache
and recurrent state of those layers, and exchanges only boundary activations with its neighbours over persistent TCP streams. Single-stream
decode gains capacity, not speed; throughput comes from keeping several micro-batches in flight so the stages overlap (below).

```
coordinator (tokenizer, scheduler,         worker A (layers 12-23,           worker B (layers 24-35, LM head,
 embeddings, layers 0-11)                   their KV cache)                    sampling head, their KV cache)
   │  hidden rows of the step ─────────────▶ │  hidden rows ────────────────────▶ │
   │◀──────────────────────────────────────────────────────── token ids (or logits) of the step
```

## Quick start

On every worker node, with that node's copy of the same model (any format the loader reads: `.slm`, GGUF, a checkpoint directory):

```
sharplight segment-worker ~/models/qwen3-8b-q4_k_m.gguf --listen 0.0.0.0:7070              # GPU 0 (Vulkan; --provider cuda)
sharplight segment-worker ~/models/qwen3-8b-q4_k_m.gguf --listen 0.0.0.0:7070 --cpu        # the CPU
sharplight segment-worker ~/models/big-moe.gguf --listen 0.0.0.0:7070 --cpu-offload --experts-on-disk
```

On the coordinator (it holds the first stage, the tokenizer and the scheduler; `--remote-only` places no layers on it):

```
sharplight ~/models/qwen3-8b-q4_k_m.gguf --workers 10.0.0.2:7070,10.0.0.3:7070 -p "The capital of France is"
sharplight serve ~/models/qwen3-8b-q4_k_m.gguf --workers 10.0.0.2:7070,10.0.0.3:7070
```

The split weights every stage by its free memory (a worker reports the sum over its devices, its CPU fallback included when it offloads);
`--split 1,2,2` gives one share per stage instead. After a run the CLI prints per worker the executions, the mean round trip, the
worker's own time and what the network and the protocol added.

Worker options: `--listen host:port` (port 0 picks one and prints it), `--advertise host:port` (the address neighbours use, when it
differs from the coordinator's), `--gpus N` (place this worker's segments over N local GPUs), `--memory 20G` (memory offered per device;
coordinators weight their split by it), and the runtime options of the other commands (`--provider`, `--device`, `--cpu`,
`--cpu-offload`, `--experts-on-disk`, `--expert-cache`, `--expert-read-depth`, `--expert-predict`, `--expert-prefill`, `--disable-features`).

Routed experts on disk are a worker-side setting: each worker places the segments it receives itself (`CompiledModel.Compile`), so its
own options decide whether experts stay on disk, the cache size, the reads in flight (`SegmentWorkerOptions.Experts.ReadDepth`,
`--expert-read-depth`), the next-layer prediction (`Experts.PredictionLayers`, `--expert-predict`; #499) and whether a CUDA GPU streaming
from the cache runs the prefill passes of the disk layers (`Experts.PrefillOnDevices`, `--expert-prefill gpu|cpu`, default gpu; #501). The prediction rewrites the
graph after placement, so on a worker it runs within each segment it compiles, between that segment's disk layers: the first disk layer of a
segment is not predicted (its predecessor runs on another stage), and a segment with a single disk layer predicts nothing. The
coordinator's own load options only apply to the layers it runs itself.

## Design

### A provider whose devices are remote workers

`RemoteProvider` is an `IExecutionProvider` like the CUDA or CPU provider. Its devices (`RemoteComputeDevice`, provider name
`remote`, kind `DeviceKind.Other`) are segment workers:

- `GetMemoryInfo()` asks the worker for its live figures (the sum over its devices), so `PlacementPlanner` weights it by free memory and
  refuses a model that fits nowhere before anything is sent. `Info.Features` are the features every pipeline device of the worker has
  enabled (so the coordinator compiles the paged-KV and window-KV forms only when the worker runs them).
- `Supports(node)` asks the worker whether its devices (or its CPU fallback) run the node; the answer is cached per op, attributes and
  operand types, so a 600-node decode graph costs a few dozen questions.
- `Compile(segment, options)` serializes the segment (below) and sends it; the worker places it over its own devices with
  `CompiledModel.Compile`, so a worker can itself split its segment over several GPUs, offload layers or routed experts to its CPU and leave
  experts on disk ([hardware.md](hardware.md)). It returns an `ICompiledSegment` proxy (`RemoteCompiledSegment`).

Placement, compilation and the run loop of `CompiledModel` are unchanged: a pipeline over `[cuda:0, remote:0, remote:1]` is a pipeline over
three devices. Everything above it (sessions, the multi-sequence paged decoder, the serving engine, speculative decoding, structured
output) works over remote stages as over local ones.

### The segment on the wire

`SegmentCodec` (`Sharplight.Package`, next to the `.slm` IR codec) writes a segment as a standalone graph: the values its nodes read from
outside become the graph's inputs, the values later segments (or the caller) read become its outputs, weights are referenced by name and
checked for type and shape against the worker's own copy, persistent states (KV caches, recurrent states) travel whole, and constants are
inlined. The worker replays the nodes through `GraphBuilder`, which runs every op's type inference again: a worker of another Sharplight
version that infers different types refuses the segment. Control-flow nodes (`Loop`, `If`) stay on the coordinator (their bodies are
placed and compiled like any graph, so their segments can be remote too); string values never leave the process that owns them.

The worker never builds the model's graphs itself, so whatever the coordinator compiled (the session's window-KV layout, the paged
multi-sequence form, the sampling head, speculative-decoding rollback rows) runs on the worker without a second graph generation.

### Model copies are verified

Before it compiles a segment, the worker compares a fingerprint of the segment's weights with the coordinator's
(`RemoteSegmentOptions.WeightVerification`): by default the names, types and shapes plus three 4 KiB samples (start, middle, end) of every
stored weight; `Full` hashes every byte on both sides; `Metadata` only names, types and shapes. Weights the importer derives at load
(permuted q/k projections of Llama-family GGUF files) are compared by metadata unless `Full`. A different model, quantization or revision
fails the load with "this worker's model copy is another model, quantization or revision" instead of producing wrong tokens.

### Boundary values go from worker to worker

`RemoteCompiledSegment` implements `IDeviceForwardingSegment`: when two consecutive segments are remote, `CompiledModel` asks the consumer
to take the value from the producer, the consumer's worker registers a tag, and the producer's worker sends the value under that tag
straight to the consumer's worker after every execution (`PeerValue` frames over a persistent link between the two; within one worker
process the value is handed over in memory). The coordinator sends each worker its execution request (inputs set since the last step,
symbol bindings, runtime scalars) and waits only for the outputs it reads: a step over `[local, A, B]` crosses the network three times
(coordinator → A → B → coordinator). `PeerForwarding = false` routes every value through the
coordinator instead (four hops for the same pipeline). The process-wide override `SHARPLIGHT_REMOTE_FORWARDING=0|1` takes precedence over
the option (read by the provider, not by `new RemoteSegmentOptions()`).

Executions are asynchronous (`ExecutesAsynchronously`): `Execute` returns once the request is sent, and the first output read waits for
the reply. A segment whose ops produce data-dependent symbols runs synchronously, because the next segment needs those symbols at once.

### Boundary values in 16 bits

`RemoteSegmentOptions.BoundaryPrecision` (hosting: `services.Configure<RemoteSegmentOptions>`; the process override `SHARPLIGHT_REMOTE_BOUNDARY=f32|f16|bf16` takes precedence when segments compile, an unknown value is ignored)
narrows the f32 activations passed between stages to f16 or bf16 (round to nearest even) and halves the bytes per hop. Only f32 values
produced by one segment and read by another are narrowed, never graph inputs or graph outputs (logits, sampled tokens, hidden states
the caller reads). The coordinator decides per value and tells each worker which of its inputs and outputs travel narrowed when it
compiles the segment, so the producer and the consumer agree whichever way the value travels (through the coordinator, over a peer link,
or in memory within one worker). The next stage computes from rounded activations, so the results may differ slightly from one process
(§115.2: greedy tokens unchanged, logits within ~1 of ~20 on SmolLM2); the default stays f32.

### Sampling on the last stage

When the devices compile a sampling head (`SamplingHead`, the default with GPU and remote devices), it is part of the last segment: the
last worker samples and only the token ids and log-probabilities return (8 bytes per row instead of `vocabulary · 4`, 600 KB per row for
a 152K vocabulary; 0.5 ms per row at 10 GbE). The full logits travel only when the caller reads them (logprobs top-k, grammar masks,
host-side sampling). Returning token ids to the first stage would save nothing more: the coordinator needs them anyway for the scheduler
and detokenization, and the embedding lookup of the next step runs on the first stage.

### Micro-batches and chunked prefill overlap the stages

- **Chunked prefill pipelines by itself.** A prefill chunk that wants no logits reads no output, so its `Run` returns as soon as the
  coordinator's own stage ran and the request is sent; the next chunk's first stage runs while the workers run the previous one. Causality
  holds because every stage processes the chunks of a sequence in order (§88: over two workers, 256 tokens in chunks of 64 prefill
  18-24 % faster than in one pass of 256, while in one process the same chunks are 26-38 % slower than one pass).
- **Several micro-batches in flight.** Several decoders (or engines) over the same remote devices step concurrently: each worker serves
  the requests of each compiled segment in order on a lane (thread) of its own, so one micro-batch runs on stage 2 while the next runs on
  stage 1, and two micro-batches on the same stage run side by side (#57, benchmarks §214; `SegmentWorkerOptions.ConcurrentSegments`,
  `SHARPLIGHT_WORKER_CONCURRENT_SEGMENTS=0|1` overrides it for the process, read when the `SegmentWorker` is created; `0` = one thread per connection). Each has its own segments and KV cache on every worker; workers share the weights between them where the device shares weights
  (`IComputeDevice.SharesWeights`). This raises throughput when a stage's time grows with its rows (prefill, large decode batches); a
  memory-bound decode step reads all weights once per micro-batch, so splitting a small batch gains little (§88).
- **Micro-batches in one serving engine.** `InferenceEngine` over several decoders of one model (`new InferenceEngine(decoders, tokenizer)`,
  the batching engine's micro-batches (Sharplight Server, `BatchingEngineOptions.MicroBatches`; no longer a hosting key, #1946)) runs one scheduler lane per
  decoder: each lane has its own slots (the model's slots split over the lanes), queue and prefix cache and steps as soon as its previous
  step returned, so the stages work on several batches at once without a bubble. Requests go to the lane their prompt's first tokens hash
  to while it has a free slot and is not clearly fuller than the others, else to the least loaded lane. Two CPU workers, Qwen3-0.6B, 8
  chats: 150 → 202 tok/s with two lanes, ITL 50 → 36 ms (benchmarks §217). On GPUs (two RTX PRO 4500, one per stage, §274) a decode step
  barely shrinks with its rows, so lanes pay when each keeps a large batch: lanes of as many slots as one lane had (more slots in total) give
  1.66x (Qwen3-8B Q4_K_M) to 1.86x (Qwen3-0.6B) of one lane; halving 64 slots into two lanes 1.32-1.42x, 32 slots 1.08-1.12x, and 16 slots
  of the 8B 0.93x (an 8-row step costs what a 16-row step does; 0.75x before #599, §274.1). The default (batching engine `MicroBatches` 0, automatic,
  `ChatModelOptions.AutomaticMicroBatches`) therefore runs as many lanes as stages while each lane keeps at least 16 slots (fewer lanes
  otherwise, at least one) when the placement has a segment worker or several local GPUs (one process over `cuda:0,cuda:1`: 0.94x / 1.08x /
  1.23x at 16 / 32 / 64 slots, §286), and one lane on one device, where lanes only cost memory and speed (CPU stages next to GPUs are not
  counted, unmeasured). An explicit count wins (`1` = one lane). Lanes do not speculate.

### Transport

`ISegmentTransport` is implemented only by the package's transports (`TcpSegmentTransport` for Ethernet, `RdmaSegmentTransport`); the frame
level (`Frame`, `FrameKind`, `ISegmentConnection`, `ISegmentListener`) is internal to the package and not an extension point. TCP:

- Frames: a 12-byte header (payload length, kind, request id, little-endian) and the payload. Request ids pair replies with requests, so
  several requests are in flight on one connection. A frame longer than `MaxFrameBytes` (1 GiB) or with an unknown kind breaks the stream.
- One persistent connection per peer, `TCP_NODELAY`, keep-alive, 4 MiB socket buffers; small frames go out in one write.
- TLS and mutual TLS: `TcpSegmentTransportOptions.ClientTls` returns the client options per worker (client certificate, validation
  callback, target host), `ServerTls` holds the worker's certificate and its client-certificate policy. Workers use `ClientTls` for their
  links to neighbours too.

`RdmaSegmentTransport` (#58) carries the same frames over RDMA (InfiniBand, RoCE, also Soft-RoCE / `rxe`) through rdma-core's verbs
library (`libibverbs.so.1`, P/Invoke, no native code of our own; the data-path calls go through `ibv_context_ops` function pointers):

- Bootstrap: each link starts as a TCP connection through `TcpSegmentTransport` (`RdmaSegmentTransportOptions.Bootstrap`: connect timeout,
  TLS / mutual TLS, `MaxFrameBytes`), which authenticates the peer and exchanges a 44-byte hello (queue pair number, PSN, LID, MTU, GID,
  slot layout) and a ready byte. Endpoints stay `host:port`. The TCP connection then stays open and silent as the liveness channel: a process
  that exits closes it and the other end's receive fails at once (as over TCP); frames sent before a close are still delivered first.
- Data: one reliable-connected queue pair per link with one registered buffer (`SendSlots` 16 + `ReceiveSlots` 32 slots of `SlotBytes`
  256 KiB). A frame is one or more SEND messages (the first holds the 12-byte header), never mixed with another frame; messages up to 128
  bytes go inline. Receiver-not-ready retries are infinite, so a slow receiver applies back pressure like a full TCP window. Receives spin
  `SpinBeforeBlocking` (50 µs) on the completion queue, then block on its completion channel. Frames are copied in and out of the slots.
- Device: `Device` (or `SHARPLIGHT_RDMA_DEVICE`, e.g. `mlx5_0`), else the first device whose `Port` (1) is active. On RoCE the GID is the RoCE
  v2 entry of the bootstrap connection's local IPv4 address (`GidIndex` overrides it); on InfiniBand routing is by LID unless `GidIndex` is set.
- Without a usable device (no rdma-core, no adapter, port down) a connection fails with the reason; `AllowTcpFallback` (on both ends)
  continues over the bootstrap TCP connection instead. `RdmaSegmentTransport.IsSupported(device, out reason)` probes the machine.
- Security: the RDMA frames are not encrypted (TLS covers the bootstrap only); keep the RDMA fabric inside the node group. Slots are
  registered for local access only (no remote keys are exchanged).
- Selection: `SHARPLIGHT_SEGMENT_TRANSPORT=tcp|rdma|rdma-or-tcp` sets the default transport of coordinators and workers without an
  explicit one (`SegmentTransports.Create`); `sharplight segment-worker --transport rdma`.
- Tests: `RdmaTransportTests` / `RdmaPipelineTests` run the transport on an in-process fabric (`FakeRdmaProvider`, no hardware);
  `RdmaTransportTests.RealDeviceCarriesFrames` runs the verbs path where a device exists (one machine is enough: Soft-RoCE over any NIC,
  `rdma link add rxe0 type rxe netdev <nic>` as root, with `SHARPLIGHT_RDMA_TEST_HOST=<that NIC's IP>`). `tools/rdma-layout-check.c` prints
  the verbs struct offsets the bindings hard-code. Not yet measured on hardware (none of the current machines has an RDMA NIC).

The protocol: `Hello`/`HelloAck` (magic, version, role, the worker's devices, memory, model and instance id), `Ping`/`Pong`,
`MemoryRequest`, `SupportsRequest`, `Compile`, `Execute`/`ExecuteReply`, `Prepare`, `ResetState`, `CopyStateRows`, `Release`,
`AddForward`/`AddForwardedInput`, `PeerValue`, `Abort`, `Error` (with a kind: general, out of memory, model mismatch).

### Feature toggles

The feature toggles a coordinator set from code (`FeatureToggles.Configured`: `DeviceOptions` / `TaskLoadOptions` / `SharplightHostingOptions.FeatureToggles`,
`--toggle`; not its environment variables) go to every worker when `RemoteProvider.OpenDevice` opens it, and again before a support question or
compilation when more were set since, so the stages of one model run with the same switches. Toggles that describe one machine stay local: files
and folders, devices and transports, CPU threads and instruction set, memory limits, `SHARPLIGHT_REMOTE_*` / `_WORKER_*` (`FeatureTogglesCodec`; workers ignore
them as well). On the worker they are process-wide: they win over its environment, apply to every coordinator and stay set until it restarts. A
toggle the worker already read with another value (many are read when its devices open) refuses the coordinator with a `SegmentWorkerException`
that names it; start the worker with the same `--toggle`. `SegmentWorkerOptions.AcceptFeatureToggles = false` ignores coordinators' toggles.

### Failure semantics: fail fast, rebuild

- The coordinator pings every connection that has been idle for half the `HeartbeatInterval` (1 s); a worker silent for
  `HeartbeatTimeout` (5 s: no reply, no pong) is dead. A closed connection (a process that exits) is noticed at once.
- A request without a reply within `ExecuteTimeout` (10 min; `CompileTimeout` 60 min for compilations) fails the connection: the worker's
  state is unknown afterwards.
- The remote segments of one compiled model form a pipeline that fails together (`RemotePipeline`): the first failure (an error, a lost
  connection, a timeout) makes every segment of the model throw the same `SegmentWorkerException`, now and for every later step, and
  every other worker is told to abort (a worker waiting for a value from a dead neighbour would otherwise wait for its timeout). A worker
  that fails an execution sends its neighbours a failure marker instead of the value, so they fail at once too.
- The request fails cleanly; to continue, dispose what was compiled and load the model again (with the worker restarted or replaced). A
  restarted worker is reached again at the same address: the coordinator's `RemoteDevicePool` reconnects on the next open, and workers drop
  a link to a neighbour as soon as the neighbour closes it.
- Workers release everything a coordinator compiled when its connection closes or stays silent for the worker's `HeartbeatTimeout` (15 s).

Measured on loopback (§88): a killed worker fails the coordinator's next step in 0.2-0.34 s; a stopped (hung) worker after 5.8 s with the
5 s heartbeat timeout; a coordinator against restarted workers runs normally.

## API

```csharp
// Coordinator: the workers as devices after the local GPU.
using var remote = new RemoteProvider(new RemoteSegmentOptions { Workers = ["10.0.0.2:7070", "10.0.0.3:7070"] });
var workers = remote.OpenAll();                                         // RemoteComputeDevice per worker, in pipeline order
using var model = new LlmModel(TaskModel.Load(loader, new LlmLoadOptions
{
    ModelPath = "qwen3-8b-q4_k_m.gguf",
    Devices = [new DeviceSlot { Device = gpu }, .. workers.Select(w => new DeviceSlot { Device = w })],
}));
// ... sessions, batch decoders and engines as with local devices; workers[i].Statistics has round trips, worker times, bytes.

// Worker: serve a model's layers on local devices.
var loader = services.GetRequiredService<ModelLoader>();
var definition = loader.Build(loader.Open("qwen3-8b-q4_k_m.gguf"));
using var worker = new SegmentWorker(definition, new SegmentWorkerOptions
{
    Listen = new SegmentEndpoint("0.0.0.0", 7070),   // default; SegmentEndpoint.Parse("host:port") reads text
    Devices = [new DeviceSlot { Device = gpu }],
    Fallback = new DeviceSlot { Device = cpu },         // optional CPU offload
    Experts = { OnDisk = true, ReadDepth = null, PredictionLayers = 1 }, // optional, with a CPU fallback: reads in flight, layers predicted ahead
});
worker.Start();
await worker.Completion;
```

| Type | What it is |
|---|---|
| `RemoteSegmentOptions` | workers (`host:port`, pipeline order), transport, heartbeat interval and timeout, execute and compile timeouts, weight verification, peer forwarding |
| `RemoteProvider` | the provider: `GetDevices()` connects and describes every worker, `OpenDevice`, `OpenAll()` |
| `RemoteComputeDevice` | one worker as a device: `Endpoint`, `Worker` (`SegmentWorkerInfo`: devices, memory, model, version), `Fault`, `Statistics`, `ResetStatistics()` |
| `RemoteDevicePool` | opens each worker once for every load that names it, reconnects after a failure (`services.AddSharplightRemoteSegments()`; hosting uses it) |
| `SegmentWorker`, `SegmentWorkerOptions` | the worker: listen and advertised address, devices, fallback, experts on disk (cache, read depth, prediction layers), transport, heartbeat timeout, log |
| `ISegmentTransport`, `TcpSegmentTransport`, `TcpSegmentTransportOptions`, `RdmaSegmentTransport`, `RdmaSegmentTransportOptions`, `SegmentTransports`, `SegmentEndpoint` | the transport and its TLS hooks |
| `SegmentWorkerException` | a worker failed, closed, went silent or timed out (`Worker`, `WorkerAlive`) |
| `RemoteSegmentStatistics` | executions, round-trip, worker and wait times, bytes; `OverheadMsPerExecution` |

Hosting: `HostedModelOptions.Workers` (JSON `"workers": ["10.0.0.2:7070", ...]`) appends the workers to the model's devices in pipeline
order, each weighted by its free memory beyond the reserve; `AddSharplightHosting()` registers `AddSharplightRemoteSegments()`, whose options
(`services.Configure<RemoteSegmentOptions>(...)`) carry the transport and its certificates. Automatic device selection never picks a remote
worker: the remote provider is not in the execution provider catalog.

## What a cluster server provides

The engine needs three things from the server that runs it on several nodes (the server's scaling row 21: all shards of a replica in one
node group with a round trip of at most 1 ms, persistent streams between neighbours, one replica is one failure domain):

1. **Discovery and placement.** Which nodes serve which stages of a replica, and their addresses: the server starts a segment worker on
   every shard node (the `SegmentWorker` API, or `sharplight segment-worker`) and gives the owner node the ordered list
   (`HostedModelOptions.Workers` or `RemoteSegmentOptions.Workers`), with `--advertise` / `SegmentWorkerOptions.Advertise` where nodes
   reach each other at other addresses than the owner does. The engine splits by the workers' free memory unless the server gives shares
   (`DeviceSlot.Weight`).
2. **Certificates.** `TcpSegmentTransportOptions.ServerTls` on every worker (its node certificate, client certificates required and
   validated against the cluster CA) and `ClientTls` on the owner and on the workers (their certificate, the CA pinned in the validation
   callback): the cluster's existing mTLS identities serve as they are. Without TLS the worker port must only be reachable inside the node
   group.
3. **Model copies.** Every shard node needs the same model (the same `.slm` package or file) on local disk; the worker reads only its
   layers' bytes, and the fingerprint check refuses a different copy. The owner node needs the file as well (it builds the graphs and reads
   its own stage's weights; the other stages' weights are not read on it except for the fingerprint samples).

On a `SegmentWorkerException` the replica is failed: the server reloads it (restarting or replacing the lost worker), as it does for a lost
single-node replica. `HostStatus` of the owner shows the model's devices, the remote ones included; each worker logs connections,
compilations and releases.

## Testing

`tests/Sharplight.Distributed.Tests`: framing and payloads, TCP on loopback (large frames, closed and refused connections, oversized
frames, mutual TLS with self-signed certificates, the 16-bit boundary codecs, a plain client refused by a TLS worker), heartbeats (a worker that goes silent after the
handshake fails within the timeout), pipelines over in-process workers on loopback (SmolLM2-135M, a tiny DeepSeek MoE with latent
attention, a tiny hybrid recurrent + attention MoE: tokens and logits equal a single CPU run, with and without peer forwarding; f16 / bf16 boundary values keep the tokens and halve the first worker's bytes; all stages
remote with several sequences; the session path; a killed worker fails the next step within seconds and every step after at once; a worker
with another model or a changed weight is refused; placement weights workers by their memory) and worker processes of the CLI build
(`MultiProcessTests`, skipped when the CLI is not built). `bench/PipelineBench` measures decode and prefill through workers against the same
split in one process, and the transport's round trip (`--echo` / `--pingpong`).

## Known gaps and next steps

- **Decode micro-batches in the engine** (#56, §217): done on CPU workers (scheduler lanes, above); numbers with one GPU per stage are open,
  and a lane's prefix cache is its own (a prompt cached on another lane is recomputed).
- **Protocol overhead** (round 2, §115.1): on an idle machine a remote stage adds ~0.1 ms per decode step over loopback, about twice the
  transport floor; round 1's 0.15-0.35 ms came from a shared, contended pod. Spinning before blocking did not measurably help and was not
  kept. Replies are written in place and frames received into uninitialized buffers.
- **Concurrent executions on a worker** (#57, §214): each compiled segment's requests run in order on a lane of their own, and a CUDA
  device waits for another segment's pending execution only within one compiled model (`CudaDevice.PendingOf(StateScope)`), so two
  micro-batches over one CUDA worker overlap as in one process (Qwen3-0.6B, B = 8 as 2 × 4: 4.57 → 2.90 ms against 2.74 in process).
- **RDMA transport on hardware**: `RdmaSegmentTransport` (#58) is tested on an in-process fabric only; verify and measure it on
  InfiniBand / RoCE (or Soft-RoCE) and consider zero-copy receives (RDMA writes into the frame buffer) for large payloads.
  **Tensor and expert parallel across nodes** for RDMA networks and large MoE models (over TCP the per-layer all-reduces cost several
  milliseconds per token, see [roadmap.md](roadmap.md)).
- **A coordinator without the model file**: the coordinator needs the graphs and its own stage's weights; a metadata-only package would
  spare it the other stages' bytes on disk.
- Studio does not create remote stages yet.
