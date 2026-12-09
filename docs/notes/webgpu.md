# WebGPU provider (#2093)

`src/Sharplight.WebGpu` runs the Slang SIMT kernels (the Vulkan provider's kernels) through the standard `webgpu.h` C API.
Its target is the browser (WebAssembly, #2092: emdawnwebgpu links `webgpu.h` into `dotnet.native.wasm`); on the desktop it runs over
wgpu-native or Dawn's `webgpu_dawn`. Provider name `webgpu`; not registered by `SharplightDefaults`. The CLI registers it last
(`--provider webgpu`; the default GPU provider stays Metal / Vulkan) and the C API when `providers` names it (#2132); Studio behind the
opt-in setting *Settings > Engine > Experimental: WebGPU provider* (#2185, see "Packaging and Studio").
Browser build: see "Browser" below (#2130).

## Kernels: pointers emulated in WGSL

WGSL has no buffer pointers, so `WgslSourceRewriter` (Sharplight.Shaders) rewrites the kernel library textually before Slang's `wgsl`
target compiles it (`KernelLibrary.ExtractWgsl`, cache folder `<hash>-wgsl-rewrite-N`; bump `WgslSourceRewriter.Version` on any
rewrite or prelude change):

- `T*` → `SlPtr<E>` (`Kernels/wgsl_ptr.slang`): `{slot, byte offset}`, 8 bytes like a Vulkan device address, so `Params` layouts
  are unchanged. Slot k is binding `1+k`, a `RWStructuredBuffer<Atomic<uint>>`; every access is a relaxed atomic word access (narrow
  stores are atomic and / or), dispatched over the slot with a `switch` (`SL_WG_SWITCH`).
- Pointer types named by a kernel macro or a type alias (`RAW* x;` in nonzero.slang, `STATE_T*`; #2141) → `SlPtr<SL_PTR_ELEM(RAW)>`:
  the prelude's `SL_PE_<type>` macros name the element after the preprocessor expanded the macro (`RAW=uint8_t` → `SlU8`), and
  `typealias X = T;` of an element type gets a `typealias SL_PE_X = E;` beside it. Only the library's declaration spelling is matched
  (upper-case name of 2+ characters, star attached, a declared name after it, at the start of a member / parameter / statement), so
  `T*` template parameters and `A * b` stay. Macro values are not type-rewritten, so a 64-bit macro type may only name a pointer
  element (`RAW=uint64_t` → `SlU64`), never a value: nonzero.slang tests an 8-byte element (NonZero over int64 / f64) as its two words
  on WGSL, `any((v & uint2(MASK_LO, MASK_HI)) != 0)`, with the mask words the lowering passes beside `MASK` (#2184).
- Integer addresses (`uint64_t(p)`, `(T*)addr`) are `slot << SL_WG_OFFSET_BITS | offset` in 32 bits (29 offset bits, 28 above 8 slots).
  #2482: `uint64_t(x)` is rewritten to the prelude's `sl_u64(x)`, which returns an `SlAddr {slot, offset}` for a pointer (or an
  `SlAddr`) and a `uint` for a number; `SlAddr ± integer` moves the offset only and `(T*)` of an `SlAddr` keeps the slot, so
  `(T*)(uint64_t(p) + n)` keeps the constant slot of the specialization. Anything else (masks, compares, `%`, a `uint64_t` variable or
  parameter) sees the one-word form through implicit conversions both ways (`SlAddr` → `uint` encodes, `uint` → `SlAddr` decodes). An
  address held in a variable, parameter, array, struct field or return value must be typed `addr_t` (common.slang: `uint64_t`, on WGSL
  `SlAddr`) to keep its slot; numbers stay `uint64_t`. Align with `a - (uint(a) & 3)`, not `a & ~3` (an `&` gives the one-word form).
- `*x` → `(x)[0]` (also `*(ptr)` opening a `#define` body), casts, `nullptr` → `SlNull()` (implicit to every `SlPtr`),
  `Interlocked*` on groupshared → `Atomic<uint>`, on pointers → `sl_atomic_*`, 64-bit / 8-bit / 16-bit ints → 32-bit or marker
  element types (`SlU8`, `SlF16`, ...; `int64_t*` → `SlI64`: 8-byte elements read as their low word, stored with the sign-extended
  high word; `uint64_t*` → `SlU64`: both words as a `uint2`, for the lowering's bit-exact 8-byte copies, #2179), `144ull` → `144u` (also in macro values), `WaveIsFirstLane` → lane == first lane
  (naga has no `subgroupElect`).
- `uniform Params p` → a read-only `ByteAddressBuffer` at binding 0, `p = buf.Load<Params>(0)` (naga's SPIR-V backend panics on
  pointers to std430 struct members, which Slang's uniform-pointer form produces).
- Lowering: `CrossWorkgroupFences = false`, code target `wgsl_sg<subgroup size>[v]_s<slots>`.
- A dereference right after `)` is read as a multiplication: `if (c) *(T*)p = v;` fails to compile ("no overload for '*'"); write the
  braces (mmvq.slang's `quantize_q8_1`, #2462).

## Subgroups (#2131)

The kernels are compiled for a constant subgroup width `SG`. WebGPU can't ask for a subgroup size: webgpu.h has no
`subgroup_size_control`, and Chrome's subgroup size control is an experimental Dawn feature. `WebGpuAdapterSummary` picks one of three
modes. The `wgsl_ptr.slang` prelude implements the `Wave*` intrinsics as macros for each mode:

| Mode | When | Code target | Kernels see |
| --- | --- | --- | --- |
| native | the probe (`WebGpuContext.ProbeSubgroupSize`) measured one size and the adapter reports no range | `wgsl_sg32_s15` | WGSL's subgroup builtins |
| logical | sizes vary (measured, or `subgroupMinSize < subgroupMaxSize` reported, as browsers do) | `wgsl_sg8v_s15` (`SL_WAVE_LOGICAL=1`) | subgroups of SG = the smallest size, several per hardware subgroup |
| none | no subgroup feature | `wgsl_sg1_s15` | one-lane subgroups, no subgroup builtin is called; `subgroup_ops` is not reported |

Logical subgroups rely on hardware sizes being powers of two ≥ SG. Lane index and count are logical (`& (SG-1)`, `SG`), and
`WaveReadLaneAt` adds the group's base lane. Reductions, prefix sums and votes run the hardware operation once per logical group, with the
other groups' lanes contributing the identity (max / min: the value of that group's first active lane, from `WaveActiveBallot`). So they stay right
in divergent control flow: inactive lanes are never read. Barrier-based emulation over workgroup memory was ruled out because WGSL's uniformity
analysis rejects barriers in the divergent branches where some kernels call wave operations. When a shader does get SG-lane subgroups, the
hardware operation runs alone (one uniform branch on `subgroup_size`).

`WebGpuProviderOptions.SubgroupSize` (toggle `SHARPLIGHT_WEBGPU_SUBGROUP_SIZE`) forces a width: a power of two up to the smallest hardware
size gives logical subgroups, and 1 gives none. Use it to test the logical and none modes on a fixed-size GPU. Kernel macros name short
identifiers (`N`, `K`, `T`, ...), so everything in the prelude is `sl_` / `Sl`-prefixed.

RTX 4090, wgpu-native v29, driver 610.57 (#2131): the device has subgroups (wgpu's native feature) of 32 lanes, so it runs natively.
Only the adapter info's `subgroupMinSize` / `MaxSize` are 0. #2093 noted "no subgroups" on NVIDIA, which would now give the none mode.
Kernel suite results and decode speed per mode: [benchmarks/2131.md](../benchmarks/2131.md). One-lane subgroups decode about 2.2x slower.

`WebGpuKernelSource` post-processes the WGSL per device: drops `enable subgroups;` when subgroups come from wgpu-native's native
feature (naga rejects the directive) and wraps `subgroupShuffle*` lanes in `u32(...)` (naga rejects Slang's `i32`).

## Host side

`WebGpuSegment` allocates one buffer per `BufferDecl`, except memory shared with the graph's other segments on the device (#2291, as on
Vulkan / CUDA; `WebGpuDevice.SharedArenas` by `StateScope`): activation buffers by name (the lowering's liveness-packed `activations`
arena, its scratch buffers and the sibling cells of #2460: a later segment that needs more allocates a larger one, which the segments after it share), and the
inputs / outputs that cross segments, which are `WebGpuBuffer.View`s (an offset) into the memory of `CompileOptions.SegmentIo`
(`SharedSegmentIoCopies` = 1). A sparse segment keeps its own activations (it runs on a worker thread). Per launch the distinct buffers
become slots, each bound as a window from its lowest used offset (the view's offset included; aligned down to
`minStorageBufferOffsetAlignment`, at most `maxStorageBufferBindingSize` and 2^offset bits). Where these limits cut a window short of its
buffer's end, a launch whose `Reads` / `Writes` range reaches past the window fails at compile time (`NotSupportedException` naming the
launch) instead of wrapping its offsets. Split-K: WebGPU orders every dispatch (`LoweringOptions.OrdersEveryDispatch`), so the lowering needs no three split-K scratch
buffers in rotation: #2291 used one, and since #2453 the partials are a scratch allocation of the activation arena, held for the
unit whose launches use them (`GraphLowerer.SplitScratch` / `FreeSplitScratch`; a launch that names released partials throws at
lowering). `DeviceMemoryBytes` at 2,048 context / 512 rows (#2291, [benchmarks/2291.md](../benchmarks/2291.md)): SmolLM2-135M
269.0 → 221.0 MiB, Qwen3-0.6B 947.8 → 887.8 MiB. The arena placement saves little on top (#2453,
[benchmarks/2453.md](../benchmarks/2453.md), Apple M6: SmolLM2-135M 215.0 → 209.0 MiB, Qwen3-0.6B unchanged): the largest partials
(the MLP's gate / up) are needed where the arena has its peak anyway. Since #2470 ([benchmarks/2470.md](../benchmarks/2470.md)) the SIMT
GEMM's K split of a batch below the largest is capped at the partial bytes the largest batch's split needs (`ChooseSimtSplit`,
`SHARPLIGHT_SIMT_SPLIT_CAP=0` off): the peak came from intermediate batches (Qwen3-0.6B: 30 MiB at 320 rows against 24 MiB at 512),
arena 56.6 → 50.6 MiB at 512 rows. What is left is the largest batch's own split, which aims at 1,024 workgroups
(`SimtTargetWorkgroups`) on discrete GPUs: halving it costs the RTX 4090 4-10 % prefill. WebGPU has no compute-unit count, so
`WebGpuAdapterSummary.ConcurrentWorkgroups` estimates the hint from the adapter's type and vendor (#2699, [benchmarks/2699.md](../benchmarks/2699.md)):
64 for integrated GPUs, CPU adapters, Apple GPUs and typeless (browser) adapters whose vendor is not NVIDIA / AMD, 0 (= 1,024) otherwise.
Apple M6: prefill +9..27 % at 128-512 tokens, arena at 512 rows SmolLM2-135M 25.5 → 15.0 MiB, Qwen3-0.6B 48 → 24 MiB; only the M6 is measured.
`SHARPLIGHT_CONCURRENT_WORKGROUPS=0` restores 1,024 for an A/B (`bench/s2699/sweep.sh`).
Since #2700 ([benchmarks/2700.md](../benchmarks/2700.md)) the split SIMT GEMM stores K slice 0's raw sums into the output itself (`SPLITK_Y0` in
matmul.slang, `GraphLowerer.SimtSliceZeroInOutput`, `SHARPLIGHT_SPLITK_Y0=0` off) and `splitk_reduce` adds the other slices to it in
place, so the partials hold split - 1 slices (the cap counts those): on the RTX 4090 Qwen3-0.6B 50.6 → 44.6 MiB at 512 rows, SmolLM2-135M
37.5 → 34.5 (512 rows) and 78.0 → 66.0 MiB (2,048 rows). Only the plain SIMT store (no epilogue / block-split / f16 copy / multi-output form);
other providers keep slice 0 in their rotating scratch buffers. With `SHARPLIGHT_LOAD_TIMING=1`
(`TaskLoadOptions.LoadTiming`) each segment logs its allocated bytes and buffers by kind (`[load] webgpu segment N: ...`).
Params are 256-byte blocks (the last 20 bytes are reserved for a folded grid, so arguments may take 236). On wgpu-native they are
immediate data (#2292, below): no binding 0, `wgpuComputePassEncoderSetImmediates` before every dispatch. Elsewhere (Dawn, the browser) they
are blocks in one storage buffer at binding 0. A pipeline's layout has only the launch's slots (#2188, below; a kernel whose unused slots could not be removed binds dummy buffers to them); bind groups are
cached per (launch, pipeline layout, block); with immediates, one per (launch, layout). The parameter buffer keeps its blocks between
executions: only blocks whose bytes changed (symbols) are written, and none while every pipeline of the segment takes immediates. Launches of a run share one compute pass, submitted in pieces
so the GPU starts while the rest is recorded: 32 launches first (`SHARPLIGHT_WEBGPU_SUBMIT_DISPATCHES`, 0 = once per run), then each piece
1.5x the one before (`SHARPLIGHT_WEBGPU_SUBMIT_GROWTH`, 1 = even pieces; #2461), a tail under half a piece joins the last one. Each
submission costs the GPU ~19 µs on an RTX 4090 (wgpu-core adds a "Transit" command buffer per submitted buffer and a pre-pass one per
compute pass, and the driver idles between submissions), while the host records a launch in ~1.4 µs against ~2 µs of GPU time, so
growing pieces keep the GPU fed with fewer submissions; growth 2 lets the GPU wait for the host ([benchmarks/2461.md](../benchmarks/2461.md)). WebGPU has no compute bundles,
so the recording itself is not reused. Read-back (#2475): the ranges a caller read after the last execution (outputs, produced symbols)
are copied into the segment's own `MapRead` buffer in the execution's last piece, so `GetOutput` maps it without a submission of its own;
the copy is used only while the context's `WorkEpoch` (bumped by every dispatch, copy, clear and queue write) is unchanged since, and a
range not read after an execution is no longer copied (first reads and reads after other work fall back to `ReadBuffer`;
`SHARPLIGHT_WEBGPU_READBACK_IN_RUN=0` always does). Matmul input statistics (imatrix collection) work as on Vulkan.
Not supported yet: grids of more than 2^32 - 1 workgroups, shared weights between models, forwarding segment values on the device
(`IDeviceForwardingSegment`: the host still reads a value back and writes it into the same place).

Weight streaming and sparse experts (#2186; design in memory.md): WebGPU has no host-mapped device memory, so every copy is a
`wgpuQueueWriteBuffer` (8 MiB chunks, each under `WebGpuDevice.Gate`, an empty submit every 64 MiB so wgpu frees its staging). A queue
write copies the bytes before it returns and takes effect after the submissions before it, so a segment writing a memory an earlier
segment still reads on the GPU needs no wait (Vulkan's `WaitForStreamedMemory` has no counterpart). Streamed weights share one buffer per
weight rank and `StreamBuffer` (`WebGpuDevice.SharedArenas`, as Vulkan's arenas); `BeginStreaming` writes on a worker thread; selected
experts of banks with a host address per expert (`WeightSourceMemory.PartPointer`) are written apart. All copies go through
`WebGpuDevice.QueueCopy`, one chain per device, so they run in the order they were started: a model's load-time copy of its last streamed
segment and the first pass's copy of its first one target the same memory, and their chunks interleaved before the chain (a
`DiskExpertStreamingTests` mismatch on the first pass). Copies on the calling thread (`StreamWeights` without a started copy, experts on
disk, `FillDiskExperts`) call `WaitForCopies` first. Sparse segments (`SparseExpertSlots`) write the selected experts and then run on that
chain (`ExecutesAsynchronously`; the next call waits), so `CopiesAsynchronously` holds and `CompiledModel` splits small passes with the
CPU. Experts on disk (`StreamsFromExpertCache`) are written from the cache's slots, never pinned (`ExpertStore.IsPinnedFor` stays
false); the decode tier's bank ranges are `WebGpuDevice.AddressOf` (2^40 bytes per buffer, WebGPU buffers have no addresses).
`DeviceMemoryLimits.MaxAllocation` lowers `LargestWeightBuffer` (row-split banks). Tests: `SHARPLIGHT_TEST_PROVIDER=webgpu` on
`StreamedExpertsTests`, `DiskExpertStreamingTests`, `DiskExpertDecodeTierTests` (20 cases, lavapipe, ~30 s).

## Speed: specializing the WGSL per launch (#2132)

The pointer emulation made every load a relaxed atomic word load inside a `switch` over the slots. On NVIDIA (wgpu-native → Vulkan)
relaxed atomics bypass L1, so a matvec re-read its activation vector from L2 once per output row: SmolLM2-135M's logits matvec
(576 → 49,152) took 1.46 ms, ~50x its weight-read time. `WebGpuDevice.Pipeline(kernel, readOnlySlots, pointerSlots, foldedGrid)` now
compiles one pipeline per launch shape from text passes over Slang's WGSL (`WgslSlotSpecialization`, `WgslGridFold`; the passes share `WgslBrackets` for matching `)` / `}`, #2372):

- **Plain access** (`SHARPLIGHT_WEBGPU_PLAIN_ACCESS`, default on): a kernel whose only accesses through pointers are whole-word loads and
  stores (no narrow stores, which `atomicAnd` / `atomicOr` their word, and no `Interlocked*`) gets `array<u32>` slots with plain `s[i]`
  loads and stores. This is the 3.4x. Kernels storing f16 / u8 / u16 through a pointer keep atomic access (a non-atomic read-modify-write
  of a shared word would race with the lane writing its other half). So shared kernels write f16 caches as whole words where a lane
  can own the word (#2290): `cache_write` takes two values per thread when its row is even (the lowering halves the grid),
  `rope_row` two pairs per lane when D and ROT are multiples of 4 (`RR_WORDS`; f16 cache rows and the Q16 rows). New kernels with
  f16 stores should do the same (`WebGpuCodeTests.F16CacheWritesGetPlainAccess` checks the two).
- **Read-only weights** (`SHARPLIGHT_WEBGPU_READONLY_WEIGHTS`): slots holding `BufferKind.Weight` buffers are `var<storage, read>` with
  their (dead) stores removed; the bind group layout marks them read-only. No measurable gain on the RTX 4090.
- **Constant slots** (`SHARPLIGHT_WEBGPU_CONSTANT_SLOTS`): the parameter words holding each pointer argument's slot (word 2j of pointer
  j) become literals, so the compiler can fold the slot switches: 25-30 % on top of plain access (nothing while loads were atomic).
- **Folded grids**: a grid with more than `maxComputeWorkgroupsPerDimension` (65,535) workgroups along any dimension is numbered linearly
  (`l = x + X * (y + Y * z)`) and dispatched as width x height x depth within the limit (`WgslGridFold.Split`); the entry point rebuilds
  `workgroup_id` / `global_invocation_id` from `l` and returns at once past the grid (Qwen3's 151,936-token logits; Y and Z since #2188).
  The fold words (X, Y, Z, width, height) are the last 20 bytes of the launch's parameter block.
- **Only the launch's slots** (`SHARPLIGHT_WEBGPU_DROP_UNUSED_SLOTS`, #2188): a launch's pointers only address the slots the host assigned,
  so the `case u32(K)` blocks and declarations of slots K >= its buffer count are removed (`WgslSlotSpecialization.DropUnusedSlots`)
  and the pipeline layout / bind group have 1 + buffer count bindings instead of 1 + 16 (unused ones were bound to dummy buffers, and
  wgpu validates and tracks every binding per dispatch). Host recording of a SmolLM2 step 0.90 → 0.73 ms; wall time unchanged, because
  the GPU, not the host, is the limit at 64-launch submissions.

- **Parameters as immediates** (`SHARPLIGHT_WEBGPU_IMMEDIATES`, default on; #2292, `WgslImmediates`): on wgpu-native (native feature
  `Immediates` = push constants on Vulkan, up to 256 bytes) the constant-word reads `sl_params_X[(u32(K))/4]` (and the folded grid's
  `sl_params_X[Nu]`) become `sl_imm.w[K/4]` of a `var<immediate>` block sized to the last word read, and the layout drops binding 0. wgpu-native v29
  takes the sizes from its native structs only: `WGPUNativeLimits.maxImmediateSize` (the standard limit stays undefined) and
  `WGPUPipelineLayoutExtras.immediateDataSize` (it ignores the standard `immediateSize`). A kernel's first loads no longer wait for the
  parameter buffer's descriptor and a load from it: SmolLM2 decode GPU span -8-12 %. The browser build links a no-op
  `wgpuComputePassEncoderSetImmediates` (Dawn has no such feature). wgpu zeroes the push constants at every `SetPipeline`, so per-launch
  profiles (one pass per launch) read ~20 % higher with immediates: compare profiles only at the same setting.

A pass that meets WGSL of another shape leaves the kernel as it was (only the folded grid throws). The toggles are A/B switches.
**Barriers between independent launches** (#2460, [benchmarks/2460.md](../benchmarks/2460.md), probe `bench/s2460`): wgpu tracks each
buffer's state per compute pass, per whole buffer. It skips the barrier before a dispatch only when every buffer the dispatch binds is
new to the pass or read-only both before and now. Read-write → read-write always gets one, and so does any change of state. Passes cost
~3 µs each (a command buffer of their own), so they are no way out. So the segment records the launches in `HazardTracker`'s barrier
batches (`SHARPLIGHT_WEBGPU_REORDER`). It binds every buffer a launch reads and does not write read-only (`SHARPLIGHT_WEBGPU_READONLY_VALUES`;
the runtime scalars too; a launch never binds one WebGPU buffer both ways). The lowering puts the outputs of the units of a dependency
level that holds several into "sibling cells", activation buffers of their own named `cell:<n>` (`LoweringOptions.SiblingCellBytes`,
`GraphLowerer.SiblingCells`, `SHARPLIGHT_WEBGPU_SIBLING_CELLS_MIB`, default 64 per segment). Values placed after their level emitted a
launch take a cell whose last value died 64 levels back (new to the 64-dispatch pass); the level's first launch and multi-output matvec
members take any free one. Before a batch whose later launches read buffers the pass holds read-write, an empty transition dispatch
(`WebGpuDevice.TransitionPipeline`, no workgroups) binds them read-only (`SHARPLIGHT_WEBGPU_TRANSITIONS`). Since #2641 the batch's first
launch binds them instead, in read-only bindings after its own slots that its kernel never reads (`WebGpuPipeline.TransitionBindings`; wgpu
tracks every buffer of a bind group, used or not), so one barrier covers both and no empty dispatch is recorded; the dispatch stays the
fallback where the kernel keeps every slot or the slots would exceed the device's storage buffers (`SHARPLIGHT_WEBGPU_FOLD_TRANSITIONS=0`:
always the dispatch). `Stats` simulates wgpu's
states, and `SHARPLIGHT_WEBGPU_LIST_LAUNCHES=1` prints each launch with its batch, barrier and bindings. SmolLM2-135M decode on an RTX
4090: 395 → 306 barriers, GPU span 1.16-1.20 → 0.97-1.01 ms, +9 MiB at 512 rows. A new launch pattern that keeps its barriers usually
writes the arena from a non-first launch of a batch, or reads a buffer the batch writes (`SHARPLIGHT_WEBGPU_LIST_LAUNCHES` shows which).

Where the per-dispatch time goes (#2292, [benchmarks/2292.md](../benchmarks/2292.md); tools in `bench/s2292`: a Vulkan layer that rewrites
wgpu's barriers and timestamps every command buffer, and a wgpu-native microbenchmark). wgpu records a pipeline barrier (1-2 buffer
barriers, graphics stages included) and a descriptor set bind before every dispatch. The barrier makes each kernel's latency count, not its
throughput: without barriers a SmolLM2 step is 0.26 ms of GPU work (Vulkan 0.18 ms), with them ~1.0-1.1 ms (Vulkan 0.85 ms with a barrier
before each of its dispatches, 0.70 ms with its 274). The parts of the ~0.7 ms gap: 121 more barriers (~0.19 ms; wgpu tracks whole
buffers and every launch touches the shared activation arena; down to 306 since #2460, above), latency per barrier-separated dispatch (~0.16 ms, of which the
immediates took ~0.1), gaps at the 64-launch submissions (~0.13 ms, #2461), host time before and after the GPU (~0.15-0.2 ms) and kernel
throughput (~0.08 ms, #2462). Not the cause: naga's bounds checks (it emits none: wgpu turns on robustBufferAccess2, and turning that
off is level), the barriers' stage masks / buffer barriers (0-5 %, not reproducible), bind group changes (free).

**Kernel throughput** (#2462, [benchmarks/2462.md](../benchmarks/2462.md); per-kernel tools in `bench/s2292`: `BL_MODULES`, `BL_SKIP`,
`BL_STATS`). Two causes found:

- **Integer addresses hide the slot.** An integer address is `slot << SL_WG_OFFSET_BITS | offset`; `(T*)(uint64_t(p) + n)` turns the slot
  into `address >> 28`, which no compiler folds (the add might carry into it), so the constant-slot specialization is lost and every load
  through the result branches over the slots. common.slang's `rowStart` (every `load8` decoder) and `byteAt` use pointer arithmetic on
  WGSL (offsets are 32 bits there anyway; the integer form stays on the other targets for >4 GiB tensors). SmolLM2-135M Q8_0 decode GPU busy
  821 → 755 µs per step. #2482 made the integer form keep the slot too (`SlAddr`, above): new kernel code that computes addresses on
  integers holds them in `addr_t`. Count slot decodes in a run's final WGSL (calls of the `SlPtr` / `SlAddr` constructors from a `u32`
  address; [benchmarks/2482.md](../benchmarks/2482.md)): none left in the decode / prompt kernels of SmolLM2, Qwen3 (Q8_0, Q4_K_M), Qwen2.5
  (Q4_K_M, f16), Qwen3.5 and Gemma-3 (Q4_K_M) on WebGPU. Still one-word: gemm_kq's row addresses (`kq_row`, `xRow` / `wRow`, where 0
  marks "no chunk" and `& ~15` aligns), which none of those models runs on WebGPU.
- **No int-dot matvec**: the f32 split-K matvec of a 1536 → 576 Q8_0 projection costs WebGPU ~65 µs of a barrier-free SmolLM2 step against
  ~29 µs for the Vulkan provider's int-dot matvec. WebGPU now reports `int_dot` (`WebGpuAdapterSummary.IntDot`) for GPUs behind Vulkan /
  D3D12: naga compiles WGSL's `dot4I8Packed` to `OpSDot`. Not behind Metal (no packed int8 dot on Apple GPUs), not on CPU adapters
  (lavapipe, so the tests' path is unchanged), not in the browser build yet (the page's `wgslLanguageFeatures` would have to be asked;
  wgpu-native v29's `wgpuInstanceHasWGSLLanguageFeature` aborts the process, "not implemented"). K-quants gain (Qwen3-0.6B Q4_K_M decode
  ~435 → ~610 tok/s with the slot fix). Single rows of Q8_0 stay on the f32 matvec (`ExactSingleRowActivations`, as on every non-SPIR-V target): the
  int-dot path's separate `quantize_q8_1` launch adds a barrier-separated dispatch per input, which costs more than the matvec saves
  (`--exact-q8 false`: SmolLM2 / Qwen3-0.6B Q8_0 decode 4-9 % slower, though 251 → 217 µs barrier-free). Norms write the
  q8_1 rows of their int-dot readers only from the readers' first int-dot row count on (`Q8ReaderRow`). The 2-8-row int-dot launches
  still cost Q8_0-only models 3-5 % of decode in per-step variant selection on the host (#2484).
- **Self-quantizing single-row int-dot matvec** (#2481, [benchmarks/2481.md](../benchmarks/2481.md)): on WGSL the single-row mmvq quantizes
  x into workgroup memory itself (`MQ_XS`; `SHARPLIGHT_MMVQ_SHARED_X=0` off, `SHARPLIGHT_MMVQ_SHARED_X_LAYOUT` forces its layout) where no norm
  wrote the q8_1 row, up to 16,384 outputs, without row-invariant rows. It needs several output rows per workgroup (8: 4 subgroups, 16
  lanes per row; one row per workgroup re-reads x N times) and its first weight loads issued before the quantization's barrier; then it
  costs about what the separate launch did, with one dispatch less. q / k / v run as one `mmvq_multi` launch on WGSL compiles without
  row-invariant rows or batch invariance. Q8_0 single rows still stay on the f32 matvec: on int-dot they cost 2-4 % more GPU time per
  step with wgpu's barriers (SmolLM2 772 vs 756 µs), the rest being the norms' q8_1 copies and the down projection.
- **Dual gate / up writing the down projection's q8_1 row** (#2538, [benchmarks/2538.md](../benchmarks/2538.md)): without cross-workgroup
  fences (`MQ_Y8` off), the single-row int-dot dual matvec takes a layout whose workgroups own 32 output rows (8 subgroups, 4 rows per
  subgroup, 8 lanes per row) and quantizes them in shared memory (`MQ_Y8L`; `SHARPLIGHT_MMVQ_Y8_LOCAL=0` off,
  `SHARPLIGHT_MMVQ_Y8_LOCAL_LAYOUT` forces its layout; not in verification steps of row-invariant compiles). Qwen3-0.6B Q8_0 single rows on
  int-dot are now level with the f32 path with barriers (~1,290 vs ~1,285 µs; down projection 173 → 142 µs per 28 launches), Q4_K_M
  1,133 → 1,127 µs. Q8_0 single rows still stay exact: SmolLM2's gate / up (Q8_0R, K = 576) run the f32 dual matvec, so its down projection
  still quantizes x itself (772 vs 756 µs; #2631).

**Not codegen** (#2483, [benchmarks/2483.md](../benchmarks/2483.md)): timed alone (`bench/s2292/kbench`, one SPIR-V module over fresh
weight copies), naga's SPIR-V of the dual gate / up matvec streams at the same DRAM bandwidth as Slang's (1.936 vs 1.933 µs per launch,
~970 GB/s) and the int-dot mmvq is within 3 %, despite 1.25-1.3x larger binaries. 16-byte loads, naga's loop bounding, `Unroll`,
`spirv-opt`, robustness, read-only bindings and buffer placement move the barrier-free step by nothing. Per-kernel knockouts (`BL_SKIP`)
inside a barrier-free step measure what the step loses without the launch, not the launch's own time, so they overstate bandwidth-bound
kernels differently per provider. The rest of SmolLM2's barrier-free difference: Q8_0 single rows on the f32 matvec (248 µs; 200 µs
with `--exact-q8 false`, the Vulkan provider's int-dot choice) and the comparison itself — the layer's timeline cannot measure the
Vulkan provider (replayed command buffers overwrite its queries), whose 178 µs is its own `GPU ms/step`. Decode attention stays two
launches on WGSL: the merged combine needs cross-workgroup fences. To look at a kernel's final WGSL, `SHARPLIGHT_WEBGPU_DUMP_PIPELINES=<dir>`
writes every pipeline's WGSL after the per-launch passes (`<kernel>-<entry>-<shape hash>.wgsl`, the same name in every process) and
compiles `<name>.subst` instead where one exists.

The #2188 view of the same gap (#2188, [benchmarks/2188.md](../benchmarks/2188.md)), SmolLM2-135M on an RTX 4090:

- **A barrier per dispatch**: WebGPU orders every dispatch of a pass. Forcing a barrier before each of the Vulkan provider's 395
  dispatches (274 normally) costs it 0.70 → 0.85 ms per step, so ordering explains about 0.15 ms of the ~0.75 ms gap.
- **GPU time per step** is ~1.1 ms (one submission per run: 0.59 ms recording, 1.71 ms wall) against 0.85 ms for Vulkan with all
  barriers; every kernel is ~1-1.5 us slower per dispatch in the per-launch profile, small ones included.
- **Not the parameters**: reading the parameter block as a uniform buffer (constant cache, as push constants on Vulkan) instead of
  read-only storage measured level (tried in #2188 and dropped).
- **Host recording** (~0.6-0.7 ms per step, WebGPU has no reusable command buffers) overlaps the GPU; one submission per run instead of
  64-launch pieces costs 1.36 → 1.71 ms.
- **Narrow stores keep atomic access**: of SmolLM2's kernels only `cache_write` (f16 V cache) and `rope_row` (rope + f16 K cache) do;
  they take ~95 / ~100 us per step in the profile against ~51 / ~52 us on Vulkan.

`SHARPLIGHT_WEBGPU_PROFILE=1` (or `IProfiledSegment.Profile`) times every launch with timestamp queries, one compute pass per launch;
the CLI's `--bench` prints the per-launch table, and `SHARPLIGHT_SEGMENT_TIMING=1` the host time per run. Numbers:
[benchmarks/2132.md](../benchmarks/2132.md).

**Variant selection per run** (#2484, [benchmarks/2484.md](../benchmarks/2484.md)): `WebGpuSegment.Order` memoizes the selected variants
and barrier order per launch list, reorder flag and bound symbol values (variant conditions read only `Bindings`; the Vulkan / CUDA /
Metal providers reuse whole recordings on the same grounds). Without it every step scanned every launch's conditions (1,237 launches
for Qwen3-0.6B Q8_0 with `int_dot`) and hashed a launch-set key: ~0.2 ms of host time per decode step. The host time of
`SHARPLIGHT_SEGMENT_TIMING` includes the selection.

## Browser (#2130)

A Mono `browser-wasm` app (`Microsoft.NET.Sdk.WebAssembly`, `wasm-tools` workload, as in #2092) imports
`src/Sharplight.WebGpu/browser/Sharplight.WebGpu.Browser.targets` (NuGet consumers get it through `buildTransitive` once the package ships):

- **Linking**: `--use-port=emdawnwebgpu` (Dawn's `webgpu.h` over the browser's WebGPU, pinned by Emscripten 6.0.3; downloaded from Dawn's
  GitHub releases on the first build). `browser/sharplight-webgpu.c` is a `NativeFileReference`: its file name makes `sharplight-webgpu`
  a native module of the build, so `WgpuApi`'s `[LibraryImport("sharplight-webgpu")]` resolve statically (the generated pinvoke table);
  `WebGpuLibrary` registers no resolver and probes no export in the browser. The C file stubs `wgpuDevicePoll` (wgpu-native only).
- **Emscripten cache**: the workload's cache is frozen (`FROZEN_CACHE`), and a port needs a writable one. The targets copy it once to
  `<LocalApplicationData>/sharplight/emscripten-cache-<version>/` (`SharplightWebGpuEmscriptenCache`; on macOS `~/Library/Application Support`)
  without its `sanity.txt` (that names the toolchain's CI build path, and a mismatch makes Emscripten clear the whole cache).
- **Waiting = JSPI** (decision): Core's compute path is synchronous (`ICompiledSegment.Execute` / `GetOutput`) and the main thread
  cannot block, so instead of a Task-returning device API the build links with `-sJSPI` and lists Mono's thread-pool pump and timer tick
  (`mono_background_exec`, `mono_wasm_execute_timer`) in `JSPI_EXPORTS`. Managed code running in a thread-pool work item or timer may
  suspend in emdawnwebgpu's `wgpuInstanceWaitAny` (an async import; `WebGpuContext` uses the timed-wait path because the library has no
  `wgpuDevicePoll`) while the page keeps running. `browser/sharplight-webgpu-jspi.js` (`--pre-js`) serializes the two exports: only one
  stack may be suspended at a time (Mono's interpreter stack and the C shadow stack are LIFO). Rules for apps: **run WebGPU work on the
  thread pool** — `await Task.Run(...)` around model loads (pipeline creation pops error scopes) and device opening; Sharplight's async
  task APIs (`ITextGenerator.GenerateAsync`, `BackgroundCompute`) already run their compute there. Code entered from JavaScript directly
  (a `[JSExport]` method's synchronous part, a JS promise continuation) runs nested and must not wait for WebGPU. Needs Chrome / Edge 137+
  (JSPI shipped there); Firefox / Safari lack JSPI. Asyncify was rejected: it would instrument the whole Mono runtime.
- **Callbacks**: Mono's generated native-to-managed thunks pass a by-value struct argument (`WGPUStringView` in every request callback)
  as the address of the pointer the wasm32 C ABI passes; `WgpuCallbacks` registers variants taking `WgpuStringView*` in the browser.
- **Kernels**: Slang does not run in WebAssembly. The host precompiles the package for the browser's device profile
  (`IComputeDevice.CreateProfile()` → `DeviceProfile.ToJson()` in the browser, `PackageTools.PrecompileAsync(..., PrecompileTarget.Profile(webGpuProvider, profile))`
  on the host, code target `wgsl_sg<N>_s<slots>`); the load then finds every kernel in the package. The subgroup size and slot count must
  match the browser's adapter, so a package carries one set per target it should run on. Tint (Dawn) needs two things naga does not:
  `diagnostic(off, subgroup_uniformity);` (added by `WebGpuKernelSource` with the standard `subgroups` feature) and barriers in provably
  uniform control flow (#2146). Every value loaded through an emulated pointer is non-uniform to Tint (read-write storage, atomic loads), so
  a kernel that returns or bounds a loop on one before a barrier (the attention's key range from the row table, the grouped GEMM's routed
  tile count, the sampler's parameter row) passes it through `SL_UNIFORM(x)` (common.slang: the identity; wgsl_ptr.slang: a workgroup atomic word read back with
  `workgroupUniformLoad`, two barriers, so only in uniform control flow and for values the whole workgroup shares). Workgroup memory
  read back after a barrier is non-uniform to Tint too (plain loads as well as atomics): reductions whose result guards a branch or a
  `break` before a barrier (sample.slang's arg-max / sum / min / scan totals, the radix select's digit) return `SL_UNIFORM(r)`. Check WGSL with
  `tools/webgpu-browser/check-wgsl.sh DIR` (Tint in headless Chrome, shader modules only; dump a model's kernels with
  `SHARPLIGHT_DUMP_KERNELS=DIR` while precompiling, e.g. the browser host's `prepare`). The kernel suite compiles for a profile without
  a device: `SHARPLIGHT_TEST_PROVIDER=webgpu-profile SHARPLIGHT_TEST_WEBGPU_PROFILE=<profile.json> SHARPLIGHT_DUMP_KERNELS=DIR dotnet run
  --project tests/Sharplight.Vulkan.Tests -c Release` dumps the WGSL of every kernel the suite compiles (its tests then fail where they
  run the graphs; only the dump matters), the widest corpus for check-wgsl.sh. 2026-12-07: SmolLM2-135M, Qwen3-0.6B and Gemma 4
  E4B at `wgsl_sg4_s9`, `sg8v`, `sg32`, and the WebGpuCodeTests graphs pass (at `sg1` too since #2166: Tint's parser stops at a nesting
  depth of ~128, and Slang folds an unrolled `r = max(r, a[i])` / `s = fma(w[i], x[i], s)` loop into one nested expression, so such loops
  over more than 32 steps stay rolled on WGSL, `SL_WGSL_LONG_CHAIN(n)` in common.slang: attention's `WG / SG` partials at `sg1`,
  `recurrent_conv1d`'s taps). The whole kernel suite (~12,350 kernels per profile at `wgsl_sg4_s9`,
  `sg8v_s9`, `sg32_s9`, checked with `GPU=1` so f16 kernels are covered) has no uniformity error left; 12 per profile fail otherwise:
  `int64_t*` parameters (#2179, fixed: `SlI64` / `SlU64`), NaN constants (fixed by #2176: Tint folds `asfloat(0x7FC00000u)` /
  `asfloat(0x7F800000u)` and rejects the constant, so kernels write `SL_NAN` / `SL_INF` (common.slang; on WGSL the bitcast of a function
  parameter, which is no constant expression, and `1.0 / 0.0`, Slang's `_slang_getInfinity` helper) or `1.0 / 0.0` / `-1.0 / 0.0`) and
  128-tap `fma` chains in `recurrent_conv1d` (fixed by #2166). `WebGpuProviderOptions.DisableUniformityAnalysis`
  (`enable chromium_disable_uniformity_analysis;`, Chrome accepts it only with `--enable-unsafe-webgpu`) is left as a diagnostic; run.sh
  keeps the analysis on unless `UNIFORMITY=off`.
- **SwiftShader** (Chrome's CPU adapter, `--use-webgpu-adapter=swiftshader --enable-unsafe-swiftshader`: subgroups, size 4, profile
  `wgsl_sg4_s9`) is the test adapter (no GPU touched), but its shader compiler is slow on the emulated-pointer kernels: every pointer
  access is a switch over the slots. With two switches per narrow store (`sl_wg_store_narrow`), `rope_row` compiled for ~45 s and the
  GPU process died (`exit_code=5`; the request fails with "Instance dropped"). One switch per store fixes that. #2147: the GPU
  process dies of memory, not time (RSS grows to ~13.5 GB, then `exit_code=133`, a trap; `--disable-gpu-watchdog` changes nothing).
  SwiftShader's compile memory grows **exponentially with the number of conditional loads in one loop body**: decode_combine's wide-row
  loop with 4 / 8 / 12 / 16 unrolled `if (active && s < ns) num += ... load4(...)` compiles in 1.4 / 2.2 / 12 s / dies, with or without a
  slot dispatch (plain loads from one slot die too); the same 16 loads outside a loop take 1 s. Kernels mark such a nested constant
  loop `SL_UNROLL_IN_LOOP` (common.slang: `[ForceUnroll]`; wgsl_ptr.slang: `[loop]`), which compiles in 0.3 s. Slot `switch`es that
  produce a value (loads) count the same way: as Slang emits them (9 slots, atomics) 21 of SmolLM2's 75 WGSL kernels died standalone
  (rope_row, the matvecs, attention / combine), all compile in 0.15-5.4 s as `if` / `else` chains. `WebGpuDevice.Pipeline` therefore
  rewrites switches as chains as its last pass (`WgslSwitchLowering`, `SHARPLIGHT_WEBGPU_SWITCH_CHAINS=0` keeps them); a launch's own
  WGSL (unused slots dropped, plain access, constant slots) did not need it for SmolLM2 (run.sh passes with `TOGGLES="SHARPLIGHT_WEBGPU_SWITCH_CHAINS=0"`,
  also with `SHARPLIGHT_WEBGPU_CONSTANT_SLOTS=0`), so it guards kernels that bind many slots or keep atomic access. Find such kernels with
  `check-wgsl.sh` `PIPELINES=1` (creates each pipeline, prints its milliseconds; the file of a GPU process crash is the last one
  logged; `ONLY=<text>` picks files; it applies the same switch rewrite unless `SWITCH_CHAINS=0`).

`tools/webgpu-browser/run.sh MODEL [TOKENS]` (projects not in the slnx; `TOGGLES="NAME=VALUE ..."` sets feature toggles in the page's runtime): publishes `Sharplight.WebGpuBrowser`, reads the profile from
headless Chrome (`CHROME=<binary>`, SwiftShader unless `GPU=1`), precompiles the converted model on the host (`Sharplight.WebGpuBrowser.Host
prepare`), generates in Chrome through `ITextGenerator` and compares the ids with the host CPU (`... reference`; WebGpuLlmTests' prompt).
Both sides also teacher-force the CPU's tokens through a one-slot `LlmModel.CreateBatchDecoder()` (`SequentialEngine` starts a thread,
which single-threaded wasm can't) and the page uploads its logits (`POST /upload/browser-logits.bin`); `... compare` applies WebGpuLlmTests'
checks (logits within 1.0 per step, a different token only at a near tie of 0.1) and prints every step's margins, so a near-tie difference
passes. `serve.py` serves the page and prints the lines it POSTs to `/log`. Chrome for Testing: `chrome-mac-arm64.zip` / `chrome-linux64.zip`
from `googlechromelabs.github.io/chrome-for-testing`. On macOS, headless Chrome needs full process access: from a sandboxed agent shell its
helpers can't reach the `MachPortRendezvousServer`, the page never runs and run.sh only reports "Chrome timed out (profile)".

Status (2026-12-07, Chrome for Testing 158):

- **Apple M6 (Mac mini, Metal, `GPU=1`, #2148)**: works. The adapter reports subgroups at a fixed size of 32 and 10 storage buffers per
  stage: native mode, `wgsl_sg32_s9`. SmolLM2-135M Q8_0, 16 greedy tokens: the first 3 match the CPU; step 3 is a near tie
  (` and` 0.086 above `.` on the CPU, `.` 0.088 above ` and` on WebGPU) and the rest follows `.`. Teacher-forced logits are within
  0.88 of the CPU at every step (the Vulkan-vs-CPU distance on lavapipe is 0.89). Package load 0.33 s, prefill (23 tokens) 0.13 s
  (1.3 s on a fresh profile), decode 21–32 tok/s (CPU on the host: ~250 tok/s). With Tint's uniformity analysis on (run.sh default since
  #2146, as in end users' browsers), same result: first different token at the step-3 near tie, teacher-forced logits within 0.881,
  decode 22 tok/s, compare pass.
- **SwiftShader** (Linux, Chrome for Testing 159, #2147): works. SmolLM2-135M Q8_0, 16 greedy tokens: the same 16 ids as the host CPU;
  teacher-forced logits within 0.885 of the CPU at every step (closest margin 0.044 at step 3), compare pass. Package load 0.3-0.5 s,
  pipelines created on first use (the attention kernels 2-6 s each on SwiftShader).

## Packaging and Studio (#2185)

- **NuGet**: `Sharplight.WebGpu` is packable and depends on `Sharplight.WebGpu.Runtime` (`src/Sharplight.WebGpu.Runtime`, modeled on
  `Sharplight.Cuda.Runtime`): wgpu-native `v29.0.0.0` (`WgpuNativeVersion`) under `runtimes/<rid>/native/` for linux-x64, linux-arm64,
  win-x64 and osx-arm64, the MIT / Apache-2.0 license texts and `THIRD-PARTY-NOTICES.md` at the root (~13 MB package). Nothing binary is
  committed: the release zips are downloaded from GitHub and checked against the pinned SHA-256 (GitHub's asset digests) on pack, on a
  build with `WebGpuTargetRid` / `-r <rid>`, or with `-p:SharplightBundleWebGpuRuntime=true`. Plain builds of the repository (CI, tests)
  download nothing. To update: `WgpuNativeVersion` and the four `Sha256` values together, then the quirks below.
  An application with a runtime identifier gets the library next to it; without one it stays under `runtimes/<rid>/native/`, which
  `WebGpuLibrary` also searches. Browser apps ignore the native assets (emdawnwebgpu is linked in; `browser/`, `buildTransitive/` are
  unchanged). New package: no API compatibility baseline (api/ApiCompat.props lists 0.3.3's packages only).
- **C API**: the archives (`packaging/c-api/package.sh`) and `Sharplight.Native` do not bundle wgpu-native — `webgpu` is opt-in there and
  ~9 MB per runtime would grow every archive; a C caller puts `libwgpu_native` next to `libsharplight` or sets `SHARPLIGHT_WEBGPU_LIBRARY`
  (a .NET consumer can take it from `Sharplight.WebGpu.Runtime`).
- **Studio**: `StudioWebGpu` (Sharplight.Studio.csproj; the same four runtimes) references the provider and the runtime package, so the
  packages carry wgpu-native; `AddStudioProviders(settings.WebGpuProvider)` registers the provider after CUDA only with the opt-in setting
  (no "unavailable" note for anyone else). webgpu.h reports no UUID, so `DeviceCatalog.PairWebGpuAdapters` gives the n-th adapter of a
  name the GPU key of the n-th device of that name of its backend's provider (`webgpu_backend`: Vulkan / Metal; else the first other
  provider listing it): the GPU shows one row with a *WebGPU* entry and a *WebGPU* provider choice (`ProviderChoice.WebGpu`).

## wgpu-native quirks (v29)

`wgpuInstanceWaitAny` is unimplemented (poll with `wgpuDevicePoll`), error filter `Internal` panics, subgroups only via the native
feature `0x00030021`, adapter info reports subgroup sizes 0 (the probe measures them: NVIDIA 32, lavapipe — the fallback adapter — 8),
`wgpuQuerySetDestroy` followed by `wgpuQuerySetRelease` panics ("Cannot remove a vacant resource"; release only),
`wgpuInstanceHasWGSLLanguageFeature` is exported but panics ("not implemented"; the process aborts).

## Testing

Test builds do not fetch wgpu-native. Build `src/Sharplight.WebGpu.Runtime` once with `-p:SharplightBundleWebGpuRuntime=true` (the pinned
library lands in its `obj/wgpu-native/<version>/<rid>/`) or download a release zip, and point `SHARPLIGHT_WEBGPU_LIBRARY` at
`libwgpu_native.so`. Tests use the fallback adapter (lavapipe, CPU; needs mesa's Vulkan lavapipe ICD) so
they never touch a GPU other sessions own; `SHARPLIGHT_WEBGPU_TEST_GPU=1` picks the real adapter. wgpu ignores `CUDA_VISIBLE_DEVICES`
and `SHARPLIGHT_VK_DEVICES`. On a multi-GPU machine, pin it to your GPU with Mesa's device-select layer:
`MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1 DRI_PRIME=pci-0000_02_00_0` (the PCI address from `nvidia-smi --query-gpu=index,pci.bus_id --format=csv`).
With it, Vulkan exposes only that GPU.

- `tests/Sharplight.WebGpu.Tests`: code generation (no library needed), interop, struct layouts, rewriter, and
  `WebGpuLlmTests` (SmolLM2-135M Q8_0 greedy vs the CPU; Vulkan on lavapipe is as far from the CPU as WebGPU).
- The Vulkan kernel suite on WebGPU: `SHARPLIGHT_TEST_PROVIDER=webgpu dotnet run --project tests/Sharplight.Vulkan.Tests -- -class "*.MatMulTests"`.
  `MatMulTests.OutputsBeyondTheWorkgroupLimit` covers folded grids.
- Speed against Vulkan on the same GPU: `sharplight <model> --provider webgpu --bench 16` (and `--provider vulkan`). WebGPU's bench
  prints no GPU time; `bench/s2292`'s layer (`BL_TIMELINE=1`) gives the GPU span and busy time per step (#2292).
- The Mesa device-select pin hides lavapipe too: with it set, the lavapipe tests skip ("vulkan had no fallback adapters"). Unset it for them.
  `ElementwiseTests` Asin / Acos fail on lavapipe for the Vulkan provider too (driver precision).
