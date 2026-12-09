# Weights in memory: MoE experts on disk, mapped weights, segment I/O, weight splitting

Agent notes moved from CLAUDE.md (#1065). How weights and activations are placed, read and split. See also docs/load-times.md and docs/storage.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- MoE experts on disk (`ExpertStore`, `--experts-on-disk`): the slot cache evicts by frequency (#5, benchmarks §138;
  `SHARPLIGHT_EXPERT_CACHE_POLICY=slru` (`Experts.CachePolicy = ExpertCachePolicy.SegmentedLru`) for round 6's policy). Tune policies offline: `SHARPLIGHT_EXPERT_TRACE=<file>` records each pass's
  experts, `bench/expert_cache_sim.py <file>` replays it (LRU / SLRU / frequency / Belady). Layers with experts
  on disk decode on the CPU, except the experts the decode tier keeps on the GPU (below, #1099; the GPU split that copied selected experts in lost on every host and was removed, #473); the split of resident experts picks its
  share by measured time, so those runs are not reproducible text-wise (§151.4).
  Next-layer prediction (#181, §145): `ExpertPrediction` rewrites the graph after placement (re-plans) when ≥ 2 expert groups are on disk:
  the next layer's router chain (norm → top-k) copied onto this layer's MoE-norm input, ending in an `ExpertPrefetch` node; the planner
  puts those nodes on the CPU fallback in segments of their own (`PredictionNodes`), so layer segments and CUDA twins are unchanged.
  Predicted slots are held (`Slot.Predicted`) until the predicted weight's next `Acquire`. `TaskLoadOptions.Experts.PredictionLayers`
  (0 / 1 / 2; toggles `SHARPLIGHT_EXPERT_PREDICT=0|trace`, `_AHEAD`), `SHARPLIGHT_EXPERT_PREDICT_RANKS` (default 5 of 8); replay traced predictions with `expert_cache_sim.py --predict 3,5,8`.
  Round 9 (#204, §144): a slot the store takes must be unevictable (pinned, `Loading` or `Predicted`) from `Take` until its read is
  submitted, or a later `Take` in the same loop picks it again (the frequency policy prefers newcomers) and two reads fill one slot. With
  experts on disk on an offloading placement the automatic rows per pass are 2048 (each prompt pass reads nearly every expert). `P` trace
  lines carry normalized router scores; `SHARPLIGHT_EXPERT_PREDICT_MASS` / replay `m0.8`, `w0.1` admit by score, measured no better than
  a rank count. To check outputs, compare `--logits` files with a resident-experts run at the same `--batch` (texts of 64 tokens hid the race):
  the automatic rows differ (disk 2048, resident by free VRAM, e.g. 512 at `--gpu-mem 16.4`), and different pass sizes move Flash-Next's
  logits by ~0.1 RMS (#911, §316), so pass `--batch 2048` to the resident run. `--expert-prefill cpu` differs by design (disk layers' prompt rows on the CPU).
  Round 10 (#213, §151): `Experts.PredictionLayers = 2` / `SHARPLIGHT_EXPERT_PREDICT_AHEAD=2` (opt-in, `_RANKS2`) also predicts the routed layer after the next; it does
  not pay off where reads are bandwidth-bound. Emulate slow drives with `SHARPLIGHT_EXPERT_READ_LIMIT_MBPS` / `SHARPLIGHT_EXPERT_READ_LATENCY_US`
  (thread reader; on macOS its waits use a `NOTE_CRITICAL` kqueue timer, since plain sleeps of a utility / background QoS process such as
  an agent runner are coalesced by up to ~150 ms, #1142) and replay with time (`expert_cache_sim.py --read-time T --read-latency L`, admission `A+B`).
  Round 11 (#235, §156): `ExpertReadTuning` — a store that owns its reader times single reads and batches at its first layout, doubles the
  reader's depth (up to 64; `IExpertReader.TryWiden`: threads start, io_uring's ring has room for 64 and caps in-flight reads in software, #257 §157) while throughput still scales, and sets
  `ExpertStore.PredictsAllRanks` when a read alone takes ≥ 8 reads' share of the bandwidth (`ExpertPrefetchOp` then reads every rank unless
  `_RANKS` / `_MASS` are set). `SHARPLIGHT_EXPERT_READ_LATENCY_US` with `SHARPLIGHT_EXPERT_READER=io_uring` emulates the latency on the ring (a linked kernel timeout before each read, so latency + transfer are serial; the thread emulation overlaps them). `SHARPLIGHT_EXPERT_READ_AUTO=0` off; an explicit `TaskLoadOptions.Experts.ReadDepth` (or `SHARPLIGHT_EXPERT_READ_DEPTH`) keeps the depth. Stores
  given a reader (tests) don't tune. On fedora-ws (62 GB, shared) big-model CPU runs need `--batch 64`: the automatic 2048 rows OOM.
  Round 13 (#264, §160): chunked prompt passes (more predicted experts than a quarter of a pool) predict their first chunk
  (`ExpertStore.Predict(firstChunk: true)`, trace lines `C`; `SHARPLIGHT_EXPERT_PREDICT_CHUNKS=0` off). Each weight reads at most its own
  pool's chunk, and only into slots beyond two chunks of the pool, retried at every `Acquire`. Predicted slots stay unevictable until their
  weight's next `Acquire`, so a new read-ahead path must keep room for the current layer's chunks, or `PinLocked` throws "no free slot".
  Round 14 (#269, §164): on CUDA (`IComputeDevice.StreamsFromExpertCache`) the disk layers keep their streamed compilations, so prompt
  passes run on the GPU: `CudaSegment.CopyDiskExperts` fills the whole bank from the cache's slots a chunk at a time (acquire, read the next
  chunk ahead, copy, release), logits bit-identical to resident experts on the same placement. `TaskLoadOptions.Experts.PrefillOnDevices` /
  CLI `--expert-prefill cpu` keeps them on the CPU (no env var). `PlacementPlanner.StreamedSegments` looks past the prediction-only CPU
  segments before a layer's experts: before #269 they left disk placements with one streamed / sparse twin instead of one per layer.
  Round 15 (#298, §202): the copy loop acquires with `chunked: true`. That holds the pending predictions back, so they don't queue ahead
  of the layer's own chunks, and keeps the weights' predicted slots unevictable across the pass's chunks; `EndChunkedPass` frees the
  leftovers. Once every remaining read of the layer is submitted, `ExpertStore.ReadAheadPredictions` reads the next layer's whole predicted
  set (cached ones held too), keeping one chunk of each pool takeable, during this layer's compute.
  Round 16 (#398, §203): on 68a2a82ba96a's real drive both caches prefill in 2.8 s (within 0.3 s of the drive). A smaller read-ahead reserve
  or reading ahead at each chunk's release measured no gain.
  Vulkan (#405, §206): the same paths where the device imports host memory (`HostMemoryImports.TryImport(committed: true)` for the slot pools).
  The fill loop is `StreamedDiskBanks.Fill`, shared with CUDA; it runs on the model's own thread, not a worker, because two layers' chunks at once
  would exhaust a pool. fedora-ws has Qwen3.6-35B-A3B UD-Q4_K_M in `~/models/gguf/Qwen3.6-35B-A3B/`.
  Streamed-weight memory ownership (#2322): `CompiledModel._residentIn` says whose weights each memory holds, and before another segment
  copies into it `Displace` sets the holder's `IStreamedSegment.WeightsResident` to false, which must end a copy the holder started that
  no execution consumed (Vulkan waits for its worker task, CUDA's copies are ordered on the upload stream). The load-time copy of a
  memory's last segment is such a copy: without that, Vulkan's first pass after a load could run layer 0 on the last layer's experts
  (seen once on MoltenVK CI; `StreamedWeightMemoryTests` in Cpu.Tests replays the order with simulated devices).
  Round 17 (#406, §230): `SHARPLIGHT_EXPERT_READER=io_uring` + `_READ_LIMIT_MBPS` paces the ring (agrees with the threads' emulation). The CPU
  segments of one compiled graph share their transient activations (`CpuSharedArena`, per `StateScope`): only pinned buffers (inputs, outputs)
  persist between runs, transient `TRef.P` is null until the first `Execute`. Layout: `CpuArenaPacker` (best fit; buffers >= 16 MB on the most
  recently released bytes if that costs <= 1/8 more, #505 §273; confirmed on the 8-CCD EPYC 7663, cap kept, #598 §273.1): on L3-sized activations the layout alone moves elementwise ops by 10-30 %. Mapped lookup tables don't count in the expert cache's budget.
  fedora-blackwell has Flash-Next UD-IQ1_S in
  `~/models/gguf/Qwen3.8-Flash-Next-UD-IQ1_S/`. Compare VRAM by nvidia-smi.
  Round 18 (#472, §266): a router behind a stream mixer (hyper-connections) is predicted from the streams through the next layer's mixer; those copies
  run in a GPU segment of their own (`ExpertPrediction.OnLayerDeviceAttribute`) — inside the layer's segment they grew the activation arena.
  Round 19 (#583, §317): `CompiledModel.Run` asks `ExpertStore.PredictsPass(rows)` once per pass and skips the prediction-only segments
  (`PlacementPlanner.PredictionNodes`) on "no". `PredictionGateState`: passes > 16 rows always predict; decode passes skip while the decayed mean of
  the experts they read (misses + read ahead used) is ≤ 1, else ABBA trials of 32 + 32 passes pick the mode with the shorter median time between
  passes (predicting must win by 2 %) for the next 128 passes that read. Trace lines `G` (rows, reads, decision, reason, ms) and `T` (trial medians); `SHARPLIGHT_EXPERT_PREDICT_GATE=0`
  (and `_ROWS`, `_READS`, `_DECAY`, `_TRIAL`, `_RUN`, `_MARGIN`); tests that count predictions set `ExpertStore.Gate = PredictionGate.Always`.
  Spare VRAM tier (#474, §331): after #471 the planner fills the GPU with whole expert layers, so with experts on disk the VRAM idle in decode is the
  streamed bank (one per device, 0.49 GB for Qwen3.6-35B-A3B): replay -22 % reads at a 0.8 GiB host cache, -5 % at 4.2 GiB; building it means GPU
  compute for the bank's experts (split decode, #473) — #1099. GPUDirect Storage needs a host with nvidia-fs (none yet, #1101); DeepSeek-V3.1 Q4_K_M (405 GB, in
  `~/models/gguf/DeepSeek-V3.1/` on fedora-ws; #1102, benchmarks/1102.md): the automatic depth, ranks (5 of 8) and 2048-row passes pick right on
  the real and emulated slow drives; its 1.5-2 s decode passes keep the prediction gate in its 64-pass trial for a whole short generation.
  Decode tier (#1099, §376; CUDA and Vulkan (#1309, benchmarks/1309.md), `IDiskExpertBankSegment`): between prompt passes the streamed bank keeps the experts decode selects most
  (`DeviceExpertTier`): every (layer, expert) at its own place in its layer's banks, greedily by count as long as its bytes overlap no expert
  taken before, so no id remapping and no new compilation (UD quants with different expert sizes per layer just overlap differently).
  `CompiledModel.RunTier` splits a decode pass (≤ `SparseExpertRows` rows) of a disk layer: the held experts on its streamed compilation with
  `WeightsResident` (no copies), the rest on the CPU (ids -1, slot weights 0), outputs added. Counts: decode passes 1 each, a prompt pass of R rows
  32 / R per id (so the first decode pass after a prompt fills from the prompt's routing); every 32 decode passes the choice is redone (held
  experts weigh 2x, counts halve), copying only newcomers. Any `Stream` into the memory (a prompt pass) empties the tier; the next decode pass
  refills it (~0.1-0.4 s for ~250 experts of Qwen3.6-35B-A3B). Predictions skip experts a device holds (`DiskExpertTensor.OnDevice`). Off:
  `SHARPLIGHT_SPARSE_EXPERT_ROWS=0` (turns every decode split off). Vulkan's bank ranges are the arena buffers' device addresses (one
  arena per streamed-weight rank, shared by the layers); WebGPU's are per-buffer ranges of `WebGpuDevice.AddressOf` (#2186, webgpu.md). Not on Metal. Decode text differs from the CPU-only run only at near-ties.
- Split decode reproducibility (#1411): `RunSplit`'s GPU share comes from `SplitBalance` (wall-clock pass times, a neighbor share probed every 8
  passes), and the GPU's sparse products round differently from the CPU's int-dot products, so resident-expert decode with CPU experts is not
  reproducible run to run (Mistral Small 4 119B Q4_K_M on the 5090: top-1 logprobs move by up to 0.25 nats, greedy text diverges at near ties).
  Every fixed share is reproducible: `ExpertOptions.ReproducibleDecode` (k / 2 slots) or `SHARPLIGHT_SPARSE_GPU_SLOTS=n`. Tests that compare a
  plain decode run with another run (speculative, a second process) on a CPU-offloaded MoE must set one of them. Bisect toggles that were clean
  there: `SHARPLIGHT_SPLIT_EXPERTS=0`, CPU only, the GPU alone; `DeviceOptions.Threads = 1` did not help (the CPU kernels are deterministic).
  Separately, the first prompt pass of a process with shared segment I/O differs slightly from later ones (`SHARPLIGHT_SHARED_SEGMENT_IO=0`
  makes it equal; deterministic, #1422).

- Mapped weights (#472, §266; Linux, `MappedMemory` = madvise): `TableReadAhead` queues the rows gathered from a mapped table ≥ 64 MiB
  (a fault reads around itself: 25 GB for 2.5 MB of n-gram rows on btrfs; `SHARPLIGHT_TABLE_READ_AHEAD=0`); each gather first queues its rows
  again that left the page cache (`mincore`, up to 3 rounds; a cgroup's reclaim between the read-ahead and the gathers doubled cold prompts,
  #912, docs/benchmarks/912.md; `SHARPLIGHT_TABLE_REQUEUE=0`, trace `SHARPLIGHT_TABLE_READ_AHEAD_TRACE=1`; `MADV_POPULATE_READ` instead
  made it worse), `MappedWeightWarmup` reads the CPU segments'
  mapped weights in the background from the start of the compilation when they fit (`SHARPLIGHT_WEIGHT_WARMUP=0`; on macOS through 8 MiB file reads + touches,
  `MappedFileReads`, shared with Metal's `MappedFilePrefault` as linked source, #937). To time cold runs, drop the files
  (`dd oflag=nocache conv=notrunc,fdatasync count=0`) and check with `fincore`.
- Derived weights (#1886): `WeightInfo.Derived` (`DerivedWeightSource`: reordered / gathered rows, conversions) caches its `byte[]` until
  `IWeightSource.Release`. Whoever copies a weight into its own memory releases the source afterwards (package writers; the CPU in
  `CpuCompiledSegment.LoadWeight`, test `DerivedWeightCopyTests`), or every derived weight lives twice — Evo 2 40B held 20 GB of reordered
  projections twice and was OOM-killed. GPU upload paths: #1895. Placement counts mapped CPU weights against the cgroup's total memory, so a
  `systemd-run -p MemoryMax=` below the model's mapped size fails placement ("Model does not fit") even though mapped pages are reclaimable.

- Segment I/O memory (#471, §233): values crossing a slot's segments live in one shared memory by live range (`SegmentIoPlan`, CUDA, Vulkan, Metal (#487) and WebGPU (#2291);
  `SHARPLIGHT_SHARED_SEGMENT_IO=0` = own buffers). An input buffer may be the producer's output or share bytes with a later value: kernels must
  never write a segment input. `IComputeDevice.SharedSegmentIoCopies` = copies of the plan a device keeps (0 = none, Vulkan 2 with staging, Metal 1: views into one shared-storage buffer, WebGPU 1: views into one storage buffer).
  `PlacementPlanner` counts I/O, activations (`SegmentMemoryEstimator`, live bytes x 2.5) and streamed banks against `--gpu-mem`; the driver's
  context and kernel code (0.8-1.1 GiB on CUDA) come on top.
  Out-of-memory retries (#585, `CompiledModel.Compile`): the next placement keeps free the failed plan's `PlacementPlan.HeadroomPerSlot` (room it
  thought it left, less the available-memory drop still visible after freeing the attempt) plus what the rest lacked (`MemoryShortfall`, which
  skips weights the compiled segments or other models already hold). Keeping only the lack free re-placed the same groups (Hy4-flash CUDA: 744 MiB
  headroom, ~0.66 GiB of kernel code growth, three identical failures); counting a shared 34 GiB weight twice put 32 of 79 GiB on Vulkan.
  `PlacementRetryTests` simulate it with byte-counting devices; `SHARPLIGHT_LOAD_TIMING=1` (`TaskLoadOptions.LoadTiming`) prints lack, headroom and the new reserve.
  Resident weight bytes (#1576): pipeline devices are filled with `IComputeDevice.ResidentWeightBytes(weight, readers, options)` (largest answer of
  the pipeline devices, at most the stored size; default the stored size), the fallback, streamed / sparse banks and `PagedBytes` keep the stored
  bytes. CUDA answers with the lowering's own rule (`GraphLowerer.ResidentWeightBytes`): NVFP4_GS weights taking the planar repack (#1269) count
  ~9 % less. A new size-changing repack must be reported there too. `PlacementPlanner.Estimate` (no device) and `WeightSplitting` still count stored bytes.

- Weight splitting (#747, #758, #768): devices without sparse binding report `IComputeDevice.LargestWeightBuffer` (Vulkan: the largest allocation;
  profiles: `max_memory_allocation` when `sparse_binding` is False; Metal: `maxBufferLength`), and `CompiledModel` rewrites larger `MatMul` /
  `Gather` / `MatMulId` / `CodebookMatMul` / convolution (grouped, transposed, deformable) weights into row pieces before planning (`WeightSplitting`,
  `GraphRewriter.InsertBefore`; docs/hardware.md). Expert banks split by rows of every expert (`ExpertRowRanges`, same ids, concatenated); only
  where one row of all experts exceeds the limit by expert ranges, whose id / mask nodes carry `split_expert_ids` (the planner's expert region takes them).
  Split `MatMul` products store their columns in place into the joining `Concat` (marked `split_products`, #759, `GraphLowerer.SplitProducts.cs`):
  `Y_STRIDE` = the concatenation's width; split-K partials stay dense rows of N (only reductions store with `Y_STRIDE`); paths not audited
  for it (int8 / fp8 / fp4 / library / split-f16 / gemm_sg / fused split-K) compute densely and copy (`→columns` launch); off with
  `SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE=1`. Only concatenations with strided slices (`StridedProductColumns`: more than one row) take their
  products out of the multi-output groups; a single row (last-row logits) keeps one `matvec_sk_multi` (#1001). Strided products join a
  matvec-only group instead (#1885, `_multiMatvecOf`, `FindSplitProductMatvecGroups`): only `matvec_sk_multi` / `mmvq_multi` (per-member row
  stride `MVM_YS` / `MQM_YS`) serve their 1-2-row steps, never the dense GEMM forms; a member that falls back to a dense product + `→columns`
  copy disables the group (the copy precedes the group launch); off with `SHARPLIGHT_SPLIT_PRODUCTS_MULTI_MATVEC=0`. `SplitProductColumnsTests` (Vulkan: lowering
  without a device + in-place vs copy form bit for bit, incl. gemm_cm2 split-K at long K); `bench/SplitHeadBench` (split LM head, phone-like profile, logits SHA).
  The activation arena is one allocation too: keep test activations well below the simulated limit. Simulate a phone with `DeviceMemoryLimits.MaxAllocation` +
  disabled feature `sparse_binding`; 68a2a82ba96a has no llvmpipe installed: extract `apt-get download mesa-vulkan-drivers` and point
  `VK_DRIVER_FILES` at its `lvp_icd.json` with an absolute `library_path`.
  Vulkan `WeightSplittingTests` (expert-row banks, expert ranges at K=16384, grouped / transposed convolutions with a strided input `Slice`)
  pass on llvmpipe in ~30 s: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json dotnet run --project tests/Sharplight.Vulkan.Tests -c Release -- -class Sharplight.Vulkan.Tests.WeightSplittingTests` (#989).
  Row-split banks stream on Vulkan (#991): a piece's experts are read from the mapped bank it was cut from (`WeightSourceMemory.PartPointer` /
  `TryGetHostRange`: one host import per bank), so CPU expert layers keep sparse / selected-expert streamed compilations
  (`StreamedExpertsTests.RowSplitExpertBanksStreamSelectedExperts`). CUDA and Metal too (#1009): CUDA page-locks the bank once (holders per
  piece) and copies each selected expert from its `PartPointer`; CUDA's `LargestWeightBuffer` is `DeviceMemoryLimits.MaxAllocation` when set,
  so `SHARPLIGHT_TEST_PROVIDER=cuda` runs the Vulkan suite's split tests. CUDA sparse compilations need page-locked banks: devices with
  `READ_ONLY_HOST_REGISTER_SUPPORTED` 0 (RTX 4090, Linux driver 610) refuse every read-only lock, so writable memory falls back to a
  read-write lock, and read-only mapped model files get no sparse compilation there.
- States and the activation arena are not split (#990, measured in docs/hardware.md): a K/V cache above 1 GiB implies >= 2 · layers GiB
  of KV in total, so the memory budget binds first. The profile devices' `CompileOnlySegment.Buffers` list every buffer a device of that
  profile would allocate (kind, name, bytes): measure buffer sizes for a phone without one there (`PhoneAllocationLimitTests`, Families).
- Activation estimate (#1153): `PlacementPlanner.EstimateArena` is 1.5x the peak of live intermediate values in graph order
  (`ActivationLiveness`; views keep their source alive; graph inputs / outputs are separate buffers), 3x with routed experts, at least two
  largest intermediates. Measured on profile devices (`ActivationEstimateTests`, Families): lowered arena = 1.21-1.33x live (Adreno Vulkan),
  1.21-1.37x (Apple 10), 1.41-1.43x (RTX 4090 CUDA) for dense Q4_K_M LLMs. When a lowering adds scratch, re-run that test. `Estimate`'s
  `ActivationBytes` = arena + graph I/O + 256 MiB granule + resident share / 25; `ResolveBatchTokens` bounds rows by the arena alone against
  `LargestWeightBuffer`, with R = slots logits rows.
- Native heap retention (#1632): CPU buffers come from glibc `malloc`, which keeps freed blocks below its (dynamic, up to 32 MB) mmap
  threshold in its per-thread arenas. Without a trim, a test process that loads and disposes models in turn held 23.6 GB anonymous in its
  24 GB scope (9.3 GB of it free blocks; 7.6 → 2.9 GB after one `malloc_trim(0)` between MusicGen tests), and cgroup-based
  `AvailableMemory` counted the retained bytes as used ("has no room"). `NativeHeapTrim` (Sharplight.Cpu) trims once per 64 MiB released by
  disposed segments and before `CpuDevice.AvailableMemory`; `SHARPLIGHT_CPU_HEAP_TRIM=0` turns it off. To check a live process:
  `grep Anonymous /proc/<pid>/smaps_rollup`, then `gdb -p <pid> -batch -ex 'call (int)malloc_trim(0)'` and compare.
- Lazily derived weights (`WeightInfo.Derived`, `DerivedWeightSource`: reordered / gathered rows, conversions, repacked quantized formats) cache their
  bytes until `IWeightSource.Release()`. Every consumer that copies a weight into memory of its own releases it afterwards: package writers, the CPU
  segment (#1886) and the GPU segments' upload (`WeightMaterialization`, #1895: after the last buffer of the segment that reads the source; the
  background materializer never produces a released source again). A wrapper source that reads another one must forward `Release()`. A weight
  the lowering computes from a model weight for the upload (`TransientWeightSource`: split-f16 parts / scales, tap-major and transposed copies,
  int8 conv codes) names that weight as `reads`, so the upload releases the model weight after the computed ones too (#2550: released after its own
  buffer, a derived f32 weight was produced a second time for its split parts whenever the copy loop ran ahead of the background threads — loads
  whose kernels compile at the same time, i.e. a cold kernel cache — and that copy stayed in the heap); or whose background producers queue behind other loads on the shared load threads, as in a full GPU test suite: #2545, the flaky CUDA `DerivedWeightUploadTests(f16: False)`). `DerivedWeightUploadCheck`'s `produceAfterUpload` cases force that order (`WeightMaterialization.ProduceAfterUpload`, an `AsyncLocal` test seam: producers start after the copy loop). A later read
  produces the weight again (correct, costs time). Qwen3-30B-A3B-GPTQ-Int4 on CUDA: anon RSS peak 3.4 → 0.66 GB (docs/benchmarks/1895.md).
- Task-client footprints (`ITaskClientFactory.EstimateFootprint`) go through `GraphFootprint` (Core/Tasks, #2449 / #2469 / #2512): weights once
  by name, per graph its estimate less the 256 MiB pool granule plus its split partial buffers (`PlacementPlanner.SplitPartialBytes`), the
  granule once. Check a new client with `bench/s2449/TaskFootprintProbe` (`PROBE_GRAPHS=1 PROBE_COMPILE=1`); per-graph buffers without a GPU
  through `CompileOnlySegment.Buffers` of the `rtx-4090` CUDA profile (`GraphFootprintPartTests`). docs/benchmarks/2512.md.
