# KV cache: paged blocks, prefix sharing, quantised storage

Status: quantised KV storage (section 2.4), paged blocks with admission by blocks and preemption by recomputation (section 2.5)
and prefix caching by block content with cache namespaces and recurrent-state snapshots (section 2.6) are implemented, and the
paged cache with prefix caching is the default of multi-slot decoders. Sections 2.1-2.3 are the original design; 2.5 and 2.6 say
where the code differs. The contiguous cache and its limits are described first (the fallback where the devices lack the paged
kernels, with `--kv-tokens 0`, or a single slot), then the design, the order in which it landed and how each step is tested. The
engine-facing contract is `IBatchDecoder`.

Since #1946 the paged pool and the prefix cache serve the dynamic-batching engine (`BatchingEngineFactory`), which is a Sharplight
Server feature; the open packages' default sequential engine runs each request on a single-sequence session and reuses only that
session's own context for the next turn.

## 1. Contiguous cache (the fallback)

- `MultiSequence.Transform` keeps every KV state at its single-sequence shape `[Ctx, heads, head_dim]` and compiles it with
  `Ctx = slots × per-slot context`. Slot `s` owns rows `[s·C, (s+1)·C)`. `CacheWrite` scatters new rows through the
  `SequenceRows` table, `CachedAttention` reads each run's rows up to the query position.
- Memory is reserved for the worst case: every slot can hold a full context, whether its request uses 50 tokens or 4000.
  With 64 slots × 4096 tokens the Llama-1B cache alone is 64 × 4096 × 16 layers × 2 × 512 × 2 bytes = 8 GiB, of which typical
  chat traffic touches a few percent. Slots, not memory, limit concurrency.
- Prefix reuse is per slot: a finished slot keeps its tokens, and a new request whose prompt starts with them is put into
  that slot and skips the shared part (`EngineOptions.PrefixCache`, `GenerationUsage.CachedTokens`), only when both requests
  have the same cache namespace (partition and salt, section 2.6) and the same non-text content up to that point. Two concurrent
  requests with the same system prompt each compute and store it.
- Storage is `LlmLoadOptions.KvCacheType` / `AdapterOptions.KvCacheType`: F16 (default), F32, Q8_0 or Q4_0 (section 2.4),
  on the CPU and on Vulkan.
- Recurrent state (Mamba, RWKV, gated delta nets, conv) has a leading `[S]` slot dimension and is small and fixed; it is not
  part of this design except where noted (prefix sharing cannot reuse it).

## 2. Target

### 2.1 Paged storage

Each KV state becomes a pool of fixed-size blocks: `[NumBlocks, BlockSize, heads, head_dim]` with `BlockSize = 16` rows
(tunable per device; 16 matches the attention kernels' row tiling and keeps internal fragmentation below one block per
sequence). All layers share one block numbering, so one table describes a sequence for every layer.

New graph input (added by `MultiSequence.Transform` when the decoder is created paged):

| input | role | shape | meaning |
|---|---|---|---|
| `block_table` | `InputRole.BlockTable` | `[U, MaxBlocksPerSeq]` i32 | per run (sequence in this step): physical block of logical block j; -1 unused |

`SequenceRows` keeps its meaning (row → run, position); the physical row of a token at position p of run u is
`block_table[u, p / BlockSize] · BlockSize + p % BlockSize`. Ops:

- `CacheWrite` (paged form): computes the physical row from the tables instead of `slot · C + p`.
- `CachedAttention` (paged form): iterates the run's blocks through the table. The Vulkan flash-attention path already
  loads K/V in row tiles; a tile becomes one block, so the inner loop gains one table lookup per 16 rows. The split-K decode
  path assigns blocks, not row ranges, to workgroups.
- Recurrent states keep the `[S]` slot dimension; a paged decoder still has a slot count, which now only bounds the batch
  (and recurrent state), while KV capacity is `NumBlocks`.

Backends advertise the paged forms through their op-support tables (`CpuOpSupport.Sequence`, the Vulkan equivalent).
A backend or device without them keeps the contiguous layout: `CreateBatchDecoder` falls back and reports
`IBatchDecoder.Paged = false`, and the engine behaves as today. Neutral feature name: `paged-kv`, switchable off per device
and per compile like the other device features, with the contiguous path as the always-available fallback.

### 2.2 Block manager (host side, `Sharplight.Llm.Serving.Kv`)

- `KvBlockPool`: free list, reference count per block, and an LRU of *cached* blocks (refcount 0 but content still valid).
- A sequence owns a `BlockTable` (list of physical blocks). Appending a token past a block boundary allocates one block;
  `Truncate` (speculation rollback) releases whole blocks past the new length.
- Allocation failure while decoding triggers preemption: the lowest-priority, most recently admitted sequence is evicted
  (its blocks released, its request re-queued at the front with prompt = prompt + generated tokens, recomputed on
  re-admission). Swapping to host memory is a later option; recomputation is simpler and cheap for small models.
- Admission control moves from "free slot" to "free slot and enough free + evictable blocks for the prompt plus a reserve"
  (`EngineOptions.KvReserveBlocks`), which is what lets 64 short chats share memory sized for 8 long ones.

### 2.3 Prefix sharing

- A *full* block is identified by `hash(parent_hash, tokens of the block)` (plus a model/adapter salt). The pool keeps
  `hash → block` for full blocks of live and cached sequences.
- On admission the prompt is cut into full blocks; the longest chain of hashes found in the pool is mapped into the new
  sequence's table with refcount + 1, and prefill starts after it. Blocks are immutable once full, so sharing needs no
  copy; the partial last block is always private (copy-on-write is therefore never needed for prompt prefixes; it is needed
  only for `n > 1` sampling from one prompt, where the shared partial block is copied when the first branch writes to it).
- This replaces the per-slot prefix cache for paged decoders: reuse works across slots and between concurrent requests.
  Metrics: `kv_prefix_hit_tokens_total`, `kv_blocks_shared`.
- Hybrid models: the recurrent state at the end of a shared prefix is not stored, so prefix sharing is disabled for models
  with recurrent state. A later step can snapshot recurrent state at block boundaries (done, section 2.6). (Speculation works for them: rejected
  drafts are rolled back by record-and-replay of the recurrent ops, see `Graph.RecurrentRollback`; the record state is
  `[slots, 2, k + 1, W]` f32 per recurrent op, about 35 MB per slot for Qwen3.8-27B with 3 drafts, against about 160 MB of
  recurrent state per slot that per-position snapshots would copy k + 1 times.)

### 2.4 Quantised KV storage (implemented)

Formats (per row of `head_dim` values, blocks of 32 along `head_dim`, the GGUF bit layout, so the CPU dequantisers apply):

| type | bytes per 32 values | vs F16 | notes |
|---|---|---|---|
| F16 | 64 | 1x | default |
| Q8_0 | 34 (f16 scale + 32 × i8) | 0.53x | scale amax / 127, round to nearest |
| Q4_0 | 18 (f16 scale + 32 × 4 bit) | 0.28x | scale = value of largest magnitude / -8 (llama.cpp's reference quantiser) |
| F8E4M3_B32 | 36 (f32 scale + 32 × E4M3) | 0.56x | scale amax / 448, E4M3 codes rounded to nearest even (the block-scaled FP8 weight layout `f8e4m3_b32`) |
| F8E4M3 | 32 (32 × E4M3, no scale) | 0.5x | the values' own E4M3 codes, rounded to nearest even and saturated at ±448: vLLM's FP8 KV cache with a unit per-tensor scale (#1956); kernels read it as 32-value blocks without a scale |

Selecting it: `LlmLoadOptions.KvCacheType` (overrides `AdapterOptions.KvCacheType`), `--kv-type f16|f32|q8_0|q4_0|f8e4m3_b32|f8e4m3` in the CLI
and in `sharplight serve`. The adapters declare each KV state through `AdapterOptions.KvCacheTypeFor(row length)`: a cache whose
rows per head are not whole 32-value blocks stays F16, and `TaskModel.Load` logs how many did. K and V share one type, and the
MLA latent cache (one row holds keys and values) is quantised as a whole. `EstimateFootprint` and placement size states from
their types, so the smaller cache shows up in the slot / layer budget.

Checkpoints that declare an FP8 KV cache (#1023, benchmarks.md §334): NVIDIA ModelOpt exports (`hf_quant_config.json` /
`quantization_config` `kv_cache_quant_algo: "FP8"`, e.g. nvidia/Qwen3-8B-FP4) and compressed-tensors checkpoints with a `kv_cache_scheme`
of `num_bits` 8 / `type` float. The Hugging Face importer records the declaration as `general.kv_cache_quantization` (`fp8`; other
declarations, e.g. ModelOpt `NVFP4` or an int8 scheme, keep their own token and are only logged), and `ArchitectureCatalog` builds such
a checkpoint's caches as `f8e4m3` when its static `k_scale` / `v_scale` tensors are all 1 or absent (`general.kv_cache_unit_scales`, #1956:
then vLLM's FP8 cache holds the values' own E4M3 codes, and so does `f8e4m3`) or one value each (#1975: the importer records them per layer
as `general.kv_cache_k_scales` / `general.kv_cache_v_scales`, and the caches hold E4M3 codes of x / scale, as vLLM's), else (per-head
scales, or a package converted before #1975 that did not record them) as `f8e4m3_b32`, when the load sets no KV cache type (`LlmLoadOptions.KvCacheType` null, hosting `kvCacheType`
unset, no `--kv-type`, Studio's *Auto (model's default)* KV cache choice, the default of its settings since #1056), as vLLM serves them with its FP8 cache (`--kv-cache-dtype auto`). An explicit type, f16 included, wins. Every load
sets the recorded scales on the `f8e4m3` caches named `layers.{i}.k_cache` / `v_cache` (`StateDefinition.KvScale`, `KvCacheScales.Apply`,
packages included: the scales come from the stored metadata, not the stored graphs); other caches (drafters, MTP layers) and other cache
types keep 1, and `f8e4m3_b32` ignores them (its blocks carry their own dynamic scale per 32 values). On nvidia/Qwen3-8B-FP4 the two FP8
caches are equally close to f16 (KL 0.077 / 0.078, benchmarks/1956.md) and `f8e4m3` takes 15-17 % less decode attention time; on Gemma 4
E4B NVFP4 (calibrated k_scale ≈ 0.002, v_scale ≈ 0.02) the scaled `f8e4m3` is slightly behind `f8e4m3_b32` (prompt KL 0.0095 vs 0.0089,
benchmarks/1975.md). A package converted from such a checkpoint stores FP8 caches (its build
record says so), and keeps them under `PackageGraphs.Auto` unless another type is requested.

Kernels:

- `CacheWrite`: Vulkan `cache_write_q` (`data.slang`), one thread per 32-value block, 16-bit stores (blocks are 2-byte
  aligned); CPU `Quant.Quantize`. The rope → cache-write fusion is skipped for q8_0 / q4_0 caches (one more dispatch per layer); on CUDA
  `f8e4m3_b32` caches keep it (#1076): `rope_qkv`'s warp form (`CACHE_F8`) quantizes each 32-value block in one warp step (warp max,
  the same bytes as `cache_write_q`).
- `CachedAttention` on Vulkan (`attention.slang`, macro `KV_FMT`): every path reads the cache through one set of helpers
  (`Kv8`, `load_kv8`, `unpack_kv8`, `kv8_to_half`): the scalar `main` kernel, split-K `decode`, the tensor-core `fa` (K/V tiles
  converted to f16 in shared memory) and the shared-row MLA kernel `fa_mqa`, which loads whole blocks with 32-bit loads.
  CPU: rows dequantised per key before the dot product / axpy.
- FP8 (`f8e4m3_b32`, 2026-11-24, default off; benchmarks.md §109): the same helpers decode E4M3 codes (sign and exponent / mantissa
  bits placed as half bits are the value times 2^-8, exact), so every generated kernel above reads it on Vulkan and CUDA; `cache_write_q`
  quantizes with one f32 scale per 32 values. On CUDA the hand-written kernels read it natively: `attn_decode_native.cu` (`ND_KVF8`, head
  sizes 64 / 128) loads a lane's 8 codes and their block scale and converts them to f16 right before the MMAs; `attn_prefill_native.cu`
  (`FN_KVF8`, head sizes up to 512) copies raw rows into its stages; since #1076 (`FN_F8REG`) each warp reads its key fragments from
  the raw stage in registers (exact code values as f16, the block scales applied to the scores per 32-value block) and the values are
  converted one tile ahead into a double-buffered f16 tile, so a tile costs one barrier as with f16 caches (`SHARPLIGHT_NATIVE_ATTN_F8_REG=0`:
  the earlier form, both tiles converted into one f16 tile behind a second barrier). Values (and the decode kernel's keys) round
  d · e4m3(q) once to f16, as the generated kernels do. `SHARPLIGHT_NATIVE_DECODE_F8=0` / `SHARPLIGHT_NATIVE_ATTN_F8=0` keep the generated
  kernels. CPU: `Quant.FloatToE4m3` / the FP8 dequantiser.
- Per-tensor FP8 (`f8e4m3`, #1956): attention.slang reads it as `KV_FP8` blocks of 32 codes without a scale (`KV_FP8_PT`: block bytes
  32, scale bytes 0, d = 1), `cache_write_q` and `rope_qkv`'s warp form (`CACHE_F8 = 2`) store each value's code. `attn_decode_native.cu`
  (`ND_KVF8 = 2`) gives each lane a contiguous quarter of a row (two 16-byte loads at head size 128; the head dimensions permuted between
  Q and K by `ND_DIM`) and converts the codes with `cvt.rn.f16x2.e4m3x2` alone; `attn_prefill_native.cu` (`FN_KVF8 = 2`) runs the
  f8e4m3_b32 forms with 32-byte blocks and a unit scale, its raw key rows padded by 16 bytes in the stages (`FN_KRS`: rows of 128 bytes
  would put a fragment's keys on the same banks).
  Static scales (#1975, `StateDefinition.KvScale`, 1 for unit scales): writes store the codes of x · (1 / scale) (`cache_write_q`'s
  `inv`, `rope_qkv`'s `kinv` / `vinv`, CPU `CacheWriteOp`); the generated attention kernels take the key and value scales as the last two
  `Params` (`kvks` / `kvvs`, bound to `g_kv_ks` / `g_kv_vs` at each entry point) and use them as the blocks' d (`kv_pt`); the native CUDA
  kernels fold the key scale into Q · SCALE (`rope_qkv`'s f16 queries carry it, `qks`) and the value scale into O after the key loop, so
  their inner loops are those of unit scales; CPU `AttentionOp` multiplies the dot products and the value weights. Runtime arguments, not
  macros, so per-layer scales compile no extra kernels.
- Not done: int8 dot products for K (the f16 tile path is used), separate K and V types, the fallback when a backend
  lacks the quantised kernels (both backends have them; an unsupported shape falls back to F16 at definition time).

Measured (2026-11-13, RTX PRO 6000 shared with other jobs, `sharplight MODEL --bench 4096 --ctx 32768 --kv-type T`; accuracy:
last-token logits after a 2.8k-token prompt, KL divergence from the F16-cache run):

| model | KV type | weights + state | prefill 4096 tok/s | decode tok/s @ 4k | KL vs F16 | top-1 |
|---|---|---|---|---|---|---|
| Mistral-7B Q4_K_M | f16 | 8.07 GiB | 8109 | 227 | – | – |
| | q8_0 | 6.20 GiB | 7401 | 215 | 0.0006 | same |
| | q4_0 | 5.20 GiB | 7269 | 215 | 0.079 | same |
| DeepSeek-V2-Lite Q4_K_M (MLA) | f16 | 10.64 GiB | 8637 | 304 | – | – |
| | q8_0 | 10.19 GiB | 8201 | 289 | 0.0045 | same |
| | q4_0 | 9.95 GiB | 8272 | 290 | 0.47 | same |
| MiniCPM3-4B (MLA) | q8_0 / q4_0 | | | | 0.000 / 0.0002 | same |
| Qwen3-0.6B Q8_0 | q8_0 / q4_0 | | | | 0.018 / 3.8 | differs |

- Memory: the KV share of the footprint shrinks to 0.53x (q8_0) and 0.28x (q4_0): Mistral at 32k context 4 GiB → 2.1 / 1.1 GiB.
- Speed: 5-9 % slower prefill and decode than F16 (more ALU per loaded value; the decode kernel issues five 16-bit loads per
  8 values). Worth it where memory limits context or concurrency, not for speed.
- Accuracy: q8_0 is close to F16. q4_0 is model dependent: fine on Mistral and MiniCPM3, poor on DeepSeek's latent cache and
  unusable on Qwen3-0.6B, whose keys have large outlier channels. CPU and Vulkan agree to the same KL (Qwen3-0.6B: q8_0 0.012 /
  0.018, q4_0 3.72 / 3.77), so the loss is the format's, not a kernel error.
- Tests: `StatefulTests.CachedAttention*` (Vulkan: q8_0 / q4_0 through decode, split-K, flash and the MLA kernels against a
  reference on the dequantised cache) and `StatefulOpTests.CachedAttentionAcrossCalls` (CPU, q8_0 / q4_0 against the reference
  on rounded keys and values); `BenchTests.LatentAttention` has q8_0 / q4_0 cases.

### 2.5 Paged blocks, admission by blocks, preemption, prefix sharing (implemented)

What landed differs from 2.1-2.3 in a few places; this section describes the code.

Selecting it: the default of `LlmModel.CreateBatchDecoder` with more than one slot (or speculation), `ChatModelOptions.KvCacheTokens`
and `sharplight serve --kv-tokens N` (K / M suffixes, binary) size the pool; section 2.6 has the defaults. `--kv-tokens 0`
(`kvCacheTokens: 0`) keeps every slot's fixed `ctx` rows.

Graph and kernels:

- `MultiSequence.Transform(g, slots, blockSize, blocksPerSlot)` sizes every KV state as a pool of `NumBlocks · 16` rows and
  adds one input `kv_block_table` (`InputRole.KvBlockTable`, `[S, MB]` i32, `MB = ⌈ctx / 16⌉`) as the last input of every
  `CacheWrite` and `CachedAttention` (attribute `block_size`). The table is per *slot*, not per run, so it only changes when a
  slot gains or loses a block and is uploaded only then. Physical row of position `p` in slot `s`:
  `table[s, p / 16] · 16 + p % 16`. All layers share one block numbering.
- Vulkan: one helper, `seq_row(pages, slot, pos)` in `common.slang` (macros `PAGED`, `PAGE_BS`, `PAGE_MB`), replaces
  `slot · SLOT_CTX + pos` in `cache_write`, `cache_write_q`, the fused rope → cache write, and every attention kernel
  (`main`, split-K `decode`, tensor-core `fa`, MLA `fa_mqa`, through `kv_base` / `kv_row`). Row offsets stay 64-bit integer
  arithmetic (the ≥ 4 GiB pointer-offset driver bug). Rows of one block are contiguous, so the existing 16- and 64-row tiles
  read whole blocks; the cost is one table load per tile. Quantised caches (2.4) page the same way.
- CPU: `KvPages` maps rows for `CacheWriteOp` and `AttentionOp`.
- Recurrent state keeps its `[S]` slot dimension; a paged hybrid model pages only its attention layers.

Host side:

- `KvBlockPool` (free stack + reference counts) inside `MultiSequenceDecoder`. A step grows each slot's block list to cover
  its new rows; `Reset` releases a slot's blocks; `Truncate` releases whole blocks past the cut (a cut inside a block still
  shared with another slot rounds down to the block start, and the engine re-feeds the difference; since #743 it keeps the block and
  copies it on the next write where the device copies rows, see 2.6).
- `IBatchDecoder` gains `KvBlockSize`, `KvBlocksTotal`, `KvBlocksFree`, `KvBlocksNeeded(slot, tokens)`,
  `KvBlocksReleasable(slot)` and `ShareKvPrefix(slot, source, tokens)`; defaults keep non-paged decoders unchanged.
- `InferenceEngine`:
  - capacity (`kv_capacity_tokens`) is the pool; a sequence's context is capped by `min(ctx, pool)`.
  - admission: a waiting request is admitted when a slot is free *and* the blocks for its prompt plus a growth reserve fit
    in the free blocks plus those idle slots could give back, after what the running sequences still need (the rest of
    their prompts plus the same growth reserve). The reserve is up to 64 generated tokens, at most a quarter of a slot's
    share of the pool. While a preempted sequence is recomputing nothing new is admitted.
  - admission policy when the pool runs short (`EngineOptions.KvAdmission` of the batching engine in Sharplight Server; no hosting key since #1946;
    `SHARPLIGHT_KV_ADMISSION=queue|preempt`):
    - `queue` (default): the rule above. New requests wait while the pool is full; running sequences are preempted only when
      they outgrow even the reserve (rare). Fewer recomputed tokens, a higher time to first token at KV saturation.
    - `preempt`: the growth reserve is one token, so a request is admitted as soon as its prompt fits next to the rest of the
      running prompts, and the running sequences take blocks as they grow; when a decoding sequence needs a block and none is
      free (and no idle context can give one back), the most recently admitted sequences are preempted by recomputation (below)
      until it fits. The preempted sequence keeps its slot and goes to the head of the waiting work: nothing new is admitted
      until its context (prompt and generated tokens) is recomputed. This is vLLM's recompute preemption. Preemption order
      follows admission order, so the oldest sequence is never preempted while another can give blocks back (no starvation:
      every sequence becomes the oldest eventually). Without a paged cache, or while the pool has room, both policies admit
      the same requests at the same steps (benchmarks.md §109).
  - before each step the blocks the decoding sequences need are freed: first idle slots' cached contexts (LRU), then by
    preempting the newest running sequence. Prefill and replay chunks only evict idle contexts and otherwise wait.
  - preemption by recomputation: the victim's blocks are released, it keeps its slot, and its context (prompt + generated
    tokens) is re-fed in prompt chunks without logits before it continues decoding. Its output is unchanged (greedy
    parity), only delayed. A step in which every running sequence waits for blocks preempts the newest one.
  - prefix sharing: by block content since section 2.6 (it first compared slot contexts token by token). Blocks are never
    written after they are full, so sharing needs no copy-on-write. The per-slot reuse of section 1 still applies on top.
  - isolation (`GenerationRequest.CachePartition`, set from the request's scope by `Sharplight.AspNetCore`): prefix reuse of a
    slot's own context and block sharing only happen between requests of the same partition, so identical prompts of different
    tenants never share cache entries (no cross-tenant timing side channel); null is one partition of its own, the default.
  - metrics: `sharplight_kv_preemptions_total` and the prefix-cache metrics of section 2.6.
- Not done: copy-on-write for `n > 1`, host swap.

Tests: `PagedAttentionTests` (Vulkan vs the CPU oracle on shuffled block tables with holes and partial last blocks, decode,
split-K, flash and MLA kernels, f16 / f32 / q8_0 / q4_0), `MultiSequenceTests.Paged_Matches_Independent_Sessions` (greedy parity of a paged decoder with
a pool smaller than slots × ctx against single-sequence sessions), `PagedEngineTests` (admission by blocks, preemption and
recompute, sequences capped by the pool, prompt prefixes shared across concurrent requests) and the existing serving tests
on the block-accounting `FakeBatchDecoder`.

Measured (2026-11-13, RTX PRO 6000 shared with other jobs; `sharplight serve MODEL --ctx 4096 --slots S [--kv-tokens N]`,
`bench/loadgen.py -c 64 --per-worker 6 --ignore-eos`: 64 streams in a closed loop, 384 requests of ~251 prompt tokens and 128
output tokens; VRAM is the server process's allocation from `nvidia-smi`, "at once" the peak of running sequences; raw
results in `bench/results/paged/`):

| model | KV layout | KV tokens | VRAM | at once | agg tok/s | TTFT p50 / p95 ms | ITL mean ms | preemptions |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | fixed, 4 slots | 16K | 2100 MiB | 4 | 2248 | 3355 / 3580 | 1.7 | – |
| | paged, 64 slots | 16K | 2100 MiB | 51 | 7115 | 160 / 761 | 5.9 | 234 |
| | paged, 64 slots | 24K | 2356 MiB | 64 | 9930 | 56 / 288 | 5.7 | 0 |
| | fixed, 16 slots | 64K | 3636 MiB | 16 | 3957 | 1555 / 1637 | 4.0 | – |
| | paged, 64 slots | 64K | 3636 MiB | 64 | 10187 | 40 / 312 | 5.7 | 0 |
| | fixed, 64 slots | 256K | 9780 MiB | 64 | 10498 | 35 / 284 | 5.6 | – |
| Mistral-7B Q4_K_M | fixed, 16 slots | 64K | 12696 MiB | 16 | 893 | 6342 / 9270 | 17.3 | – |
| | paged, 64 slots | 64K | 12678 MiB | 64 | 1976 | 212 / 1593 | 29.5 | 0 |
| | paged, 64 slots | 24K | 7814 MiB | 64 | 2011 | 210 / 1547 | 29.0 | 0 |
| | fixed, 64 slots | 256K | 37254 MiB | 64 | 2065 | 209 / 1570 | 28.2 | – |

Shared system prompt (`--shared-prefix-words 800 --prompt-words 50`: every prompt starts with the same ~800 tokens, 852
tokens on average; Llama-1B):

| KV layout | KV tokens | VRAM | at once (context tokens) | agg tok/s | TTFT p50 / p95 ms | prefix tokens shared |
|---|---|---|---|---|---|---|
| fixed, 16 slots | 64K | 3636 MiB | 16 (15.6K) | 3839 | 1602 / 1756 | – |
| paged, 64 slots | 16K | 2100 MiB | 64 (61.6K) | 11438 | 83 / 154 | 48000 |
| paged, 64 slots | 64K | 3636 MiB | 64 (62.2K) | 11069 | 78 / 146 | 48000 |
| fixed, 64 slots | 256K | 9780 MiB | 64 (62.2K) | 11399 | 38 / 96 | – (per-slot reuse) |

- Concurrency per memory: in the same VRAM the paged cache runs 4x the sequences of the fixed layout (16 → 64 in 3.6 GiB for
  Llama-1B, 12.4 GiB for Mistral; 64 is the slot count, the 64K pool would hold about 170 such sequences) and 2.2-2.6x the
  throughput at c = 64. A 24K pool (a tenth of the fixed 64-slot cache) is enough for 64 such streams: Mistral at 7.8 GiB
  instead of 37 GiB within 3 % of the throughput. With a shared system prompt 64 contexts of ~980 tokens (62K tokens) fit
  in a 16K pool.
- Cost of paging: 1-4 % lower throughput than the fixed layout at the same concurrency (within the run-to-run noise of this
  shared GPU; one table load per 16-row tile).
- An undersized pool degrades gracefully: at 16K (0.65 of what 64 streams need) 51 run at once and newer ones are preempted
  and recomputed (234 preemptions for 384 requests), still 3.2x the 4-slot fixed layout in the same memory. Admission keeps
  up to 64 tokens of growth room per running sequence (at most a quarter of a slot's share of the pool), which cut the
  preemptions at 16K from 850 to 234 and raised throughput from 5230 to 7115 tok/s.
- TTFT with the shared prefix is higher on the paged decoder than on a fixed 64-slot cache whose every slot already holds the
  prefix: a pool sized for the working set evicts idle contexts and maps shared blocks instead of reusing a slot's own copy.

### 2.6 Prefix caching by block content (implemented, the default)

Automatic prefix caching in the sense of vLLM's APC: every full block of a paged cache is named by a hash of its content, a block
that no sequence holds any more keeps its rows until its memory is needed, and a later prompt that starts with the same blocks
attaches them instead of computing them.

Defaults and sizing:

- `LlmModel.CreateBatchDecoder` with more than one slot (or speculation) builds a paged decoder by default: a pool of `slots × ctx`
  tokens (`LlmModel.DefaultKvCacheTokens`, the memory the contiguous cache reserved, so placement and the model host see the same
  footprint as before). The pool is used only where every device that runs the cache ops has their paged forms (`Supports` of the
  transformed nodes, neutral feature name `DeviceFeatures.PagedKv` = `paged_kv`, which `LlmLoadOptions.DisabledFeatures` or
  `SHARPLIGHT_DISABLE_FEATURES=paged_kv` turn off); otherwise, with `kvCacheTokens: 0` / `--kv-tokens 0`, or for one slot without
  speculation (a single-sequence session), the contiguous cache of section 1 remains.
- Hosted chat models (`LlmChatModelLoader`, so `sharplight serve` and Studio): when the model host has to load a model into less memory
  than its footprint (`IPreparedModel.Load(limit)`), a default-sized pool shrinks to fit (to at least one full context plus a block per
  slot, leaving one 256 MiB allocation granule) before layers are offloaded; an explicit `ChatModelOptions.KvCacheTokens` is kept. The
  host takes that path whenever the smallest pool would fit (`IPreparedModel.ShrinkableTo`), with or without a CPU fallback, so
  `sharplight serve MODEL --slots 256 --ctx 2560` fills the free memory with KV blocks the way vLLM's `gpu_memory_utilization` does
  instead of refusing the model (benchmarks.md §105.5: Qwen3-8B-FP8 143,264 tokens, Llama-3.1-8B 111,069, gpt-oss-20b 613,478 on 32 GB).
- `LlmModel.CreateBatchDecoder` itself (no fallback device; #210, benchmarks.md §154): a decoder that would not fit the devices'
  available memory less the reserve (weights, state and the rows-dependent part of the activation estimate, `LlmModel.DecoderNeed`)
  first shrinks a default-sized pool (`kvCacheTokens` null) to the largest that fits, at least one full context plus a block per slot,
  then halves its rows per step (`IBatchDecoder.MaxBatchTokens`, at least 128, the slots' decode rows and a prefix model's block) below
  `LlmModel.BatchTokens`: the window-sized caches hold a step's new rows next to every slot's window, so for Gemma 4 31B 2048-row steps
  cost 1.5 GiB more than 512-row ones. An explicit pool keeps its size. When even the smallest choice does not fit, the decoder asked for
  is compiled (and refused by the planner). Callers that chunk prompts themselves must chunk by the decoder's `MaxBatchTokens`.
- `EngineOptions.PrefixCache` (default on; Sharplight Server's `inference:batching:scheduler:prefixCache`) turns all prefix reuse off.

Hashing and namespaces (`KvBlockHash`):

- Block j's hash is SHA-256, truncated to 128 bits, of block j - 1's hash, the block's token ids and the hashes of the non-text
  content overlapping the block (`GenerationRequest.PromptContent`: image or audio placeholder spans with a content hash, the
  equivalent of vLLM's multimodal hashes). The chain starts at a seed of the request's *cache namespace*: `GenerationRequest.CachePartition`
  (the isolation scope a host sets, e.g. the tenant or space) and `GenerationRequest.CacheSalt` (vLLM's `cache_salt`). Requests of
  different namespaces never produce equal hashes, so they never share blocks, never wait for each other's blocks and never reuse
  each other's slots (no cross-tenant timing side channel). Null partition and salt are one shared namespace, the single-scope default.
  A collision-resistant hash keeps a prompt from being crafted to alias another prompt's blocks within a namespace.
- Hashing runs on the scheduler thread once per prompt at admission (about 1 µs per block) and once per block that fills while decoding.
- The model and its adapters are fixed per engine (one engine per loaded model and pool), so they need no part in the key; per-token
  adapter routing (`SwitchedLora`) is part of the model graph.

Block pool (`KvBlockPool`, `KvBlockCache`):

- Reference counts, a content index `hash → block`, and one free queue: blocks without content first, then *cached* blocks (free,
  content kept) in the order they were released. A sequence releases its blocks last first, so its tail is evicted before its prefix,
  and a system prompt shared by many sequences is released last. `Allocate` takes the head and, for a cached block, drops its hash
  (an eviction). Attaching a cached block takes it out of the queue.
- A block is published (named) only when it is full; a published or shared block is never written again. A truncation into one keeps
  it where the device copies KV rows (`KvBlockCache.CanCopyTail`): the slot's next write first copies the kept rows into a private block
  (`Unshare`, the copy-on-write of forks; `Needed` / `WindowNeeded` count that block), and the published block stays cached. So the same
  prompt sent again after its reply reuses all but its last token from the slot, also when its end lies inside a full block (#743:
  Gemma 3 1B with a 112-token prompt reused 96 tokens before, 111 now). Without row copies the whole block is dropped. A duplicate (the
  same content computed twice) stays private.
- Idle slots keep their contexts as before; evicting one (for blocks) now only moves its blocks to the cached end of the queue.

Engine (`InferenceEngine`):

- Admission: the slot's own context (section 1) or the cached blocks of the prompt, whichever reaches further; the attached blocks
  count as cached prompt tokens (`GenerationUsage.CachedTokens`, `prompt_tokens_details.cached_tokens`). Admission by blocks counts
  only the blocks the prompt must newly take: cached blocks other sequences hold cost nothing (cached free blocks are counted as
  free already).
- Mid-prompt hits: before every prefill chunk the engine attaches blocks published since admission, so a prompt arriving while another
  prompt with the same prefix is still prefilling does not compute the prefix again: the blocks a prefilling prompt will compute are
  registered at its admission, and a later prompt's chunk stops before the first such block of another prompt and attaches it once it
  is published (waits follow admission order, so they cannot cycle), unless computing the blocks itself is cheaper (below). Prefill
  chunks that do not end the prompt end on a block boundary. Attached tokens take no step budget.
- Cost model (`StepCostModel`, internal): the engine fits `step ms ≈ fixed + per-row × rows` to the steps it runs (exponentially
  weighted least squares over the last ~50 steps; steps more than 3x slower than predicted, such as first recordings of a step shape, are
  left out) and times its state copies. Every prefix-cache decision that trades passes for rows is priced with it:
  - wait or recompute: a prompt waits for blocks another prompt is computing only if computing them itself (per-row × rows × running
    requests, since a longer step delays all of them) costs more than the passes it would wait (the owner's remaining passes to the
    point where the two prompts part × the cost of a pass); otherwise it computes them in the same step;
  - recurrent-state snapshots: see below;
  - with a frozen model (tests: `EngineOptions.StepCost`) the decisions are deterministic.
- Several samples of one prompt (`n` > 1 in the chat and completion APIs, which submit n requests, or the same prompt sent twice at
  once): a request whose prompt (tokens, content, namespace) equals one that is still prefilling becomes its follower and computes
  nothing. At the leader's first token the follower forks the leader's context (`IBatchDecoder.ForkKv`: it shares all of the leader's
  KV blocks, including the partly filled last one, and gets a copy of the recurrent state) and samples its own first token from a copy
  of the leader's logits row (so the leader's last prompt row is sampled on the CPU). Copy-on-write: the first slot that writes into a
  block another slot holds copies the block's rows into a new block (`KvBlockCache.Unshare`, `CompiledModel.CopyStateRows` with a row
  count: `vkCmdCopyBuffer` on Vulkan, `cuMemcpyDtoDAsync` on CUDA, memcpy on the CPU and in Metal shared storage); full blocks are never written, so only the last one is ever copied. A follower
  whose leader is cancelled or preempted first computes its prompt itself (attaching what is cached). Needs a device that copies state
  rows and KV caches with one row per token (compressed caches: no forks). Metric: `EngineMetricsSnapshot.ForkedSequences`.
- Preemption: a preempted sequence's blocks are released into the cache; when it resumes, the blocks still cached are attached and
  only the rest is recomputed.
- Speculation: drafts are verified as before; published blocks are full and committed, rollbacks only touch the private last block.
  A draft head's own cache treats attached prefixes as a gap (as for reused prefixes before).
- `GenerationRequest.BypassPrefixCache`: nothing is reused (for requests that need every prompt position computed, e.g. prompt
  log-probabilities, which vLLM also computes without the cache); the request's blocks are still published.

Models with recurrent state (gated delta nets, Mamba, Mamba-2, RWKV, short convolutions; hybrids and pure recurrent models):

- KV rows of the attention layers can be attached, but the recurrent state after a prefix cannot be rebuilt from them. The decoder
  keeps *state snapshots* in spare rows of every recurrent state (`MultiSequence.Transform(..., spareStateRows)`, `[slots + N, ...]`),
  copied with `CompiledModel.CopyStateRows` (CPU: memcpy; Vulkan: `vkCmdCopyBuffer` ordered with the steps; a device without it,
  falls back to no prefix caching for such models; CUDA: `cuMemcpyDtoDAsync` on the segment stream; Metal: a copy in shared storage between command buffers). A snapshot is keyed by the hash of the block it ends with;
  blocks are attached only up to the last block with a snapshot, which is restored into the slot's row.
- In-step snapshots (`Graph.RecurrentSnapshots`): when every op with per-slot state has a snapshot form (CausalConv1d, GatedDeltaRule,
  SelectiveScan, Wkv7, Wkv6; not the compressor ring of compressed caches), the multi-sequence graph takes a snapshots table [U, 2]
  (rows k, spare row) and the recurrent kernels also store the state after a run's first k rows into a spare row while they walk it (the
  chunked delta rule starts such a run with a chunk of k mod 64 rows, so a chunk ends at k). The decoder reserves the row before the step
  (`KvBlockCache.ReserveSnapshot`) and keeps it once the block is published (`IBatchDecoder.SnapshotsInsideSteps`,
  `SequenceInput.StateSnapshotRows`, `SaveKvStateSnapshotAt`): a snapshot inside a prompt chunk then costs neither a pass nor a copy.
  CPU and the Slang kernels (Vulkan, CUDA, Metal); `SHARPLIGHT_STEP_SNAPSHOTS=0` turns it off. Measured in benchmarks.md section 55.
- Where snapshots are taken (bounded memory instead of one per block). Without in-step snapshots a snapshot is the state after a step,
  so a boundary inside a prompt chunk costs that prompt one more pass (the chunk is cut there), while a boundary where the chunk ends
  anyway costs only the copy. The engine therefore prices each candidate boundary b of a chunk with the cost model (with in-step
  snapshots every inner boundary is free and the best one is kept without cutting the chunk): the value is what later prompts save by restoring
  it instead of recomputing from the prompt's previous snapshot (per-row × (b - previous snapshot) × running requests, times the expected
  uses), the cost is the copy plus, unless the cut is free, one pass; the best positive boundary wins, else the chunk is not cut. A cut is
  free when the step budget ends the chunk early anyway and the rest of the prompt needs no more passes from b than from the chunk's end.
  Candidates and their expected uses:
  - the end of the prefix a new prompt shares with a running prompt or a slot's context (one expected use: the second prompt with a
    system prompt leaves the snapshot the third and later ones restore), plus every running prompt that parts from this one exactly there
    and waits for its blocks (each saves its own rows);
  - one block before the last full block of every prompt (a later turn of the same conversation restores the state after most of the
    previous prompt; one block of slack because chat templates render the generation prompt, e.g. an empty thinking block, differently
    once the reply is part of the history), with the learnt rate at which such snapshots were restored ((restored + 1) / (taken + 2),
    counted apart for prompts that continue an earlier prompt themselves and for others, so a load of unrelated prompts stops paying for
    them);
  - every block boundary where a prefill chunk ends because of the step budget, when recomputing from the previous snapshot would cost more
    than two copies (these are free, like vLLM's states at scheduler-step ends; `EngineOptions.StateSnapshotInterval` sets a least
    distance between them, 0 by default).
  - branch snapshots (#1266): inner boundaries of a long prompt at 1/2, 3/4 and 7/8 of the way to its prompt-end boundary (at least two
    blocks apart and past the prefix it shares or attached), for the first later prompt that parts from it inside (A = system prompt +
    schema hint + user part, B = the same without the hint): it restores the last of them before its branch point, so a branch at
    fraction f ≥ 1/2 of the prompt reuses at least 2f - 1 of it where they were taken. They never replace the chunk's best other boundary: a step keeps one state
    inside a chunk, so with in-step snapshots the branch boundary is kept inside and the chunk is cut at the other one (a pass unless the
    budget cuts it there anyway); without, the chunk is cut at the branch boundary first when the other one still pays from there. Their
    expected use is the learnt rate at which branch snapshots were restored, and they are kept as speculative snapshots (replaced only
    by other speculative ones, `SequenceInput.SpeculativeSnapshot` for in-step ones), so they never push out a shared-prefix or prompt-end one. A chunk is planned
    around one only while a speculative snapshot would get a row, and the rate counts every planned one, stored or not (#1284: with
    the rows full of prompt-end snapshots, every prompt of a serving run otherwise took one more pass, TTFT p50 2x).
  Prefixes too short to pay off (a one-block system prompt) are not snapshotted, and a waiting prompt whose rows are cheap recomputes them.
- Capacity: `BatchingEngineOptions.KvStateSnapshots` / `stateSnapshots` (default
  `LlmModel.DefaultStateSnapshots`: as many as fit in half the KV pool's memory or 512 MiB, whichever is more, at least 2 and
  at most two per slot), each the size of one slot's recurrent state (`LlmModel.RecurrentStateBytesPerSlot`, counted in
  `EstimateFootprint`); least recently used first out, and dropped together with their block when the pool evicts it.
- vLLM 0.33 (`mamba_cache_mode="align"`) caches Mamba / GDN state only at multiples of its Mamba block size (aligned to the attention
  page: 544-576 tokens for Qwen3.5-0.8B) at the end of scheduler steps, plus optionally at a shared-prefix junction seen with EAGLE / MTP, and does
  not cache attention-free models (pure Mamba / RWKV). Here the granularity is 16 tokens, junctions are found for every prompt, and pure
  recurrent models are cached the same way. Measured (benchmarks.md sections 48.3, 48.6): higher hit rates than vLLM on shared system
  prompts and conversations; with the cost model (48.6) snapshots and waits no longer cost passes where they do not pay: TTFT p50 with
  the cache is below vLLM's in 6 of 8 rows on the small hybrid model (all but the conversations, 1.16-1.19x) and below the cache-off TTFT
  on shared prompts and RAG (0.24-0.91x); on conversations it stays 1.2-1.3x above the cache-off TTFT (a prompt-end snapshot still costs
  most turns a pass, which the cost model judges worth the recomputation it saves at 16 concurrent chats).

API and hosting:

- OpenAI chat / completions and Anthropic messages: the partition is the request context's scope (`SharplightRequestContext.Scope`), the
  salt the context's `CacheSalt`. The request field `cache_salt` (vLLM's name) is accepted only with
  `SharplightServerOptions.AllowClientCacheSalt` (`sharplight serve --allow-cache-salt`); it is appended to the host's salt, so it can
  narrow sharing but never widen it. Without the option a request carrying it is refused with 400 (`param: cache_salt`), so a client
  never believes it is isolated when it is not. Extensions.AI: `ServingChatClientOptions.CacheSalt` and the per-call property
  `sharplight.cache_salt`.
- Metrics, summed over all namespaces (no namespace or tenant labels): `sharplight_kv_prefix_hit_tokens_total`,
  `sharplight_kv_prefix_shared_blocks_total`, `sharplight_kv_blocks_cached`, `sharplight_kv_block_evictions_total`,
  `sharplight_kv_state_snapshots_total`, besides `sharplight_cached_prompt_tokens_total` and the lookups / hits counters
  (`EngineMetricsSnapshot.SharedPrefixTokens`, `SharedPrefixBlocks`, `KvBlocksCached`, `KvBlocksEvicted`, `StateSnapshots`).

What a host such as Sharplight Server passes (one request = one namespace):

- The namespace: `SharplightRequestContext.Scope` = the space (tenant) id, from authentication, never from the request body; optionally
  `SharplightRequestContext.CacheSalt` for a finer split (per user, per data classification). Keep `AllowClientCacheSalt` off unless a
  deployment wants client-chosen salts.
- KV caching on: nothing to set (paged + prefix caching is the default); size the pool with `ChatModelOptions.KvCacheTokens` when the
  default (`slots × ctx`) is not what the replica should hold, and keep `EngineOptions.PrefixCache` on.
- Routing affinity: a prefix cache is per engine (per replica and model), so a router should send requests that share a prefix to
  the same replica: key = (model, scope, salt, a hash of the start of the rendered prompt, e.g. the system prompt or the first 1-2 KB of
  the conversation), consistent hashing over the replicas, with a load bound. A conversation id works as well for multi-turn chats.
  The key must include the scope so that one tenant's prefixes never steer another tenant's routing.
- Warm-up requests (#650): a prefix is reused only if the warm-up rendered the same tokens. A JSON `response_format` /
  `output_format` appends its instruction and the whole schema to the system prompt by default, so a warm-up must send the same
  `response_format` as the real requests, or both set `"response_format_hint": false` (then the format changes nothing in the prompt
  and only the grammar enforces it; docs/api-overview.md "JSON response formats and the prompt"). Measured by a customer: the hint
  added 62 tokens (1329 vs 1267), a warm-up without the format matched only 1232 tokens of the real prompt, and the 97 recomputed
  tokens took TTFT from 0.9 to 3.4 s.

Step shapes prepared at start-up: a provider that records command buffers per step shape (Vulkan: one recording per binding of the
token, run and logits-row counts, 1-50 ms each, the first ones slowest) would record every batch size's decode step the first time it
occurs, inside the first round of a load. `InferenceEngine` therefore prepares the decode steps of 1 to `slots` sequences when it starts
(`IBatchDecoder.PrepareDecodeSteps`, `CompiledModel.Prepare`, `ICompiledSegment.Prepare`; `EngineOptions.PrepareDecodeSteps`, default on;
`InferenceEngine.PrepareTime`). Mixed decode and prefill steps take arbitrary row counts and are still recorded when first met (and kept,
least recently used first out, 256 per segment). Measured in benchmarks.md section 48.6.

Tests: `PrefixCacheTests` (Serving: blocks outlive their slot, namespaces of partition and salt, content keys, bypass, concurrent prompts
waiting for each other's blocks instead of computing the prefix twice where rows are costly and recomputing it where a pass is costlier,
preempted contexts reattached, tail-first eviction, published blocks never rewritten, recurrent models restoring snapshots for shared
prefixes, the next turn of a conversation and chunk ends, skipping snapshots that cost a pass when recomputing is cheaper, none without
snapshots, samples of one prompt forking it copy-on-write with and without recurrent state, followers computing their prompt when the
leader is cancelled, in-step snapshots costing no pass), `CachePartitionTests`, `MultiTenantApiTests.AClientCacheSaltIsRefusedUnlessTheServerAllowsIt`,
`ServingChatClientTests.TheCacheSaltNarrowsSharingWithinAPartition`, and `PrefixCacheParityTests` (Families: greedy output with the cache
on equals the cache off for shared prefixes, sequential and concurrent, on CPU and Vulkan or CUDA (`SHARPLIGHT_TEST_PROVIDER=cuda`), for attention-only, gated delta net, Mamba,
Mamba-2, short-convolution and RWKV-7 tiny models and for Qwen3.5-0.8B and Qwen3-0.6B, and three samples of one prompt forking it), and
`StepStateSnapshotTests` (Families: a state kept inside a step at 48 or 112 rows, restored in another slot, continues like the whole
prompt, for every recurrent op on CPU and GPU and for Qwen3.5-0.8B with f32 and bf16 state on the chunked delta rule).

### 2.7 Image and audio prompts in the batched engine (implemented)

Vision-language and audio-language requests run on the same engine, decoder and KV pool as text requests: they are batched with them,
admitted by blocks, preempted and recomputed, prefix-cached and speculated like any other sequence.

Decoder (`IBatchDecoder`):

- `LlmModel.CreateBatchDecoder(..., mediaInput: true)` compiles the `decode_multimodal` graph (token ids, an embeddings input
  `[T, H·(1 + DeepStack layers)]` and its row mask, the media weight mask of models with visual experts) instead of `decode`; text rows
  get zero rows and mask 0, which leaves their input exactly the token embedding. `IBatchDecoder.EmbeddingWidth` (0 for token-only
  decoders), `PositionAxes`, `TextPositionAxes`.
- `SequenceInput` gains `Embeddings` (runs of rows of the input filled from encoder rows, `EmbeddingRun`, no copy of the encoder output),
  `Positions` (explicit rope position ids `[rows, axes]`, M-RoPE / XD-RoPE prompts), `PositionOffset` (rope position minus cache position
  of rows after an M-RoPE prompt, vLLM's `mrope_position_delta`) and `MediaWeights`. `MultiSequenceDecoder` packs them into the step's
  inputs next to the token ids (cache rows stay at their cache positions; only the rope positions differ); `SessionBatchDecoder` feeds
  such inputs to its session as a `MultimodalPrompt`.

Requests (`GenerationRequest`):

- `PromptMedia`: `PromptMedia(start, MediaContent)` per image or audio clip; the content has a hash, a row count and an `IMediaEncoder`.
  `ImagePrompts` (over a `VisionEncoder`) builds image requests from a prompt with one placeholder per image: it runs the architecture's
  prompt assembly (`IMultimodalArchitecture`), hashes the preprocessed pixels (128 bits of SHA-256 over the patches, grid and layout) and
  sets `PromptPositions` / `NextPosition` / `PromptMediaWeights`. `EncodedMedia` carries rows computed elsewhere (the audio tower of an
  audio-language model, a caller's encoder).
- The engine validates the media (inside the prompt, not overlapping, rows of the decoder's width) and builds a `PromptLayout` per
  request: it turns every input of the sequence (prompt chunks, recomputation after preemption, decode and verification rows) into the
  decoder's form by cache position, so preemption, prefix reuse and speculation need no special cases.

Encoder stage and caches:

- Before each step the engine collects the media that the next prompt (or recomputation) chunk of each sequence can reach and that
  have no rows yet, takes their rows from the encoder-output cache (`EngineOptions.MediaCacheBytes`, 256 MiB by default, LRU by content
  hash) or encodes them: one `IMediaEncoder.Encode` call per encoder for all requests of the step, each distinct content once, up to
  `EngineOptions.MediaEncodeRowsPerStep` rows (default the step budget; at least one content). A chunk stops before media whose rows are
  not there yet (at a block boundary where it can). An encoder failure ends the requests that need the content, not the engine.
- Prefix cache: the media hashes are part of the block hashes (`PromptContentKey`, section 2.6), so a prompt whose blocks up to and past
  an image are cached attaches them at admission: the image is neither encoded (the encoder stage never reaches rows inside attached
  blocks) nor prefilled. The per-slot prefix reuse and the n > 1 forks compare the same content keys.
- Metrics: `EngineMetricsSnapshot.MediaEncoded`, `MediaCacheHits`, `MediaEncodeTime`.

Speculation: the verification rows of an M-RoPE sequence carry its position offset. `ISpeculator.SetLayout` hands a draft head the
sequence's layout; `MtpSpeculator` applies it to the head's rows (the target rows' positions, and for a row whose successor is an image
or audio row that row's embedding, through the head's `mtp_draft_multimodal` graph, built next to `mtp_draft` for models with a vision or
audio tower). N-gram speculation needs nothing. `BlockDraftSpeculator` does not apply layouts yet (its drafts are only less often accepted
on M-RoPE prompts; verification keeps the output exact).

Hosting: `ChatModelOptions.RgbImage` (default on) loads a model with a vision tower with the media decoder and its vision encoder
(`LlmChatModelLoader`; `LlmModel.EstimateFootprint(..., mediaInput: true)` and `EstimateVisionFootprint` count both in the residency
budget), and `ModelService` accepts image parts (decoded by `ModelServiceOptions.ImageDecoder`; the hosting loader and Studio decode
PNG, JPEG and the other common formats), so the OpenAI `image_url` and Anthropic `image` inputs and Studio's image chats run batched.

Tests: `BatchedMultimodalTests` (Vision: image and text requests decoded together equal the single-session path, and a repeated image
prompt is served from the prefix cache without encoding, for tiny Qwen2-VL, Qwen2.5-VL, Qwen3-VL-MoE and GLM-4V checkpoints, Qwen3-VL-2B,
Qwen3.5-0.8B and GLM-OCR, CPU and Vulkan; GLM-OCR's MTP head speculating on image prompts with identical output),
`AudioLanguageBatchedTests` (Speech: Qwen3-ASR prompts with audio rows, batched, equal the recognizer's session path),
`MultimodalEngineTests` (Serving: layout, positions, encoder stage, cache hits, preemption and validation on the fake decoder).

### 2.8 Window-sized caches for sliding-window layers (implemented, the default)

Models that alternate full and sliding-window attention (gpt-oss: 12 of 24 layers attend to the last 128 keys; Gemma 2-4, Cohere2,
Granite SWA, Mistral-style windows) do not need every position in the window layers' caches. With the paged cache,
`MultiSequence.WindowedCaches` finds the caches only sliding-window attention reads (every `CachedAttention` of the cache causal, with the
same `window`, without chunks or a selection) and `MultiSequence.Transform(..., windowRows)` gives them a pool of their own, addressed
through a second block table (`InputRole.KvWindowBlockTable`, input `kv_window_block_table`). The kernels are the paged forms already
used (only the table and the cache's row count differ), so CPU, Vulkan, CUDA and Metal run them unchanged.

- `KvWindowBlocks` (inside `KvBlockCache`) keeps, per slot, the blocks a query at the slot's next position reads (the last `window`
  positions) plus a margin (`KvWindowBlocks.Margin`) so the slot can be cut back below its length at its last step. A step first trims
  every slot (after the engine has published the blocks the previous step filled), then grows the slots it feeds. Entries of blocks a
  slot no longer holds name block 0 (the kernels never read them: they lie before every query's window).
- Prefix caching: a full window block is published under the hash of the main block at its index, so when it leaves the window it stays
  cached (evictable, least recently released first) like main blocks. `Find` / `Attach` take a run of cached blocks only up to a boundary
  whose window blocks (the last `window` positions before it) are held by the slot or cached; the window blocks before them are not
  attached.
- Forks share the held window blocks (copy-on-write of the partly filled one, through the window caches' own row copies); followers share
  a leader's prefix only as far as the leader still holds its window; `Truncate` to a length whose window was already trimmed starts the
  slot over (length 0); preemption recomputes as before.
- Margin: rejected drafts of the step just run never need one (a slot's window blocks are trimmed at the start of its next step, from the
  length before the drafts), so target decoders take 0 without drafts and 64 positions (`MultiSequenceDecoder.WindowKvMargin`,
  `WindowKvMarginFor`) with `draftTokens`; draft-head decoders, which chain draft steps and roll back over several of them, keep 64.
  Without a margin, a new prompt that leaves the slot's context before its last step starts the slot over and attaches the cached
  blocks again (#247).
- Size: `KvWindowBlocks.PoolBlocks` = slots × (ceil((window + margin) / block) + 3) + one step's rows, so by default the window pool
  never runs out and admission, preemption and the block gauges stay those of the main pool. The feature is used when that is smaller
  than the main pool (`MultiSequenceDecoder.WindowCacheRows`). `EstimateFootprint` and `KvBytesPerToken` count the window caches at that
  fixed size, so hosted models fit more context in the same memory.
- Below the worst case (#366): `CreateBatchDecoder(..., windowSlots: n)` / `EstimateFootprint(..., windowSlots: n)` /
  `ChatModelOptions.KvWindowSlots` / hosting `KvWindowSlots` size the pool for n slots' windows (`PoolBlocks(n, ...)`, at least 1, at most
  the slots; `FitDecoder` / `DecoderNeed` use the same n). Gemma 4 31B with 8 slots and 2048 rows per step: each window ring is ~0.85 GiB,
  so `KvWindowSlots = 2` saves ~5 GiB. The pool can then run out, so the decoder reports window gauges (`IBatchDecoder.KvWindowBlocksTotal`,
  `KvWindowBlocksFree` and `KvWindowBlocksNeeded(slot, tokens)`, both counted after the trim the next step does first, `KvWindowBlocksReleasable`
  and `KvWindowSlotBlocks` = one slot's share), and the engine uses them next to the main gauges:
  admission (`HasKvRoomFor`: each running sequence and the new one counts min(its blocks at prompt + MaxTokens + 1, a slot's share),
  under either `KvAdmission` policy, plus one step's rows, against the pool's total; idle slots are evicted when needed), the step budget (`StepBudget.WindowBlocks`: decode, chunked prefill and
  replay rows via `KvRoom`, and attaching cached blocks only with a slot's share left), `EnsureKvBlocksForDecode` (evicts idle slots, then
  preempts the newest sequence, holding blocks of the pool that is short). `MultiSequenceDecoder.GrowBlocksForStep` throws when a step
  needs more window blocks than are free; the engine never schedules one. More sequences than n then run at once only while some of them
  are shorter than a window. Draft-head decoders keep a full-size pool (their steps are not budgeted by the engine). `BatchBench
  --window-slots n` steps the decoder without the engine, so only up to n long sequences run there (`--engine N` runs N chats through
  the engine). Measured on Gemma 4 31B Q4_K_M, RTX 4090 (benchmarks.md section 195): ~800 MiB of device memory per window slot (estimate 838 MiB),
  decode unchanged. 8 slots × 8K load on 24 GB only with `KvWindowSlots` ≤ 2. Engine output is token-identical to full-length caches under
  the same batching. Long prompts run n at a time (8 slots with n = 2 decode like a 2-slot decoder). Short prompts that will grow past the window
  count as a full share from the start (#381): counted by their current blocks they were admitted 3-4 at a time and then preempted as they
  crossed the window (183 preemptions for 8 × (512 + 1024), 60.6 tok/s); now n run at a time, 0 preemptions, 80.1 tok/s like a 2-slot
  decoder. The window-pool branch of `EnsureKvBlocksForDecode` stays as a safety net (forks, speculative drafts).
- `DeviceFeatures.WindowKv` = `window_kv` (`LlmLoadOptions.DisabledFeatures`, `SHARPLIGHT_DISABLE_FEATURES=window_kv`) turns it off.
- One-slot serving (#714): hosts (`LlmChatModelLoader`: `serve --slots 1`, Studio, the CLI's chat REPL, the C API) run a one-slot engine on a
  one-slot multi-sequence decoder (`CreateBatchDecoder(..., singleSlotSession: false)`, paged pool of one context; `EstimateFootprint`'s
  internal overload with the same flag), not on a `SessionBatchDecoder`, unless prefix caching is off (`EngineOptions.PrefixCache`) — the
  session can only continue its whole context (prompt and reply), so a shared system prompt, the same prompt again or a template that drops
  the last turn's thinking was prefilled from scratch every time (Gemma 4 12B on an M6: 15-16 s TTFT for every request). `PrecompileOptions.Slots`
  = 1 compiles that decoder too. Library callers of the public `CreateBatchDecoder(1)` still get the session (tests use it as the reference).
- Kept windows (#714): the window pool evicts plain cached blocks least recently released first, so the window blocks before a shared
  prefix's end, which leave a slot's window early, were gone after a reply longer than the window plus the pool's spare step rows. The
  engine marks the window blocks of block boundaries a later prompt is likely to continue from (`IBatchDecoder.KeepKvWindow`): the end of
  the prefix a prompt shares with known contexts (`SharedBlocks`), the end of the prefix it reused or attached, and its own last two full
  blocks (a conversation's next turn), once the slot reaches them (`EngineSequence.WindowKeeps`). Marked blocks wait in a second free queue
  of the window pool (`KvBlockPool.Keep`) that is evicted only when the first is empty, so they change no gauge. The first
  request that diverges after a long reply still recomputes the shared prefix (nothing marked it yet); the following ones attach it
  (`WindowKvCacheTests.OneSlot_SharedPrefix_*`).
  Kept blocks need room of their own (#745): a one-slot pool of one live window plus one step's rows has only those rows to spare (Gemma 4
  on Metal: 67 + 32 = 99 blocks), and the kept blocks of a prefix end are about a window (~64 blocks), so they were evicted during every
  reply longer than the window plus the step rows (`cached_tokens` 0 on every request, benchmarks §296). The one-slot decoder's pool therefore holds one
  kept window beside its live one (`KvWindowBlocks.KeptWindowsFor`, counted by `WindowCacheRows`, so `EstimateFootprint` / `FitDecoder`
  include it; the load log says "2 full windows"); it costs one window of the sliding layers' KV, far less than a context. Pools of several
  slots keep blocks in idle slots' windows and get none; a pool sized below its slots (`windowSlots`) stays as asked. Measured on
  Metal (Gemma 4 12B QAT, 166 instead of 99 blocks, benchmarks §296 / #755): requests after a 1.4K-token reply attach the 2544-token
  prefix (TTFT 6.0 → 0.6-0.8 s), a second round attaches each prompt's own end, decode unchanged, +178 MiB of the 7.3 GiB load.
- Branches inside a prompt (#1259): a later prompt that shares only the start of a prompt (the same request without the schema hint
  appended to its system text, an edited message) needs the window blocks at that earlier boundary, which the explicit keeps above do not
  cover. They were plain cached blocks that left the slot's window during the prompt, so during a long reply they were evicted before the
  kept windows of earlier requests (Gemma 4 12B on Metal, one slot: 0 cached tokens after a 269-token reply, the whole prompt recomputed).
  `KvBlockPool` now has three eviction tiers: unmarked blocks (the replies'), plainly kept blocks and firmly kept ones. The engine marks
  the window blocks of every block boundary of a prompt plainly as the slot passes them (`EngineSequence.PromptWindowsKept`,
  `KeepKvWindow(..., firm: false)`), the boundaries above firmly, and on every admission turns the firm marks of free blocks into plain
  ones (`IBatchDecoder.LoosenKeptKvWindows`, `KvBlockPool.Loosen`): the windows earlier requests kept rank below those of the prompts
  admitted after them, still above every reply. A branch then attaches the longest prefix whose window survived (`KvBlockCache.Find`
  checks the window only at the end of the run), the shared prefix when the pool holds it. The one-slot pool (two windows plus one step's
  rows) has about a window plus a step's rows free beside the live window, so after a reply longer than the window it covers branches up to
  about one step's rows before the prompt's end (Gemma 4 on Metal: 512), more after shorter replies; pools of several slots keep more in idle
  slots' windows (`WindowKvCacheTests.BranchInsideThePrompt_*`,
  `WindowKvParityTests.OneSlot_BranchInsideThePromptAfterALongReply_*`: tiny Gemma 4 / Cohere2 MoE, the cold run's tokens). Models with
  recurrent state only restore at snapshots (shared-prefix ends and prompt ends), so their first branch inside a prompt still recomputes it.
- Single-sequence sessions (`LlmModel.CreateSession`: the CLI's one-shot runs; hosts with prefix caching off): when the decode graph has window-sized caches,
  the session compiles the one-slot paged form of the graph (`SessionKvLayout`) with fixed block tables: the full caches map position p to
  row p (identity table over the context's blocks), the window caches map block b to block b mod R of a ring of R blocks,
  R = ceil((window + rows per pass − 1) / block) + 1, every position one pass reads or writes (the window before its first row and its
  own rows), so the ring never overwrites a row a query of the pass can still see. Used where the ring at most halves the window
  layers' caches (the one-slot paged form costs ~2 % of a CUDA decode step against the contiguous cache). The session only appends (no truncation), so the
  results are those of the paged form with full-length caches bit for bit (`SessionWindowKvTests`). Gemma 4 31B Q4_K_M at 32K: 21.1 GiB
  of weights and state instead of 44.8 GiB (50 window layers at 2,064 ring rows instead of 32,768), and 128K fits a 32 GB card (28.2 GiB
  with f16 caches, 23.2 GiB with q8_0); benchmarks.md section 77. `EstimateFootprint(slots: 1)` and the automatic rows per pass count the
  ring. Fallbacks: the plain graph (a row per position everywhere) when `window_kv` or `paged_kv` is disabled, for encoder-decoder graphs,
  graphs without a multi-sequence form, or devices without the paged kernels.
- Tests: `WindowKvCacheTests` (Serving.Tests: the fake decoder checks every query's window rows through the window table, with prefix
  hits, forks, preemption and drafts, also with a window pool below the worst case: `windowPoolBlocks`) and `WindowKvParityTests`
  (Families.Tests: tiny Cohere2 / Gemma 4 MoE with 8-key windows decode token-identically with and without the feature on CPU, Vulkan and
  CUDA, also six concurrent sequences on four slots with a one-slot window pool); `DecoderFitTests.WindowSlots_SizeTheWindowPool`. Measured in benchmarks.md section 60.

## 3. Steps

1. Done: quantised KV in the contiguous layout (independent of paging): Q8_0 and Q4_0 `CacheWrite` + `CachedAttention` for
   CPU and Vulkan, `LlmLoadOptions.KvCacheType` / `--kv-type`, footprint estimate from the state types.
2. Done: paged ops (`kv_block_table` input, paged `CacheWrite` / `CachedAttention` on CPU and Vulkan, all attention kernels).
3. Done: `KvBlockPool` + dynamic allocation + admission by blocks + preemption by recompute; `IBatchDecoder` gains
   `KvBlocksFree` / `KvBlockSize` and per-sequence block management (`Truncate`, `Reset` release blocks); `--kv-tokens`.
4. Done: prefix sharing between slots, first by comparing slot contexts, then by block content hashes with an LRU of cached blocks,
   cache namespaces and recurrent-state snapshots (2.6); paged KV and prefix caching on by default.
   Open: `n > 1` sharing with copy-on-write.
5. Optional: host swap.

## 4. Testing and acceptance

- Op level: paged vs contiguous attention on random tables (holes, shuffled blocks, partial last block), CPU vs Vulkan,
  for F16 and Q8_0; quantised vs F16 within a tolerance per format.
- Model level: `MultiSequenceTests` parity (paged decoder vs single-sequence session) across architectures; perplexity delta
  on a fixed text for Q8_0 / Q4_0 KV (Llama-1B, Qwen3-0.6B, the 27B).
- Engine level (fake decoder with a block budget): admission by blocks, preemption order and recompute correctness,
  prefix hits across concurrent requests, rollback releasing blocks.
- Serving: `bench/loadgen.py` at c = 64 with 512-token contexts and with a shared 1k-token system prompt; acceptance is more
  concurrent sequences per GiB of KV and lower TTFT for shared prefixes at unchanged ITL. `/metrics` already reports
  `kv_capacity_tokens`, `kv_tokens`, `kv_active_tokens`, `kv_utilization`; paging adds block counts and prefix hits.
