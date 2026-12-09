# KV cache: paged blocks, quantised storage

Status: quantised KV storage (section 2.4) and the paged-attention ops (section 2.1) are in the open packages, with window-sized caches
for single-sequence sessions (section 2.8). The paged block pool, cross-request prefix sharing, admission by blocks, preemption and
the batching engine that drives them are Sharplight Server features since #1947 (see "What moved to Sharplight Server" at the end).
The contiguous cache and its limits are described first (the fallback where the devices lack the paged kernels, or with
`--kv-tokens 0`), then the paged ops and the storage formats. The engine-facing contract is `IBatchDecoder`.

The open packages' default engine is the sequential engine (#1946): each request runs on a single-sequence session of the model. A
session keeps its own context and reuses it for a next turn that continues it (`GenerationUsage.CachedTokens`); sessions of one engine
(`MaxConcurrentRequests` > 1) never share KV blocks.


## 1. Contiguous cache (the fallback)

- `MultiSequence.Transform` keeps every KV state at its single-sequence shape `[Ctx, heads, head_dim]` and compiles it with
  `Ctx = slots × per-slot context`. Slot `s` owns rows `[s·C, (s+1)·C)`. `CacheWrite` scatters new rows through the
  `SequenceRows` table, `CachedAttention` reads each run's rows up to the query position.
- Memory is reserved for the worst case: every slot can hold a full context, whether its request uses 50 tokens or 4000.
  With 64 slots × 4096 tokens the Llama-1B cache alone is 64 × 4096 × 16 layers × 2 × 512 × 2 bytes = 8 GiB, of which typical
  chat traffic touches a few percent. Slots, not memory, limit concurrency.
- Prefix reuse in the open engine is per session: a finished session keeps its tokens, and a next request whose prompt starts with them
  skips the shared part (`GenerationUsage.CachedTokens`), when both requests have the same cache namespace (partition and salt) and the
  same non-text content up to that point. Sessions do not share their caches with each other; with several sessions a request runs on
  the idle one whose context holds most of its prompt (#2320; among equals the one with the shortest context). A session drops the end
  of its context and keeps the start it shares with the new prompt (#2345, `InferenceSession.Truncate`): the same prompt again
  (regenerate), another conversation with the same system message, or a turn whose template renders the previous answer differently
  from what was generated (reasoning stripped, other end tokens) compute only what follows the common start. Nothing is copied: the
  caches are addressed by position, so the next pass overwrites the dropped rows before a query can read them, and the result is
  bit for bit that of a context which never held them. This holds where the graph's state is KV caches with a row per position, written
  by `CacheWrite` and read by causal `CachedAttention` (`InferenceSession.TruncatesExactly`). Elsewhere the prompt must continue the whole
  context, or the session starts over: recurrent state (Mamba, RWKV, gated delta nets, causal convolutions), compressed or pooled caches,
  chunked or selecting attention and key indexers, bidirectional runs, encoder-decoder models, and sessions that wrap their cache
  positions. With window-sized caches (section 2.3, `SessionKvLayout`) a cut is kept while the ring still holds the keys the window before
  it sees: position q survives until position q + ring is written, so the context may have grown ring − window rows past the cut
  (about one pass: `MaxBatchTokens` rows) since its last reset; a longer answer dropped this way starts the prompt over. A request that
  generates computes at least its last prompt token (for the logits; the sequential engine runs that row as a step of its own for greedy
  and seeded requests even when nothing is cached, so a repeated request takes the same one-row kernels as the first, #2725); a warm-up (`GenerationRequest.PromptOnly`,
  `ModelService.WarmUpAsync`) needs none, so a repeated one finds its whole prefix cached. `IBatchDecoder.Truncate` may keep less than
  asked, and the engine continues from `Length`.
- Storage is `LlmLoadOptions.KvCacheType` / `AdapterOptions.KvCacheType`: F16 (default), F32, Q8_0 or Q4_0 (section 2.4),
  on the CPU and on Vulkan.
- Recurrent state (Mamba, RWKV, gated delta nets, conv) has a leading `[S]` slot dimension and is small and fixed; it is not
  part of this design.


## 2. Design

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
A backend or device without them keeps the contiguous layout: the decoder falls back and reports
`IBatchDecoder.Paged = false`. Neutral feature name: `paged-kv`, switchable off per device
and per compile like the other device features, with the contiguous path as the always-available fallback.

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
then vLLM's FP8 cache holds the values' own E4M3 codes, and so does `f8e4m3`) or calibrated (#1975: the importer records them per layer
as `general.kv_cache_k_scales` / `general.kv_cache_v_scales`, and the caches hold E4M3 codes of x / scale, as vLLM's; per-head scales,
compressed-tensors' `strategy: attn_head`, as each layer's largest head scale, #1979 — what a per-tensor calibration of the same
activations gives, so no head saturates and the smaller heads only lose range at the subnormal end; vLLM applies per-head scales only in
its Flash Attention backend; on an 8B attn_head checkpoint, emulated true per-head scales are no closer to f16 than the maximum,
benchmarks/2033.md), else (non-positive or non-finite scales, two different scales for one layer, or a package converted before
#1975 that did not record them) as `f8e4m3_b32`, when the load sets no KV cache type (`LlmLoadOptions.KvCacheType` null, hosting `kvCacheType`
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


### 2.8 Window-sized caches for sliding-window layers (implemented, the default)

Models that alternate full and sliding-window attention (gpt-oss: 12 of 24 layers attend to the last 128 keys; Gemma 2-4, Cohere2,
Granite SWA, Mistral-style windows) do not need every position in the window layers' caches. With the paged cache,
`MultiSequence.WindowedCaches` finds the caches only sliding-window attention reads (every `CachedAttention` of the cache causal, with the
same `window`, without chunks or a selection) and `MultiSequence.Transform(..., windowRows)` gives them a pool of their own, addressed
through a second block table (`InputRole.KvWindowBlockTable`, input `kv_window_block_table`). The kernels are the paged forms already
used (only the table and the cache's row count differ), so CPU, Vulkan, CUDA and Metal run them unchanged. The block bookkeeping of that
pool (trimming, the margin, sharing of window blocks between sequences, sizing with `windowSlots`) belongs to the batching engine
(Sharplight Server); `PagedKvLayout` is the open sizing helper.

- Single-sequence sessions (`LlmModel.CreateSession`: the CLI's one-shot runs, and every session of the open sequential engine): when the decode graph has window-sized caches,
  the session compiles the one-slot paged form of the graph (`SessionKvLayout`) with fixed block tables: the full caches map position p to
  row p (identity table over the context's blocks), the window caches map block b to block b mod R of a ring of R blocks,
  R = ceil((window + rows per pass − 1) / block) + 1, every position one pass reads or writes (the window before its first row and its
  own rows), so the ring never overwrites a row a query of the pass can still see. Used where the ring at most halves the window
  layers' caches (the one-slot paged form costs ~2 % of a CUDA decode step against the contiguous cache). An appending session's
  results are those of the paged form with full-length caches bit for bit (`SessionWindowKvTests`); dropping the end of the context
  (section 1, #2345) is kept only while the ring holds the keys before the cut, else the session starts over (`SessionTruncateTests`). Gemma 4 31B Q4_K_M at 32K: 21.1 GiB
  of weights and state instead of 44.8 GiB (50 window layers at 2,064 ring rows instead of 32,768), and 128K fits a 32 GB card (28.2 GiB
  with f16 caches, 23.2 GiB with q8_0); benchmarks.md section 77. `EstimateFootprint(slots: 1)` and the automatic rows per pass count the
  ring. Fallbacks: the plain graph (a row per position everywhere) when `window_kv` or `paged_kv` is disabled, for encoder-decoder graphs,
  graphs without a multi-sequence form, or devices without the paged kernels.

## 3. What moved to Sharplight Server (#1947)

The batching engine is built on top of the open ops and `IBatchDecoder`, and lives in Sharplight Server (commercial, private repository);
its design notes (block manager, prefix caching by block content, preemption, snapshots of recurrent state, media prompts in the batched
engine, the window pool's bookkeeping, tests and measurements) are in that repository's docs. This page used to describe them in sections
2.2, 2.3, 2.5, 2.6 and 2.7. The code remains in this repository's git history before #1947 and in the published 0.6 alpha packages
(MIT license). What the open code still provides:

- the paged `CacheWrite` / `CachedAttention` ops, the `block_table` and `kv_window_block_table` inputs and `MultiSequence.Transform`;
- `LlmModel.PlanBatchDecoder` (a `MultiSequenceDecoderSpec`), `MultiSequenceCompilation.Compile` and `PagedKvLayout`, with which an
  engine compiles and sizes a paged decoder;
- `IBatchDecoder`, `SequenceInput`, `EngineSequence`, `EngineSlot`, `EngineMetrics`;
- the open decoders' fallbacks: a contiguous cache and the single-sequence session.

## 4. Testing

- Op level: paged vs contiguous attention on random tables (holes, shuffled blocks, partial last block), CPU vs Vulkan,
  for F16 and Q8_0; quantised vs F16 within a tolerance per format.
- Model level: `MultiSequenceTests` parity (paged decoder vs single-sequence session) across architectures; perplexity delta
  on a fixed text for Q8_0 / Q4_0 KV (Llama-1B, Qwen3-0.6B, the 27B); `SessionWindowKvTests` for the single-sequence window rings.
