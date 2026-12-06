# Roadmap

> **Note (2026-11-26):** open work from this document has been moved to the project issue board as backlog issues
> (performance rounds, feature waves, Studio/platform tracks and the "Other" items). The board is the authoritative
> list of planned work; this document stays as technical context (goals, measurements and the history of the
> benchmark rounds) and is updated as rounds complete.

Goals: run every architecture llama.cpp supports, match or beat llama.cpp and vLLM on the same hardware, and cover the
full ONNX operator set. Optimizations stay generic (op and kernel selection, not per model); hardware paths are device
features with a fallback and a disable switch; anything consumers see goes through the provider abstraction.

> **Note (2026-12-06, #1947):** the dynamic / continuous-batching engine (`InferenceEngine`, step pricing, wave hold, latency-bounded
> steps, micro-batches), the cross-request paged KV block / prefix cache and speculative decoding (MTP and n-gram drafts) are features of
> Sharplight Server (commercial, private repository) and no longer part of this repository. Roadmap items and benchmark rounds below that
> concern them (serving against vLLM, ITL tails, speculation, decode micro-batches) are history here; their open work is tracked in the
> Sharplight Server repository. The open engine serves one request at a time per session (docs/api-overview.md, section 3).

Numbers below refer to sections of [benchmarks.md](benchmarks.md).

## In progress

- **Remaining gaps to vLLM (§329 / §333, #1020 / #1021, 2026-12-03)**: re-measured on current main, the dense / MXFP4 8B-20B models serve at
  0.92-1.05x (prefill 0.97-1.23x, decode 1.08-1.28x), NVFP4 at 16 streams 1.17-1.34x (single-stream decode 1.5-2.4x). Open, each named by
  kernel: NVFP4 at 64 streams (dense ModelOpt 0.89x, MoE 0.91x) and NVFP4 prefill (0.68-0.78x at 2,048-8,192 tokens) — the FP4 prompt GEMM
  (#1106) and the FP4 MoE expert GEMMs (#1107); Qwen3.8-27B-FP8 0.98 / 0.94 / 0.86 / 0.93x at 1 / 4 / 16 / 64 streams (was 0.69-0.82) — the
  chunked delta rule in prompt steps (#1108) and the FP8 GEMMs at 16 decode rows (#1109, also Qwen3-8B-FP8's 0.92x at 16); NVFP4 batch
  invariance (#1110); the ITL p99 tail (2-8x vLLM's, the price of a third of its TTFT, #1024), FP8 KV like vLLM (#1023), no comparison on Ada (#1025).
- **Prefill against vLLM on identical weights** (§38-§40, same HF bf16 / FP8 checkpoints on both sides): prompts prefill in
  passes of up to 2048 rows and the server prefills a prompt in whole passes; round 4 (§39) added a grouped tile order for
  large-weight GEMMs, a dual bf16 gate / up GEMM and a register softmax in the prefill attention; round 5 (§40) converts bf16
  weights after the MMAs instead of at the fetch (bf16 GEMMs +10-14 %) and lets the dual GEMM store the down projection's f16
  input. pp2048 is now at 1.02x (Qwen3-0.6B), 1.02x (Llama-1B), 0.90x (Qwen3-8B bf16) and 0.74x (FP8) of
  vLLM; pp8192 at 0.91x / 0.93x / 0.89x / 0.74x (same statistic on both sides, median of 5: pp2048 1.05x / 0.98x / 0.87x /
  0.72x; GGUF against llama.cpp 1.65x / 1.02x / 0.93x for Qwen3-0.6B Q8_0 / Llama-1B Q8_0 / Qwen3-8B Q4_K_M, §40.9). Decode is level.
  Round 6 (§42): per-model gap table with the identical procedure (Qwen3-8B bf16 0.87-0.89x, Llama-3.1-8B bf16 0.86-0.89x,
  Qwen3-8B-FP8 0.71-0.74x of vLLM; Llama-3.1-8B Q4_K_M 0.91x → 0.97x and Qwen3.8-27B Q8_0 0.94-1.00x of llama.cpp; decode
  1.00-1.05x); the dual gate / up GEMM now serves quantized weights; stream-K in one launch was built and measured (no gain
  end to end, not kept); the FP8 GEMM is bound by L2 fetch bandwidth against MMAs at ~335 TFLOPS (§42.3). Next: the FP8 and
  bf16 GEMM fetch (bigger tiles with less L2 traffic per FLOP), norms writing the f16 / E4M3 activations at prefill sizes,
  the K/V staging of the attention kernel, Gemma-3 from Hugging Face.
  Round 7 (§44): row norms write the GEMMs' f16 / E4M3 activations from 128 rows and skip their f32 rows when every reader takes
  the copy (Qwen3-8B-FP8 pp2048 +3 %, bf16 +1.6 %, Q4_K_M +0.8 %, greedy output byte-identical); against §42's vLLM figures
  Qwen3-8B bf16 0.91-0.92x, Llama-3.1-8B 0.91-0.92x, Qwen3-8B-FP8 0.76-0.78x. Gemma 3 vision-language checkpoints import as their
  text decoder (gemma-3-12b-it matches transformers). Separate K/V staging in `fe` was slower (it runs at 255 registers, one
  workgroup per SM; staging is 23 % of its time); bigger FP8 / bf16 GEMM tiles do not fit 48 KB of shared memory and 255
  registers (§44.3). Next: attention at 8192 tokens (20 % of the FP8 pass), the down projection's E4M3 input.
  Round 8 (§46): fresh vLLM 0.33.0 baseline with the identical procedures (vLLM measures 1.5-6 % faster prefill than in §42):
  Qwen3-8B bf16 0.86-0.88x, Llama-3.1-8B 0.88-0.89x, Qwen3-8B-FP8 0.70-0.75x, decode 1.02x.
  Round 9 (§47): prefill unchanged. FP8 GEMM 64-row tiles where they pad fewer rows (129-192, 257-320 rows) gain 12-13 % per mixed
  step but not in serving, so they are opt-in (`SHARPLIGHT_FP8_SHORT_TILES=1`); the int8 / fp8 split-K variants are now probed every
  64 rows (a tile-height change had left row counts without a GEMM launch). Host overhead per step is ~0.1 ms (0.5 %).
  Next: FP8 prefill GEMM (§44.3), why per-step FP8 gains do not reach serving, decode-row attention in mixed steps.
  Round 10 (§49): serving steps carry up to 2048 rows (the automatic rows per pass were capped at one slot's context: 512 in the
  serving benchmark, against vLLM's 8192); a 64-stream round is ~75 % decode-only steps and prompt waves at the budget, which is
  also why the 64-row FP8 tiles of round 9 never met their step sizes. Qwen3-8B-FP8 serving at 64 streams 0.74x → 0.79x of vLLM,
  0.83x at 16. Next: FP8 prefill GEMM, Qwen3-8B-FP8 decode steps at 16-64 sequences, TTFT at 16 streams (now 1.4x vLLM's).
  Round 11 (§50): load-adaptive step budget (at least 768 rows, 32 per sequence holding a slot, the oldest prompt always whole,
  `--min-step-tokens`): Qwen3-8B-FP8 TTFT at 16 streams 216 → 153 ms (vLLM 158) at equal throughput (0.83x / 0.78x of vLLM at 16 /
  64 streams; 0.84x / 0.79x with the full budget). Decode steps -2 % (norms write the fp8 / f16 GEMM rows from 17 rows, decode
  attention one key row per batch). FP8 GEMMs run at 180-195 TFLOPS in prefill; the down projection's activation quantization cannot
  move into the gate / up store (its 128-value scale groups span two 64-column dual tiles). Next: FP8 prefill per row, a Q / K / V
  multi-output GEMM for decode batches (K / V latency bound at ~270-450 GB/s).
  Round 13 (§57): the FP8 GEMMs run at the board's 200 W limit, so they are compared per SM cycle and sustained, not in bursts
  (ours 65 % of the MMA peak per cycle, CUTLASS ~90 %); a warp-specialized persistent FP8 GEMM with tensor copies (CUDA, compute
  capability 9.0+, 76 %) lifts Qwen3-8B-FP8 prefill 9-11 % to 0.99 / 0.88 / 0.86x of vLLM at 512 / 2048 / 8192 rows; Vulkan
  unchanged. Decode at 64 sequences unchanged (CUDA 17.9, Vulkan 17.3, vLLM 15.6 ms per step; attention configurations, fused
  combine and launch bounds measured at ±1 %). Next: the FP8 promotion (per-output scale products), the CUDA forms of
  `gemm_fp8.slang` at decode sizes (0.7 ms per step behind their SPIR-V forms), a multi-output q / k / v GEMM, split-K reductions without a launch.
  Round 14 (§58): a FlashAttention-2-style prefill attention kernel on CUDA (`attn_prefill_native.cu`, `native_attention`, compute
  capability 8.0+: register softmax, `cp.async` K / V ring, windows, sinks, GQA, multi-sequence runs) replaces `fa` / `fe` for causal
  attention over f16 caches. gpt-oss-20b attention at 2048 tokens 16.4 → 3.5 ms (FlashInfer 4.4); prefill 0.88 → 0.97x / 0.72 → 0.92x of vLLM
  at 2048 / 8192 tokens; Qwen3-8B-FP8 1.00x / 0.95x. Serving gpt-oss 0.82x / 0.75x of vLLM at 16 / 64 streams (was 0.80x / 0.73x
  in the same session). Programmatic dependent launches (`dependent_launches`, 9.0+) are worth ±1 % on decode steps: graph-replayed
  launches leave almost no gaps. Vulkan unchanged. Long contexts against vLLM, 16K-128K (§58.8, `bench/s58_long.sh`, run every
  round): prefill 0.92-0.93x (gpt-oss) and 0.93-1.00x (Qwen3-8B-FP8 with YaRN), attention flat at 117-131 TFLOPS; decode
  0.92-1.04x. Four 128K gpt-oss streams do not fit, because the window layers keep full-length caches (vLLM sizes them to the
  window). The ranked plan to ≥1.0x is §58.9: decode-step GEMMs (multi-output q / k / v, split-K in the GEMM, MXFP4 and FP8 skinny
  GEMMs at the read limit), serving host time and mixed steps, the native f16 GEMM with bias epilogues and fused MoE glue for
  gpt-oss prefill, the FP8 main loop, attention efficiency at 128K, window-sized KV caches.
  Round 15 (§61): decode-step GEMMs. Launch bounds for the expert-grouped skinny GEMMs on CUDA (ptxas scheduled them for full occupancy)
  take gpt-oss-20b's decode step at 16 / 64 sequences from 11.9 / 17.8 to 10.1 / 16.1 ms (vLLM ~16.2 at 64); a multi-output q / k / v
  GEMM over the separate weight buffers (no `.slm` change; gemm_cm2 on CUDA, the fp8 GEMM on both providers) takes Qwen3-8B-FP8's from
  17.4 to 16.9 ms (vLLM 15.6). The native f16 GEMM stores biases (gpt-oss prefill +2 % at 2048 / 8192 tokens: 0.98x / 0.94x of vLLM).
  The split-K reduction in the GEMM's last workgroup was built and measured slower than the separate launch (opt-in). Serving gpt-oss
  0.91x / 0.80x of vLLM at 16 / 64 streams (was 0.80x / 0.76x); the 64-stream gap is now the prompt rows of mixed steps (the grouped
  MXFP4 GEMM at 16-48 rows per expert) and the FP8 decode GEMMs (gate / up at 1 workgroup per SM, 2.3 waves). Next: §61.8.
  Round 16 (§63): a decode form of the hand-written FP8 GEMM (64-row weight tiles from 32 rows, outside the multi-output q / k / v
  GEMM) takes Qwen3-8B-FP8's 64-sequence decode step from 17.2 to 16.4 ms (0.91x → 0.95x of vLLM) and its 64-stream serving from 0.89x
  to 0.92x; 64-row routing tiles at two blocks per SM for the grouped MXFP4 GEMM up to 24 items per expert cut a 64 + 107-row gpt-oss
  mixed step by 0.64 ms (its expert GEMMs at 82-87 % of the 785 GB/s read limit); a three-stage K / V ring in the prefill attention at
  head size 128 (+0.5-1 % at 16K-128K). gpt-oss serving stays 0.91x / 0.81x: its prompt waves run full 128-row expert tiles, which reach
  122 of the 236 TFLOPS MMA peak. Long prefill 0.92-0.94x (gpt-oss) / 0.94-1.01x (Qwen3). Vulkan unchanged. Next: §63.7.
  Round 17 (§64): the decode-step comparison with vLLM was not like for like: vLLM's profile feeds back generated tokens, BatchBench
  fed fixed random ids, which route MoE layers far more narrowly. On generated tokens (BatchBench `--feedback` / `--text`, new) the
  gpt-oss-20b 64-sequence step was 0.81-0.82x of vLLM, not 1.00x. The hand-written grouped MXFP4 GEMM now takes batched decode steps
  from 1 item per expert on new 32-row routing tiles (two blocks per SM, four stages), instead of the skinny GEMM up to 12: the step at
  64 sequences 19.9 / 21.2 → 18.5 / 19.6 ms (0.88x), gpt-oss serving 0.91x / 0.81x → 0.92x / 0.86x at 16 / 64 streams. The full
  128-row tiles turn out to be power-limited (200 W at 2.25 GHz), not latency-limited; their MoE per 2048-row pass is at Marlin's, so
  the long-prefill gap (0.92-0.94x) is attention. Qwen3 and Vulkan unchanged. Next: §64.9 (the expert GEMMs' copy issue at decode
  sizes: ~650 GB/s where a plain `cp.async` ring over the same layout reads 730-790).
  Round 18 (§65): the expert GEMMs' decode tiles are at the read limit after all (788 GB/s gate / up): the harness's memset eviction
  had left the L2 full of dirty lines. What keeps the gpt-oss decode step at 0.87-0.88x is experts that text routing gives 33-64 items:
  their second 32-row tile reads the weights again at ~62 % of a fresh read; uniform 64-row decode tiles lose in the engine, so the next
  step is a per-expert tile class. Two query fragments per warp in the prefill attention at head size 64 (each K / V fragment feeds
  twice the MMAs): gpt-oss-20b long prefill 0.92-0.94x → 0.95 / 0.96 / 0.98 / 1.01x at 16K / 32K / 64K / 128K, byte-identical greedy
  text. Twice the decode-attention splits at depth on CUDA for head sizes up to 64: decode at 128K 0.93x / 0.89x → 0.99x / 0.93x
  (1 / 4 streams), ~0.5 % on short-context steps. Table-free four-stage short expert tiles (mixed steps -0.6-1.1 %). Qwen3 and Vulkan
  unchanged. Next: §65.7.
  Round 19 (§67): a routing histogram of text decode steps has ~1.1 split experts per layer at 64 sequences (none at 16-32), so a
  per-expert tile class is worth at most 0.26 ms. Replayed back to back, the expert GEMMs equal Marlin's 0.473 ms per layer isolated but
  run at the 200 W limit in a step (SM clock ~1.78 GHz): they are energy-bound. The MXFP4 decode now takes one shift and one logic
  operation per code pair and skips the scale's second factor where it is 1 (bit-identical): gpt-oss-20b 64-sequence step 0.87 →
  0.88x (`--text` / `--feedback`), serving at 64 streams 0.86 → 0.88x. A multi-output form of the FP8 decode GEMM for q / k / v at
  48-64 rows: Qwen3-8B-FP8 step 0.94 → 0.95x, serving at 64 streams 0.91 → 0.92x. 32-key prefill-attention tiles at head size 128 lose (withdrawn). Vulkan unchanged. Next: §67.7.
  Round 20 (§68): a decode form of the hand-written f16 GEMM (64-token tiles, no K split, bias store) with a multi-output q / k / v
  form replaces gpt-oss's split-K projections and reductions at 33-64 rows (102 → 84 µs per layer); the down product reuses its
  block's routing (one `moe_route` per block, found: the gate / up routing had no launch condition) and the router's top-k then softmax
  is one launch: gpt-oss-20b 64-sequence step 0.88 / 0.89 → 0.90 / 0.91x (`--text` / `--feedback`), serving at 64 streams 0.88 → 0.89x.
  32-row token tiles for the FP8 decode form (two blocks per SM) and the FP8 GEMM from 9 rows: Qwen3-8B-FP8 steps at 12-32 sequences
  -5-7 %, serving at 16 streams 0.89 → 0.93x. Greedy text byte-identical; Vulkan 64-sequence step -1.5 % (routing, router). Next: §68.7.
  Round 21 (§70): the decode attention's combine is launched only where a row can split (none for Qwen3-8B-FP8 at 64 rows, none for
  gpt-oss's sliding-window layers), and the split count follows the key count (one 320-key range instead of 256 + 44 at 64 rows; one
  range more where a launch has few workgroups): gpt-oss-20b 64-sequence step -1.3-1.6 % (`--feedback` / `--text`), Qwen3-8B-FP8 -0.6-0.9 %
  at 48-64 rows and one row, Vulkan unchanged. Measured and not kept: the expert GEMM's activation copies are worth at most 0.5-2 %
  (wider tiles lose), the router's logits in its top-k launch (72 launches fewer, step unchanged), 32-row FP8 token tiles at 64 rows,
  decode-attention workgroup shapes and split targets for long contexts. Next: §70.6.
  Round 22 (§72): a tensor-core split-K decode attention on CUDA (`attn_decode_native.cu`: a KV group's heads as MMA rows, K / V
  chunks loaded straight into operands, `movmatrix` for V, no shared memory in the key loop): gpt-oss-20b decode attention at 64
  sequences 1.32 → 1.03 ms per step (vLLM 1.20), 64-sequence step 0.97 → 0.99x of vLLM in the same hold, 4 x 128K decode 0.93 → 0.95x,
  32K 1.12x; Qwen3-8B-FP8 -1.8 % at 48 rows. Measured and not kept: the expert GEMM's operand swap (40 % fewer MMAs, step unchanged)
  and a contiguous weight layout (slower). The 4 x 128K gap is outside attention (at the read rate). Next: §72.6.
  Round 23 (§73, measurements only): NVML clock / power sampling and a Marlin replay on recorded routings show both expert GEMMs at
  the power limit, Marlin ~300 MHz higher; on the same routing ours is at par with Marlin on our text routing and 10 % behind on vLLM's
  own (24.2 instead of 27.2 experts per layer: its split experts cost us a second full tile). vLLM's decode step depends on the steps
  averaged (15.25 ms over all, 15.53 without the first five); long-context decode now fed back on both engines (32K 1.06 / 1.05x,
  128K 1.00 / 0.93x). Measured and not kept: constant / integer-made E8M0 factors, 64-row tiles, prefetch-hint variants, zeroed
  partial rows. Next: §73.6.
  Round 24 (§75): `develop` produced garbage on CUDA for gpt-oss-20b since the perf/offload-r5 merge (its 64-sequence step looked 35 %
  faster on garbage routing): bisected to the f32-only matmul epilogue rule of `572eeb80`, fixed (only int-dot weights take the separate
  launch; the root cause was found in round 25). The expert GEMM runs one pipelined K loop per live fragment count instead of a switch
  inside the loop: decode gate / up -1 %, down -2 %, prefill tiles -1-8 %; gpt-oss-20b 64-sequence step -1.6 / -1.1 % (`--text` /
  `--feedback`). Measured and not kept: 64-row expert tiles in several forms (a 64-row tile costs 1.65x a 32-row one, so a per-expert
  choice gains at most ~3 % of the expert GEMMs on vLLM's routing). Qwen3's norm + E4M3 launch is bound by its f32 rows, not by its
  quantization (bank-conflict padding: -2 % of the launch). Next: §75.6.
  Round 25 (§76): the root cause of round 24's bug: a q / k / v member's separate bias launch was emitted before the multi-output
  GEMM that writes the members' products (emitted after the group's last member), so for 9-256 rows it read stale values; this also
  broke Qwen2.5 and gpt-oss-20b Q4_K_M GGUF models on CUDA (int-dot weights) and FP8 checkpoints with biases on both providers. The
  launches now follow that GEMM; `ProjectionBiases` reproduces it. Fused row norms of 4096+ values take 1024-thread blocks at decode
  steps on CUDA: Qwen3-8B-FP8 64-sequence step 15.85 → 15.59-15.67 ms (1.00x of vLLM). Measured and not kept: a K-major expert weight
  layout with bulk L2 prefetches (1-8 % slower: the per-row 256-byte hints already prefetch eight K steps). Next: §76.6.
  Round 26 (§78): gpt-oss-20b's 4 x 128K decode point measured like for like at depth 130,048 on both engines, vLLM's step from its own
  profile (the old 0.93x came from a decode time computed as the difference of two ~80 s prefills): at par before this round. The
  decode attention prefetches each warp's next key / value tile into L2 (harness 4 x 130K: 1.44 → 1.31 ms per layer, 739 → 815 GB/s;
  2-9 % at every shape), so the point is 1.00-1.03x now (0.98-1.01x before). A layer's q rope, k rope + cache write and v cache write run as one launch on
  CUDA (Qwen3 three launches 0.54 → 0.25 ms per step in the profile, the step within noise: they already overlapped as graph branches;
  the SPIR-V form gave wrong rows for small heads, Vulkan keeps three launches); int-dot q / k / v biases are added in the multi-output
  GEMM's store. Measured and not kept: decode split counts, a bulk prefetch of the cache blocks, 8-warp blocks. Next: §78.7.
  Round 27 (§80): serving against vLLM re-measured in one hold and taken apart: at 64 streams (0.93x) the GPU is busy 98 % of a round and
  the host's gap between steps is 1 %, so the gap is device time: prompt rows ~12 % dearer per row (expert GEMMs at par with Marlin per
  row; dense projections, the expert gathers, rope_qkv, the slot sum, norms and short-prompt attention are the rest) and decode steps ~4 %.
  The prefill attention enumerates the runs' query tiles (no empty blocks for short prompts), `rope_qkv` runs 4 / 8 rows per workgroup
  without q / k norms (2,048 tokens 161 → 72 µs), the skinny GEMM applies matmul epilogues in its store (72 fewer launches per 4-row
  gpt-oss step): gpt-oss-20b prompt steps -2 %, serving 0.95x at 64 streams, 1.00x at 16; Qwen3-8B-FP8 0.94 / 0.95x. Measured and not kept:
  the expert slot sum read in place by the residual norm (no gain), the full step budget at any load, a uniform-flow norm reduction for
  `rope_qkv` on Vulkan (still wrong, also without the norm). Next: §80.8.
  Round 28 (§82): gpt-oss prompt rows. The gate / up expert GEMM stores the down projection's expert-sorted f16 rows itself (values
  ≥ 2^15 flagged and fixed up by `moe_range_fixup`; never flagged on gpt-oss, whose clamped SwiGLU stays below ~56), reads its token
  rows from the router's f16 copy, prompt-sized q / k / v run as one launch, the router [2880 → 32] moves to gemm_cm2's K split, the
  f16 GEMM unscales ranged rows in its store, and multi-sequence prefill attention takes a KV head's query heads per block: the
  2,048-row prompt step 123.0 → 116.1 ms, the 64-row decode step -1.2 %, gpt-oss-20b serving 0.94 → 0.98x of vLLM at 64 streams (1.00x
  at 16); Qwen3-8B-FP8 unchanged (0.94x). Greedy text byte-identical, sorted store bit-identical to the gather path; long-prompt logits
  move with the router's summation order (now Vulkan's). Measured and not kept: the tensor-copy FP8 GEMM's multi-output q / k / v.
  Next: §82.6.
  Round 29 (§84): Qwen3-8B-FP8 decode at 16 rows. The dual gate / up pair on grouped E4M3 weights takes the FP8 GEMM's decode form
  from 9 rows (the skinny GEMM keeps 1-8), a register-streaming FP8 decode GEMM (`gemm_fp8_decode.cu`: no shared-memory stages, weights
  as the MMA's A operand, K split over a block's warps) serves single matmuls at 9-16 rows, and the FP8 decode kernels copy their first
  weights before `griddepcontrol.wait`: the 16-sequence step 12.59 → 12.19 ms (at or below vLLM's like for like), serving at 16 streams
  0.94 → 0.97-0.98x, at 64 unchanged (0.94x). vLLM's prompt GEMMs run at twice our rate (block-scaled MMA with E8M0 scales, 545 TFLOPS
  against 256): the next lever. Measured and not kept: L2 prefetches before the wait, the dual pair on the new kernel. Next: §84.6.
  Rounds 30-48 (§86-§114) are recorded in benchmarks.md. Round 49 (§116), back on the RTX PRO 6000: Qwen3-8B-FP8 against vLLM 0.33
  pp512 / 2048 / 8192 1.01 / 0.97 / 0.91x (prefill attention, ~210 TFLOPS, is the long-prompt gap), decode within the run spread; one
  multi-output matvec for q / k / v at one row, bit-identical (72 fewer launches per Qwen3-8B step; -1.4 to -9 % where launches run in
  order, unchanged under CUDA's concurrent lanes); the serving text check no longer flags Markdown. Next: §116.4.
  Round 50 (§141, #59, RTX PRO 4500): `attn_prefill_native` is level with vLLM 0.34's FLASH_ATTN (FA2) per 2,048-row pass (6,144 keys
  before: 1.634 against 1.626 ms) and Qwen3-8B-FP8 pp8192 is 1.02x of vLLM there; what costs is the last wave of short grids (512
  blocks: 6.2 waves on 82 SMs, 2.7 on the PRO 6000's 188). A tail split gives the last wave's query tiles 2-4 key ranges (device-side
  plan from n_past, fixed-order merge): prefill attention -3.4 % at pp8192, -4 to -8 % per pass at 6-14K keys, pp32768 +2.1 % (1.05x of
  vLLM). Measured and not kept: software-pipelined S = Q · Kᵀ (ptxas hoists the MMAs anyway), FN_MR = 2 at head size 128 (spills),
  8,192-row passes (+1 %). Next: the MMA issue-bound core (§141.5).
  Re-measured on the RTX PRO 6000 (§143, #199): Qwen3-8B-FP8 pp512 / 2048 / 8192 / 32768 1.09 / 1.07 / 1.01 / 1.05-1.09x of vLLM 0.33
  (the GPU time is §116.1's; the host side caught up). The tail split is neutral on 188 SMs (kernel +7 % at 2K keys, -2 % at d 256 from
  6K; since #205 a host-side gate takes it only where it pays, §242); one 8,192-row pass takes 11-13 % off the attention but only 1.7 % off the wall time, so
  `AutomaticMaxBatchTokens` stays 2,048 (serving steps would hold the other streams 4x longer). `s42_gap.sh` needs
  `SL_ARGS="--provider cuda"` (the default provider is Vulkan).
  Serving and the three gap tables on the RTX PRO 6000, runs gated on the desktop's SM use (§234, #61): tok/s at 16 / 64 streams 0.95 / 1.02x
  (Qwen3-8B-FP8), 1.03 / 0.97x (Llama-3.1-8B bf16), 1.03 / 0.96x (gpt-oss-20b) of vLLM 0.33 (§116.1's 1.23-1.28x, under desktop load, does not hold),
  TTFT p50 0.31-0.42x, ITL p99 1.6-4.2x; pp512 / 2048 / 8192 1.09 / 1.15 / 0.99x, 1.10 / 0.94 / 0.95x, 1.23 / 1.09 / 0.97x, decode
  1.08-1.28x. Open: Llama bf16 prefill from 2,048 rows, the ITL tail.
- **Feed round 1 (§74)**: the verified feed's GGUF K-quant models fully on the GPU against llama.cpp b11177, CUDA and Vulkan (Gemma 4
  31B, Qwen3.8 27B, Qwen3-8B, all Q4_K_M). The largest gap was attention at head sizes above 128: Gemma 4's 512-wide global layers ran
  the per-(head, query) kernel (Gemma prefill 0.32-0.79x of llama.cpp, 36 % of pp2048), and the 256-wide layers of both large models
  the staged `fa` (Qwen3.8 27B pp32768 0.84 / 0.87x). The hand-written CUDA prefill attention now takes head sizes up to 512 (32 / 16-key
  tiles, warp pairs splitting the head dimensions above 256), `fe` up to 512 on Vulkan (subgroup pairs), sliding windows in the causal
  `fe`, the split-K decode attention fits 512-wide heads in Vulkan's 48 KiB (two key rows per batch there at 256+), and captured CUDA
  step graphs run independent launches as parallel branches (Qwen3-8B 64-sequence step -6.7 %). Next: §74.6.
- **Feed round 2 (§77)**: window-sized KV caches for single-sequence sessions (the one-slot paged form with a ring for sliding-window
  layers): Gemma 4 31B Q4_K_M at 32K takes 21.1 instead of 44.8 GiB on the session path (prefill 1.04x / 1.21x of llama.cpp on CUDA /
  Vulkan) and 128K fits a 32 GB card (28.2 GiB f16, 23.2 GiB q8_0). A hand-written K-quant decode GEMM on CUDA (`native_gemm_kquant`,
  raw Q4_K / Q5_K / Q6_K blocks dequantized into MMA fragments in registers): Qwen3-8B batched decode 1.37 / 1.41 / 1.38x of llama.cpp
  CUDA at 16 / 32 / 64 sequences (from 0.99x), Qwen3.8 27B 1.67 / 2.04x at 16 / 64, Gemma 4 31B 1.11x at 16 (from 0.84x). Next: §77.5.
- **Feed round 3 (§79)**: 48-row token tiles for decode batches of 33-48 rows on the CUDA K-quant GEMM and on gemm_cm2 (Vulkan):
  Qwen3-8B Q4_K_M at 48 sequences 1.40x of llama.cpp on CUDA (from 1.16x) and 1.81x on Vulkan (from 1.72x), Qwen3.8 27B 2.01x (from
  1.76x); a dual gate / up form of the K-quant GEMM (one launch, the activation product in its store); the 64-row tiles measured as
  MMA-issue bound. Gemma 4 31B at 128K on the session path: decode 19.97 tok/s (0.80x of llama.cpp). Next: §79.7.
- **Feed round 5 (§83)**: a cooperative-matrix K-quant decode GEMM for Vulkan (`gemm_kq.slang`: raw Q4_K / Q5_K / Q6_K blocks staged and
  dequantized into MMA-layout fragments, single / q / k / v / dual gate-up forms, 9-64 rows): batched decode on Vulkan against llama.cpp
  Qwen3-8B 2.93 / 2.30 / 2.02 / 1.79x at 16-64 sequences (from 2.09-1.67x), Qwen3.8 27B 3.45-2.62x, Gemma 4 31B 2.65x at 16. 64-query
  `fe` blocks at head size 512 (Gemma 4 31B 128K prefill on Vulkan 513 → 705 tok/s), q8_0 caches on the wide decode forms of both
  providers (Qwen3.8 27B at 32K 1.39x / 1.15x of llama.cpp with q8_0 KV), a row norm + group + row norm in one launch. Next: §83.9.
- **Feed round 6, Gemma 4 31B at 128K (§140)**: on a 32 GB card with the same statistic as §107, decode after a 128K prompt is 25.20 ±
  0.04 tok/s against llama.cpp's 24.41 ± 0.14 (1.03x; §79's 0.80x was closed by §81's tensor-core decode attention). q8_0 caches on the
  hand-written CUDA prefill attention (raw rows staged and converted per tile, also at head size 512): Gemma's 8K q8_0 prompt 251 →
  1624 tok/s, 1.04x / 1.06x of llama.cpp at 8K / 32K with q8_0 KV. Next: Vulkan's `fe` at head size 512 (32-key tiles, q8_0; #198).
- **Feed round 7, RTX 4090 (§137)**: the three feed models on a 24 GB Ada card against llama.cpp b11177: decode level on CUDA (1.00-1.09x)
  and 5-14 % ahead on Vulkan, batched decode 1.4-2.7x at 16-64 sequences, but CUDA prefill 0.58-0.78x (K-quant prompt GEMMs, #182) and
  Vulkan prefill 0.80-1.0x. The CUDA int-dot matvec at 2-8 rows runs one weight row per workgroup (decode steps at 4 rows -35 to -39 %,
  Gemma 4 31B at 8 sequences 0.54x → 0.67x of llama.cpp). Next: the K-quant decode GEMM from 5 rows on CUDA (#209), Gemma at 32K on 24 GB (#210).
- **CUDA prefill on Ada (§147)**: K-quant / Q8_0 prompt GEMMs on a hand-written int8 MMA GEMM (`native_gemm_int8`, llama.cpp's MMQ
  scheme: q8_1 activations, per-32-value scales in the f32 epilogue): Qwen3-8B Q4_K_M on the RTX 4090 at 1.02 / 1.03 / 1.00 / 0.97x of
  llama.cpp CUDA at pp512 / 2048 / 8192 / 32768 (was 0.58-0.78x). Prompt logits now carry 8-bit activation noise on Ada, as llama.cpp's.
  Next: sm_120 (#215), the kernel's staging (~220 of 660 TOPS) and q8_1 rows from the dual store (#216).
- **Serving round 1 (§60)**: a per-step serving profile (`SHARPLIGHT_STEP_PROFILE`), asynchronous CUDA / Vulkan executions with token
  streaming overlapped with the next step, first runs of a shape launched while they are recorded, and window-sized KV caches for
  sliding-window layers (`window_kv`: gpt-oss's window layers hold 0.07 instead of 12 GiB at 4 x 128K, so four 128K streams fit:
  149 tok/s, 0.85x of vLLM). A 64-stream gpt-oss round is GPU-bound (busy 92 % → 97 %); serving stays 0.80x / 0.76x of vLLM at 16 / 64
  streams because the device time is the gap: vLLM's ITL p50 at 64 streams is ~13 ms against our 18.7 ms decode step, and prompt rows
  cost 58 µs each, mostly the grouped MXFP4 expert GEMM above 64 rows (native form at ~21 rows per expert). Next (kernels): the 64-row
  decode step (expert and projection GEMMs) and an expert GEMM at the read limit for 64-200 rows; host side, only vLLM-style scheduling
  ahead of the sampled tokens is left (≤ 3 % of a round).
- **Per-row prefill cost (serving at 16–64 streams)**: a serving step costs the decode step plus ~0.24 ms per prompt row
  (vLLM ~0.17 ms), so throughput and TTFT at 16–64 streams follow the prefill kernels, not the chunk / budget settings.
  The 27B FP8 serves 16 / 64 streams at 0.63x / 0.68x of vLLM (§20.1, §20.5). The dual gate/up fp8 GEMM now also runs
  above 64 rows where it is bit-identical to the separate launches (pp2048 +3 %, §22.2). Next: a fetch-efficient fp8
  GEMM (~280 of ~520 TFLOPS without global loads, §20.2, §22.10). The aligned split FP8 layout gives the GEMM 2–7 %
  (274–297 TFLOPS on the 27B shapes at 512 rows, §23.2); that is within the noise end to end.
- **Skinny GEMM (2–16 rows)**: on NVIDIA (`matrix_mma_layout`), operands now load straight into the MMA fragments
  (§23.1). FP8 gate/up runs at 1.38 TB/s and [17408→5120] at 1.24 TB/s at 16 rows. The 16-row step dropped from 34.3 to
  29.6 ms (FP8) and from 33.7 to 29.3 ms (Q8_0), against vLLM's 26.2 ms mean ITL at 16 streams. Long K now splits over 16
  subgroups instead of 8 (§125; RTX 4090: FP8 [17408→5120] 166 → 127 µs, dual gate/up 265 → 208 µs, Qwen3-14B-FP8 steps at
  2-16 rows -16 to -18 % on Vulkan, Q8_0 at 12-16 rows -12 to -14 %). Next:
  - confirm the 16-subgroup rule on the Blackwell card's full 27B steps (unmeasured there, §125.5); the gap to f16's
    ~1.65 TB/s remains;
  - the small [5120→48] β / α split-K matmuls (~1 ms per step in the serialized profile) are not worth folding: they share
    a barrier batch with the qkv / z GEMMs, and removing a whole one of the pair left the 27B's 8 / 16-row steps unchanged
    on Vulkan and CUDA (§128; the in-GEMM reduction alone neither, §125.5);
  - Q8_0 at 5–8 rows now takes the direct GEMM (27B steps -10 to -12 % on Vulkan, -15 to -16 % on CUDA) with greedy MTP
    output still equal to plain decoding (§129; on the RTX 4090 14B Q8_0 steps -3 % on Vulkan, -19 % on CUDA, §129.6); 27B Q8_0 MTP k = 3 on Vulkan went from 55 back to
    82 tok/s (§131: more output rows per split-K matvec workgroup in the row-invariant buckets), still below §23.4's 104.6 on
    the int-dot matvec; merging the q / k / v launches there gained nothing from 3 rows (§216, capped at 2);
  - serving against vLLM (§28.6): 0.81x / 0.82x / 0.69x / 0.77x at 1 / 4 / 16 / 64 streams (bf16 state opt-in: 0.83x /
    0.85x / 0.71x / 0.80x); mixed decode + prompt steps are 70 % fp8 GEMM at 100-500 rows and 20 % delta rule (§28.4).
  - sustained serving steps on the 300 W Max-Q card run at the power cap (SM clock 1.6-1.8 GHz, §29.2): narrow fp8
    tiles that were 5-24 % faster in micro-benchmarks gave no end-to-end gain (§29.1). Prefer changes that move fewer
    bytes or do fewer operations over wave-fill and occupancy tuning, and confirm every kernel win on full steps.
  - the f32 delta-rule state already streams at the memory bandwidth (§29.4); only the opt-in bf16 state makes it cheaper.
- **Reduced-precision delta-rule state**: done as an opt-in (`--reduced-precision` stores it as bf16; 64-row step
  -8.6 %, 16-row -2.7 % on the 27B FP8, §24.6); the chunked prefill rounds it per chunk, and the selective scan
  (Mamba-1 / Mamba-2 / PLaMo-2) and Wkv6 / Wkv7 states take the same 16-bit types (§126). Next: measure the scan / RWKV
  state on batched decode of the larger Mamba-2 hybrids and RWKV-7.
- **Fewer glue launches per batched step**: row norms now write the f16 activation copy for 2-16-row steps (1334 → 1158
  dispatches, 917 → 789 barriers at 16 rows on the 27B FP8; Blackwell GPU time unchanged, §28.3). Left: the copies after
  elementwise and matmul epilogues (attention gate, SwiGLU output), fp8 quantization and split-K reductions.
- **New card baseline** (§34, RTX PRO 4500 Blackwell 32 GB): decode 0.88-0.99x of llama.cpp CUDA, dense prefill
  0.71-0.85x, MoE / hybrid prefill 0.95-1.12x, serving 1.1-4.4x llama-server and ahead of vLLM except Llama-1B at 64
  streams (0.75x). Two prefill changes that alter greedy output are now the default (§34.5, decided 2026-11-15): K splits
  from the SM count (pp2048 +2-17 %, `SHARPLIGHT_GEMM_WAVE=fixed` for the old splits) and the causal `fe` flash kernel
  (pp2048 +6-38 %, `SHARPLIGHT_ATTN_FE_CAUSAL=0` for `fa`); together Qwen3-0.6B goes 0.71x → 1.09x of llama.cpp CUDA.
  Round 2 (§36, output unchanged): 4-warp GEMM tiles at every grid size and cheaper K-quant fetches (pp2048 Qwen3-8B
  0.82x → 0.93x, Mistral-7B 0.88x → 0.98x of llama.cpp CUDA), split-K decode attention merged in the last workgroup (one
  launch and barrier less per layer for narrow head groups). Next: a deeper GEMM fetch pipeline (the Q4_K GEMM is bound by
  weight-load latency at two workgroups per SM), rope / q-k norm / cache writes inside decode attention (Qwen3-0.6B decode
  0.80x; barriers are ~30 % of its step), batched expert matmuls at 16-64 rows.
- **Single-stream gaps** (§28.5): re-measured (§133, RTX PRO 6000), no output change needed: 27B Q8_0 decode 1.04x of llama.cpp
  CUDA on CUDA, 1.0x on Vulkan; Mistral-7B Q4_K_M pp512 1.0x on CUDA, 0.91x on Vulkan (1.03x of llama.cpp Vulkan; the same
  gemm_cm2 tiles compile 14-23 % slower on NVIDIA Vulkan than through NVRTC, #160). Other K
  splits in the single-row matvecs gain at most 0.5 % of the 27B step and were not made.
- **Row-invariant MTP verification** (§28.1, §123): verification rows now reproduce plain decoding bit for bit, on K-quant
  weights too (§123: the int-dot matvec's explicit sums; on Mesa RADV they only agree within the speculative compile). The 5-8 % that
  FP8 k = 3 lost to the skinny GEMM (§28.1): on CUDA the f32 matvec's subgroup sums as one transposed butterfly make the 4-row
  verification step 12 % faster (FP8) and faster than the skinny GEMM on Qwen3-8B / RTX PRO 4500 (§238, bit-identical; a skinny GEMM for
  single rows cost 10 % at k = 0). On the 27B / RTX PRO 6000 (§277) MTP k = 3 gained 6.9 % (FP8) and 6.6 % (Q8_0), but the FP8 4-row
  step was still 11 % behind the skinny GEMM; with 4 output rows per workgroup (#604, §321) it is level and k = 3 gained another 11-12 % (89 → 99.5 tok/s). The SPIR-V form is done (#510), FP8 2-row plain steps on the matvec (#509); 3-row plain steps on the 188-SM GPU: #924.
- **MTP follow-ups**: the shared embedding / LM head, device-side verification (greedy and sampled), the footprint of the
  records and the head, the DeepSeek-V3 / GLM-4.5 NextN heads and the chunked delta rule in rollback-form graphs are done
  (§17.4). Left: acceptance of the NextN heads on real DeepSeek-V3 / GLM-4.5 checkpoints (only tiny models were run).
- **ONNX operator coverage**: control flow (Loop, If, Scan), sequences and the rest of the opset.
- **ONNX latency parity with onnxruntime** (§21, §25-§27, §30, §31, §33). Done:
  - conv / matmul epilogues on CPU and Vulkan, prepacked weights, decomposed LayerNorm / GELU and attention-scale
    translation, block-quantized MatMulNBits;
  - the 128x128 SIMT GEMM, bmm split-K, the CPU conv as one implicit GEMM (with a shifted stride-1 form);
  - Vulkan NMS / RoiAlign / MaxPool indices / NonZero, CumProd;
  - the reduced-precision device loss and its batch-1 slowness;
  - fused encoder attention (decomposed MatMul → Softmax → MatMul and com.microsoft Attention / MultiHeadAttention)
    on the CPU tiled kernel and a Vulkan flash kernel with split-f16 products in strict precision;
  - the split-f16 tensor-core GEMM and conv at f32 accuracy (row / block scales, promoted tensor-core sums) as the
    strict default for f32 weights (`SplitHalfMatMul`, §30);
  - CPU conv task planning by operand traffic, subsampled strided 1x1 convs, row-form max pooling, core-affine
    parallel loops; fused sibling (Q / K / V) projections; Vulkan Det / Inverse / volumetric GridSample / int64
    CumSum (§27);
  - CPU channels-last (NHWC) convs, depthwise convs and pooling with layout propagation; Vulkan attention over strided
    K / V; data-dependent counts grouped by level with device-side forwarding (R-CNN wall 119 → 12 ms);
    LinearAttention / DeformConv / Unique / TfIdf / tree ensembles / SVM on Vulkan; AggressiveOptimization on the
    CPU kernels for package consumers (§30);
  - elementwise groups in the split-f16 GEMM's store, 64-token split tiles for few hundred rows, a reworked encoder
    flash kernel, in-place LayerNorm over channel-strided views, conv_narrow for few output channels, sub-millisecond
    re-recording for new detection counts; for devices without matrix units an f32 encoder flash kernel and tiles
    sized by `DeviceInfo.ConcurrentWorkgroups` (integrated GPU: whisper-tiny 16x, vit-base 3.2x) (§31);
  - opt-in fast matrix precision (TF32 class) for GEMMs, convs and attention: 0.60-1.00x of ORT's TF32 default on the
    encoders and convnets (raft 1.04x); ScatterND over a symbolic axis on Vulkan (qwen2.5 q4 in one segment); phi-3.5 parity against
    an f32-copy reference; conformance 1863 / 1884 node and 171 / 172 extra tests (§33).
  - on the RTX PRO 4500 against onnxruntime 1.32 (§35): fast precision 0.46-0.94x of ORT's TF32 default on every
    model but the phi-3.5 decoder step, strict 0.06-0.95x of ORT strict; decomposed attention that round-trips its
    probabilities through Reshapes is fused; concatenation inputs are computed in their output slices (SegFormer b8
    GPU time -7 %); the ssd-12-int8 reference follows the spec (ORT's u8 x s8 kernels saturate on AVX2 without VNNI).
  - convs against TensorRT (§37): tap-major implicit-GEMM reduction (one address per 8-channel item), im2col scaling after
    the previous step's products, fast-precision block scales kept across K steps (products accumulate on the tensor
    cores), narrow convs (K, channels from 16) on the tensor cores, 4 outputs per thread in wide depthwise convs; Q4_0
    group decode with 16-bit loads (phi-3.5 q4f16 decode step at ORT CUDA's level); Vulkan Unique along an axis (the
    three remaining Vulkan conformance failures); ssd-10's strict parity gap verified as tie order (all 200 detections
    match, two near-tied boxes swap).
  - decode steps (§120): fused elementwise kernels store into strided concatenation slices and sibling elementwise
    groups that share an input run as one launch, so ONNX RotaryEmbedding is one launch per q / k, written in place
    (phi-3.5 q4f16 GPU time -1.6 % Vulkan, -2.7 % CUDA). §212: MultiHeadAttention's head-tiled attention bias (onnxruntime GenAI
    exports) is read once per key, so the step takes the fused attention instead of bmm + softmax + bmm; Q4_0 split-K matvecs
    step over half blocks on CUDA (phi-3.5 q4f16, RTX PRO 4500: GPU time 3.27 → 3.07 ms, -5.9 %); Vulkan keeps group steps
    (RTX 4090: 3.02 → 2.87 ms, -4.9 %, §212.5).

  Open gaps:
  - strict Vulkan against ORT's TF32 on the RTX PRO 4500 (§37): vit 1.7-1.8x, convnext b8 1.19x, whisper 1.03x,
    resnet50 b8 1.04x (fast precision closes all of them). The split GEMM's three products cost about 1.5x by
    construction. LayerNorms write the split activations themselves and short rows take a narrow split pass (§211: convnext b8
    -3.5 %, vit -1 % on CUDA; -4.8 % / -0.9 % on an RTX 4090's Vulkan); GELU outputs (GEMM epilogues) still split in a pre-pass, about 2 % of the time;
  - TensorRT against fast precision (§37, re-measured on CUDA in §213): convnext 1.11-1.16x, yolov10n 1.17x, mobilenetv2 1.11-1.14x,
    resnet50 b8 1.07x (mobilesam 1.31x, ssd-10 1.20x in §37). A double-buffered conv_cm and 128 x 64 tiles for its scaled form
    measured slower (§213, patch kept). The headroom is channels-last activations with per-item exponents (reduced precision's
    conv_cl: resnet50 b8 1.59 vs 2.13 ms; #434). yolov10n's single-row TopKs take ~7 % (#435);
  - phi-3.5 q4f16 decode at 1.04x of ORT CUDA on the RTX PRO 4500 (0.83-0.85x on an RTX 4090, §120): the f32-activation
    Q4_0 matvec reads about 520 GB/s; f16 MultiHeadAttention does not take the fused attention (f32 only);
  - strided concatenation slices from Resize and 2-D convs (batch-strided, §226: also when convs / pools / resizes read the slice,
    ppocrv5-det b8 -2.5 %) and plain fused elementwise kernels (any outer strides, §120); GEMM-fed concatenations still copy
    (#462, no measured model has one at batch > 1);
  - convnext b8 1.5x strict (low-K GEMMs, split-K reductions; it has no data concatenations, §226); raft-large on CUDA
    (§228): strict 0.86x / fast 0.61x of TensorRT after the softmax-weighted-sum fold and 128 x 128 bmm tiles; the correlation bmm
    runs on the tensor cores with operands split per call (§246, #464: 1.33 -> 0.94 ms strict, 1.29 -> 0.36 ms fast; model -1 % / -4 %;
    Vulkan unmeasured, #531); convs read the ConvGRU concatenations from their parts (§247, #465: 73 -> 25 concat launches per pass,
    -1.2 %; fast precision's conv_cl not yet, #537); left: 25 concatenations (grid_sample lookups, an unaligned flow slice, #538);
  - `fes` serves head sizes up to 256 and `ConcurrentWorkgroups` comes from the compute-unit query (§210, #73; Vulkan RTX 4090 §239;
    RADV iGPU §284: `fes` 6-19x, the derived hint kept with a 128 x 128 conv-tile rule for small devices);
  - CPU Winograd on the channels-last layout (§117) wins only with AVX2 at batch ≥ 4; CPU vit b8 1.03x of ORT CPU after the
    L2-blocked GEMM on prepacked weights (§152; Faster / Mask R-CNN on the CPU now 0.86 / 0.98x, vit b1 1.00x, resnet50 b8 0.95x).
- **Sharplight Studio**: desktop app (Avalonia) for model search, download, conversion, chat and serving.
  Sizing round 2 (studio.md "Load options"): the load panel shows the engine's own footprint for one slot (window-sized session caches,
  KV type) with a GPU / CPU (expert) offload / does-not-fit verdict, the longest context that fits on the GPU and with offload, and what
  the other KV cache type saves; the device memory figures are read again when a picker opens, after loads and unloads and every 5 s
  while one is visible; the feed's variant ladders show a per-variant fit. Gemma 4 31B Q4_K_M: weights and state 20.7 GiB at 32K and
  28.2 GiB at 128K (23.0 GiB with q8_0), the total adds the activation bound of the 512-row prompt batch. Done in #30: feed
  packages record the session footprint (`LlmModel.EstimateSessionFootprint`: window rings, so sliding-window models are no longer
  overstated), and the single-sequence activation bound counts one logits row as the session compiles it (Gemma 4 31B: 1.1 GiB instead
  of 3.1 GiB, totals 21.8 / 29.3 / 24.1 GiB). Confirmed on CUDA in #187 (RTX PRO 4500, `SizingRealModelTests`): the loads hold
  21.0 / 28.5 / 23.3 GiB, 0.8 GiB under the estimate; on Vulkan in #441 (RTX PRO 6000): 21.1 / 28.6 / 23.3 GiB, 0.7 GiB under it.

## Performance ideas

GPU (Vulkan):

- **Faster FP8 prefill GEMM**: 27B FP8 prefill is at 0.83x / 0.72x of vLLM at 512 / 2048 tokens (§22.2). A
  workgroup-scope matrix (`VK_NV_cooperative_matrix2`) version was 1.6x slower than `gemm_fp8` (§24.4); the fetch
  needs a deeper kernel-managed pipeline within the 48 KB of shared memory Vulkan exposes.
  The down projection's E4M3 rows cannot come from the dual GEMM's store: a 128-output tile costs ~240 µs per 2,048-row
  layer to save ~45 µs of quantize_fp8 (§118.3).
- **K-quant MMQ**: the generated integer-dot GEMM (`mmq.slang`) for Q4_K / Q5_K / Q6_K is still 6 % slower than the f16 path on the 27B
  Q4_K_M (§24.4) and stays opt-in; any int8 path changes greedy output against the f16 default. On GeForce Ada the hand-written
  int8 MMA GEMM takes these formats by default (§147); other devices are not measured yet (#215). 27B Q4_K_M prefill
  is still 2–4 % behind llama.cpp CUDA (§18).
- **MoE expert GEMMs**: gpt-oss is at 0.95x / 1.10x of llama.cpp CUDA at pp512 / pp2048 and 0.97x in decode (§24);
  sinks now run on the causal `fe` (§118: attention 8.7 → 3.1 ms per 2,048 rows, pp8192 +21 %), so of the 2,048-row gap to our CUDA
  provider (~92 against ~62 ms) the expert GEMMs are ~26 ms and the bf16 projections ~3 ms;
  the two split-tile launches no longer wait on a barrier (pp512 +10 %, §28.2).
  Left: the expert GEMM's weight fetch (64-row tiles still about 65 % full before the split launch), and the
  dual gate/up and slot-sum fusions for the batched expert GEMM (they cover the int-dot matvec only).
  #66 (§142): expert-sorted activation rows from one base address (dual gate / up -5 %) and the dual gate / up gemm_cm2 storing the
  down projection's sorted f16 rows (its gather skipped): pp2048 / pp8192 +3 / +6 %, 0.74x of our CUDA provider at both sizes (CUDA re-measured: 31,974 / 29,619 tok/s). Scales
  through shared memory, shallower activation prefetch, GPF 3-4 and other tile layouts measured slower (§142.4): the 128-row tile
  is register- and latency-bound at 8 warps per SM within 48 KiB; the slot-sum fusion is still open.
  Serving (§43): 16-64 sequences now take the grouped GEMM from half the expert count of items (16 streams +48-79 %).
  Round 8 (§46): an expert-grouped form of the skinny GEMM (16-row expert tiles, MXFP4 fetched raw and decoded after the MMAs)
  serves up to 12 items per expert (direct path) and the per-item matvec hands over at a quarter of the experts: gpt-oss-20b
  decode steps at 4-32 sequences -8 to -22 %, serving at 4 / 16 streams 382 → 470 / 1075 → 1201 tok/s; against a fresh vLLM
  1.05x / 0.94x / 0.84x / 0.61x at 1 / 4 / 16 / 64 streams. The MoE grouped GEMM's sorted f16 rows are row-ranged (§46.6).
  Round 9 (§47): MXFP4 weights decoded per MMA in the direct skinny GEMM (gpt-oss decode steps at 4-64 sequences -2 to -4 %),
  bias / residual epilogues in the split-K reduction of the f16 tensor-core GEMM (96 fewer launches per gpt-oss step); serving
  +2-3 % from 4 streams, gaps to vLLM unchanged (0.84x / 0.61x at 16 / 64 streams). Diagnostics show the grouped MXFP4 gemm_cm2
  at 20-30 items per expert is bound by its weight fetch (~575 GB/s), not by MMAs or decode (§47.2); deeper register prefetch,
  other tile layouts and register-direct 32-row expert tiles (`SHARPLIGHT_MOE_WIDE`, opt-in) were slower.
  Round 10 (§49): 2048-row serving steps (§49.2); gpt-oss's fused gate / up matrix runs as a dual pair of halves in the grouped
  gemm_cm2 / skinny GEMMs with the clamped SwiGLU and both bias rows in their store (the 2I-wide product is never stored), separate
  gate / up pairs use the same dual form, and the expert-sum group (down bias, router weight) and lone bias Adds run in the grouped
  GEMMs' store. gpt-oss decode step at 64 sequences 18.0 → 17.1 ms, 2048-row prompt step 193 → 170 ms (same build, switches off / on); serving 1191 → 1287 / 2001 →
  2244 tok/s at 16 / 64 streams, 0.90x / 0.70x of vLLM (was 0.83x / 0.62x). Tile-major expert grids (opt-in) and two skinny tiles
  per expert were no faster; cooperative vectors (f16 / int8 only) and cooperative matrix 2 offer no larger effective FP8 tile.
  Next: the grouped MXFP4 gemm_cm2 at 256 rows per expert (~90 TFLOPS against ~120 dense), the bf16 projections / LM head at 64 rows.
  Round 11 (§50): load-adaptive serving steps take TTFT at 16 streams from 193 to 133 ms (vLLM 182) for 3 % of 16-stream
  throughput (1253 against 1292 tok/s with round 10's fixed budget, `--min-step-tokens 0`; 0.89x / 0.72x of vLLM at 16 / 64 streams,
  0.91x / 0.73x with the full budget). 64-row expert tiles up to 320 rows per expert (2048-row prompt step 171 → 165 ms, grouped
  MXFP4 ~104 TFLOPS against ~117 dense), norm-written GEMM copies from 17 rows and one-row decode attention batches (64-sequence
  decode step 18.0 → 17.4 ms). The LM head already reads at ~800 GB/s; the attention projections at 64 rows read at 580-650 GB/s and
  K / V at ~270 GB/s (latency bound; the skinny GEMM at 64 rows and more K splits were no faster). Next: prefill per row (vLLM runs
  a whole 16-prompt wave in ~180 ms), a Q / K / V multi-output GEMM, the expert-grouped skinny GEMMs (57 % of the decode step).
  Round 12 (§56, CUDA): a hand-written grouped MXFP4 expert GEMM (`gemm_moe_native.cu`, feature `native_gemm_moe`: raw codes in a
  `cp.async` ring, decoded per MMA, empty fragments of partial tiles skipped, generated epilogues in CUDA C++) from 12 rows per
  expert: gpt-oss-20b expert GEMMs at 2048 tokens 108 → 83 ms (Marlin in vLLM: 87 ms), prefill 0.81 → 1.07x / 0.74 → 0.87x /
  0.63 → 0.71x of vLLM at 512 / 2048 / 8192 tokens, mixed serving steps of 171-2048 rows 15-26 % faster, CUDA serving 0.75 → 0.79x /
  0.70 → 0.75x of vLLM at 16 / 64 streams (TTFT below vLLM's); outputs identical to gemm_cm2. `serve --provider` was ignored (CUDA serving rows of §53.6 / §54.5 ran on Vulkan), fixed. Next: prefill attention
  (`fa` 16.4 ms at 2048 tokens against FlashInfer's 4.4, 30 % of an 8192-token prefill), q / k / v as one GEMM, the 64-sequence
  decode step (19.8 against ~16.2 ms; it is the rest of the 64-stream gap). Vulkan's gemm_cm2 cannot take the same form (no `cp.async`, opaque cooperative-matrix
  fragments; a subgroup-uniform skip of empty fragments made it 50 % slower).
  Earlier next: an expert GEMM fetching at ~800 GB/s for 16-48 rows per expert (raw MXFP4 stages in shared memory, 3 workgroups per SM);
  Qwen3.8-Flash-Next with CPU offload against llama.cpp (not measured, §43.5).
- **MoE with CPU offload** (§59): routed experts placed apart from their layer (the first layers' experts on the CPU, everything dense on
  the GPU, llama.cpp's `--n-cpu-moe`), shared activation arenas, fused AVX2 integer dots for the IQ grid formats, and prefill with the
  CPU experts streamed to the GPU (page-locked mapped weights, copied while the layer before runs). Round 2 (§62): decode passes split each
  CPU layer's experts between the CPU and the GPU (the GPU copies only the experts of its share of the slots), the streaming memory keeps a
  layer resident for decode, integer dots for the IQ grid formats in the GPU expert matvec, router fusion, a 512 MiB reserve with
  shortfall-driven retries, Vulkan on the driver's budget: Qwen3.5-122B IQ2_XXS at llama.cpp's decode on CUDA (1.0x, prefill 1.03x) and 1.5x on
  Vulkan. Round 3 (§66): split decode for gpt-oss (sparse compilations keep the stored layout, gathered bias tables kept whole, slot
  weights zeroed per share), the split share chosen by measured pass time (0 = the CPU alone), streamed layers in the stored layout (direct
  copies), half of the memory for page-locked expert sources, a vectorized exp on the CPU (the runtime's ran scalar), an in-place slot sum,
  a fused Q4_K integer dot, and Vulkan host-memory imports with a probed fallback. Round 4 (§69): llama.cpp-style Q4_K / Q6_K CPU dots (int16 scale weighting, ~2x) with row pairs for short rows, the expert MLP on the CPU in two passes (gated activation in the gate / up units, weighted slot sum in the down product), CUDA steps as one graph with their staged copies, batched split copies, vector tanh / softplus / mish and the unary kernels out of the JIT's inlining budget: Qwen3-Coder-Next CUDA decode from 0.77x to 0.9-1.0x of llama.cpp (Vulkan 1.45-1.6x). Round 5 (§71): small-op fusion on the generated path, for every model: the router top-k with its row in registers (15 → 5.6 µs for 512 experts), the delta rule reading repeated key heads in place (with the L2 norms absorbed behind the repeat), row norms writing the int-dot matvecs' q8_1 rows, elementwise groups in the int-dot matvec's store: Coder-Next 1349 → 1004 kernels and ~0.6 ms less GPU time per decode step, CUDA decode +5-9 % (0.91-0.97x of llama.cpp's undisturbed runs, not yet 1.0x robustly), the 122B 1.04-1.10x, Vulkan 1.5-1.7x / 1.45-1.5x. Next: the expert down-projections' q8 inputs written by the dual matvec, the store epilogue in the f32 split-K matvec (the 122B's Q8_0 gates), one layer fewer on the CPU (the streaming memory holds a whole layer while llama.cpp keeps 16 CPU layers against our 17 + 1 resident); a float erf; Vulkan imports where the driver allows them; AVX-512 / VNNI and NEON fused dots; Qwen3.8-Flash-Next (66 GB, larger than the cgroup memory) offloaded against llama.cpp.
  Round 6 (§85): routed experts on disk for models larger than RAM + VRAM (opt-in `ExpertsOnDisk`, CLI `--experts-on-disk`, hosting,
  Studio): the CPU's experts stay in the model file and are read on demand into a segmented-LRU slot cache through `IExpertReader`
  (io_uring with a thread fallback detected at run time, `O_DIRECT`), layer prefetch and chunked prefill, outputs bit-identical to resident
  experts; CUDA split decode copies from the page-locked cache slots (removed in #473: slower than the CPU alone on every host, §230). DeepSeek-V3.1 Q4_K_M (405 GB) on the 62 GB / 32 GB pod: 0.9-1.2 tok/s
  decode, reads at the disk's 7.3 GB/s. Next: next-layer expert prediction to overlap the reads with the GPU part of the step, spare VRAM
  as a second cache tier, prefill on the GPU from the cache slots (streamed chunks), Vulkan imports of the slots, io_uring on a host that
  allows it, DirectStorage / GPUDirect Storage readers.
  Round 7 (§138): frequency-aware eviction (uses counted over every pass, kept after eviction, halved as a pool ages; a newcomer used once is the
  next to go) replaces the segmented LRU: Qwen3.6-35B-A3B with ~9 % of its experts cached 35-48 → 55 % hits, 9-27 % fewer bytes read (equal at 26 %
  cached); an access trace (`SHARPLIGHT_EXPERT_TRACE`) and an offline replay (`bench/expert_cache_sim.py`, Belady's optimum 17 points higher at
  8 %). Next: next-layer expert prediction, spare VRAM as a second tier, GPU prefill from the slots, Vulkan slot imports, GPUDirect Storage.
  Round 8 (§145): next-layer expert prediction: the next layer's router copied onto the current hidden state (a CPU segment before the
  layer's experts), the best 5 of 8 predicted experts read behind the layer's own reads and held until their pass: misses -47-53 %, bytes
  +2-7 %, CUDA split decode of Qwen3.6-35B-A3B 1.3-1.5x, outputs unchanged (81 % of the predictions right; with them the replay's waits
  drop below Belady's without prediction). Next: prediction for prefill, confidence-based admission, spare VRAM as a second tier, GPU
  prefill from the slots, Vulkan slot imports, GPUDirect Storage, DeepSeek-V3.1 on a read-bound host.
  Round 9 (§144): a prefetch race fixed (since round 7 a slot taken for a read ahead could be taken again in the same loop, so multi-pass
  prefill with a large cache computed with wrong experts, the logits changing run to run); the largest automatic pass (2048 rows) when experts
  stay on disk: a 1705-token prompt reads 2.1-2.5x fewer bytes (31 / 23 against 65 / 57 GB), prefill 0-12 % faster on this 4 GB/s host. Admission by the router's score measured no
  better than a rank count (kept as `SHARPLIGHT_EXPERT_PREDICT_MASS`). Next: predicting two layers ahead, spare VRAM as a second tier, GPU
  prefill from the slots, Vulkan slot imports, GPUDirect Storage, DeepSeek-V3.1 on a read-bound host.
  Round 10 (§151): predicting two layers ahead (`SHARPLIGHT_EXPERT_PREDICT_AHEAD=2`, opt-in) measured on emulated slow drives
  (`SHARPLIGHT_EXPERT_READ_LIMIT_MBPS` / `_LATENCY_US`) and in a timed replay: no gain where reads are bandwidth-bound (the drive is
  already busy), at most 5 % fewer waits with a per-read latency, where reading all 8 ranks one layer ahead with 32 reads in flight gains
  more (waits -21 %). CUDA split decode text is still not reproducible run to run (the time-measured split, not the race). Next (#235):
  spare VRAM as a second tier, GPU prefill from the slots, chunked-pass prediction, Vulkan slot imports, GPUDirect Storage, DeepSeek-V3.1.
  Round 11 (§156): the read depth and the prediction's ranks are chosen at load from a probe of the drive (`ExpertReadTuning`): the thread
  reader doubles its depth (up to 64) while the throughput still scales, and every rank is read ahead where one read takes ≥ 8 reads' share
  of the bandwidth. With 5 ms per read: 8 → 32-64 in flight and all ranks, waits -29 / -34 %, decode +16 / +70 %; NVMe, bandwidth limits and 2 ms per
  read keep best 5. Next (#257): io_uring ring depth, spare VRAM as a second tier, GPU prefill from the slots, chunked-pass prediction,
  Vulkan slot imports, GPUDirect Storage, DeepSeek-V3.1.
- **Chunked delta rule, split form**: tried and dropped (#115, benchmarks §134). FLA's split (short sequential state pass,
  chunk-parallel W / U0 and output kernels) made 27B prefill 1–4 % slower on Vulkan and CUDA: the new kernels are bound by
  memory traffic and the sequential pass only got 1.6x shorter. The patch is in `bench/results/s134/`. The remaining
  lever is the CUDA build of the fused pass, 35 % slower than Vulkan's (#164).
- **Chunked scans for other recurrences**: Mamba-2 SSD runs on the chunked delta-rule kernels (benchmarks §135; computing
  C Bᵀ once per group instead of per head is open, #162); RWKV-7 needs a formulation for its per-channel decay and low-rank
  term (FLA `chunk_dplr`, #161).
- **ONNX `LinearAttention`**: all four rules with a per-head decay (or none), grouped query heads included, run on the
  chunked delta-rule kernels (benchmarks §132, §159); only per-key-dim decay takes the per-column kernel. Grouped heads
  compute the key/value-head work (k planes, solve, Tb) once per key/value head and carry the state once per query head:
  the state pass is latency-bound, so one state per key/value head would be slower (#277, §219).

CPU:

- Polynomial `exp`. Conv / MatMul epilogues (§21), the attention-scale fold (§25) and the single-pass vectorized
  LayerNorm (§119) are done.
- Conv GEMM: one implicit GEMM over N·H·W with in-task packing and a shifted stride-1 form reaches 1.6-2.2 TFLOPS per
  conv (§25); channels-last convs with layout propagation are done (§30). Winograd F(4x4, 3x3) on the channels-last layout
  (§117): 1.2-2.3x per isolated conv at 3.6x the direct conv's (still f32-class) error, but inside models only AVX2 at batch
  ≥ 4 gains (ResNet-50 b8 -10 %), so it is on there and off with AVX-512 (`SHARPLIGHT_CPU_WINOGRAD`); its transformed
  weights from DRAM and cross-CCD operand traffic are the limits. Channels-last pooling runs four channel vectors per
  pass with a separable form for stride-1 windows (§153: 2.3-2.8x per pool in ResNet-50 / yolov10n, under 1 % of either model now).
- 128-bit GEMM / channels-last conv kernels for the v128 tier and channels-last on NEON are done (§121). The v128 tier
  has SSSE3 `pmaddubsw` int dots and tiled attention too (§124: decode near AVX2, prefill ~half of it). Next: an int8 GEMM
  for prompt-sized quantized matmuls on every tier (#80); SVE kernels.

## Precision options

Defaults keep near-f32 accuracy, except that matmuls over 2+ activation rows multiply f16 activations on tensor cores
(E4M3 with block scales for FP8 weights from 17 rows, as vLLM does); single-row decode stays on the f32 matvec (§19).
`--reduced-precision` (`LlmLoadOptions.AllowReducedPrecision`,
`CompileOptions.AllowReducedPrecision`) opts in to faster f16 paths, e.g. one f16 product instead of two in the chunked
delta rule: about 3 % of 27B prefill, 10 % at FP8 with 512-token prompts, and no difference in greedy output in the tests
of §18. It also stores the gated delta rule's recurrent state in bf16 (`LlmLoadOptions.RecurrentStateType`, diagnostic
override `SHARPLIGHT_RECURRENT_STATE=f32|bf16|f16`): the token-by-token kernel rounds the state after every row (so MTP
verification still matches plain decoding), the chunked prefill after every 64-row chunk (so prefill passes cut at chunk ends
give the outputs of one pass, §126). On the 27B FP8 it halves the `delta_rule`
kernel (226 → 108 us per layer at 64 decode rows) and cuts the step GPU time by about 3 % at 16 rows and 9 % at 64. f16 is
more accurate but its integer round-to-nearest-even conversion eats most of the gain (−1.4 % at 64 rows). The other recurrences
(`SelectiveScan` of Mamba-1 / Mamba-2 / PLaMo-2 layers, `Wkv6` / `Wkv7`) store their state in the same type, rounded after every
token on every provider (§126; granite-4.0-h-350m bf16: 100 % of the teacher-forced steps within 2 % of the f32 logit spread).

`CompileOptions.MatrixPrecision = MatrixPrecision.Fast` (`SHARPLIGHT_MATRIX_PRECISION=fast`, OnnxBench `--fast-precision`)
is the opt-in TF32-class mode for f32 GEMMs, convs and encoder attention on Vulkan (§33). It uses one tensor-core product
of row-scaled 11-bit inputs per multiply-add instead of the strict three-product split. Its error against an f64
reference is 5.6-6.8e-4 (ORT TF32: 5.5-7.9e-4). It is 1.1-2.2x faster than strict on encoders, and matches or beats ORT's
TF32 default on vit, whisper, bert, convnext and resnet50. `AllowReducedPrecision` takes precedence when both are set.
Devices without f16 matrix units keep strict. Large single-batch bmms (raft) take it through per-call split operands (§246). Open: the q4 decoders do not use it yet.

`MatrixPrecision.Full` (`SHARPLIGHT_MATRIX_PRECISION=full`, §208) is the opt-in in the other direction: strict, and matmuls on f16 / bf16
weights keep f32-accurate activations on the GPU (split activations, two tensor-core products). It takes 1.1-2.4x the default's prefill
time; decode of a single sequence is unchanged. Open: expert products run the f32 grouped GEMM there.

## Multi-node inference

- **Pipeline parallel across a cluster**: done in round 1 ([multinode.md](multinode.md), benchmarks §88): `Sharplight.Distributed`'s
  remote execution provider, whose devices are segment workers (`sharplight segment-worker`, `SegmentWorker`) that load only their own
  layers from their local copy (fingerprint-checked), keep the KV cache of those layers and exchange only boundary activations, worker to
  worker over persistent TCP streams (mutual TLS optional); `--workers` on the CLI and `serve`, `workers` per hosted model. Output equals
  the single-machine run (tokens and logits); a lost or hung worker fails the request in under a second or at the heartbeat timeout.
  Chunked prefill overlaps the stages; several decoders over one pipeline overlap their steps. Round 2 (§115): f16 / bf16 boundary
  values (`RemoteSegmentOptions.BoundaryPrecision`, half the bytes per hop); the per-step protocol cost measured at ~0.1 ms on an idle
  machine (round 1's 0.15-0.35 ms was a contended pod). Next: concurrent executions on a
  worker, verifying the RDMA transport (`RdmaSegmentTransport`, #58: verbs over a TCP bootstrap, tested on an in-process fabric) on hardware.
- Later: tensor and expert parallel across nodes for RDMA networks (InfiniBand / RoCE) and large MoE models; over TCP the
  per-layer all-reduces cost several milliseconds per token.

## Android (later)

Target: Sharplight as an on-device runtime on Android (arm64), first for ONNX models on the CPU, where the desktop CPU provider
already runs at 0.62-1.53x onnxruntime's time (§98), then small LLMs. The competitor there is onnxruntime Mobile with XNNPACK and
llama.cpp's ARM CPU and Adreno OpenCL backends. Status and open steps: [android.md](android.md) (#32: the CPU and Vulkan providers
read Android's kernel files and loader, big.LITTLE-aware default threads; no Android build, sample or device run yet).

- **Runtime**: Core, importers and the CPU and Vulkan providers built for `android-arm64` (.NET for Android, NativeAOT for size and
  startup); a small sample app.
- **CPU first**: most CPU kernels use portable `Vector128` / `Vector256`, which map to NEON; the paths written with x86
  intrinsics (AVX2 / AVX-512 / FMA) need arm64 counterparts. Then dot-product (`sdot`), int8 matrix (`i8mm`) and, on the
  newest chips, SME2 kernels; big.LITTLE-aware threading (pin to performance cores); measure against onnxruntime + XNNPACK.
- **Vulkan second**: a mobile capability profile checked against Android's Vulkan baseline profile (no cooperative matrix, so
  the shader-math GEMMs; subgroup sizes 16-128; small storage-buffer ranges, so weights split across bindings; f16 / int8
  arithmetic), plus a per-driver workaround list (Adreno, Mali, Xclipse, PowerVR).
- **NPU later**: an execution provider for phone NPUs (Qualcomm QNN / Hexagon, MediaTek NeuroPilot, LiteRT on Google Tensor)
  for fixed-shape graphs; an OpenCL path for Adreno only if Vulkan stays behind there.
- Testing needs real devices (one Adreno, one Mali at least) or a device farm; the emulator's Vulkan is not representative.

## Other

- `optimize` command for `.slm` packages: done (`sharplight-convert optimize`, see [model-format.md](model-format.md)).
- Re-quantizing `.slm` weights without the source: done (`sharplight-convert quantize`, #44; llama.cpp mixes such as Q4_K_M, importance matrices from `llama-imatrix`, Q2_K / Q3_K / IQ4_NL / IQ4_XS encoders, #245). Open: an engine-side calibration pass that collects the importance matrix itself, IQ2 / IQ3 encoders.
- Offline compilation for devices not present: portable code for any exported or shipped profile (Vulkan, CUDA, Metal), and
  profiles of known NVIDIA GPU models built without the device (`IKnownDeviceCatalog`, `precompile --profile cuda:rtx-4090`, #34).
  Known Apple GPU families for Metal: done (`precompile --profile metal:apple7`, #252).
  Open: driver-independent cubins compiled offline for a known model's real architecture,
  choosing a known device in Studio's precompile dialog (follow-up issues of #34).
- `vkCreateDevice` failures when tests create devices in parallel: done (#35). Device creation and teardown are serialized
  process-wide and transient failures are retried (`VulkanDevice.CreateDeviceSerialized`,
  `DeviceLifetimeTests.OpenAndDisposeDevicesInParallel`). Stress run (#511, RTX PRO 6000 on driver 610.57, plus the test loop on
  RADV / Mesa 26.1): about 14,000 calls, no failure and no retry: 4 suites in concurrent processes, then each with parallel
  collections (partly concurrent, limited by memory). 23 control runs without lock and retries were clean too,
  so the original flake no longer reproduces on this driver
  and the run does not show that the lock is what prevents it.
