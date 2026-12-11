using System.Globalization;
using Sharplight.Runtime;

namespace Sharplight.Shaders;

/// <summary>
/// Every <c>SHARPLIGHT_*</c> feature toggle (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) read by the Shaders project, read once per process.
/// The switches are diagnostics and tuning knobs: the defaults are the shipped behavior, and each "disable" switch
/// selects a kernel that is also the portable fallback on devices lacking the feature.
/// <list type="bullet">
/// <item><c>SHARPLIGHT_DUMP_KERNELS=&lt;dir&gt;</c>: write the source and macros of every compiled kernel to the directory, and next to it the
/// code it compiled to (<c>.spv</c> SPIR-V, <c>.cu.txt</c> CUDA C++ / PTX, <c>.metal</c>); kernels written in CUDA C++ as <c>.cu</c> (the source with its
/// headers and macros, buildable with nvcc) and <c>.cu.txt</c>.</item>
/// <item><c>SHARPLIGHT_COMPILE_THREADS=n</c>: number of kernels compiled with Slang at the same time (default: half the processor
/// count, between 2 and 8; more threads make the weight upload that overlaps the compilation slower).</item>
/// <item><c>SHARPLIGHT_COMPILE_IDLE_MS=n</c>: a compile worker idle for n ms releases its Slang global session (~190 MB of native memory)
/// and ends (default 5000; negative = keep the sessions for the life of the process, as before #640).</item>
/// <item><c>SHARPLIGHT_NO_DUAL=1</c>: do not fuse gate/up matmul pairs into one dual matvec.</item>
/// <item><c>SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS=n</c>: fewest rows from which AQLM products decode their weight into an f16 panel and run the
/// dense GEMMs on it (0: never; #519).</item>
/// <item><c>SHARPLIGHT_CODEBOOK_PANEL_SLOTS=0|1</c>: decoded codebook panels in two alternating panel slots (1; default on CUDA, where a
/// panel's decode then runs next to the previous panel's GEMMs) or in scratch that lives for their unit (0; default elsewhere; #635).</item>
/// <item><c>SHARPLIGHT_NO_LAUNCH_BATCH=1</c>: emit every generated elementwise / copy kernel as its own launch instead of running the
/// small independent ones of a dependency level as one launch.</item>
/// <item><c>SHARPLIGHT_ARENA_FRESH_LEVELS=n</c>: the activation arena avoids bytes freed within n dependency levels (default 2; 0 = plain
/// first fit); <c>SHARPLIGHT_ARENA_FRESH_VALUES=0</c>: only scratch tensors avoid them (#589); <c>SHARPLIGHT_ARENA_FRESH_ANCESTORS=0</c>:
/// also bytes whose accesses all come from ancestors of the writer (#595).</item>
/// <item><c>SHARPLIGHT_NO_TOPK_REGISTER_ROW=1</c>: the router top-k keeps per-lane sorted lists instead of the row in registers.</item>
/// <item><c>SHARPLIGHT_NO_GROUPED_KEY_HEADS=1</c>: materialize the in-place head repeats (Tile) of a delta rule's q / k instead of
/// reading key head h / repeats in the kernel.</item>
/// <item><c>SHARPLIGHT_NO_NORM_Q8_COPY=1</c>: int-dot matvecs quantize a row norm's output with their own launch instead of reading
/// q8_1 rows the norm wrote (decode steps).</item>
/// <item><c>SHARPLIGHT_NO_INT_DOT_EPILOGUE=1</c>: run the elementwise group consuming a matmul of int-dot weights (activation, gates)
/// as its own launch instead of in the int-dot matvec's store.</item>
/// <item><c>SHARPLIGHT_GEMM_TM=0</c>: devices with Metal 4 tensor operations (<c>matrix_tensor_ops</c>) run the 8x8 prefill GEMM's products on
/// simdgroup matrices instead of <c>matmul2d</c> (#717).</item>
/// <item><c>SHARPLIGHT_GEMM_TM_FORM=1</c>: the tensor-operation <c>gemm_sg</c> keeps its 64 x 128 tiles staging x and W instead of the
/// 128 x 64 tiles reading x from device memory (#1310).</item>
/// <item><c>SHARPLIGHT_GEMM_SG_DUAL=0</c>: gate / up pairs on the tensor-operation <c>gemm_sg</c> run as two GEMMs plus their elementwise
/// group instead of the dual launch (#1310).</item>
/// <item><c>SHARPLIGHT_MOE_TM=0</c>: devices with Metal 4 tensor operations run the grouped expert GEMM's (<c>moe_gemm_cm</c>) products on
/// simdgroup matrices instead of <c>matmul2d</c> (#855).</item>
/// <item><c>SHARPLIGHT_CONV_TM=0</c>: devices with Metal 4 tensor operations run the implicit-GEMM convolution's (<c>conv_cm</c>) products on
/// simdgroup matrices instead of <c>matmul2d</c> (#1139).</item>
/// <item><c>SHARPLIGHT_GEMM_SG=0</c>: devices with only 8x8 subgroup matrices (Metal) run prefill matmuls on the SIMT GEMM instead of
/// <c>gemm_sg</c>.</item>
/// <item><c>SHARPLIGHT_NO_BIAS_FOLD=1</c>: do not add matmul biases in the single-row matvec's store.</item>
/// <item><c>SHARPLIGHT_NORM_WIDE=0</c>: fused row norms of 4096 values and more keep 256-thread workgroups at decode-size steps on
/// CUDA instead of 1024; <c>SHARPLIGHT_NORM_THREADS=n</c>: threads per workgroup of every fused row norm (experiments).</item>
/// <item><c>SHARPLIGHT_NORM_INVARIANT=0</c>: the 256-thread form of those norms sums in its own order instead of the 1024-thread form's (#1453).</item>
/// <item><c>SHARPLIGHT_NO_CONV_EPILOGUE=1</c>: run the elementwise group consuming a convolution (activation, residual add) as its
/// own launch instead of in the convolution's store.</item>
/// <item><c>SHARPLIGHT_NO_MATMUL_EPILOGUE=1</c>: run the elementwise group consuming a weight matmul (bias, activation, residual
/// add) as its own launch instead of in the split-f16 GEMM's store.</item>
/// <item><c>SHARPLIGHT_NO_NARROW_CONV=1</c>: run convolutions with up to 8 output channels through the implicit GEMMs instead of
/// the per-pixel conv_narrow kernel.</item>
/// <item><c>SHARPLIGHT_NO_STRIDED_LAYERNORM=1</c>: copy a channel-strided LayerNorm input (the channels-last view of an NCHW
/// tensor) to a dense temporary instead of normalizing it in place.</item>
/// <item><c>SHARPLIGHT_NO_FUSED_CONCAT=1</c>: copy each input of a concatenation with its own launch instead of one launch over
/// the output.</item>
/// <item><c>SHARPLIGHT_NO_GROUP_MERGE=1</c>: fuse only consecutive elementwise nodes (no merging of groups along data flow).</item>
/// <item><c>SHARPLIGHT_NO_GATHER_FOLD=1</c>: materialize row gathers (GatherAxis on axis 0, e.g. the per-expert biases of the
/// selected experts) with their own launch instead of reading the rows in place inside the fused elementwise group consuming them.</item>
/// <item><c>SHARPLIGHT_NO_SCHEDULE=1</c>: keep graph order instead of grouping launches by dependency level.</item>
/// <item><c>SHARPLIGHT_NO_REPACK=1</c>: keep Q8_0 and MXFP4 weights in the file layout (no aligned-quants repack).</item>
/// <item><c>SHARPLIGHT_REPACK_MXFP4=0</c>: keep MXFP4 expert tensors in the file layout (no 16-row-group split into aligned codes
/// and scales, <c>WeightRepack.Mxfp4Split</c>).</item>
/// <item><c>SHARPLIGHT_ROW_INVARIANT=n</c>: rows up to which a step computes every row like a single-row step, overriding
/// <c>CompileOptions.RowInvariantRows</c> (speculative decoding sets it to the verification rows; 0 turns it off).</item>
/// <item><c>SHARPLIGHT_ROW_INVARIANT_STEPS=0</c>: a program compiled with row-invariant rows runs them for every step, prompt chunks and plain
/// decode rows included, instead of choosing per step (<c>WellKnown.RowInvariantStepSymbol</c>, #794).</item>
/// <item><c>SHARPLIGHT_MMVQ_BLOCK=0</c>: keep the 32-value block formats (Q8_0 as stored, Q4_0, Q5_0, IQ4_NL, MXFP4, and Q4Z / Q8Z / NVFP4 / NVFP4_GS) on the f32
/// matvecs instead of the integer-dot matvec.</item>
/// <item><c>SHARPLIGHT_MMVQ_MAX_ROWS=n</c>: largest activation row count served by the integer-dot matvec (default 8; for
/// Q8_0 16 on devices without the f16 tensor-core path and 4 where the direct skinny GEMM takes 5-8 rows; K-quants on CUDA 4 where the
/// skinny GEMM takes 5-8 rows).</item>
/// <item><c>SHARPLIGHT_CUDA_KQ_SKINNY=0|1</c>: CUDA K-quant matmuls keep the integer-dot matvec up to 8 rows (0) or take the skinny GEMM from 5
/// rows (1, there the hand-written K-quant GEMM since #599); default 1, on Ada (compute capability 8.9) only where the hand-written K-quant GEMM takes 5-8 rows (#601).</item>
/// <item><c>SHARPLIGHT_MMVQ_METAL_MAX_ROWS=n</c> / <c>SHARPLIGHT_MMVQ_METAL_Q8_MAX_ROWS=n</c>: largest activation row count of the integer-dot matvec
/// on Metal for every format but Q8_0 (default 2) / for Q8_0 (default 4); <c>SHARPLIGHT_MMVQ_METAL_ROWS=0</c>: several weight rows per workgroup
/// from 4 rows there (default one; #800).</item>
/// <item><c>SHARPLIGHT_MMVQ_LAYOUT=rows,subgroups</c>: force the integer-dot matvec's weight rows and subgroups per workgroup.</item>
/// <item><c>SHARPLIGHT_MMVQ_CUDA_ROWS_TABLE=4:1,8:2,d8:1</c>: weight rows per workgroup of the CUDA integer-dot matvec by bucket
/// (<c>d</c> = dual gate / up), replacing the default rule for the listed buckets.</item>
/// <item><c>SHARPLIGHT_MMVQ_MACROS=NAME=value,...</c>: extra macros for the integer-dot matvec's 2-8-row buckets (kernel experiments).</item>
/// <item><c>SHARPLIGHT_FP8_CVT=0</c>: CUDA C++ kernels decode E4M3 weights with integer operations instead of the hardware conversion
/// <c>cvt.rn.f16x2.e4m3x2</c> (sm_89 and later; same weights, #2434).</item>
/// <item><c>SHARPLIGHT_ALIGNED_LOADS=MV,KQ,SK,MQ,ATT,CV,CH</c>: kernel families whose vector loads / stores declare 16-byte (CH: 8-byte)
/// alignment on SPIR-V / Metal (matvecs, gemm_kq, the skinny GEMM, the integer-dot matvec, attention K / V, the f32 → f16 activation
/// conversions, chunked.slang's P stores; #189, #627, common.slang <c>SL_A16_*</c>), replacing the default (<c>MQ</c>, <c>MV</c>, <c>CV</c>
/// and <c>CH</c> on devices with <c>aligned_vector_loads</c>: NVIDIA Ada and Blackwell on Vulkan, #517 / #626 / #627; <c>SK</c> for MXFP4R
/// weights there, for E4M3 weights only with <c>aligned_skinny_loads</c>: Blackwell); <c>0</c>: none.</item>
/// <item><c>SHARPLIGHT_MMQ=0|all|fmt,fmt</c>: weight formats whose prefill matmuls use the int8 tensor-core GEMM (q8_1
/// activations, <c>mmq.slang</c>) instead of the f16 one: none, every supported format (q8_0, q4_k, q5_k, q6_k, iq4_nl, iq4_xs),
/// or a list (default: iq4_nl, iq4_xs, and q8_0 for matmuls with N and K of at least 4096; an explicit list drops that size
/// limit). Disabling <c>matrix_int8</c> turns it off as well.</item>
/// <item><c>SHARPLIGHT_MMQ_MIN_ROWS=n</c>: activation rows from which the int8 GEMM serves a matmul (default 33).</item>
/// <item><c>SHARPLIGHT_MMQ_CFG</c>, <c>SHARPLIGHT_MMQ_CFG64=wm,wn,fm,fn</c>: force the layout of the 128- and 64-token int8 GEMM
/// tiles. <c>SHARPLIGHT_MMQ_GENERIC=1</c>: scale its accumulators through the per-element (layout independent) path.
/// <c>SHARPLIGHT_MMQ_BK=32|64|128</c>: preferred K step of the int8 GEMM (default 128, 64 for Q6_K).</item>
/// <item><c>SHARPLIGHT_LIBRARY_GEMM_MIN_ROWS=n</c>: rows from which matmuls run on the vendor GEMM library (DeviceFeatures.LibraryGemm;
/// default 256).</item>
/// <item><c>SHARPLIGHT_FP8_GEMM=0</c>: run prefill matmuls with block-scaled E4M3 weights on the f16 tensor-core GEMM instead of the
/// fp8 one (<c>gemm_fp8.slang</c>, E4M3 activations). Disabling <c>matrix_fp8</c> turns it off as well.
/// <c>SHARPLIGHT_FP8_GEMM_MIN_ROWS=n</c>: activation rows from which the fp8 GEMM serves a matmul (default 17).
/// <c>SHARPLIGHT_FP8_DUAL=0</c>: run gate/up style matmul pairs as two fp8 GEMMs plus the elementwise launch instead of one
/// dual fp8 GEMM with the elementwise group as its epilogue. <c>SHARPLIGHT_FP8_DUAL_MAX_ROWS=n</c>: largest batch it serves
/// (default: every batch for which the separate GEMMs would not split K, and 17-64 rows).</item>
/// <item><c>SHARPLIGHT_NATIVE_GEMM_MIN_ROWS=n</c>: activation rows from which the hand-written provider GEMMs serve a matmul
/// (DeviceFeatures.NativeGemmFp8; default 256).</item>
/// <item><c>SHARPLIGHT_GEMM2=0</c>: use the older gemm_cm tensor-core GEMM instead of gemm_cm2.</item>
/// <item><c>SHARPLIGHT_GEMM_WIDE=0</c>: keep large SIMT (f32) matmuls on the 64 x 64 gemm tile instead of the 128 x 128 gemm_wide;
/// <c>=force</c> also uses gemm_wide on devices whose workgroup memory it would fill.</item>
/// <item><c>SHARPLIGHT_GEMM2_CFG=wm,wn,fm,fn</c>: force one gemm_cm2 warp/fragment layout (must give 128x128 tiles).</item>
/// <item><c>SHARPLIGHT_GEMM2_SKINNY=0</c>: always use 128-token gemm_cm2 tiles (no 32/64-token tiles for small batches).</item>
/// <item><c>SHARPLIGHT_GEMM2_CFG32</c>, <c>SHARPLIGHT_GEMM2_CFG64=wm,wn,fm,fn</c>: force the layout of the 32- and 64-token
/// gemm_cm2 tiles.</item>
/// <item><c>SHARPLIGHT_SKINNY_GEMM=0</c>: serve small-batch matmuls (2-16 rows for formats without an integer-dot matvec such
/// as f16, bf16, FP8, NVFP4; 9-16 rows for Q8_0 and the K-quants) with the multi-row f32 matvec, the integer-dot matvec and
/// gemm_cm2 (split-K) instead of the skinny tensor-core GEMM (<c>matmul_skinny.slang</c>: every weight read once, K split
/// inside the workgroup; matrices with fewer than 1024 output rows, or 4096 above 8 rows, stay on the split-K kernels).
/// <c>SHARPLIGHT_SKINNY_MAX_ROWS=n</c>: largest row count it serves at every width (default 16 for N of at least 4096, at most
/// 64). <c>SHARPLIGHT_SKINNY_CFG=fn,sg,bk</c>: force its weight fragments per workgroup, subgroups per workgroup and K block.
/// <c>SHARPLIGHT_SKINNY_X16=0</c>: convert f32 activation rows while staging instead of reading the shared f16 copy.
/// <c>SHARPLIGHT_SKINNY_DIRECT=0</c>: always stage its operands in shared memory (no direct fragment loads).
/// <c>SHARPLIGHT_FP8_MATVEC_ROWS=single[,dual]</c> / <c>SHARPLIGHT_HALF_MATVEC_ROWS=single[,dual]</c>: rows up to which plain CUDA compiles keep FP8 /
/// 16-bit matmuls (gate / up pairs) on the f32 split-K matvec.</item>
/// <item><c>SHARPLIGHT_GEMM_WAVE=n</c>: tensor-core GEMM tiles assumed to run at once when choosing K splits (default: the
/// device's compute units, 192 when unknown); <c>fixed</c> restores the earlier 192-tile splits.</item>
/// <item><c>SHARPLIGHT_ATTN_FE_CAUSAL=0</c>: causal single-sequence prefill attention on the general flash kernel <c>fa</c>
/// instead of <c>fe</c>.</item>
/// <item><c>SHARPLIGHT_ATTN_FM=0</c>: causal prompt rows on Metal (8x8 fragments) without <c>fm</c> (#656): <c>fa</c> where its tiles fit,
/// else the per-(head, query) kernel. <c>SHARPLIGHT_ATTN_FM_CFG=bk,qreg</c>: its keys per tile and query fragments in registers.</item>
/// <item><c>SHARPLIGHT_ATTN_FM_FULL=0</c>: bidirectional (encoder) attention on Metal devices without tensor operations (M1-M4) on <c>fa</c>
/// FA_FRAG8 instead of <c>fm</c>'s FULL_ATTN form (#1440).</item>
/// <item><c>SHARPLIGHT_ATTN_FA_TM=0</c>: devices with Metal 4 tensor operations run <c>fa</c>'s products (bidirectional / encoder attention and
/// the prompt attention <c>fm</c> does not take) on 8x8 simdgroup matrices (FA_FRAG8) instead of <c>matmul2d</c> (FA_TM, #1140).</item>
/// <item><c>SHARPLIGHT_ATTN_FM_TM=0</c>: devices with Metal 4 tensor operations run <c>fm</c>'s products on simdgroup matrices instead of
/// <c>matmul2d</c> (#854). <c>SHARPLIGHT_ATTN_FM_TM_CFG=queries,keys[,qdev]</c>: the tensor form's tile (qdev 0 staged queries,
/// 1 f32 queries from device memory, 2 their f16 copy; a tile that does not fit falls back to the lowering's choice);
/// <c>SHARPLIGHT_ATTN_FM_TM_PF=0</c>: its K / V tiles without register prefetch; <c>SHARPLIGHT_ATTN_FM_TM_KVDEV=0</c>: f16 caches staged as
/// well instead of read from the cache by the products, <c>SHARPLIGHT_ATTN_FM_TM_KVCONV=0</c>: quantized caches staged per tile instead of
/// converted into an f16 scratch by a pass of their own (#910). <c>SHARPLIGHT_ATTN_FM_TM_QKS=n</c> (#1217): slices of the score product's
/// reduction over the SIMD-groups at head sizes above 256 (1, 2, 4 or 8; 1 = one product of all 8 SIMD-groups).</item>
/// <item><c>SHARPLIGHT_ATTN_FM_REG=0</c>: <c>fm</c>'s tensor form without the register form (#2425: per-SIMD-group products on cooperative
/// input tensors, everything in registers) that prompt steps of one run of at least 64 rows take at head sizes up to 128.</item>
/// <item><c>SHARPLIGHT_MV_ROWS=n</c>: output rows per workgroup of the single-row split-K matvec (default 2 for single matrices
/// with at least 1024 rows, else 1; 1 restores one row per workgroup). <c>SHARPLIGHT_MV_INVARIANT_ROWS=single[,dual]</c>: the same
/// for the row-invariant 2-8-row buckets (SPIR-V default 8 for single matrices and 2 for dual pairs from 1024 rows, else the single-row count).</item>
/// <item><c>SHARPLIGHT_MV_XSUM=0|1</c>: split-K matvecs sum each accumulator over the subgroup with its own WaveActiveSum (0) or all of a
/// thread's accumulators in one transposed butterfly (1; bit-identical, #77). Default 1 on CUDA and on Vulkan devices with
/// <c>subgroup_sum_tree</c> (NVIDIA Ada and Blackwell, #510 / #616), else 0.</item>
/// <item><c>SHARPLIGHT_FP8_DUAL_TALL=0</c>: the dual fp8 gate / up GEMM keeps 64-row tiles above 64 rows.</item>
/// <item><c>SHARPLIGHT_NORM_HALF_COPY=0</c>: row norms and dual GEMMs feeding matmuls do not also write the f16 activation copy the
/// tensor-core GEMMs read; a separate conversion launch makes it.</item>
/// <item><c>SHARPLIGHT_F16_RANGE=0</c>: the f16 activation copies of values no norm bounds are plain f16 rows instead of row-ranged
/// ones (<c>f16_range_scale</c> in common.slang: rows reaching 2^15 scaled by a power of two that the GEMMs undo), so values beyond
/// 65504 become infinities, as before the guard (for A/B measurements).</item>
/// <item><c>SHARPLIGHT_GEMM_BK=32|64</c>: preferred K block of gemm_cm2 (64 when K allows it).</item>
/// <item><c>SHARPLIGHT_GEMM_X16=0</c>: tensor-core GEMMs read f32 activations instead of an f16 copy.</item>
/// <item><c>SHARPLIGHT_GEMM_NV2=1</c>: default of <see cref="Runtime.MatMulKernelOptions.PreferWorkgroupMatrixGemm"/>.</item>
/// <item><c>SHARPLIGHT_GEMM_NV2_TILE=bt,bn,bk</c>: tile of the workgroup-matrix GEMM (default 128,128,32).</item>
/// <item><c>SHARPLIGHT_ATTN_FA=0</c>, <c>SHARPLIGHT_ATTN_SPLIT=0</c>, <c>SHARPLIGHT_ATTN_SEQ_FA=0</c>: disable tensor-core
/// flash attention, split-key decode attention, and flash attention for multi-sequence batches.</item>
/// <item><c>SHARPLIGHT_ATTN_DECODE=0</c>: disable split-K flash decoding (GQA-grouped decode attention with a run-time split
/// count); decode then uses the per-head split kernel. <c>SHARPLIGHT_ATTN_DECODE_CFG=wg,keys,splits[,rows]</c>: workgroups the split
/// count aims for, minimum keys per split, maximum splits (default 1024,128,64), and optionally key rows per lane group and batch.
/// Set, its target applies to every form, also to Metal's few-row form, which otherwise aims for one wave (GPU cores x 8, #1405).</item>
/// <item><c>SHARPLIGHT_ATTN_DECODE_FUSED=0</c>: merge the partials of split-K decoding in a separate <c>decode_combine</c> launch instead of in the last workgroup of each row.</item>
/// <item><c>SHARPLIGHT_ATTN_MQA=0</c>: disable the tensor-core attention for many query heads on one key row whose values are a
/// row prefix (absorbed multi-head latent attention, <c>fa_mqa</c>); prefill and decode then use the generic kernels.</item>
/// <item><c>SHARPLIGHT_DELTA_LPR</c>, <c>SHARPLIGHT_DELTA_DVB</c>, <c>SHARPLIGHT_SSM_LPR</c>: lanes per row and value-row
/// block of the delta-rule and selective-scan kernels.</item>
/// <item><c>SHARPLIGHT_MODAL_TB=n</c>: x rows the modal scan (<c>modal.slang</c>) loads ahead per block (default 16).</item>
/// <item><c>SHARPLIGHT_DELTA_CHUNK=0</c>: run the gated delta rule token by token for every batch (no chunked tensor-core form,
/// <c>chunked.slang</c>). <c>SHARPLIGHT_DELTA_CHUNK_MIN=n</c>: rows of a sequence from which the chunked form serves it (default
/// 64). <c>SHARPLIGHT_DELTA_CHUNK_BV=16|32|64</c>: state columns per workgroup of its sequential pass,
/// <c>SHARPLIGHT_DELTA_CHUNK_THREADS=128|256</c> its threads per workgroup.
/// <c>SHARPLIGHT_DELTA_CHUNK_PARTS=1|2</c>: force one f16 product or the two-part f16 split (near f32); by default one part at reduced
/// precision and where the rule's values come from a projection on non-f32 weights unless the precision is full (#1228).</item>
/// <item><c>SHARPLIGHT_DELTA_CHUNK_KV_SHARED=0</c>: LinearAttention with grouped query heads on the chunked kernels computes the k planes,
/// the decay sums and the solve per query head (as before #277) instead of once per key/value head.</item>
/// <item><c>SHARPLIGHT_WKV_CHUNK=0</c>: run the RWKV-7 recurrence token by token for every batch (no chunked f32 form,
/// <c>wkv7_chunked.slang</c>; runs from 128 rows take it, with <c>=1</c> from <c>SHARPLIGHT_DELTA_CHUNK_MIN</c> rows on). <c>SHARPLIGHT_WKV_CHUNK_BV=8|16</c>: value
/// channels per workgroup of its sequential pass (default 16 on CUDA, 8 on Vulkan).</item>
/// <item><c>SHARPLIGHT_CONV1D_PARALLEL=0</c>: run the causal conv1d of prefill batches token by token per channel (no
/// token-parallel <c>conv1d_tokens</c> + <c>conv1d_state</c>). <c>SHARPLIGHT_CONV1D_TOKENS=n</c>: tokens per thread of the
/// token-parallel form (default 8). <c>SHARPLIGHT_CONV_TOKENS_NATIVE=0</c>: the CUDA provider runs the q / k planes form as recurrent.slang's
/// <c>conv1d_tokens</c> instead of <c>conv_tokens_native.cu</c> (#2312); <c>SHARPLIGHT_CONV_TOKENS_NATIVE_ROWS=n</c>: its rows per lane (default 4).
/// <c>SHARPLIGHT_DELTA_CHUNK_PREP_NATIVE=0</c>: the CUDA provider runs the chunked gated delta rule's chunk preparation as chunked.slang's
/// <c>delta_chunk_prep</c> instead of <c>delta_chunk_prep_native.cu</c> (#2312).</item>
/// <item><c>SHARPLIGHT_MOE_MV_MAX</c>, <c>SHARPLIGHT_MOE_MMVQ_MAX</c>, <c>SHARPLIGHT_MOE_TILE</c>, <c>SHARPLIGHT_MOE_SCALAR_ROWS</c>,
/// <c>SHARPLIGHT_MOE_NO_COOP=1</c>: expert-matmul tuning (see <c>GraphLowerer.Moe.cs</c>). <c>SHARPLIGHT_MOE_GEMM2=0</c>: run
/// grouped expert matmuls on moe_gemm_cm instead of the expert-grouped gemm_cm2.</item>
/// <item><c>SHARPLIGHT_MOE_X16=0</c>: the expert-grouped gemm_cm2 gathers and converts the f32 activation rows itself (in every
/// column tile) instead of reading the expert-sorted f16 rows written once per routing by <c>moe_gather_x16</c>.</item>
/// <item><c>SHARPLIGHT_MOE_SKINNY=n</c>: average items per expert up to which the expert-grouped skinny GEMM serves the grouped
/// expert products (0: gemm_cm2 at every size).</item>
/// <item><c>SHARPLIGHT_MOE_WIDE=fm,fn,sg,ks,n</c>: wide expert tiles of the direct skinny GEMM (experiment, off by default).</item>
/// <item><c>SHARPLIGHT_MOE_BIAS_EPILOGUE=0</c>: add the routed experts' bias rows to a grouped expert product in a separate
/// launch instead of in the grouped GEMM's store.</item>
/// <item><c>SHARPLIGHT_MOE_DUAL=n</c>: gate / up expert pairs on one dual launch storing the elementwise group (bit 0 grouped
/// gemm_cm2, bit 1 expert-grouped skinny GEMM; default 3, 0: two launches and the group's).</item>
/// <item><c>SHARPLIGHT_SPLITK_EPILOGUE=0</c>: run a matmul's bias / residual group as its own launch instead of in the split-K
/// reduction of the f16 tensor-core GEMM.</item>
/// <item><c>SHARPLIGHT_NATIVE_GEMM_EPILOGUE=0</c>: keep f16-weight matmuls with a folded group off the hand-written f16 GEMM (#1691).</item>
/// <item><c>SHARPLIGHT_NATIVE_STREAM_MIX=0</c>: keep the hyper-connection stream mix as its own launch after the gate GEMM (#2819);
/// <c>SHARPLIGHT_NATIVE_STREAM_MIX_MIN_ROWS=N</c>: its first row count; <c>SHARPLIGHT_NATIVE_STREAM_MIX_CONFIG=0|1|3</c>: its only tile configuration.</item>
/// <item><c>SHARPLIGHT_NATIVE_EPILOGUE_CHOICE=0</c>: a fixed-batch product with a folded group takes the hand-written f16 GEMM at every
/// row count from 1,024 instead of where it is estimated faster than gemm_cm2 + the group's launch (#1706).</item>
/// <item><c>SHARPLIGHT_NATIVE_F16_WAVE_COST=0</c>: the hand-written f16 GEMM's tile choice without tensor copies counts a token tile past the
/// batch's last row as a full one and no stores (the estimate before #1706).</item>
/// <item><c>SHARPLIGHT_HALF_WEIGHT_EPILOGUES=0</c>: fold no elementwise group into f16 / bf16 weight matmuls (#1691).</item>
/// <item><c>SHARPLIGHT_SG_EPILOGUE=0</c>: Metal's <c>gemm_sg</c> (tensor operations) and its split-K reduction leave a folded group of f16 / bf16
/// weights to its own launch instead of applying it in their store (#1757).</item>
/// <item><c>SHARPLIGHT_SG_RESIDUAL=0</c>: Metal's <c>gemm_sg</c> (tensor operations) leaves the residual add of a fused <c>[Add]+RmsNorm</c> to
/// the norm's launch instead of adding it in its store (#2318).</item>
/// <item><c>SHARPLIGHT_GEMM_SG_DUAL_Y16_ONLY=0</c>: Metal's dual <c>gemm_sg</c> writes its f32 output rows also where every reader takes the
/// f16 copy (#2318).</item>
/// <item><c>SHARPLIGHT_SPLIT_REDUCE_COST=0</c>: the many-tile K split rule ignores the reduction (#1691).</item>
/// <item><c>SHARPLIGHT_PART_TILE_MAX_WHOLE=n</c>: whole tiles before a part-filled one that still take the part-tile K split (default 2, #1691).</item>
/// <item><c>SHARPLIGHT_FLAT_MATMUL_ROWS=0</c>: keep a weight matmul's static leading axes as leads of rows instead of one row axis (#1691).</item>
/// <item><c>SHARPLIGHT_FLAT_SYMBOLIC_MATMUL_ROWS=0</c>: keep a weight matmul's symbolic leading axis as leads of rows instead of the symbolic row axis T·N (#1717).</item>
/// <item><c>SHARPLIGHT_FP8_SHORT_TILES=1</c>: the fp8 GEMM takes 64-row tiles at 129-192 and 257-320 rows (opt-in).</item>
/// <item><c>SHARPLIGHT_MMQ_SHORT_MAX_ROWS=n</c>: the int8 / fp8 GEMMs take 64-row tiles exactly up to n rows.</item>
/// <item><c>SHARPLIGHT_MMQ_TILE_COST=0</c>: the int8 GEMM (<c>gemm_mmq</c>) takes 64-row tiles only up to 64 rows (before #1739), not by its
/// tile cost model for K up to 1,024.</item>
/// <item><c>SHARPLIGHT_CONV_NO_MATRIX=1</c>: run convolutions on the SIMT conv_gemm instead of the cooperative-matrix conv_cm.</item>
/// <item><c>SHARPLIGHT_MTL_SLANG_KEEP_LOCALS=0</c>: compile Metal kernels without Slang's standard debug information, which lets Slang fold
/// groupshared loads past barriers (#827, <see cref="MetalKeepsLocals"/>).</item>
/// <item><c>SHARPLIGHT_DFT_DIRECT=1</c>: lower every <c>Dft</c> to the direct O(L²) kernel instead of the mixed-radix FFT (#1022).</item>
/// <item><c>SHARPLIGHT_SPLIT_REDUCE=0</c>: max / min reductions of few outputs over many values stay on one workgroup per output (#1716).</item>
/// <item><c>SHARPLIGHT_INDEXER_BLOCK_KEYS=0</c>: IndexerTopK mean groups recompute each group's normed, rotated mean key per query row instead
/// of scoring the keys index_block_keys computes once per launch (#2660).</item>
/// <item><c>SHARPLIGHT_INDEXER_ROW_SCORES=0</c>: IndexerTopK mean groups score a query row that is alone in its run (decode) through
/// index_block_keys and the tiled product too, instead of index_scores_row's fused mean keys (#2689).</item>
/// <item><c>SHARPLIGHT_INDEXER_BLOCK_KEYS_RUNS=0</c>: index_block_keys of multi-sequence steps launches one grid row per query row (all but each
/// run's last returning at once) instead of one per run (#2897).</item>
/// <item><c>SHARPLIGHT_INDEXER_SELECT_SG=0</c>: IndexerTopK selects with the 8-bit radix passes over the score row in memory instead of
/// index_select's subgroup form (three radix passes over the row in registers, ordered listing through bitmaps, #2689).</item>
/// </list>
/// </summary>
internal static class DiagnosticSwitches
{
    /// <summary>False (<c>SHARPLIGHT_INDEXER_BLOCK_KEYS=0</c>) when IndexerTopK mean groups keep the per-row mean keys (#2660).</summary>
    public static bool IndexerBlockKeys { get; } = ReadBool("SHARPLIGHT_INDEXER_BLOCK_KEYS") is not false;

    /// <summary>False (<c>SHARPLIGHT_INDEXER_BLOCK_KEYS_RUNS=0</c>) when index_block_keys launches one grid row per query row, not per run (#2897).</summary>
    public static bool IndexerBlockKeysRunGrid { get; } = ReadBool("SHARPLIGHT_INDEXER_BLOCK_KEYS_RUNS") is not false;

    /// <summary>False (<c>SHARPLIGHT_INDEXER_ROW_SCORES=0</c>) when lone query rows of IndexerTopK mean groups keep the block keys (#2689).</summary>
    public static bool IndexerRowScores { get; } = ReadBool("SHARPLIGHT_INDEXER_ROW_SCORES") is not false;

    /// <summary>False (<c>SHARPLIGHT_INDEXER_SELECT_SG=0</c>) when IndexerTopK keeps the portable radix selection (#2689).</summary>
    public static bool IndexerSelectSubgroup { get; } = ReadBool("SHARPLIGHT_INDEXER_SELECT_SG") is not false;

    /// <summary>Directory receiving every compiled kernel's source, or null.</summary>
    /// <summary>False (<c>SHARPLIGHT_GEMM_SG=0</c>) when devices with 8x8 subgroup matrices keep the SIMT GEMM for prefill.</summary>
    public static bool SmallMatrixGemm { get; } = ReadBool("SHARPLIGHT_GEMM_SG") is not false;

    /// <summary>False (<c>SHARPLIGHT_GEMM_TM=0</c>) when <c>gemm_sg</c> keeps its simdgroup-matrix products on devices with tensor operations.</summary>
    public static bool TensorOpsGemm { get; } = ReadBool("SHARPLIGHT_GEMM_TM") is not false;

    /// <summary>
    /// The tensor-operation form of <c>gemm_sg</c> (<c>SHARPLIGHT_GEMM_TM_FORM</c>): 2 (default) = 128 tokens x 64 rows on 4 SIMD-groups with x
    /// read from device memory by the tensor operation (#1310), 1 = the 64 x 128 tile on 8 SIMD-groups with x and W staged (#717).
    /// </summary>
    public static int TensorOpsGemmForm { get; } = ReadInt("SHARPLIGHT_GEMM_TM_FORM") == 1 ? 1 : 2;

    /// <summary>False (<c>SHARPLIGHT_MOE_TM=0</c>) when <c>moe_gemm_cm</c> keeps its simdgroup-matrix products on devices with tensor operations.</summary>
    public static bool TensorOpsMoe { get; } = ReadBool("SHARPLIGHT_MOE_TM") is not false;

    /// <summary>False (<c>SHARPLIGHT_CONV_TM=0</c>) when <c>conv_cm</c> keeps its simdgroup-matrix products on devices with tensor operations.</summary>
    public static bool TensorOpsConv { get; } = ReadBool("SHARPLIGHT_CONV_TM") is not false;

    public static string? DumpKernelsDirectory { get; } = Read("SHARPLIGHT_DUMP_KERNELS");

    /// <summary>
    /// True (<c>SHARPLIGHT_SPLIT_REDUCE=0</c>) when max / min reductions of few outputs over many values keep one workgroup per output
    /// instead of partial reductions on many workgroups and a second pass (#1716).
    /// </summary>
    public static bool NoSplitReduce { get; } = ReadBool("SHARPLIGHT_SPLIT_REDUCE") is false;

    /// <summary>
    /// True (<c>SHARPLIGHT_MINMAX_REDUCE=0</c>) when a Reduce max and a Reduce min of the same tensor over the same axes (DynamicQuantizeLinear's
    /// pair) stay two split reductions instead of one pass computing both (#1726).
    /// </summary>
    public static bool NoMinMaxReduce { get; } = ReadBool("SHARPLIGHT_MINMAX_REDUCE") is false;

    /// <summary>
    /// Metal code keeps Slang's named locals (#827): Slang's MSL emitter folds a local that is used once into its use, also past a
    /// <c>GroupMemoryBarrierWithGroupSync</c> (stores stop the folding, barriers do not; its CUDA emitter keeps the order). A reduction that
    /// reads its result from groupshared memory before the barrier that lets other threads overwrite it
    /// (<c>float r = sRed[0]; GroupMemoryBarrierWithGroupSync(); return r;</c>) then reads it after that barrier, racing the next reduction's
    /// writes: rows_split's GroupNorm statistics came out wrong in some runs. With standard debug information Slang emits every named local
    /// where the kernel assigns it; Metal's compiler optimizes the code as before. <c>SHARPLIGHT_MTL_SLANG_KEEP_LOCALS=0</c> turns it off.
    /// </summary>
    public static bool MetalKeepsLocals { get; } = ReadBool("SHARPLIGHT_MTL_SLANG_KEEP_LOCALS") is not false;

    /// <summary>
    /// The K split of <c>lstm.slang</c> (<c>SHARPLIGHT_LSTM_KS</c>: 1, 2 or 4): each step's recurrent product runs on 256 x KS threads, every
    /// 256 of them over one KS-th of the hidden state (#1858), for every launch; unset = the lowering's choice (2 on CUDA, and on NVIDIA
    /// Vulkan with f16 weights, for launches with at most one sequence per SM, else 1; #1894, #1921).
    /// </summary>
    public static int? LstmKSplit { get; } = ReadInt("SHARPLIGHT_LSTM_KS") is 1 or 2 or 4 ? ReadInt("SHARPLIGHT_LSTM_KS") : null;

    /// <summary>
    /// True (<c>SHARPLIGHT_TILED_TRANSPOSE=0</c>) when transposing copies (a dense copy of a view whose unit-stride axis is not the innermost
    /// one) take the generic strided copy instead of the 32 x 32 shared-memory tiles of <c>TryEmitTiledTranspose</c> (#1950).
    /// </summary>
    public static bool NoTiledTranspose { get; } = ReadBool("SHARPLIGHT_TILED_TRANSPOSE") is false;

    /// <summary>Idle time after which a compile worker releases its Slang global session; negative = never (#640).</summary>
    public static int CompileIdleMilliseconds { get; } = ReadInt("SHARPLIGHT_COMPILE_IDLE_MS") ?? 5000;

    /// <summary>
    /// True (<c>SHARPLIGHT_KERNEL_COMPILER=off</c>) when the process acts as if Slang were missing (Android, #798): only stored kernels run
    /// (<see cref="KernelCompiler"/>).
    /// </summary>
    public static bool NoKernelCompiler { get; } = Read("SHARPLIGHT_KERNEL_COMPILER") is "off" or "0";

    /// <summary>Degree of parallelism of kernel compilation.</summary>
    public static int CompileThreads { get; } = FeatureToggles.ReadInt("SHARPLIGHT_COMPILE_THREADS") is int threads and > 0 ? threads : Math.Clamp(Environment.ProcessorCount / 2, 2, 8);

    /// <summary>
    /// Disables the expert slot-sum fusion (the down projection of a MoE block, its elementwise group and the sum over the
    /// slots in one decode launch).
    /// </summary>
    public static bool NoExpertSum { get; } = IsSet("SHARPLIGHT_NO_EXPERT_SUM");

    /// <summary>
    /// Keeps a Softmax, the Mul of its probabilities and the ReduceSum over the softmax axis (a convex combination, RAFT's mask
    /// upsampling) in separate launches instead of one <c>softmax_wsum</c> (<c>SHARPLIGHT_NO_SOFTMAX_WSUM=1</c>, #425).
    /// </summary>
    public static bool NoSoftmaxWeightedSum { get; } = IsSet("SHARPLIGHT_NO_SOFTMAX_WSUM");

    /// <summary>
    /// Keeps large activation x activation products (bmm) on the f32 SIMT kernel instead of the split-f16 / single-product tensor-core
    /// GEMM on operands split per call (<c>SHARPLIGHT_BMM_SPLIT_F16=0</c>, #464).
    /// </summary>
    public static bool BmmSplitHalf { get; } = IsNotZero("SHARPLIGHT_BMM_SPLIT_F16");

    /// <summary>Keeps large bmm grids on 64 x 64 tiles instead of 128 x 128 ones (<c>SHARPLIGHT_NO_BMM_LARGE_TILES=1</c>, #425).</summary>
    public static bool NoBmmLargeTiles { get; } = IsSet("SHARPLIGHT_NO_BMM_LARGE_TILES");

    /// <summary>Keeps the router's softmax, top-k and weight normalization in separate launches (<c>SHARPLIGHT_NO_ROUTER_FUSION=1</c>).</summary>
    public static bool NoRouterFusion { get; } = IsSet("SHARPLIGHT_NO_ROUTER_FUSION");

    /// <summary>The router top-k keeps per-lane sorted lists instead of its row in registers (<c>SHARPLIGHT_NO_TOPK_REGISTER_ROW=1</c>).</summary>
    public static bool NoTopKRegisterRow { get; } = IsSet("SHARPLIGHT_NO_TOPK_REGISTER_ROW");

    /// <summary>
    /// Lowers top-k rows of more than 16 results to the portable <c>topk_rows</c> kernel (Hillis-Steele scans, bitonic sort) instead of
    /// <c>topk_rows_sg</c> (one 11-bit radix pass, ranks through subgroup-sorted lists; #435), <c>SHARPLIGHT_NO_TOPK_SG_ROWS=1</c>.
    /// Same results either way.
    /// </summary>
    public static bool NoTopKSubgroupRows { get; } = IsSet("SHARPLIGHT_NO_TOPK_SG_ROWS");

    /// <summary>
    /// Workgroup size of <c>topk_rows_sg</c> (256, 512 or 1024, <c>SHARPLIGHT_TOPK_SG_WG</c>) instead of the one chosen from the row length
    /// and k (#435 A/B); k above it, or a size above the device's limit, lowers to <c>topk_rows</c>.
    /// </summary>
    public static int? TopKRowsWorkgroup { get; } = ReadInt("SHARPLIGHT_TOPK_SG_WG");

    /// <summary>
    /// Leaves the biases of int-dot q / k / v projections to their own launch after the multi-output GEMM instead of its store
    /// (<c>SHARPLIGHT_NO_INT_DOT_MULTI_BIAS=1</c>).
    /// </summary>
    public static bool NoIntDotMultiBias { get; } = IsSet("SHARPLIGHT_NO_INT_DOT_MULTI_BIAS");

    /// <summary>
    /// Tiles ahead each warp of the native decode attention prefetches its key and value rows into L2 (<c>SHARPLIGHT_ATTN_DECODE_PF=n</c>,
    /// 0 turns it off; unset: the kernel's default of one tile).
    /// </summary>
    public static int? AttentionDecodePrefetch { get; } = ReadInt("SHARPLIGHT_ATTN_DECODE_PF");

    /// <summary>Lowers a layer's query rope, key rope + cache write and value cache write as separate launches (<c>SHARPLIGHT_NO_ROPE_QKV=1</c>).</summary>
    public static bool NoRopeQkv { get; } = IsSet("SHARPLIGHT_NO_ROPE_QKV");

    /// <summary>
    /// Rows per warp of <c>rope_qkv</c>'s warp form (<c>SHARPLIGHT_ROPE_QKV_WARP=n</c>; 0 keeps the 64-thread workgroups per row; unset:
    /// the lowering's default).
    /// </summary>
    public static int? RopeQkvWarpRows { get; } = ReadInt("SHARPLIGHT_ROPE_QKV_WARP");

    /// <summary>
    /// False (<c>SHARPLIGHT_ROPE_Q16=0</c>) keeps <c>rope_qkv</c>'s query rows f32 at steps whose attention runs on <c>attn_prefill_native.cu</c>
    /// instead of storing them as f16 Q · scale (#1571, <c>Q_F16</c> / <c>FN_Q16</c>; the attention computes the same bits either way).
    /// </summary>
    public static bool RopeQueryHalf { get; } = IsNotZero("SHARPLIGHT_ROPE_Q16");

    /// <summary>
    /// False (<c>SHARPLIGHT_ROPE_QKV_VNORM=0</c>) keeps a weight-less RmsNorm of the value rows (Gemma 4's v_norm) a launch of its own instead of
    /// normalizing the value rows in the merged <c>rope_qkv</c> launch (#2349, <c>NORM_V</c>).
    /// </summary>
    public static bool RopeQkvValueNorm { get; } = IsNotZero("SHARPLIGHT_ROPE_QKV_VNORM");

    /// <summary>Names the attention layers whose ropes and cache writes stay separate launches, and why (<c>SHARPLIGHT_ROPE_QKV_DEBUG=1</c>).</summary>
    public static bool RopeQkvDebug { get; } = ReadBool("SHARPLIGHT_ROPE_QKV_DEBUG") is true;

    /// <summary>Materializes the in-place head repeats of a delta rule's q / k (<c>SHARPLIGHT_NO_GROUPED_KEY_HEADS=1</c>).</summary>
    public static bool NoGroupedKeyHeads { get; } = IsSet("SHARPLIGHT_NO_GROUPED_KEY_HEADS");

    /// <summary>Row norms do not write the q8_1 rows of the int-dot matvecs reading them (<c>SHARPLIGHT_NO_NORM_Q8_COPY=1</c>).</summary>
    public static bool NoNormQ8Copy { get; } = IsSet("SHARPLIGHT_NO_NORM_Q8_COPY");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_Q8_PREFILL=0</c>: row norms write the q8_1 rows of their int8 GEMM readers (prompt steps) no more; those GEMMs
    /// quantize the norm's f32 rows in a <c>quantize_q8_1</c> launch of their own (#1778).
    /// </summary>
    public static bool NormQ8Prefill { get; } = IsNotZero("SHARPLIGHT_NORM_Q8_PREFILL");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_Q8_PREFILL_MIN_ROWS=n</c>: row norms write their int8 GEMM readers' q8_1 rows from n step rows on (at least
    /// from the GEMMs' first row count); smaller GEMM steps quantize into them (#1778). Unset: above the 1024-thread "wide" norms' steps
    /// (up to the SM count) where those apply, else from the GEMMs' first row count.
    /// </summary>
    public static long? NormQ8PrefillMinRows { get; } = ReadLong("SHARPLIGHT_NORM_Q8_PREFILL_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_Q8_SKIP_ROWS=0</c>: a row norm writing its int8 GEMM readers' q8_1 rows for prompt steps (#1778) still stores the f32
    /// rows at those steps when every reader takes the q8_1 rows.
    /// </summary>
    public static bool NormQ8SkipRows { get; } = IsNotZero("SHARPLIGHT_NORM_Q8_SKIP_ROWS");

    /// <summary>Elementwise groups after a matmul of int-dot weights run as their own launch (<c>SHARPLIGHT_NO_INT_DOT_EPILOGUE=1</c>).</summary>
    public static bool NoIntDotEpilogue { get; } = IsSet("SHARPLIGHT_NO_INT_DOT_EPILOGUE");

    /// <summary>Disables the dual (gate/up) matvec fusion.</summary>
    public static bool NoDualMatMul { get; } = IsSet("SHARPLIGHT_NO_DUAL");

    /// <summary>Disables adding matmul biases in the single-row matvec (separate Add launches instead).</summary>
    public static bool NoBiasFold { get; } = IsSet("SHARPLIGHT_NO_BIAS_FOLD");

    /// <summary>Disables the convolution epilogue fusion (elementwise consumers of a conv computed in its store).</summary>
    public static bool NoConvEpilogue { get; } = IsSet("SHARPLIGHT_NO_CONV_EPILOGUE");

    /// <summary>Runs convolutions with few output channels through the implicit GEMMs instead of conv_narrow.</summary>
    public static bool NoNarrowConv { get; } = IsSet("SHARPLIGHT_NO_NARROW_CONV");

    /// <summary>Concatenations run as one launch over the output (off with <c>SHARPLIGHT_NO_FUSED_CONCAT=1</c>: one copy per input).</summary>
    public static bool FusedConcat { get; } = !IsSet("SHARPLIGHT_NO_FUSED_CONCAT");

    /// <summary>
    /// Inputs of a concatenation whose leading axes have extent 1 are computed in their slices of the output, without a copy
    /// (off with <c>SHARPLIGHT_NO_CONCAT_IN_PLACE=1</c>).
    /// </summary>
    public static bool ConcatInPlace { get; } = !IsSet("SHARPLIGHT_NO_CONCAT_IN_PLACE");

    /// <summary>
    /// The products of a split <c>MatMul</c> weight (#747, concatenations marked <c>split_products</c>) store their columns in place into the
    /// concatenation, row stride the full width (#759; off with <c>SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE=1</c>: the concatenation copies them).
    /// </summary>
    public static bool SplitProductsInPlace { get; } = ConcatInPlace && !IsSet("SHARPLIGHT_NO_SPLIT_PRODUCTS_IN_PLACE");

    /// <summary>
    /// Strided products of a split <c>MatMul</c> weight (#1885: the pieces of an LM head compiled for several logits rows) keep one multi-output
    /// matvec (<c>matvec_sk_multi</c> / <c>mmvq_multi</c>) for their single-row and row-invariant steps, each piece storing its rows with the
    /// concatenation's row stride; off with <c>SHARPLIGHT_SPLIT_PRODUCTS_MULTI_MATVEC=0</c> (one matvec per piece).
    /// </summary>
    public static bool SplitProductsMultiMatvec { get; } = ReadBool("SHARPLIGHT_SPLIT_PRODUCTS_MULTI_MATVEC") is not false;

    /// <summary>
    /// The activation arena avoids bytes freed within this many dependency levels where other free memory fits (<c>ActivationAllocator</c>,
    /// #589: fewer write-after-read hazards between independent launches, so larger launch batches; default 2,
    /// <c>SHARPLIGHT_ARENA_FRESH_LEVELS=0</c> = plain first fit).
    /// </summary>
    public static int ArenaFreshLevels { get; } = ReadInt("SHARPLIGHT_ARENA_FRESH_LEVELS") ?? 2;

    /// <summary>
    /// Values, not only scratch tensors, avoid freshly freed arena bytes (in free blocks only; off with <c>SHARPLIGHT_ARENA_FRESH_VALUES=0</c>,
    /// which keeps the arena sizes of plain first fit more closely, #589).
    /// </summary>
    public static bool ArenaFreshValues { get; } = ReadBool("SHARPLIGHT_ARENA_FRESH_VALUES") is not false;

    /// <summary>
    /// Freed arena bytes whose producer and readers are all ancestors of the writer being placed count as old, not fresh: the writer waits
    /// for them anyway, and reusing them keeps L2-warm bytes in use (#595; off with <c>SHARPLIGHT_ARENA_FRESH_ANCESTORS=0</c>, as in #589).
    /// </summary>
    public static bool ArenaFreshAncestors { get; } = ReadBool("SHARPLIGHT_ARENA_FRESH_ANCESTORS") is not false;

    /// <summary>
    /// The arena placement rule of a lowering (<c>Lowering.ArenaPlacementRule</c>): <c>SHARPLIGHT_ARENA_RULE=ancestors</c> (default, #595),
    /// <c>levels</c> (#589, also <c>SHARPLIGHT_ARENA_FRESH_ANCESTORS=0</c>) or <c>direct</c> (#597).
    /// </summary>
    internal static Lowering.ArenaPlacementRule ArenaRule { get; } = Read("SHARPLIGHT_ARENA_RULE") switch
    {
        "levels" => Lowering.ArenaPlacementRule.Levels,
        "direct" => Lowering.ArenaPlacementRule.DirectInputs,
        "ancestors" => Lowering.ArenaPlacementRule.Ancestors,
        null => ArenaFreshAncestors ? Lowering.ArenaPlacementRule.Ancestors : Lowering.ArenaPlacementRule.Levels,
        var other => throw new ArgumentException($"SHARPLIGHT_ARENA_RULE={other}: expected ancestors, levels or direct."),
    };

    /// <summary>
    /// Backends that measure placements (CUDA graph edges) get the segment lowered under the other arena rules too and keep the fastest
    /// per recording (#608, <c>LoweringOptions.PlacementAlternatives</c>; off with <c>SHARPLIGHT_ARENA_ALTERNATIVES=0</c>).
    /// </summary>
    public static bool ArenaAlternatives { get; } = ReadBool("SHARPLIGHT_ARENA_ALTERNATIVES") is not false;

    /// <summary>
    /// Concatenations that repeat another one's in-place input at the same slice, with disjoint live ranges, reuse that concatenation's
    /// buffer, so the shared input is written once (RAFT's update block, #565; off with <c>SHARPLIGHT_NO_SHARED_CONCAT_BUFFERS=1</c>).
    /// </summary>
    public static bool SharedConcatBuffers { get; } = !IsSet("SHARPLIGHT_NO_SHARED_CONCAT_BUFFERS");

    /// <summary>
    /// A channel concatenation of two parts read only by convolutions on conv_cm is not materialized: those convs read their
    /// input channels from the two parts (RAFT's ConvGRU <c>cat([h, x])</c>; off with <c>SHARPLIGHT_NO_CONV_CONCAT_INPUTS=1</c>).
    /// </summary>
    public static bool ConvConcatInputs { get; } = !IsSet("SHARPLIGHT_NO_CONV_CONCAT_INPUTS");

    /// <summary>Densifies channel-strided LayerNorm inputs for the row kernel instead of reading them in place (layernorm_cs).</summary>
    public static bool NoStridedLayerNorm { get; } = IsSet("SHARPLIGHT_NO_STRIDED_LAYERNORM");

    /// <summary>Disables the matmul epilogue fusion (elementwise consumers of a weight matmul computed in the split-f16 GEMM's store).</summary>
    public static bool NoMatMulEpilogue { get; } = IsSet("SHARPLIGHT_NO_MATMUL_EPILOGUE");

    /// <summary>False keeps the 32-value block formats off the integer-dot matvec.</summary>
    public static bool IntDotBlockFormats { get; } = IsNotZero("SHARPLIGHT_MMVQ_BLOCK");

    /// <summary>
    /// <c>SHARPLIGHT_MMVQ_Y8=0</c>: the single-row dual gate / up int-dot matvec stores only the f32 products, and the next int-dot matvec
    /// quantizes them to q8_1 itself (instead of reading the q8_1 row the matvec's last workgroup per 32-value block writes, #1173).
    /// </summary>
    public static bool IntDotQ8Copy { get; } = IsNotZero("SHARPLIGHT_MMVQ_Y8");

    /// <summary>
    /// <c>SHARPLIGHT_MMVQ_Y8_LOCAL=0</c>: where workgroups cannot hand data to each other (WGSL), the single-row dual gate / up int-dot matvec
    /// stores only the f32 products (instead of a layout whose workgroups own whole 32-value blocks and write their q8_1 rows, <c>MQ_Y8L</c>, #2538).
    /// </summary>
    public static bool IntDotQ8LocalCopy { get; } = IsNotZero("SHARPLIGHT_MMVQ_Y8_LOCAL");

    /// <summary>
    /// Forced layout of the single-row int-dot matvec that writes the q8_1 row of y in the workgroup (<c>MQ_Y8L</c>, #2538): weight rows per
    /// row group, subgroups per workgroup and lanes per row group (<c>SHARPLIGHT_MMVQ_Y8_LOCAL_LAYOUT=rows,subgroups,lanes</c>), or null.
    /// </summary>
    public static int[]? IntDotQ8LocalLayout { get; } = Read("SHARPLIGHT_MMVQ_Y8_LOCAL_LAYOUT")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>
    /// <c>SHARPLIGHT_MMVQ_SHARED_X=0</c>: on WGSL the single-row int-dot matvec reads the q8_1 row of a <c>quantize_q8_1</c> launch of its own
    /// instead of quantizing the f32 row into shared memory per workgroup (<c>MQ_XS</c>, #2481).
    /// </summary>
    public static bool IntDotSharedX { get; } = IsNotZero("SHARPLIGHT_MMVQ_SHARED_X");

    /// <summary>False keeps the grid formats (IQ2 / IQ3) of routed experts off the integer-dot expert matvec (<c>SHARPLIGHT_MMVQ_GRID=0</c>).</summary>
    public static bool IntDotGridFormats { get; } = IsNotZero("SHARPLIGHT_MMVQ_GRID");

    /// <summary>
    /// Emits every generated one-thread-per-element kernel as its own launch instead of batching the independent ones of a dependency
    /// level into one launch (<c>SHARPLIGHT_NO_LAUNCH_BATCH=1</c>, #476).
    /// </summary>
    public static bool NoLaunchBatch { get; } = IsSet("SHARPLIGHT_NO_LAUNCH_BATCH");

    /// <summary>Disables merging elementwise groups along data flow.</summary>
    public static bool NoGroupMerge { get; } = IsSet("SHARPLIGHT_NO_GROUP_MERGE");

    /// <summary>Disables reading row gathers (e.g. selected experts' biases) in place inside their fused consumer group.</summary>
    public static bool NoGatherFold { get; } = IsSet("SHARPLIGHT_NO_GATHER_FOLD");

    /// <summary>Lowers every Dft to the direct O(L²) sum instead of the workgroup FFT (#1022).</summary>
    public static bool DirectDft { get; } = IsSet("SHARPLIGHT_DFT_DIRECT");

    /// <summary>Disables level scheduling of units.</summary>
    public static bool NoSchedule { get; } = IsSet("SHARPLIGHT_NO_SCHEDULE");

    /// <summary>Disables the Q8_0 aligned-quants repack.</summary>
    public static bool NoWeightRepack { get; } = IsSet("SHARPLIGHT_NO_REPACK");

    /// <summary>False keeps MXFP4 expert tensors in the file layout (no aligned 16-row-group repack).</summary>
    public static bool Mxfp4Repack { get; } = IsNotZero("SHARPLIGHT_REPACK_MXFP4");

    /// <summary>Repack block-scaled FP8 weights into the aligned split layout (<c>SHARPLIGHT_REPACK_FP8=0</c> disables).</summary>
    public static bool Fp8Repack { get; } = IsNotZero("SHARPLIGHT_REPACK_FP8");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_GROUPED</c>: 1 stores block-scaled E4M3 matrices in the 128-row groups (<c>WeightRepack.Fp8B128Grouped</c>) on
    /// every target, 0 on none; unset: where the hand-written FP8 GEMM reads them (CUDA).
    /// </summary>
    public static bool? Fp8Grouped { get; } = FeatureToggles.ReadBool("SHARPLIGHT_FP8_GROUPED");

    /// <summary>Forced row-invariance bound (<c>SHARPLIGHT_ROW_INVARIANT</c>), or null for the compile option.</summary>
    public static long? RowInvariantRows { get; } = ReadLong("SHARPLIGHT_ROW_INVARIANT");

    /// <summary>
    /// Whether a program compiled with row-invariant rows also holds the plain form and chooses per step (<c>SHARPLIGHT_ROW_INVARIANT_STEPS</c>,
    /// default on; #794, <c>RowInvariantSteps</c>).
    /// </summary>
    public static bool RowInvariantSteps { get; } = IsNotZero("SHARPLIGHT_ROW_INVARIANT_STEPS");

    /// <summary>
    /// False (<c>SHARPLIGHT_BATCH_INVARIANT_GEMM=0</c>) when batch-invariant compiles keep the row-count forms of 16-bit / Q8_0 / K-quant dense
    /// matmuls (matvecs, skinny GEMM, int8 GEMM, ...) instead of gemm_cm2 from one row (#1471, <c>BatchInvariantMatMul</c>), and of block-scaled
    /// FP8 matmuls instead of the hand-written FP8 GEMM's row-invariant forms (#1472, <c>BatchInvariantFp8</c>).
    /// </summary>
    public static bool BatchInvariantGemm { get; } = IsNotZero("SHARPLIGHT_BATCH_INVARIANT_GEMM");

    /// <summary>
    /// <c>SHARPLIGHT_BATCH_INVARIANT_FP8_QSTORE=0</c>: batch-invariant compiles keep the dual FP8 pair's f32 outputs and down's separate
    /// quantize_fp8 at every row count instead of the pair's E4M3 store from <c>Fp8StoreMinRows</c> (1,536 rows; #1697; the store's codes and scales
    /// are quantize_fp8's bit for bit, so both give the same results).
    /// </summary>
    public static bool BatchInvariantFp8Store { get; } = IsNotZero("SHARPLIGHT_BATCH_INVARIANT_FP8_QSTORE");

    /// <summary>
    /// <c>SHARPLIGHT_BATCH_INVARIANT_FP8_NORM_COPY=0</c>: batch-invariant compiles keep the row norms' f32 rows and the FP8 readers' separate
    /// quantize_fp8 at every row count instead of the norm-written E4M3 copy (#1697, <c>AddFp8CopyOutput</c>; bit for bit the same codes).
    /// </summary>
    public static bool BatchInvariantFp8NormCopy { get; } = IsNotZero("SHARPLIGHT_BATCH_INVARIANT_FP8_NORM_COPY");

    /// <summary>Largest K split of batch-invariant matmuls (<c>SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT=n</c>, #1471, and of the FP8 products, #1508; default: the split of 32 rows / of the FP8 rule, at most 4 there), or null.</summary>
    public static int? BatchInvariantGemmSplit { get; } = ReadInt("SHARPLIGHT_BATCH_INVARIANT_GEMM_SPLIT") is { } split && split >= 1 ? split : null;

    /// <summary>
    /// Most rows a batch-invariant FP8 product with a fixed K split runs as the split launch (<c>SHARPLIGHT_BATCH_INVARIANT_FP8_LAUNCH_ROWS=n</c>,
    /// #1508; default 16, at most 64; larger batches sum the slices in each block), or null.
    /// </summary>
    public static long? BatchInvariantFp8LaunchRows { get; } = ReadLong("SHARPLIGHT_BATCH_INVARIANT_FP8_LAUNCH_ROWS");

    /// <summary>
    /// Forced first row count from which batch-invariant matmuls sum their K slices inside one gemm_cm2 workgroup (<c>GEMM_SLICES</c>, #1484)
    /// instead of the split-K launch and its reduction (<c>SHARPLIGHT_BATCH_INVARIANT_SLICE_ROWS=n</c>; 0: never), or null for the rule
    /// (<c>GraphLowerer.BatchInvariantSliceMinRows</c>).
    /// </summary>
    public static long? BatchInvariantSliceRows { get; } = ReadLong("SHARPLIGHT_BATCH_INVARIANT_SLICE_ROWS");

    /// <summary>
    /// False (<c>SHARPLIGHT_BATCH_INVARIANT_DUAL=0</c>) when batch-invariant gate / up pairs run as two gemm_cm2 products and their elementwise
    /// group instead of the dual gemm_cm2 forms (split-K dual + <c>splitk_reduce_dual</c>, in-workgroup dual slices; #1584,
    /// <c>GraphLowerer.LowerBatchInvariantDualMatMul</c>).
    /// </summary>
    public static bool BatchInvariantDualGemm { get; } = IsNotZero("SHARPLIGHT_BATCH_INVARIANT_DUAL");

    /// <summary>Forced token tile (32, 48, 64 or 128) of the in-workgroup K slices of batch-invariant matmuls (<c>SHARPLIGHT_BATCH_INVARIANT_SLICE_TILE</c>, #1484), or null.</summary>
    public static int? BatchInvariantSliceTile { get; } = ReadInt("SHARPLIGHT_BATCH_INVARIANT_SLICE_TILE") is { } tile && tile is 32 or 48 or 64 or 128 ? tile : null;

    /// <summary>
    /// <c>SHARPLIGHT_BATCH_INVARIANT_DEEP_K=0</c>: batch-invariant gemm_cm2 launches of long K ranges (the output head) keep 64-value K blocks
    /// instead of 128 (#1639, <c>GraphLowerer.InvariantDeepK</c>; bit-identical results, measurements).
    /// </summary>
    public static bool BatchInvariantDeepK { get; } = IsNotZero("SHARPLIGHT_BATCH_INVARIANT_DEEP_K");

    /// <summary>
    /// <c>SHARPLIGHT_GEMM_DEEP_K=0</c>: the gemm_cm2 launches of plain (not batch-invariant) compiles that would stage 128-value K blocks keep
    /// 64-value blocks (#1657, #1690, <c>GraphLowerer.PlainDeepK</c>; measurements).
    /// </summary>
    public static bool GemmDeepK { get; } = IsNotZero("SHARPLIGHT_GEMM_DEEP_K");

    /// <summary>Forced largest activation row count served by the integer-dot matvec, or null for the per-format default.</summary>
    public static long? IntDotMaxRows { get; } = ReadLong("SHARPLIGHT_MMVQ_MAX_ROWS");

    /// <summary>Largest activation row count of the integer-dot matvec for Q8_0 on Metal (<c>SHARPLIGHT_MMVQ_METAL_Q8_MAX_ROWS</c>, default 4; #800).</summary>
    public static long? MetalQ8IntDotMaxRows { get; } = ReadLong("SHARPLIGHT_MMVQ_METAL_Q8_MAX_ROWS");

    /// <summary>Largest activation row count of the integer-dot matvec for the formats other than Q8_0 on Metal (<c>SHARPLIGHT_MMVQ_METAL_MAX_ROWS</c>, default 2; #800).</summary>
    public static long? MetalIntDotMaxRows { get; } = ReadLong("SHARPLIGHT_MMVQ_METAL_MAX_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_MMVQ_METAL_ROWS=0</c> gives Metal compiles of the integer-dot matvec several weight rows per workgroup from 4 activation
    /// rows, as on SPIR-V (default: one, #800).
    /// </summary>
    public static bool MetalIntDotSingleRow { get; } = IsNotZero("SHARPLIGHT_MMVQ_METAL_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_MMVQ_CUDA_ROWS=0</c> gives CUDA C++ compiles of the integer-dot matvec several weight rows per workgroup at 2-8
    /// activation rows, as on SPIR-V (default: one row per workgroup there, benchmarks section 137).
    /// </summary>
    public static bool IntDotCudaSingleRow { get; } = IsNotZero("SHARPLIGHT_MMVQ_CUDA_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_CUDA_KQ_SKINNY=0</c> keeps CUDA C++ compiles of K-quant (Q4_K / Q5_K / Q6_K) matmuls on the integer-dot matvec up to 8
    /// activation rows; <c>=1</c> keeps it up to 4 and takes the skinny GEMM from 5 where it serves 8 rows at the matmul's width
    /// (benchmarks section 148; the hand-written K-quant GEMM takes them there since #599). Null: the device's default (1; on Ada, section 218.4,
    /// only where the hand-written K-quant GEMM takes 5-8 rows, section 276.2).
    /// </summary>
    public static bool? CudaKQuantSkinny { get; } = ReadBool("SHARPLIGHT_CUDA_KQ_SKINNY");

    /// <summary>Forced integer-dot matvec layout (weight rows per workgroup, subgroups per workgroup), or null.</summary>
    public static int[]? IntDotLayout { get; } = Read("SHARPLIGHT_MMVQ_LAYOUT")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>
    /// Forced layout of the single-row int-dot matvec that quantizes x itself (<c>MQ_XS</c>, #2481): weight rows per lane group, subgroups
    /// per workgroup and lanes per row group (<c>SHARPLIGHT_MMVQ_SHARED_X_LAYOUT=rows,subgroups,lanes</c>), or null.
    /// </summary>
    public static int[]? IntDotSharedXLayout { get; } = Read("SHARPLIGHT_MMVQ_SHARED_X_LAYOUT")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>Weight formats of the int8 tensor-core GEMM ("0", "all" or a comma-separated list), or null for the default.</summary>
    public static string? MmqFormats { get; } = Read("SHARPLIGHT_MMQ");

    /// <summary>Activation rows from which the int8 GEMM serves a matmul.</summary>
    public static long? MmqMinRows { get; } = ReadLong("SHARPLIGHT_MMQ_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ=0</c>: prompt matmuls keep the generated int8 GEMM (or gemm_cm2) where the hand-written int8 MMA GEMM
    /// (<c>gemm_mmq_native.cu</c>, <c>DeviceFeatures.NativeGemmInt8</c>) would serve them; <c>=1</c> also turns it on for CUDA devices
    /// of compute capability 8.0 and later without the feature (measurements).
    /// </summary>
    public static string? NativeMmq { get; } = Read("SHARPLIGHT_NATIVE_MMQ");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_FORMATS=q4_k,q5_k,q6_k,q8_0,iq4_nl,iq4_xs,q4z_g32,q4z_g128</c>: the weight formats the hand-written int8 MMA GEMM
    /// serves, or null (the default: all eight where it is preferred — <c>DeviceFeatures.NativeGemmInt8Preferred</c> or <c>SHARPLIGHT_NATIVE_MMQ=1</c> — else all but Q6_K).
    /// </summary>
    public static IReadOnlySet<string>? NativeMmqFormats { get; } = Read("SHARPLIGHT_NATIVE_MMQ_FORMATS") is { } v
        ? v.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(f => f.ToLowerInvariant()).ToHashSet()
        : null;

    /// <summary><c>SHARPLIGHT_NATIVE_MMQ_MIN_ROWS=n</c>: activation rows from which the hand-written int8 MMA GEMM serves a matmul.</summary>
    public static long? NativeMmqMinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_MMQ_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_Q6K_MIN_N=n</c>: output columns from which Q6_K matmuls take the hand-written int8 MMA GEMM where it is
    /// not preferred (Blackwell; default 4096, 0 = every width).
    /// </summary>
    public static long? NativeMmqQ6KMinColumns { get; } = ReadLong("SHARPLIGHT_NATIVE_MMQ_Q6K_MIN_N");

    /// <summary><c>SHARPLIGHT_NATIVE_MMQ_BM=64|128</c>: token rows of the hand-written int8 MMA GEMM's tile, or null (chosen per batch).</summary>
    public static int? NativeMmqTileRows { get; } = ReadInt("SHARPLIGHT_NATIVE_MMQ_BM");

    /// <summary><c>SHARPLIGHT_NATIVE_MMQ_SPLIT=n</c>: forced K split of the hand-written int8 MMA GEMM, or null (chosen per grid).</summary>
    public static int? NativeMmqSplit { get; } = ReadInt("SHARPLIGHT_NATIVE_MMQ_SPLIT");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_SK_PIECES=0</c>: grids of the hand-written int8 MMA GEMM under one round of column tiles keep whole tiles / the
    /// K split instead of stream-K with pieces summed by each tile's owner (<c>MQN_SK 2</c>, #2477).
    /// </summary>
    public static bool NativeMmqStreamKPieces { get; } = IsNotZero("SHARPLIGHT_NATIVE_MMQ_SK_PIECES");

    /// <summary><c>SHARPLIGHT_NATIVE_MMQ_DUAL=0</c>: gate / up pairs on the int8 MMA GEMM run two launches and the elementwise launch.</summary>
    public static bool NativeMmqDual { get; } = IsNotZero("SHARPLIGHT_NATIVE_MMQ_DUAL");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_MULTI=0</c>: q / k / v groups on the int8 MMA GEMM run one launch per member (with the group's K splits, so
    /// the products are bit-identical to the multi-output form, except where that takes stream-K with summed pieces, #2477); <c>=own</c>: one launch per member with its own K split (before #353).
    /// </summary>
    public static string? NativeMmqMulti { get; } = Read("SHARPLIGHT_NATIVE_MMQ_MULTI");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_EPILOGUE=0</c>: the dense int8 MMA GEMM stores its products and the elementwise group after it (scales of
    /// static int8 products, output quantize / dequantize, bias, activation, residual) runs as its own launch (#1692).
    /// </summary>
    public static bool NativeMmqEpilogue { get; } = IsNotZero("SHARPLIGHT_NATIVE_MMQ_EPILOGUE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_KV_F16=0</c>: the sliced store of the dense int8 MMA GEMM (<c>MQN_YSPLIT</c>) writes only the f32 rows of a
    /// QDQ encoder's K / V members, and an elementwise launch per member converts them to the f16 copies attention reads (#2401) instead
    /// of the store writing the copies (<c>MQN_YSPLIT_H</c>, #2429).
    /// </summary>
    public static bool NativeMmqKvHalfCopy { get; } = IsNotZero("SHARPLIGHT_NATIVE_MMQ_KV_F16");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8=0</c>: convolutions of static int8 QDQ files (the <c>int8_codes</c> attribute, #1709) keep the float
    /// convolution kernels instead of the int8 implicit-GEMM convolution (CUDA <c>conv_int8.cu</c>, Vulkan <c>conv_int8.slang</c> #1723).
    /// </summary>
    public static bool ConvInt8 { get; } = IsNotZero("SHARPLIGHT_CONV_INT8");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_PRODUCERS=0</c>: neither an int8 convolution (#1709) nor a fused elementwise group (#1722) stores the int8
    /// channels-last input of the int8 convolutions reading its output; every such reader stages it from the f32 codes (<c>conv_int8_stage</c>).
    /// </summary>
    public static bool ConvInt8Producers { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_PRODUCERS");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_ELEMENTWISE=0</c>: a fused elementwise group whose output int8 convolutions read stores only its f32 values;
    /// the readers stage their int8 channels-last input (<c>conv_int8_stage</c>) instead (#1722).
    /// </summary>
    public static bool ConvInt8Elementwise { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_ELEMENTWISE");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_POOL=0</c>: a max pool whose output only a fused elementwise group storing int8 convolution codes reads
    /// (ResNet's QDQ after the stem's pool) runs as its own launch writing f32, instead of inside the group's kernel (#1735); also a pool
    /// whose output is itself int8 codes int8 convolutions read (#1931), which otherwise writes their int8 channels-last form itself.
    /// </summary>
    public static bool ConvInt8Pool { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_POOL");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_POOL_CODES=0</c>: such a pool over int8 codes an int8 convolution produces reads their f32 values instead of
    /// the int8 channels-last form the convolution would then store in their place (#1735).
    /// </summary>
    public static bool ConvInt8PoolCodes { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_POOL_CODES");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_POOL_CONV=0</c>: a max pool over the int8 codes of an int8 convolution's store epilogue, folded into the
    /// fused group after it (#1735), stays that group's launch instead of running in the convolution's store (<c>CI8_POOL</c>, #1904).
    /// </summary>
    public static bool ConvInt8PoolConv { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_POOL_CONV");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_RESIDUAL_CODES=0</c>: the residual operand of a CUDA int8 convolution's store epilogue that dequantizes int8
    /// codes with an int8 channels-last form (<c>codes · s</c>, ResNet's identity shortcuts) is read as its stored f32 value instead of as
    /// the code times s, and its producer keeps storing that f32 value (#1924).
    /// </summary>
    public static bool ConvInt8ResidualCodes { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_RESIDUAL_CODES");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_POOL_ROWS=128|256</c>: the conv pixels per block of an int8 convolution with a folded max pool (#1904);
    /// unset: the one computing the fewest rows.
    /// </summary>
    public static int? ConvInt8PoolRows { get; } = ReadInt("SHARPLIGHT_CONV_INT8_POOL_ROWS");

    /// <summary><c>SHARPLIGHT_CONV_INT8_POOL_STAGES=n</c>: the <c>cp.async</c> stages of an int8 convolution with a folded max pool (#1904).</summary>
    public static int? ConvInt8PoolStages { get; } = ReadInt("SHARPLIGHT_CONV_INT8_POOL_STAGES");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_CODES=0</c>: an elementwise group that materializes both codes read by int8 convolutions and another value
    /// (a ResNet stage's first residual block: the quantized output and its dequantized value) stays its own launch instead of an int8
    /// convolution's store epilogue that writes the codes' int8 channels-last form (#1722).
    /// </summary>
    public static bool ConvInt8Codes { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_CODES");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_S2D=0</c>: a stride-2 int8 convolution over at most 8 input channels (ResNet's 7x7 stem) reads the plain
    /// channels-last input with CP-byte copies instead of its space-to-depth form as a stride-1 convolution over 4·CP channels (#1790, #1904).
    /// </summary>
    public static bool ConvInt8SpaceToDepth { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_S2D");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_B_L1=0</c>: <c>conv_int8.cu</c> copies the weights through L2 only (<c>cp.async.cg</c>) instead of through L1
    /// too (<c>CI8_B_CA</c>, #1790).
    /// </summary>
    public static bool ConvInt8WeightsL1 { get; } = IsNotZero("SHARPLIGHT_CONV_INT8_B_L1");

    /// <summary>
    /// <c>SHARPLIGHT_CONV_INT8_WIDE_MIN=steps</c>: the fewest 64-value K steps for which <c>conv_int8.cu</c> takes 128-value steps (#1724,
    /// #1790).
    /// </summary>
    public static int? ConvInt8WideMinSteps { get; } = ReadInt("SHARPLIGHT_CONV_INT8_WIDE_MIN");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_SLICED_EPILOGUE=0</c>: a product whose columns are sliced into the members of a QDQ encoder's merged q / k / v
    /// projection stores its own group's output, and each member's group (output quantize / dequantize, bias) runs as its own launch,
    /// instead of the dense int8 MMA GEMM storing every member's group output (#1710).
    /// </summary>
    public static bool NativeMmqSlicedEpilogue { get; } = IsNotZero("SHARPLIGHT_NATIVE_MMQ_SLICED_EPILOGUE");

    /// <summary>
    /// <c>SHARPLIGHT_INTEGER_Q8_COPY=0</c>: the row kernel producing the int8 codes of a static quantization (<c>Clip(Round(x / s))</c>, read by
    /// int8 GEMMs) stores them as f32 rows only, and every GEMM reading them quantizes them in a <c>quantize_q8_1</c> launch of its own (#1702).
    /// </summary>
    public static bool IntegerQ8Copy { get; } = IsNotZero("SHARPLIGHT_INTEGER_Q8_COPY");

    /// <summary>
    /// <c>SHARPLIGHT_LAYERNORM_HEAD=0</c>: a LayerNorm whose output only the next elementwise group reads stays a launch of its own
    /// (<c>layernorm_wg</c>) instead of being computed in the group's row kernel (#1702).
    /// </summary>
    public static bool LayerNormHead { get; } = IsNotZero("SHARPLIGHT_LAYERNORM_HEAD");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_DUAL_Q8=0</c>: the int8 MMA GEMM's dual gate / up form stores only the f32 products, and the next matmul
    /// quantizes them to q8_1 itself (instead of reading the q8_1 rows the dual store writes).
    /// </summary>
    public static bool NativeMmqDualQ8 { get; } = IsNotZero("SHARPLIGHT_NATIVE_MMQ_DUAL_Q8");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MMQ_ZINT=0</c>: Q4Z_G32 / Q4Z_G128 weights with integer zero points (<c>WeightInfo.IntegerZero</c>) keep the
    /// int8 MMA GEMM's minimum-term form instead of signed codes q - z (<c>MQN_ZINT</c>, #1387).
    /// </summary>
    public static bool NativeMmqZint { get; } = IsNotZero("SHARPLIGHT_NATIVE_MMQ_ZINT");

    /// <summary>Activation rows from which the vendor GEMM library serves a matmul, or null for the default.</summary>
    public static long? LibraryGemmMinRows { get; } = ReadLong("SHARPLIGHT_LIBRARY_GEMM_MIN_ROWS");

    /// <summary>Activation rows from which the fp8 GEMM serves a matmul, or null for the default.</summary>
    public static long? Fp8GemmMinRows { get; } = ReadLong("SHARPLIGHT_FP8_GEMM_MIN_ROWS");

    /// <summary>Forced layout of the 128-token int8 GEMM tile (warps M, warps N, fragments M, fragments N), or null.</summary>
    public static int[]? MmqLayout { get; } = Read("SHARPLIGHT_MMQ_CFG")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>Forced layout of the 64-token int8 GEMM tile, or null.</summary>
    public static int[]? MmqLayout64 { get; } = Read("SHARPLIGHT_MMQ_CFG64")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>Forced preferred K step of the int8 GEMM, or null for the per-format default.</summary>
    public static int? MmqBlockK { get; } = ReadInt("SHARPLIGHT_MMQ_BK");

    /// <summary>True when the int8 GEMM always scales its accumulators per element.</summary>
    public static bool MmqGenericLayout { get; } = IsSet("SHARPLIGHT_MMQ_GENERIC");

    /// <summary>Activation rows from which the hand-written provider GEMMs serve a matmul, or null for the default.</summary>
    public static long? NativeGemmMinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_GEMM_MIN_ROWS");

    /// <summary>
    /// Average routed rows per expert from which the hand-written grouped MXFP4 expert GEMM serves an expert product
    /// (<c>SHARPLIGHT_NATIVE_MOE_MIN_ROWS</c>), or null for the default.
    /// </summary>
    public static long? NativeMoeMinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_MOE_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_TMA=0</c> keeps the 128-row tiles of the hand-written FP8 GEMM on its per-thread-copy form
    /// (<c>gemm_fp8_native.cu</c>) where the device has <c>tensor_copies</c> (default: the warp-specialized <c>gemm_fp8_tma.cu</c>).
    /// </summary>
    public static bool NativeFp8Tma { get; } = IsNotZero("SHARPLIGHT_FP8_TMA");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_WG=0</c> runs <c>gemm_fp8_tma.cu</c> in its 9-warp form (one copy warp, 168 registers per computing thread)
    /// instead of the copy warpgroup that hands its registers to the computing warps (<c>F8N_WG</c>, the default where the device has
    /// <c>register_reallocation</c>). Off by default in benchmarks.md section 92, when the copy warpgroup's multi-output launch changed
    /// from run to run with NVRTC's machine code; the cause was the missing proxy fence between the computing warps' reads of a stage
    /// and the next tensor copy into it (section 93).
    /// </summary>
    public static bool Fp8CopyWarpgroup { get; } = IsNotZero("SHARPLIGHT_FP8_WG");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_TMA_SLICES=0</c> keeps the 128-row tiles of batch-invariant FP8 products with a fixed K split (#1508) on
    /// <c>gemm_fp8_native.cu</c> where the device runs tensor copies (default: <c>gemm_fp8_tma.cu</c> with <c>F8N_SLICES</c> when it has the
    /// copy warpgroup, #1640; the same bits).
    /// </summary>
    public static bool NativeFp8TmaSlices { get; } = IsNotZero("SHARPLIGHT_FP8_TMA_SLICES");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP8_WIDE=0</c> keeps the block-scaled FP8 tensor-copy GEMM's prompt batches above 256 rows on 128-row tiles
    /// (default: 256-row tiles, <c>F8N_WIDE</c> of gemm_fp8_tma.cu, where they take fewer rounds of the persistent blocks' work; single and
    /// multi-output forms with the copy warpgroup; #1341, the same results bit for bit).
    /// </summary>
    public static bool NativeFp8Wide { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP8_WIDE");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_UNIFORM_SCALES=0</c>: <c>gemm_fp8_tma.cu</c> promotes every K block with per-row weight scales even for weights
    /// whose 128-row groups share each block's scale (default: one weight scale per group, <c>F8N_WUNI</c>; the same results).
    /// </summary>
    public static bool Fp8UniformScales { get; } = IsNotZero("SHARPLIGHT_FP8_UNIFORM_SCALES");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_ATTN</c>: which causal prefill attentions run on the hand-written flash-attention kernel
    /// (<c>attn_prefill_native.cu</c>) where the device has <c>native_attention</c>: <c>0</c> none, <c>1</c> (default) all it serves,
    /// <c>2</c> only those the generated <c>fe</c> kernel does not serve (windows, chunks, soft caps, sinks).
    /// </summary>
    public static int NativeAttention { get; } = ReadInt("SHARPLIGHT_NATIVE_ATTN") ?? 1;

    /// <summary>
    /// <c>SHARPLIGHT_CUDA_WEIGHT_PREFETCH</c> (#568): <c>0</c> turns the detached L2 prefetch of a decode matvec's weight after decode
    /// attention off; <c>n</c> (KiB) replaces the bytes it prefetches. Unset: on, with the lowering's byte budget.
    /// </summary>
    public static long? WeightPrefetchKiB { get; } = ReadLong("SHARPLIGHT_CUDA_WEIGHT_PREFETCH");

    /// <summary><c>SHARPLIGHT_CUDA_WEIGHT_PREFETCH_BLOCKS=n</c>: blocks of the detached weight prefetch (default 1; more compete with the matvec's own reads, §261.1).</summary>
    public static int? WeightPrefetchBlocks { get; } = ReadInt("SHARPLIGHT_CUDA_WEIGHT_PREFETCH_BLOCKS");

    /// <summary><c>SHARPLIGHT_NATIVE_DECODE=0</c>: split-K decode attention stays on the generated <c>decode</c> kernel instead of <c>attn_decode_native.cu</c>.</summary>
    public static bool NativeDecodeAttention { get; } = IsNotZero("SHARPLIGHT_NATIVE_DECODE");

    /// <summary>
    /// True (default) when decode rows of head sizes 256 and 512 run the wide form of the hand-written decode attention
    /// (<c>SHARPLIGHT_NATIVE_DECODE_WIDE=0</c> keeps the generated <c>decode</c> for them).
    /// </summary>
    public static bool NativeWideDecodeAttention { get; } = IsNotZero("SHARPLIGHT_NATIVE_DECODE_WIDE");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_TALL_COST</c>: time of a 128-row block of the hand-written FP8 GEMM relative to a 64-row one in its tile
    /// choice, or null for the default.
    /// </summary>
    public static double? NativeFp8TallCost { get; } = ReadDouble("SHARPLIGHT_FP8_TALL_COST");

    /// <summary>False keeps E4M3-weight prefill matmuls off the fp8 tensor-core GEMM.</summary>
    public static bool Fp8Gemm { get; } = IsNotZero("SHARPLIGHT_FP8_GEMM");

    /// <summary>False runs fused matmul pairs (gate/up) as two fp8 GEMMs and an elementwise launch instead of one dual fp8 GEMM.</summary>
    public static bool Fp8DualGemm { get; } = IsNotZero("SHARPLIGHT_FP8_DUAL");

    /// <summary>Largest batch above 64 rows the dual fp8 GEMM serves, or null for no limit.</summary>
    public static long? Fp8DualGemmMaxRows { get; } = ReadLong("SHARPLIGHT_FP8_DUAL_MAX_ROWS");

    /// <summary>False keeps large SIMT matmuls on the 64 x 64 gemm tile (no gemm_wide).</summary>
    public static bool WideSimtGemm { get; } = Read("SHARPLIGHT_GEMM_WIDE") != "0";

    /// <summary>True (<c>SHARPLIGHT_GEMM_WIDE=force</c>) uses gemm_wide also where its 32 KB fill the device's workgroup memory.</summary>
    public static bool ForceWideSimtGemm { get; } = Read("SHARPLIGHT_GEMM_WIDE") == "force";

    /// <summary>False selects gemm_cm instead of gemm_cm2.</summary>
    public static bool Gemm2 { get; } = IsNotZero("SHARPLIGHT_GEMM2");

    /// <summary>Forced gemm_cm2 layout (warps M, warps N, fragments M, fragments N), or null.</summary>
    public static int[]? Gemm2Layout { get; } = Read("SHARPLIGHT_GEMM2_CFG")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>False keeps gemm_cm2 at 128-token tiles for every batch.</summary>
    public static bool Gemm2Skinny { get; } = IsNotZero("SHARPLIGHT_GEMM2_SKINNY");

    /// <summary>
    /// False runs a batch's part-filled last 128-row token tile on the plain gemm_cm2 kernel instead of the one that skips its fragments
    /// and activation rows past the batch (<c>GEMM_SKIP</c>, #791; <c>SHARPLIGHT_GEMM_SKIP=0</c>). Outputs are the same either way.
    /// </summary>
    public static bool Gemm2SkipPartTiles { get; } = IsNotZero("SHARPLIGHT_GEMM_SKIP");

    /// <summary>Forced layout of the 32-token gemm_cm2 tile, or null.</summary>
    public static int[]? Gemm2Layout32 { get; } = Read("SHARPLIGHT_GEMM2_CFG32")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>Forced layout of the 64-token gemm_cm2 tile, or null.</summary>
    public static int[]? Gemm2Layout64 { get; } = Read("SHARPLIGHT_GEMM2_CFG64")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>
    /// Tensor-core GEMM tiles assumed to run at once when choosing K splits (<c>SHARPLIGHT_GEMM_WAVE=n</c>; <c>fixed</c> = 192,
    /// the splits before 2026-11-15), or null for the default (the device's compute units).
    /// </summary>
    public static long? GemmWaveTiles { get; } = Read("SHARPLIGHT_GEMM_WAVE") is { } v
        ? v == "fixed" ? 192 : long.Parse(v, CultureInfo.InvariantCulture)
        : null;

    /// <summary>Forced output rows per workgroup of the single-row split-K matvec, or null for the default.</summary>
    public static long? SplitKMatvecRows { get; } = ReadLong("SHARPLIGHT_MV_ROWS");

    /// <summary>
    /// Forced output rows per workgroup of the split-K matvec for row-invariant rows (single matrices, dual gate / up pairs), or null for
    /// the default.
    /// </summary>
    public static long[]? InvariantSplitKMatvecRows { get; } = Read("SHARPLIGHT_MV_INVARIANT_ROWS") is { } v
        ? Array.ConvertAll(v.Contains(',') ? v.Split(',') : [v, v], s => long.Parse(s, CultureInfo.InvariantCulture))
        : null;

    /// <summary>
    /// False (<c>SHARPLIGHT_CUDA_MV_INVARIANT_ROWS=0</c>): CUDA C++ split-K matvecs of 2-8 rows keep the single-row kernel's output rows per
    /// workgroup instead of 4 (single matrices) / 2 (dual pairs) (#604).
    /// </summary>
    public static bool CudaInvariantMatvecRows { get; } = IsNotZero("SHARPLIGHT_CUDA_MV_INVARIANT_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_MV_XSUM=0|1</c>: split-K matvecs (<c>matvec_sk</c>) reduce each accumulator with its own WaveActiveSum (0) or all of a
    /// thread's accumulators in one transposed xor butterfly (1), or null for the default (GraphLowerer.TransposedMatvecSums).
    /// </summary>
    public static bool? MatvecTransposedSum { get; } = ReadBool("SHARPLIGHT_MV_XSUM");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_MATVEC_ROWS=single[,dual]</c>: rows up to which plain CUDA (and SPIR-V) compiles run block-scaled FP8 matmuls (and gate / up pairs)
    /// on the f32 split-K matvec instead of the skinny GEMM (0: none), or null for the default (GraphLowerer.PlainMatvecRows). SPIR-V
    /// compiles take it where the transposed subgroup sums are on (#617).
    /// </summary>
    public static long[]? Fp8MatvecRows { get; } = Read("SHARPLIGHT_FP8_MATVEC_ROWS")?.Split(',').Select(v => long.Parse(v, CultureInfo.InvariantCulture)).ToArray();

    /// <summary>
    /// <c>SHARPLIGHT_HALF_MATVEC_ROWS=single[,dual]</c>: the same for f16 / bf16 weights, or null for the default (Blackwell: the FP8
    /// rows of at most 128 SMs on any SM count, #619).
    /// </summary>
    public static long[]? HalfMatvecRows { get; } = Read("SHARPLIGHT_HALF_MATVEC_ROWS")?.Split(',').Select(v => long.Parse(v, CultureInfo.InvariantCulture)).ToArray();

    /// <summary>False keeps small-batch matmuls off the skinny tensor-core GEMM.</summary>
    public static bool SkinnyGemm { get; } = IsNotZero("SHARPLIGHT_SKINNY_GEMM");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_L2_PREFETCH=n</c>: K blocks of its weight rows each block of the hand-written FP8 GEMM's decode form asks L2 for
    /// before it waits for the previous launch (0: none), or null for the default.
    /// </summary>
    public static int? Fp8L2Prefetch { get; } = ReadInt("SHARPLIGHT_FP8_L2_PREFETCH");

    /// <summary>Forced largest row count of the skinny GEMM, or null for the default.</summary>
    public static long? SkinnyGemmMaxRows { get; } = ReadLong("SHARPLIGHT_SKINNY_MAX_ROWS");

    /// <summary>Forced skinny GEMM configuration (weight fragments, subgroups, K block), or null.</summary>
    public static int[]? SkinnyGemmConfig { get; } = Read("SHARPLIGHT_SKINNY_CFG")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>Let the skinny GEMM load its operands straight into the fragment registers where the device's layout allows.</summary>
    public static bool SkinnyGemmDirect { get; } = IsNotZero("SHARPLIGHT_SKINNY_DIRECT");

    /// <summary>Forced activation source of the skinny GEMM (true: f16 copy, false: f32 rows), or null for the default.</summary>
    public static bool? SkinnyGemmHalfActivations { get; } = ReadBool("SHARPLIGHT_SKINNY_X16");

    /// <summary>Let row norms and dual GEMMs feeding tensor-core matmuls write the f16 activation copy too (no separate conversion launch).</summary>
    public static bool NormHalfCopy { get; } = IsNotZero("SHARPLIGHT_NORM_HALF_COPY");

    /// <summary>
    /// Let LayerNorms feeding split-f16 GEMMs write the split activation rows themselves (no <c>split_rows</c> launch; #69);
    /// <c>SHARPLIGHT_NORM_SPLIT_COPY=0</c> disables it.
    /// </summary>
    public static bool NormSplitCopy { get; } = IsNotZero("SHARPLIGHT_NORM_SPLIT_COPY");

    /// <summary>
    /// Let workgroup LayerNorms whose every reader is an f16 tensor-core GEMM write the row-ranged f16 copy those GEMMs read (no
    /// <c>to_f16_ranged</c> launch; an encoder's q / k / v and up projections, #1708); <c>SHARPLIGHT_LAYERNORM_HALF_COPY=0</c> disables it.
    /// </summary>
    public static bool LayerNormHalfCopy { get; } = IsNotZero("SHARPLIGHT_LAYERNORM_HALF_COPY");

    /// <summary>
    /// Let the hand-written f16 GEMM with an elementwise group in its store (<c>H_EPI1</c>, CUDA) write the row-ranged f16 copy that the
    /// next f16 tensor-core GEMM reads (an encoder's up projection with GELU feeding the down projection, #1708) and, where every reader takes
    /// it, leave out its f32 rows; <c>SHARPLIGHT_EPILOGUE_HALF_COPY=0</c> disables it.
    /// </summary>
    public static bool EpilogueHalfCopy { get; } = IsNotZero("SHARPLIGHT_EPILOGUE_HALF_COPY");

    /// <summary>
    /// Let the dual gate / up form of the hand-written K-quant decode GEMM (<c>gemm_kq_native.cu</c>, <c>KQ_Y16</c>) write the row-ranged f16
    /// copy of its products that the down projection's K-quant decode GEMM reads, instead of a <c>to_f16_ranged</c> launch (#2056);
    /// <c>SHARPLIGHT_KQ_DUAL_F16_COPY=0</c> disables it.
    /// </summary>
    public static bool KQuantDualHalfCopy { get; } = IsNotZero("SHARPLIGHT_KQ_DUAL_F16_COPY");

    /// <summary>
    /// Let the split-K reduction that applies a matmul's elementwise group (<c>splitk_reduce</c>) write the f16 copy of the group's output that
    /// the next f16 tensor-core GEMM reads, as the unsplit store does (#1748: an encoder's up projection with bias + GELU at batch 1, where its K
    /// splits); <c>SHARPLIGHT_SPLIT_REDUCE_HALF_COPY=0</c> disables it.
    /// </summary>
    public static bool SplitReduceHalfCopy { get; } = IsNotZero("SHARPLIGHT_SPLIT_REDUCE_HALF_COPY");

    /// <summary>
    /// Let the fused row norms (RmsNorm / L2 norm groups) write the split activation rows of a pass-2 value that a split-f16 GEMM reads as x,
    /// next to its f32 rows (no <c>split_rows</c> launch; #1352: Gemma 4's per-layer-embedding gate input);
    /// <c>SHARPLIGHT_ROW_NORM_SPLIT_COPY=0</c> disables it.
    /// </summary>
    public static bool RowNormSplitCopy { get; } = IsNotZero("SHARPLIGHT_ROW_NORM_SPLIT_COPY");

    /// <summary>
    /// Let the split pass of short rows (up to 1024 values) take a subgroup's lanes per row (<c>split_rows_narrow</c>) instead of a
    /// workgroup per row (#69); <c>SHARPLIGHT_SPLIT_ROWS_NARROW=0</c> keeps <c>split_rows</c>.
    /// </summary>
    public static bool SplitRowsNarrow { get; } = IsNotZero("SHARPLIGHT_SPLIT_ROWS_NARROW");

    /// <summary>
    /// Let split-f16 GEMMs (store or split-K reduction, after a fused epilogue such as GELU) whose output feeds another split-f16 GEMM write
    /// it as block-split rows, one scale per 32 values, which that GEMM reads with per-block scales (no split pass; #429; CUDA C++, and Vulkan on MatrixMmaLayout devices, #834);
    /// <c>SHARPLIGHT_GEMM_SPLIT_COPY=0</c> keeps the f32 output and the split pass.
    /// </summary>
    public static bool GemmSplitCopy { get; } = IsNotZero("SHARPLIGHT_GEMM_SPLIT_COPY");

    /// <summary>
    /// <see cref="GemmSplitCopy"/> under fast matrix precision: the single-product GEMMs write block-scaled rows (hi parts, one scale per 32
    /// values) for the next one (#835); <c>SHARPLIGHT_GEMM_SCALED_COPY=0</c> keeps the split pass there only.
    /// </summary>
    public static bool GemmScaledCopy { get; } = IsNotZero("SHARPLIGHT_GEMM_SCALED_COPY");

    /// <summary>
    /// False (<c>SHARPLIGHT_NORM_COMPLETE_RANGE=0</c>) keeps the matmul readers' own <c>to_f16_ranged</c> launch for unbounded values of a row
    /// norm launch (a post-norm's residual sum) that only f16-weight GEMMs read, instead of the norm writing the complete row-ranged f16 copy
    /// from its registers (#2349, <c>RowNormKernelSource.CompleteRangedHalfOutputs</c>).
    /// </summary>
    public static bool NormCompleteRangedCopy { get; } = IsNotZero("SHARPLIGHT_NORM_COMPLETE_RANGE");

    /// <summary>False (<c>SHARPLIGHT_F16_RANGE=0</c>) when f16 activation copies are plain f16 rows even for values no norm bounds.</summary>
    public static bool F16RangeGuard { get; } = IsNotZero("SHARPLIGHT_F16_RANGE");

    /// <summary>
    /// False keeps row norms at prefill sizes writing f32 rows only (separate f16 conversion / E4M3 quantization launches)
    /// instead of the activations of the tensor-core GEMMs that read them.
    /// </summary>
    public static bool NormPrefillCopy { get; } = IsNotZero("SHARPLIGHT_NORM_PREFILL_COPY");

    /// <summary>Smallest step from which row norms write the GEMMs' activations instead of f32 rows, or null for the default.</summary>
    public static long? NormCopyMinRows { get; } = ReadLong("SHARPLIGHT_NORM_COPY_MIN_ROWS");

    /// <summary>Let the dual fp8 gate / up GEMM use 128-row tiles above 64 rows.</summary>
    public static bool Fp8DualGemmTall { get; } = IsNotZero("SHARPLIGHT_FP8_DUAL_TALL");

    /// <summary>Preferred K block of gemm_cm2.</summary>
    public static int GemmBlockK { get; } = ReadInt("SHARPLIGHT_GEMM_BK") ?? 64;

    /// <summary>True when tensor-core GEMMs read an f16 copy of the activations.</summary>
    public static bool GemmHalfActivations { get; } = IsNotZero("SHARPLIGHT_GEMM_X16");

    /// <summary>
    /// <c>SHARPLIGHT_GEMM2_TILE48=0</c>: batches of 33-48 rows on gemm_cm2 take 64-token tiles instead of 48-token tiles (one 4-warp
    /// subgroup row of three 16-row fragments).
    /// </summary>
    public static bool Gemm2Tile48 { get; } = IsNotZero("SHARPLIGHT_GEMM2_TILE48");

    /// <summary>False runs f16 / bf16 matmul pairs (gate / up) at prefill as two gemm_cm2 launches and an elementwise launch.</summary>
    public static bool DualGemm2 { get; } = IsNotZero("SHARPLIGHT_GEMM2_DUAL");

    /// <summary>
    /// False (<c>SHARPLIGHT_GEMM_SG_DUAL=0</c>) when gate / up pairs on <c>gemm_sg</c>'s tensor-operation form (Metal, M5 / M6) run as two
    /// GEMMs and the elementwise launch instead of one dual launch with the group in its store (#1310).
    /// </summary>
    public static bool DualSmallMatrixGemm { get; } = IsNotZero("SHARPLIGHT_GEMM_SG_DUAL");

    /// <summary>
    /// Token tiles per group of the grouped tile order of the tensor-core GEMMs (<c>SHARPLIGHT_GEMM_GROUP=n</c>; 0 keeps the
    /// launch order, column tiles first).
    /// </summary>
    public static int GemmTileGroup { get; } = ReadInt("SHARPLIGHT_GEMM_GROUP") ?? 16;

    /// <summary>
    /// Extra macros for the tensor-core GEMM kernels and the grouped expert GEMM <c>moe_gemm_cm</c> (<c>SHARPLIGHT_GEMM_MACROS=NAME=value,NAME=value</c>,
    /// e.g. <c>MOE_LAYOUT=0</c>), for kernel experiments.
    /// </summary>
    public static IReadOnlyDictionary<string, string> GemmExtraMacros { get; } = (Read("SHARPLIGHT_GEMM_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>
    /// Extra macros for the 8x8 subgroup-matrix GEMM <c>gemm_sg</c> (<c>SHARPLIGHT_GEMM_SG_MACROS=NAME=value,...</c>, e.g. <c>SG_DB=0</c>; <c>SG_TBM</c> /
    /// <c>SG_TBN</c> fix the tile), for kernel experiments. Tile order (#2435, #2444): <c>SG_TM2_ORD=0</c> / <c>SG_TM2_G=n</c> (form 2: the
    /// pre-#2435 index, token tiles per group), <c>SG_ORD=0|1</c> / <c>SG_G=n</c> (form 1, default 1; the simdgroup form of M1-M4, default 0:
    /// their threadgroup start order is unmeasured).
    /// </summary>
    public static IReadOnlyDictionary<string, string> SmallMatrixGemmExtraMacros { get; } = (Read("SHARPLIGHT_GEMM_SG_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>Default of <see cref="Runtime.MatMulKernelOptions.PreferWorkgroupMatrixGemm"/>.</summary>
    public static bool WorkgroupMatrixGemm { get; } = IsSet("SHARPLIGHT_GEMM_NV2");

    /// <summary>Workgroup-matrix GEMM tile: token tile, column tile, K tile.</summary>
    public static int[] WorkgroupMatrixTile { get; } = (Read("SHARPLIGHT_GEMM_NV2_TILE") ?? "128,128,32").Split(',').Select(int.Parse).ToArray();

    /// <summary>
    /// Extra macros for the chunked delta-rule / SSD kernels (<c>SHARPLIGHT_DELTA_CHUNK_MACROS=NAME=value,...</c>, e.g. <c>PREFETCH_K=0</c>),
    /// for kernel experiments.
    /// </summary>
    public static IReadOnlyDictionary<string, string> DeltaChunkExtraMacros { get; } = (Read("SHARPLIGHT_DELTA_CHUNK_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>Extra macros for the <c>fe</c> attention kernel (<c>SHARPLIGHT_FE_MACROS=NAME=value,...</c>), for kernel experiments.</summary>
    public static IReadOnlyDictionary<string, string> AttentionExtraMacros { get; } = (Read("SHARPLIGHT_FE_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_DECODE_Q8=0</c>: decode rows of head sizes 256 / 512 over q8_0 caches keep the generated <c>decode</c> instead of
    /// the wide form of <c>attn_decode_native.cu</c> with raw q8_0 tiles (CUDA).
    /// </summary>
    public static bool NativeWideDecodeQ8 { get; } = IsNotZero("SHARPLIGHT_NATIVE_DECODE_Q8");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_DECODE_F8=0</c>: decode rows of head sizes 64 / 128 over f8e4m3_b32 / f8e4m3 caches keep the generated <c>decode</c> instead
    /// of <c>attn_decode_native.cu</c> with raw FP8 chunks (CUDA).
    /// </summary>
    public static bool NativeDecodeFp8 { get; } = IsNotZero("SHARPLIGHT_NATIVE_DECODE_F8");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_ATTN_F8=0</c>: prompt rows over f8e4m3_b32 / f8e4m3 caches keep the generated flash kernels instead of
    /// <c>attn_prefill_native.cu</c> with raw FP8 stages (CUDA).
    /// </summary>
    public static bool NativeAttentionFp8 { get; } = IsNotZero("SHARPLIGHT_NATIVE_ATTN_F8");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_ATTN_F8_REG=0</c>: <c>attn_prefill_native.cu</c> over f8e4m3_b32 / f8e4m3 caches converts each key and value tile into one
    /// f16 tile behind a second barrier (the #1023 form) instead of reading the keys from the raw stage in registers and converting the
    /// values one tile ahead (<c>FN_F8REG</c>, #1076).
    /// </summary>
    public static bool NativeAttentionFp8Registers { get; } = IsNotZero("SHARPLIGHT_NATIVE_ATTN_F8_REG");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_ATTN_Q8=0</c>: prompt rows over q8_0 caches keep the generated flash kernels (and, at head size 512, the
    /// per-(head, query) kernel) instead of <c>attn_prefill_native.cu</c> with raw q8_0 stages (CUDA).
    /// </summary>
    public static bool NativeAttentionQ8 { get; } = IsNotZero("SHARPLIGHT_NATIVE_ATTN_Q8");

    /// <summary><c>SHARPLIGHT_COOP_KQ_NT=1|2</c>: 64-row weight tiles per workgroup of the cooperative-matrix K-quant decode GEMM, or null for the default.</summary>
    public static int? CoopKQuantWeightTiles { get; } = ReadInt("SHARPLIGHT_COOP_KQ_NT");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_HEAD_TAIL=0</c>: a row norm in front of an elementwise group that already ends in a row norm stays its own launch
    /// (instead of one launch for norm, group and norm, e.g. Gemma's post-attention norm, residual add and pre-feed-forward norm).
    /// </summary>
    public static bool NormHeadAndTail { get; } = IsNotZero("SHARPLIGHT_NORM_HEAD_TAIL");

    /// <summary>
    /// <c>SHARPLIGHT_ELEMENTWISE_VEC4=0|1</c>: generated elementwise kernels compute one element per thread (0) or four consecutive ones of
    /// the last axis with <c>float4</c> loads and stores (1) on every target but WGSL, instead of the lowering's choice (four on CUDA and HIP
    /// and on Vulkan devices with <see cref="Runtime.DeviceFeatures.AlignedVectorLoads"/>, one on Metal and other Vulkan devices; #2818, #2889).
    /// </summary>
    public static bool? ElementwiseVector { get; } = ReadBool("SHARPLIGHT_ELEMENTWISE_VEC4");

    /// <summary>Extra macros for the hand-written int8 MMA GEMM (<c>SHARPLIGHT_NATIVE_MMQ_MACROS=NAME=value,...</c>), for kernel experiments.</summary>
    public static IReadOnlyDictionary<string, string> NativeMmqExtraMacros { get; } = (Read("SHARPLIGHT_NATIVE_MMQ_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>
    /// <c>SHARPLIGHT_MMVQ_CUDA_ROWS_TABLE=4:1,8:2,d8:1</c>: weight rows per workgroup of CUDA C++ compiles of the integer-dot matvec
    /// by activation-row bucket (<c>d</c>: the dual gate / up form), replacing the default rule for the listed buckets; buckets
    /// with row-invariant rows always keep one row. For re-tuning on other GPUs.
    /// </summary>
    public static IReadOnlyDictionary<string, int>? IntDotCudaRows { get; } = Read("SHARPLIGHT_MMVQ_CUDA_ROWS_TABLE") is { } t
        ? t.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split(':')).ToDictionary(kv => kv[0], kv => int.Parse(kv[1], CultureInfo.InvariantCulture))
        : null;

    /// <summary>
    /// <c>SHARPLIGHT_FP8_CVT=0</c>: CUDA C++ kernels decode E4M3 weights with integer operations (<c>fp8x2_bits</c>) instead of the hardware
    /// conversion <c>cvt.rn.f16x2.e4m3x2</c> (sm_89 and later, <c>FP8_CVT</c> in quant_fp8.slang, #2434). Both give the same weights.
    /// </summary>
    public static bool Fp8HardwareConversion { get; } = ReadBool("SHARPLIGHT_FP8_CVT") is not false;

    /// <summary>
    /// Kernel families whose vector loads / stores declare their alignment on SPIR-V / Metal (<c>SHARPLIGHT_ALIGNED_LOADS=MV,KQ,SK,MQ,ATT,CV,CH</c>,
    /// #189, #627): NVIDIA's Vulkan compiler splits an access that declares only the element alignment into 4-byte accesses. Null (unset): the
    /// lowering's choice (MQ, MV, CV and CH on devices with <see cref="Runtime.DeviceFeatures.AlignedVectorLoads"/>, #517 / #626 / #627, SK for
    /// MXFP4R weights there and for E4M3 weights with <see cref="Runtime.DeviceFeatures.AlignedSkinnyLoads"/>); set, exactly the
    /// listed families (<c>0</c>: none).
    /// </summary>
    public static IReadOnlyList<string>? AlignedLoads { get; } = Read("SHARPLIGHT_ALIGNED_LOADS")?
        .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Where(f => f != "0").Select(f => f.ToUpperInvariant()).ToArray();

    /// <summary><c>SHARPLIGHT_MV_MMA=0</c>: Metal steps of 3-8 rows keep the f32 matvec instead of the few-row MMA kernel <c>matvec_mma</c> (#825), and 9-16 rows the GEMM path (#907).</summary>
    public static bool FewRowMma { get; } = IsNotZero("SHARPLIGHT_MV_MMA");

    /// <summary>Fewest rows of x of the few-row MMA kernel on Metal (<c>SHARPLIGHT_MV_MMA_MIN_ROWS</c>, default 3; #825), or null for the default.</summary>
    public static long? FewRowMmaMinRows { get; } = ReadLong("SHARPLIGHT_MV_MMA_MIN_ROWS");

    /// <summary>
    /// Most rows of x of the few-row MMA kernel on Metal (<c>SHARPLIGHT_MV_MMA_MAX_ROWS</c>, default 16: two 8-row x tiles from 9 rows, #907;
    /// 8 sends 9+ rows to the GEMM path again), or null for the default.
    /// </summary>
    public static long? FewRowMmaMaxRows { get; } = ReadLong("SHARPLIGHT_MV_MMA_MAX_ROWS");

    /// <summary>Extra macros for the two-tile (9-16-row) form of <c>matvec_mma</c> only (<c>SHARPLIGHT_MV_MMA2_MACROS=NAME=value,...</c>; #907), applied after <see cref="MatvecExtraMacros"/>.</summary>
    public static IReadOnlyDictionary<string, string> WideMatvecExtraMacros { get; } = (Read("SHARPLIGHT_MV_MMA2_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>
    /// Rows up to which plain Metal steps run the f32 split-K single-row kernel with more columns (<c>SHARPLIGHT_METAL_MATVEC_ROWS=n</c>, every
    /// format; 0: none; #904), or null for the default (GraphLowerer.MetalPlainMatvecRows: Q4_0 up to 3, #949).
    /// </summary>
    public static long? MetalPlainMatvecRows { get; } = ReadLong("SHARPLIGHT_METAL_MATVEC_ROWS");

    /// <summary>Extra macros for the few-row MMA kernel <c>matvec_mma</c> (<c>SHARPLIGHT_MV_MACROS=NAME=value,...</c>, e.g. <c>MM_NSG=16,MM_NT=1</c>), for kernel experiments.</summary>
    public static IReadOnlyDictionary<string, string> MatvecExtraMacros { get; } = (Read("SHARPLIGHT_MV_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>Extra macros for the integer-dot matvec at 2-8 rows (<c>SHARPLIGHT_MMVQ_MACROS=NAME=value,...</c>), for kernel experiments.</summary>
    public static IReadOnlyDictionary<string, string> IntDotExtraMacros { get; } = (Read("SHARPLIGHT_MMVQ_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>Extra macros for conv_cl, the convolution only (<c>SHARPLIGHT_CONV_CL_MACROS=NAME=value,...</c>), for kernel experiments.</summary>
    public static IReadOnlyDictionary<string, string> ConvChannelsLastExtraMacros { get; } = (Read("SHARPLIGHT_CONV_CL_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>Extra macros for the cooperative-matrix K-quant decode GEMM (<c>SHARPLIGHT_COOP_KQ_MACROS=NAME=value,...</c>), for kernel experiments.</summary>
    public static IReadOnlyDictionary<string, string> CoopKQuantExtraMacros { get; } = (Read("SHARPLIGHT_COOP_KQ_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>
    /// Queries per <c>fe</c> workgroup for head sizes above 256 (split head dimensions, <c>SHARPLIGHT_ATTN_FE_WIDE_ROWS</c>: 32 or 64). 64 shares
    /// each 16-key tile between twice the queries (Q staged in two passes); see <c>FeBlockRows</c>.
    /// </summary>
    public static int AttentionSplitHeadRows { get; } = ReadInt("SHARPLIGHT_ATTN_FE_WIDE_ROWS") ?? 64;

    /// <summary>
    /// Keys per <c>fe</c> tile for head sizes above 256 (<c>SHARPLIGHT_ATTN_FE_WIDE_KEYS</c>: 16, the default, or 32). 32 lets the K and V tiles
    /// take turns in one shared buffer (<c>FE_KVSHARE</c>), so they fit 48 KiB; it measured slower on NVIDIA Vulkan (benchmarks.md section 146).
    /// </summary>
    public static int AttentionSplitHeadKeys { get; } = ReadInt("SHARPLIGHT_ATTN_FE_WIDE_KEYS") ?? 16;

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_FE_Q8=0</c>: prompt rows over q8_0 and f8e4m3_b32 caches keep <c>fa</c> up to head size 256 and the per-(head, query)
    /// kernel above it instead of the register-softmax <c>fe</c> (rows converted to the f16 tile, d · q rounded once; f8e4m3_b32 since #1325).
    /// </summary>
    public static bool AttentionFeQ8 { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_Q8");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_CM2=1</c> (default 0): causal prompt rows of padded head sizes above 256 (Gemma 4's global layers) over f16 / q8_0 caches
    /// run the flash attention on workgroup-scope cooperative matrices (attention.slang <c>fc2</c>, VK_NV_cooperative_matrix2) instead of
    /// <c>fe</c>; see <c>GraphLowerer.WorkgroupMatrixFlash</c>. Measured 3.3-4x slower than <c>fe</c> (docs/benchmarks.md section 149).
    /// </summary>
    public static bool AttentionWorkgroupMatrix { get; } = IsSet("SHARPLIGHT_ATTN_CM2");

    /// <summary>Tile of <c>fc2</c> (<c>SHARPLIGHT_ATTN_CM2_TILE=br,bc,dk,dc</c>: queries, keys, key and value dimensions per operand; default 32,32,64,64, the fastest measured).</summary>
    public static int[] AttentionWorkgroupMatrixTile { get; } = (Read("SHARPLIGHT_ATTN_CM2_TILE") ?? "32,32,64,64").Split(',').Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();

    /// <summary>Queries per <c>fe</c> workgroup with the register softmax (<c>SHARPLIGHT_ATTN_FE_ROWS</c>: 64 or 128).</summary>
    public static int AttentionRegisterSoftmaxRows { get; } = ReadInt("SHARPLIGHT_ATTN_FE_ROWS") ?? 128;

    /// <summary>False keeps the staged softmax of the <c>fe</c> attention kernel on devices with the MMA fragment layout.</summary>
    public static bool AttentionRegisterSoftmax { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_REG");

    /// <summary>
    /// False keeps head sizes above 128 off the register-softmax <c>fe</c> (<c>SHARPLIGHT_ATTN_FE_WIDE=0</c>): they then take <c>fa</c>.
    /// </summary>
    public static bool AttentionWideRegisterSoftmax { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_WIDE");

    /// <summary>
    /// False keeps passes whose rows look ahead (bidirectional image rows, CachedAttention <c>lookahead</c>) on the per-(head, query) kernel
    /// instead of the flash kernels with the per-row key limit (<c>SHARPLIGHT_ATTN_LOOKAHEAD_FLASH=0</c>).
    /// </summary>
    public static bool AttentionLookaheadFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_LOOKAHEAD_FLASH");

    /// <summary>False keeps causal sliding-window attention on <c>fa</c> instead of the causal <c>fe</c> (<c>SHARPLIGHT_ATTN_FE_WINDOW=0</c>).</summary>
    public static bool AttentionCausalFlashWindow { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_WINDOW");

    /// <summary>
    /// False keeps causal attention with per-head sinks (gpt-oss) on <c>fa</c> instead of the causal <c>fe</c>, which adds the sink to
    /// the softmax denominator of its rows' outputs (<c>SHARPLIGHT_ATTN_FE_SINKS=0</c>).
    /// </summary>
    public static bool AttentionCausalFlashSinks { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_SINKS");

    /// <summary>True when tensor-core flash attention may be used.</summary>
    public static bool AttentionFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_FA");

    /// <summary>
    /// True (default) when attention with DeBERTa's disentangled bias runs on the flash kernels (<c>fe</c>, else <c>fa</c>) where flash attention applies;
    /// <c>SHARPLIGHT_ATTN_DIS_FLASH=0</c> keeps it on the per-(head, query) kernel (#275).
    /// </summary>
    public static bool AttentionDisentangledFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_DIS_FLASH");

    /// <summary>
    /// True (default) when RelativeAttention (conformer encoders' Transformer-XL relative positions) runs on the tiled flash kernel
    /// (64 query rows per workgroup, shared q / k / position tiles; #1123); <c>SHARPLIGHT_RELATTN_TILED=0</c> keeps one workgroup per
    /// (query row, head).
    /// </summary>
    public static bool RelativeAttentionTiled { get; } = IsNotZero("SHARPLIGHT_RELATTN_TILED");

    /// <summary>
    /// True (default) when the tiled RelativeAttention kernel runs on 8x8 f32 simdgroup matrices where the device has them (Metal; #1421):
    /// both score terms and the weighted sum as fragment products, the softmax in registers. <c>SHARPLIGHT_RELATTN_SG=0</c> keeps the
    /// scalar tiled kernel (#1123).
    /// </summary>
    public static bool RelativeAttentionFragments { get; } = IsNotZero("SHARPLIGHT_RELATTN_SG");

    /// <summary>
    /// True (default) when RelativeAttention runs on Metal 4 tensor operations with single f16 products where f16 products are allowed
    /// (reduced / fast matrix precision; #1481). <c>SHARPLIGHT_RELATTN_TM=0</c> keeps the f32 simdgroup kernel (#1421).
    /// </summary>
    public static bool RelativeAttentionTensorOps { get; } = IsNotZero("SHARPLIGHT_RELATTN_TM");

    /// <summary>
    /// True (default) when the producers of a tensor-operation RelativeAttention's operands write its f16 rows (#1837): fused elementwise
    /// groups (qc / qp) store them instead of f32 rows, split-K reductions (k, v, positions) with their store. <c>SHARPLIGHT_RELATTN_OPERAND_STORES=0</c>
    /// keeps the attention's conversion launches at every step.
    /// </summary>
    public static bool RelativeAttentionOperandStores { get; } = IsNotZero("SHARPLIGHT_RELATTN_OPERAND_STORES");

    /// <summary>
    /// True (default) when flash attention over f32 K/V may run in the split-f16 form under strict precision (two f16 parts per
    /// value, three tensor-core products); <c>SHARPLIGHT_ATTN_SPLIT_F16=0</c> leaves those to the f32 scalar kernel.
    /// </summary>
    public static bool AttentionSplitHalf { get; } = IsNotZero("SHARPLIGHT_ATTN_SPLIT_F16");

    /// <summary>
    /// True (default) when bidirectional flash attention with few query blocks may split each block's keys over several
    /// workgroups (merged by a combine kernel); <c>SHARPLIGHT_ATTN_FA_KSPLIT=0</c> keeps one workgroup per block.
    /// </summary>
    public static bool AttentionFlashKeySplit { get; } = IsNotZero("SHARPLIGHT_ATTN_FA_KSPLIT");

    /// <summary>
    /// Key ranges of bidirectional <c>fe</c> on encoder tiles, overriding the fill rule of <c>GraphLowerer.FlashKeySplits</c>
    /// (measurement knob, #1822): <c>SHARPLIGHT_ATTN_FE_RANGES=N</c> (1-8) takes N ranges wherever the rule may split, still at most one
    /// range per 32-key tile pair. Unset: the rule.
    /// </summary>
    public static int? AttentionEncoderRanges { get; } = ReadInt("SHARPLIGHT_ATTN_FE_RANGES") is int ranges and >= 1 and <= 8 ? ranges : null;

    /// <summary>
    /// True (default): bidirectional attention on <c>fe</c>'s register softmax takes 64-query blocks with 32-key tiles (#1693);
    /// <c>SHARPLIGHT_ATTN_FE_ENCODER_TILES=0</c> keeps the 128-query blocks with 64-key tiles of causal prefill.
    /// </summary>
    public static bool AttentionEncoderTiles { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_ENCODER_TILES");

    /// <summary>
    /// True (default): causal prefill on <c>fe</c>'s register softmax over an f16 KV cache (an f32 cache on CUDA) takes 64-query blocks
    /// with 32-key tiles (#1713); <c>SHARPLIGHT_ATTN_FE_CAUSAL_TILES=0</c> keeps 128 x 64.
    /// </summary>
    public static bool AttentionCausalTiles { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_CAUSAL_TILES");

    /// <summary>
    /// True (default): under single f16 products (fast matrix precision, or reduced precision's scaled products), a fused Q / K / V
    /// projection whose every reader is bidirectional attention stores its K / V columns as f16 rows from the split-f16 GEMM's store or
    /// split-K reduction, which attention reads as an f16 cache, and skips their f32 rows (#1705); on Metal with tensor operations the
    /// f16 / bf16-weight projection's <c>gemm_sg</c> store does the same (#1797), and so does the Slang int8 GEMM's sliced store for the k / v
    /// members of a QDQ encoder's merged projection (#1940); <c>SHARPLIGHT_ATTN_KV_F16_COPY=0</c> keeps the f32 K / V slices.
    /// </summary>
    public static bool AttentionKvHalfCopy { get; } = IsNotZero("SHARPLIGHT_ATTN_KV_F16_COPY");

    /// <summary>
    /// True (default): with <see cref="AttentionKvHalfCopy"/>, the projection's f16 copy also holds the query columns, which <c>fe</c> reads
    /// as f16 rows (<c>Q_F16</c>, #1720) instead of converting the f32 queries; where every query reader does, the store skips their f32
    /// rows too (no f32 rows at all). <c>SHARPLIGHT_ATTN_Q_F16_COPY=0</c> keeps the f32 query columns.
    /// </summary>
    public static bool AttentionQueryHalfCopy { get; } = IsNotZero("SHARPLIGHT_ATTN_Q_F16_COPY");

    /// <summary>
    /// True (default): bidirectional attention on <c>fe</c>'s register softmax whose output only split-f16 GEMMs read (an encoder's o
    /// projection) writes their block-scaled (or block-split) rows from its epilogue (<c>O_SPLIT</c>, #1712) instead of f32 rows and a
    /// <c>split_rows</c> launch per layer; <c>SHARPLIGHT_ATTN_SPLIT_OUT=0</c> keeps the f32 output.
    /// </summary>
    public static bool AttentionSplitOutput { get; } = IsNotZero("SHARPLIGHT_ATTN_SPLIT_OUT");

    /// <summary>
    /// True (default): the single-product split-f16 GEMM (fast matrix precision) on block-scaled x (<c>X_BLOCKS</c>) runs on one
    /// reference scale per row and rescales the staged x tiles by their blocks' scales (<c>XB_ROW_REF</c> in matmul.slang, #1719)
    /// instead of adding every 32-value block's products to the accumulators times the rows' block scales;
    /// <c>SHARPLIGHT_XBLOCKS_ROW_REF=0</c> keeps the per-block accumulation of #835.
    /// </summary>
    public static bool BlockScaledRowReference { get; } = IsNotZero("SHARPLIGHT_XBLOCKS_ROW_REF");

    /// <summary>
    /// True (default): bidirectional attention on <c>fe</c>'s register softmax whose output only a static quantization
    /// <c>Clip(Round(o / s))</c> reads, whose int8 codes the o projection's int8 GEMM reads (QDQ encoders), writes those codes as the GEMM's
    /// integer q8_1 rows from its epilogue (<c>O_Q8</c>, #1715) instead of f32 rows and a <c>fused[Div,Round,Clip]</c> launch per layer;
    /// <c>SHARPLIGHT_ATTN_Q8_OUT=0</c> keeps the f32 output and the launch. Also off with <c>SHARPLIGHT_INTEGER_Q8_COPY=0</c>.
    /// </summary>
    public static bool AttentionQ8Output { get; } = IsNotZero("SHARPLIGHT_ATTN_Q8_OUT");

    /// <summary>
    /// True (default): a gated attention output <c>Mul(o, Sigmoid(gate))</c> (Qwen3.5 / 3.6 / 3.8's <c>attn_output_gate</c>) is computed in the
    /// epilogue of the CUDA prompt attention (<c>attn_prefill_native.cu</c>'s <c>FN_GATE</c>, #1480) at the steps it runs, which then writes
    /// the product's rows (or the o projection's E4M3 rows, <see cref="AttentionGateFp8"/>) instead of the attention's f32 rows, and the
    /// <c>fused[Sigmoid,Mul]</c> launch runs only at the other steps; <c>SHARPLIGHT_ATTN_GATE=0</c> keeps the launch at every step.
    /// Per load: <c>TaskLoadOptions.Performance.FusedAttentionGate</c> (<see cref="PerformanceOptions"/>, #1966); this switch is the process-wide override.
    /// </summary>
    public static bool AttentionGate { get; } = IsNotZero("SHARPLIGHT_ATTN_GATE");

    /// <summary>
    /// True (default): with <see cref="AttentionGate"/>, the prompt attention writes the gated product as the E4M3 rows of the fp8 GEMM
    /// reading it (<c>FN_F8OUT</c>, #1480) when every reader takes them; <c>SHARPLIGHT_ATTN_GATE_FP8=0</c> keeps its f32 rows.
    /// </summary>
    public static bool AttentionGateFp8 { get; } = IsNotZero("SHARPLIGHT_ATTN_GATE_FP8");

    /// <summary>
    /// Keys per range of causal prompt attention on <c>fe</c> with adaptive key ranges (<c>FE_KCHUNK</c>, #1332;
    /// <c>SHARPLIGHT_ATTN_FE_KCHUNK</c>, default 4096; 0 = one workgroup per query block, as before): a block whose last query sees L keys
    /// splits them into ceil(L / chunk) ranges, at most <see cref="AttentionCausalKeyRanges"/>.
    /// </summary>
    public static int AttentionCausalKeyChunk { get; } = ReadInt("SHARPLIGHT_ATTN_FE_KCHUNK") ?? 4096;

    /// <summary>Most key ranges per query block of <c>fe</c>'s adaptive key ranges (<c>SHARPLIGHT_ATTN_FE_KRANGES</c>, default 4, 2-8).</summary>
    public static int AttentionCausalKeyRanges { get; } = Math.Clamp(ReadInt("SHARPLIGHT_ATTN_FE_KRANGES") ?? 4, 2, 8);

    /// <summary>
    /// True (default) when plain bidirectional attention (encoders, also packed in spans: no window, causal mask, distance biases,
    /// softcap or sinks) may use the encoder flash kernel <c>fe</c>; <c>SHARPLIGHT_ATTN_FE=0</c> uses the general flash kernel.
    /// </summary>
    public static bool AttentionEncoderFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_FE");

    /// <summary>
    /// True (default): plain causal prefill attention of one sequence uses <c>fe</c> in its causal form;
    /// <c>SHARPLIGHT_ATTN_FE_CAUSAL=0</c> uses the general flash kernel <c>fa</c> (the summation order before 2026-11-15).
    /// </summary>
    public static bool AttentionCausalFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_FE_CAUSAL");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_FM=0</c>: causal prompt rows on devices with 8x8 fragments only (Metal) keep <c>fa</c> where its tiles fit and the
    /// per-(head, query) kernel elsewhere (head sizes above 128: Gemma 4's 256 / 512) instead of <c>fm</c> (#656).
    /// </summary>
    public static bool AttentionFrag8Flash { get; } = IsNotZero("SHARPLIGHT_ATTN_FM");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_FM_FULL=0</c>: plain bidirectional (encoder) attention on devices with 8x8 fragments and no Metal 4 tensor operations
    /// (M1-M4) keeps <c>fa</c> FA_FRAG8 instead of <c>fm</c>'s FULL_ATTN form (#1440).
    /// </summary>
    public static bool AttentionFrag8FullFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_FM_FULL");

    /// <summary>
    /// Keys per tile and query fragments in registers of <c>fm</c> (<c>SHARPLIGHT_ATTN_FM_CFG=bk,qreg</c>, e.g. <c>32,1</c>); default: the
    /// lowering's choice (see <c>GraphLowerer.Frag8FlashKeys</c>).
    /// </summary>
    public static int[]? AttentionFrag8FlashConfig { get; } = Read("SHARPLIGHT_ATTN_FM_CFG")?.Split(',').Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();

    /// <summary>False (<c>SHARPLIGHT_ATTN_FA_TM=0</c>) when <c>fa</c>'s 8x8 form keeps its simdgroup-matrix products on devices with tensor operations (#1140).</summary>
    public static bool AttentionFlashTensorOps { get; } = ReadBool("SHARPLIGHT_ATTN_FA_TM") is not false;

    /// <summary>False (<c>SHARPLIGHT_ATTN_FM_TM=0</c>) when <c>fm</c> keeps its simdgroup-matrix products on devices with tensor operations (#854).</summary>
    public static bool AttentionFrag8FlashTensorOps { get; } = ReadBool("SHARPLIGHT_ATTN_FM_TM") is not false;

    /// <summary>
    /// Queries, keys per tile and device-memory queries of <c>fm</c>'s tensor form (<c>SHARPLIGHT_ATTN_FM_TM_CFG=bq,bk[,qdev]</c>, e.g. <c>32,16,1</c>);
    /// default:
    /// the lowering's choice (see <c>GraphLowerer.Frag8FlashTensorTile</c>).
    /// </summary>
    public static int[]? AttentionFrag8FlashTensorConfig { get; } = Read("SHARPLIGHT_ATTN_FM_TM_CFG")?.Split(',').Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();

    /// <summary>
    /// False (<c>SHARPLIGHT_ATTN_FM_REG=0</c>) when <c>fm</c>'s tensor form never takes its register form (attention.slang <c>FMT_REG</c>, #2425).
    /// </summary>
    public static bool AttentionFrag8FlashRegisters { get; } = ReadBool("SHARPLIGHT_ATTN_FM_REG") is not false;

    /// <summary>
    /// False (<c>SHARPLIGHT_ATTN_FM_O_F16=0</c>): <c>fm</c>'s register form over an f16 value cache stores f32 rows only, and the o projection's
    /// <c>gemm_sg</c> converts them (<c>x→ranged f16</c>) instead of reading the plain f16 rows <c>fm</c> writes (<c>FMR_OH</c>, #2426).
    /// </summary>
    public static bool AttentionFrag8FlashOutputHalf { get; } = ReadBool("SHARPLIGHT_ATTN_FM_O_F16") is not false;

    /// <summary>
    /// False (<c>SHARPLIGHT_ATTN_FM_Q16=0</c>): the query rope stores f32 rows at every step, also where <c>fm</c>'s register form reads them
    /// (else f16 words of Q · scale there, <c>Q16</c> in rope.slang / <c>FMR_QH</c>, #2426; the attention computes the same bits either way).
    /// </summary>
    public static bool AttentionFrag8FlashQueryHalf { get; } = ReadBool("SHARPLIGHT_ATTN_FM_Q16") is not false;

    /// <summary>
    /// False (<c>SHARPLIGHT_ATTN_FM_TM_PF=0</c>) when <c>fm</c>'s tensor form loads each K / V tile after the preceding tensor operation instead of
    /// fetching it into registers before it (staged after it).
    /// </summary>
    public static bool AttentionFrag8FlashTensorPrefetch { get; } = ReadBool("SHARPLIGHT_ATTN_FM_TM_PF") is not false;

    /// <summary>
    /// False (<c>SHARPLIGHT_ATTN_FM_TM_KVDEV=0</c>) when <c>fm</c>'s tensor form stages the K / V tiles of f16 caches in threadgroup memory instead of
    /// reading them from the cache in its products (#910).
    /// </summary>
    public static bool AttentionFrag8FlashTensorDeviceKv { get; } = Read("SHARPLIGHT_ATTN_FM_TM_KVDEV") != "0";

    /// <summary>
    /// False (<c>SHARPLIGHT_ATTN_FM_TM_KVCONV=0</c>) when <c>fm</c>'s tensor form stages the K / V tiles of quantized caches (converted to f16 per tile)
    /// instead of converting the pass's cache rows into an f16 scratch first and reading that in its products (#910).
    /// </summary>
    public static bool AttentionFrag8FlashTensorConvertKv { get; } = Read("SHARPLIGHT_ATTN_FM_TM_KVCONV") != "0";

    /// <summary>
    /// Runs of a prompt step whose rows <c>fm</c>'s tensor form converts into its f16 copy (<c>SHARPLIGHT_ATTN_FM_TM_KVCONV_RUNS=n</c>, #1218: one
    /// region of the copy per run, bounded by the copy's size cap), or null for as many as fit; 1 converts only steps of a single run (before #1218).
    /// </summary>
    public static int? AttentionFrag8FlashTensorConvertRuns { get; } = ReadInt("SHARPLIGHT_ATTN_FM_TM_KVCONV_RUNS");

    /// <summary>
    /// False (<c>SHARPLIGHT_ATTN_FM_TM_KVCONV_F16=0</c>) when paged f16 caches whose blocks don't hold a whole 32-key tile (the serving default of
    /// 16 rows) read 16-key tiles from the cache instead of copying the pass's rows by key position first and reading 32-key tiles from the copy (#1218).
    /// </summary>
    public static bool AttentionFrag8FlashTensorConvertF16 { get; } = ReadBool("SHARPLIGHT_ATTN_FM_TM_KVCONV_F16") is not false;

    /// <summary>
    /// Window share for the f16 copy of paged f16 caches with a sliding window (<c>SHARPLIGHT_ATTN_FM_TM_KVCONV_F16_WINDOW=n</c>, #1431): steps copy
    /// where they have at least window / n query rows per run (default 4); 0 reads such caches in place with 16-key tiles (before #1431).
    /// </summary>
    public static int? AttentionFrag8FlashTensorConvertF16WindowShare { get; } = ReadInt("SHARPLIGHT_ATTN_FM_TM_KVCONV_F16_WINDOW");

    /// <summary>
    /// Slices of the reduction of <c>fm</c>'s score product (<c>SHARPLIGHT_ATTN_FM_TM_QKS=n</c>, 1 / 2 / 4 / 8, #1217) where the lowering splits it
    /// (head sizes above 256, f16 query copy, K from device memory), or null for its default.
    /// </summary>
    public static int? AttentionFrag8FlashTensorScoreSlices { get; } = ReadInt("SHARPLIGHT_ATTN_FM_TM_QKS");

    /// <summary>False keeps bidirectional attention on devices without the tensor-core flash kernels off the f32 encoder flash kernel (fes).</summary>
    public static bool AttentionSimtFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_FES");

    /// <summary>
    /// True (default) when f32 matmuls may run on the split-f16 tensor-core GEMM where a compilation allows it
    /// (<c>CompileOptions.SplitHalfMatMul</c>); <c>SHARPLIGHT_GEMM_SPLIT_F16=0</c> keeps them on the f32 SIMT GEMM.
    /// </summary>
    public static bool GemmSplitHalf { get; } = IsNotZero("SHARPLIGHT_GEMM_SPLIT_F16");

    /// <summary>
    /// True (default) when gemm_cm2's three-product split-f16 form on f32 weights reads the f32 weights and splits them while staging
    /// (<c>W_F32</c>, #1823) instead of a hi / lo copy split on the host: the device then holds an f32 checkpoint's matmul weights once
    /// instead of twice (the matvec rows read the f32 weights). <c>SHARPLIGHT_GEMM_SPLIT_ON_LOAD=0</c> uploads the host-split copy again.
    /// </summary>
    public static bool GemmSplitOnLoad { get; } = IsNotZero("SHARPLIGHT_GEMM_SPLIT_ON_LOAD");

    /// <summary>
    /// True (default) when f32-weight matmuls under reduced precision with f16 activations take the split-f16 GEMM's single scaled
    /// product (fast matrix precision's form: host-scaled f16 weights, row-scaled f16 activations, fused epilogues; #905) on devices
    /// with f16 matrix products; <c>SHARPLIGHT_GEMM_REDUCED_SCALED=0</c> keeps them on gemm_cm2 over f32 weights converted on load
    /// (the f32 SIMT GEMM on grids under 96 workgroups).
    /// </summary>
    public static bool GemmReducedScaled { get; } = IsNotZero("SHARPLIGHT_GEMM_REDUCED_SCALED");

    /// <summary>
    /// Which f32 matmuls take the split-f16 GEMM on 8x8 fragments (gemm_cm2 <c>GEMM_FRAG8</c>, devices with only small subgroup matrices:
    /// Apple GPUs; #263). Unset: fast matrix precision only (its one product per multiply-add beats the f32 SIMT GEMM, 1.2-1.4x on the
    /// M6); strict precision's three products and full precision's two run at 0.5-0.75x the SIMT GEMM there, so they stay on it (on GPUs
    /// with Metal 4 tensor operations, f32 weights under strict precision and f16 / bf16 weights under full precision take
    /// <c>gemm_sg</c>'s split form instead, see <see cref="GemmSplitTensorOps"/>).
    /// <c>SHARPLIGHT_GEMM_SPLIT_FRAG8=1</c> takes every form (accuracy before speed: 1.8e-7 against the SIMT GEMM's 5e-7 relative RMS);
    /// <c>=0</c> none.
    /// </summary>
    public static string? GemmSplitFrag8 { get; } = Read("SHARPLIGHT_GEMM_SPLIT_FRAG8");

    /// <summary>
    /// False (<c>SHARPLIGHT_GEMM_SPLIT_TM=0</c>) when f32 matmuls under strict precision stay on the f32 SIMT GEMM on Apple GPUs with Metal 4
    /// tensor operations instead of the split-f16 <c>gemm_sg</c> form (three <c>matmul2d</c> products per K step, #1318), and f16 / bf16
    /// weights under full precision instead of its two-product form on the whole weights (<c>SPLIT_W16</c>, #999).
    /// </summary>
    public static bool GemmSplitTensorOps { get; } = ReadBool("SHARPLIGHT_GEMM_SPLIT_TM") is not false;

    /// <summary>
    /// <c>SHARPLIGHT_GEMM_SPLIT_FILL=1</c>: grids of a wave or more of tensor-core GEMM tiles split their K in two by the earlier rule
    /// (two halves fill the last wave 15 points better) instead of by the time in whole waves.
    /// </summary>
    public static bool GemmSplitFillRule { get; } = ReadBool("SHARPLIGHT_GEMM_SPLIT_FILL") is true;

    /// <summary>
    /// True (default) when strict-precision convs with constant f32 weights may run in the split-f16 form of conv_cm
    /// (<c>CompileOptions.SplitHalfMatMul</c>); <c>SHARPLIGHT_CONV_SPLIT_F16=0</c> keeps them on the three-part bf16 form.
    /// </summary>
    public static bool ConvSplitHalf { get; } = IsNotZero("SHARPLIGHT_CONV_SPLIT_F16");

    /// <summary>
    /// True (default) when bidirectional attention reads strided f32 K / V (slices of a fused projection) in place;
    /// <c>SHARPLIGHT_ATTN_STRIDED_KV=0</c> copies them to dense rows first.
    /// </summary>
    public static bool AttentionStridedKv { get; } = IsNotZero("SHARPLIGHT_ATTN_STRIDED_KV");

    /// <summary>
    /// True (default) when <c>fa</c> reads strided K / V rows in place on devices with 8x8 fragments only (Metal, where bidirectional
    /// attention runs <c>fa</c> instead of <c>fe</c>; #1797); <c>SHARPLIGHT_ATTN_FA_STRIDED_KV=0</c> copies them to dense rows first.
    /// </summary>
    public static bool AttentionFlashStridedKv { get; } = IsNotZero("SHARPLIGHT_ATTN_FA_STRIDED_KV");

    /// <summary>
    /// True (default) when bidirectional attention's key-range combine (#1797), or <c>fa</c> itself in one key range (#1813), writes the
    /// row-ranged f16 copy of its output that the o projection reads, on devices with 8x8 fragments only (Metal), and <c>fe</c>'s epilogue
    /// writes the plain f16 copy (<c>O_H16</c>, #1748: CUDA / NVIDIA Vulkan fixed-batch encoders); <c>SHARPLIGHT_ATTN_O_F16_COPY=0</c> leaves the
    /// conversion to the projection.
    /// </summary>
    public static bool AttentionOutputHalfCopy { get; } = IsNotZero("SHARPLIGHT_ATTN_O_F16_COPY");

    /// <summary>
    /// True (default) when split-K decoding on the hand-written CUDA kernel over f16 caches writes the plain f16 copy of its output that the
    /// o projection's f16 GEMM reads (<c>O_H16</c> in attn_decode_native.cu's direct store, <c>DC_H16</c> in <c>decode_combine</c>, #2370);
    /// <c>SHARPLIGHT_ATTN_DECODE_F16_COPY=0</c> leaves the conversion to the projection.
    /// </summary>
    public static bool AttentionDecodeHalfCopy { get; } = IsNotZero("SHARPLIGHT_ATTN_DECODE_F16_COPY");

    /// <summary>True when decode attention may split the keys over several workgroups.</summary>
    public static bool AttentionSplit { get; } = IsNotZero("SHARPLIGHT_ATTN_SPLIT");

    /// <summary>
    /// True when sparse attention (a selection input) of more rows than split-K decoding takes may run on the tensor-core <c>fsel</c>
    /// kernel (#2659); <c>SHARPLIGHT_ATTN_SPARSE_FLASH=0</c> keeps it on the per-(head, query) kernel.
    /// </summary>
    public static bool AttentionSparseFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_SPARSE_FLASH");

    /// <summary>
    /// True (default) when sparse attention whose selection holds every visible position of short rows runs as dense causal attention in
    /// steps bound <c>short_context</c> 1 (#2849, <c>GraphLowerer.ShortContextDensePlan</c>); <c>SHARPLIGHT_ATTN_SHORT_DENSE=0</c> keeps the
    /// selection kernels for every step.
    /// </summary>
    public static bool AttentionShortContextDense { get; } = IsNotZero("SHARPLIGHT_ATTN_SHORT_DENSE");

    /// <summary>
    /// True when <c>fsel</c> runs one pass over the selection with the online maximum (rescaling its accumulators' rows in registers) on CUDA
    /// and on Vulkan devices with <c>DeviceFeatures.MatrixMmaLayout</c>; <c>SHARPLIGHT_ATTN_FSEL_ONEPASS=0</c> keeps the two passes (maximum
    /// and sum first, then the products) that other devices run.
    /// </summary>
    public static bool AttentionSparseFlashOnePass { get; } = IsNotZero("SHARPLIGHT_ATTN_FSEL_ONEPASS");

    /// <summary>
    /// True when <c>fsel</c> first lists a row's valid selection entries so that its key loop visits only full tiles (#2773);
    /// <c>SHARPLIGHT_ATTN_FSEL_COMPACT=0</c> visits every tile of the selection (and turns off <see cref="AttentionSparseFlashSplit"/>).
    /// </summary>
    public static bool AttentionSparseFlashCompact { get; } = IsNotZero("SHARPLIGHT_ATTN_FSEL_COMPACT");

    /// <summary>
    /// True when sparse attention of decode rows past the row-invariant ones runs <c>fsel</c> with the listed entries' tiles split over
    /// several workgroups per (row, KV head), merged by <c>combine</c> (#2773); <c>SHARPLIGHT_ATTN_FSEL_SPLIT=0</c> keeps `main`'s split form
    /// up to its rows and one fsel workgroup per (row, KV head) beyond.
    /// </summary>
    public static bool AttentionSparseFlashSplit { get; } = IsNotZero("SHARPLIGHT_ATTN_FSEL_SPLIT");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_FSEL_ROWS=0|16|32</c> (#2886): MMA rows of <c>fsel</c>'s rows form, whose workgroups attend the union of the
    /// IndexerTopK selections of 16 / G or 32 / G consecutive query rows (G query heads per KV head), so a key tile is gathered once for
    /// them; 0 keeps one workgroup per (row, KV head). Null: the default.
    /// </summary>
    public static int? AttentionSparseFlashRows { get; } = ReadInt("SHARPLIGHT_ATTN_FSEL_ROWS") is 0 or 16 or 32 ? ReadInt("SHARPLIGHT_ATTN_FSEL_ROWS") : null;

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_FSEL_WINDOW_WORDS</c> (#2886, a power of two from 4 to 256): 32-position bitmap words of the union window of
    /// <c>fsel</c>'s rows form (tests: several windows over short contexts), or null for 256 (8,192 positions). Not below 4: with 1 or 2
    /// words NVIDIA's Vulkan compiler computes wrong products (the small shared arrays beside the cooperative matrices, docs/notes/vulkan.md).
    /// </summary>
    public static int? AttentionSparseFlashWindowWords { get; } = ReadInt("SHARPLIGHT_ATTN_FSEL_WINDOW_WORDS") is { } w and >= 4 and <= 256 && (w & (w - 1)) == 0 ? w : null;

    /// <summary><c>SHARPLIGHT_ATTN_FSEL_KEYS=16|32|64</c>: key tile of the sparse flash kernel <c>fsel</c>, or null for the default.</summary>
    public static int? AttentionSparseFlashKeys { get; } = ReadInt("SHARPLIGHT_ATTN_FSEL_KEYS") is 16 or 32 or 64 ? ReadInt("SHARPLIGHT_ATTN_FSEL_KEYS") : null;

    /// <summary>Whether few-row bidirectional / cross attention splits its keys like decode attention (<c>SHARPLIGHT_ATTN_SPLIT_FULL=0</c> disables; #939).</summary>
    public static bool AttentionSplitFull { get; } = IsNotZero("SHARPLIGHT_ATTN_SPLIT_FULL");

    /// <summary>True when decode attention may use the GQA-grouped split-K kernel.</summary>
    public static bool AttentionDecode { get; } = IsNotZero("SHARPLIGHT_ATTN_DECODE");

    /// <summary>False merges the partials of split-K decoding in a separate combine launch instead of the last workgroup of each row (<c>SHARPLIGHT_ATTN_DECODE_FUSED=0</c>).</summary>
    public static bool AttentionDecodeFusedCombine { get; } = IsNotZero("SHARPLIGHT_ATTN_DECODE_FUSED");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1</c>: split-K decoding keeps <c>decode</c> with the fused combine where the hand-written CUDA decode
    /// kernel would serve (before #679), for A/Bs.
    /// </summary>
    public static bool AttentionDecodeFusedOverNative { get; } = IsSet("SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_ONE_RANGE=n</c>: workgroups per SM (per key range: rows x workgroups per row) from which the hand-written CUDA
    /// decode kernel (head size 64; 128 with at least 4 query heads per block, #1448) runs one key range per row without the combine launch
    /// (#713; default 1 since #896, 0 turns the rule off).
    /// </summary>
    public static int? AttentionDecodeOneRange { get; } = ReadInt("SHARPLIGHT_ATTN_DECODE_ONE_RANGE");

    /// <summary><c>SHARPLIGHT_ATTN_DECODE_FUSED_WIDTH</c>: largest merged width (heads per workgroup x DV) of the fused decode combine, or null for the default.</summary>
    public static long? AttentionDecodeFusedWidth { get; } = ReadLong("SHARPLIGHT_ATTN_DECODE_FUSED_WIDTH");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_HPW=n</c>: most query heads of a GQA group that one workgroup of the split-K decode attention takes
    /// (<c>HPW</c>; the largest divisor of the group size up to n), or null for the default (8).
    /// </summary>
    public static int? AttentionDecodeHeadsPerGroup { get; } = ReadInt("SHARPLIGHT_ATTN_DECODE_HPW");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_FEW=0</c>: no few-row form of the split-K decode attention on Metal (fewer query heads per workgroup for
    /// launches of up to 16 rows where a GQA group has more than 4 heads; #1005).
    /// </summary>
    public static bool AttentionDecodeFewRows { get; } = IsNotZero("SHARPLIGHT_ATTN_DECODE_FEW");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_MACROS=NAME=value,...</c>: extra macros of the split-K decode attention, for kernel experiments.
    /// <c>KLANES</c> and <c>DEC_R</c> replace the lowering's lanes per key row and rows per lane group and batch (the derived macros follow).
    /// <c>DEC_LONG_R</c> / <c>DEC_LONG_KEYS</c> replace the rows per batch of long key ranges and the keys such a range has (#2479, Metal's 2 /
    /// 512; <c>DEC_LONG_R=1</c>: one form, <c>DEC_LONG_KEYS=0</c>: every range).
    /// </summary>
    public static IReadOnlyDictionary<string, string> AttentionDecodeExtraMacros { get; } = (Read("SHARPLIGHT_ATTN_DECODE_MACROS") ?? "")
        .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(kv => kv.Split('=')).ToDictionary(kv => kv[0], kv => kv.Length > 1 ? kv[1] : "1");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_WAVE=n</c>: workgroups per GPU core the single decode form aims for on Apple GPUs while a launch's rows fit
    /// in them (<c>DEC_WAVE_WG</c> = cores x n; default 4, #1478), for A/Bs of the key ranges alone: unlike <c>SHARPLIGHT_ATTN_DECODE_CFG</c>
    /// it leaves the configured target of the larger launches as it is (#2541).
    /// </summary>
    public static int? AttentionDecodeWavePerCore { get; } = ReadInt("SHARPLIGHT_ATTN_DECODE_WAVE");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_FEW_WAVE=n</c>: workgroups per GPU core the few-row decode form aims for on Apple GPUs (default 8, #1405),
    /// as <c>SHARPLIGHT_ATTN_DECODE_WAVE</c> for the single form.
    /// </summary>
    public static int? AttentionDecodeFewWavePerCore { get; } = ReadInt("SHARPLIGHT_ATTN_DECODE_FEW_WAVE");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_ROW_WAVE=wg[,longWg[,keys]]</c>: workgroups a single-row launch of the single decode form aims for on Apple
    /// GPUs at every head size (<c>DEC_ROW_WG</c>), those it aims for once each range then holds <c>keys</c> keys (<c>DEC_ROW_LONG_WG</c> /
    /// <c>DEC_ROW_LONG_KEYS</c>; 0 or left out: none, keys 1024 by default), or null for the default (head size 64: GPU cores x 2, x 1 from
    /// 1,024 keys; #2541). <c>0</c> turns the single-row targets off (the wave of <c>SHARPLIGHT_ATTN_DECODE_WAVE</c> then serves single rows too).
    /// </summary>
    public static int[]? AttentionDecodeRowWave { get; } = Read("SHARPLIGHT_ATTN_DECODE_ROW_WAVE") is { } rowWave
        && rowWave.Split(',').Select(x => int.TryParse(x, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : -1).ToArray() is { Length: >= 1 and <= 3 } rowWaveValues
        && rowWaveValues.All(v => v >= 0) ? rowWaveValues : null;

    /// <summary>Split-K decode tuning: target workgroups, minimum keys per split, maximum splits, [rows per lane group and batch].</summary>
    public static int[] AttentionDecodeConfig { get; } = (Read("SHARPLIGHT_ATTN_DECODE_CFG") ?? "1024,128,64").Split(',').Select(int.Parse).ToArray();

    /// <summary>True when <c>SHARPLIGHT_ATTN_DECODE_CFG</c> is set (its target workgroups then apply on every target).</summary>
    public static bool AttentionDecodeConfigSet { get; } = Read("SHARPLIGHT_ATTN_DECODE_CFG") is not null;

    /// <summary>
    /// True (default) when multi-sequence steps that mix decode rows with prompt chunks split attention between split-K decoding
    /// (short runs) and flash attention (long runs); <c>SHARPLIGHT_ATTN_MIXED=0</c> keeps one kernel for the whole step.
    /// </summary>
    public static bool AttentionMixed { get; } = IsNotZero("SHARPLIGHT_ATTN_MIXED");

    /// <summary>
    /// True (default) when the flash half of a mixed attention step runs no blocks in steps none of whose runs can reach its minimum run
    /// rows (decode-only steps beyond the decode kernel's rows); <c>SHARPLIGHT_ATTN_MIXED_SKIP=0</c> launches it anyway (A/B runs).
    /// </summary>
    public static bool AttentionMixedSkip { get; } = IsNotZero("SHARPLIGHT_ATTN_MIXED_SKIP");

    /// <summary>
    /// True (default) when the decode rows of a mixed attention step beyond the decode kernel's rows split their keys by the step's runs
    /// (<c>DEC_MIX_PARTS</c>, #1762) instead of running one key range per row; <c>SHARPLIGHT_ATTN_MIXED_SPLIT=0</c> keeps one range (A/B runs).
    /// </summary>
    public static bool AttentionMixedSplit { get; } = IsNotZero("SHARPLIGHT_ATTN_MIXED_SPLIT");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_MIXED_NATIVE_SM_DIV=n</c>: the hand-written CUDA decode kernel splits the decode rows of a mixed step by the step's
    /// runs only while runs x blocks per row stay below SMs / n (<c>DEC_MIX_ONE_RANGE_WG</c>, #1909; default 4, 0 = no limit).
    /// </summary>
    public static int? AttentionMixedNativeSmDivisor { get; } = ReadInt("SHARPLIGHT_ATTN_MIXED_NATIVE_SM_DIV");

    /// <summary>
    /// Mean rows per run below which a multi-sequence step takes the mixed attention form (<c>SHARPLIGHT_ATTN_MIXED_RUN_ROWS=n</c>; unset:
    /// the lowering's default).
    /// </summary>
    public static long? AttentionMixedRunRows { get; } = ReadLong("SHARPLIGHT_ATTN_MIXED_RUN_ROWS");

    /// <summary>
    /// Rows of a step from which causal attention takes flash attention instead of the split-K decode kernel (<c>SHARPLIGHT_ATTN_FLASH_ROWS=n</c>,
    /// up to 65; 0 or below 8: from 8 rows per run on any device, the rule before #546, in sessions too since #885; unset: the lowering's choice per attention).
    /// </summary>
    public static long? AttentionFlashRows { get; } = ReadLong("SHARPLIGHT_ATTN_FLASH_ROWS");

    /// <summary>True when multi-sequence batches may use flash attention.</summary>
    public static bool AttentionSequenceFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_SEQ_FA");

    /// <summary>True when shared-key-row attention (absorbed MLA) may use the tensor-core <c>fa_mqa</c> kernel.</summary>
    public static bool AttentionMqaFlash { get; } = IsNotZero("SHARPLIGHT_ATTN_MQA");

    /// <summary>
    /// True (default) when decode rows of head sizes 256 and 512 with separate key and value caches may run the tensor-core
    /// <c>fa_mqa</c> form (<c>FM_SEPV</c>) on targets without the hand-written CUDA kernel (<c>SHARPLIGHT_ATTN_DECODE_TC=0</c>: <c>decode</c>).
    /// </summary>
    public static bool AttentionDecodeTensorCores { get; } = IsNotZero("SHARPLIGHT_ATTN_DECODE_TC");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_DECODE_TC_CFG=waves,minKeys,maxSplits,keys</c>: the split rule and tile of the tensor-core decode form (workgroups
    /// per compute unit the split count aims for, minimum keys per range, maximum ranges, keys per tile), or null for the defaults.
    /// </summary>
    public static int[]? AttentionDecodeTensorCoreConfig { get; } = Read("SHARPLIGHT_ATTN_DECODE_TC_CFG")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>Preferred lanes per state row of the gated delta rule.</summary>
    public static int DeltaLanesPerRow { get; } = ReadInt("SHARPLIGHT_DELTA_LPR") ?? 8;

    /// <summary>Preferred state rows per workgroup of the gated delta rule.</summary>
    public static long DeltaRowsPerBlock { get; } = ReadLong("SHARPLIGHT_DELTA_DVB") ?? 16;

    /// <summary>True when the gated delta rule may use its chunked tensor-core form for long runs.</summary>
    public static bool DeltaChunked { get; } = IsNotZero("SHARPLIGHT_DELTA_CHUNK");

    /// <summary>
    /// True when the Mamba-2 selective scan (scalar decay per head) may use the chunked SSD form of the delta-rule kernels for long
    /// runs (<c>SHARPLIGHT_SSM_CHUNK=0</c> keeps the token-by-token scan; <c>SHARPLIGHT_DELTA_CHUNK=0</c> disables both).
    /// </summary>
    public static bool SsmChunked { get; } = IsNotZero("SHARPLIGHT_SSM_CHUNK");

    /// <summary>
    /// True when the RWKV-7 recurrence (Wkv7) may use its chunked form (<c>wkv7_chunked.slang</c>) for long runs
    /// (<c>SHARPLIGHT_WKV_CHUNK=0</c> keeps the token-by-token kernel; <c>SHARPLIGHT_DELTA_CHUNK=0</c> disables it too).
    /// </summary>
    public static bool WkvChunked { get; } = IsNotZero("SHARPLIGHT_WKV_CHUNK");

    /// <summary>
    /// <c>SHARPLIGHT_WKV_CHUNK=1</c>: the chunked Wkv7 form serves runs from <see cref="DeltaChunkMinRows"/> rows on (by default it
    /// takes them from 128 rows on).
    /// </summary>
    public static bool WkvChunkForced { get; } = ReadBool("SHARPLIGHT_WKV_CHUNK") is true;

    /// <summary>Value channels per workgroup of the chunked Wkv7 scan (8 or 16; 0 = the lowering's default: 16 on CUDA, 8 otherwise).</summary>
    public static int WkvChunkColumns { get; } = ReadInt("SHARPLIGHT_WKV_CHUNK_BV") ?? 0;

    /// <summary>
    /// <c>SHARPLIGHT_DELTA_SIDE_BY_SIDE=0</c>: the token-by-token delta rule (the decode runs of a multi-sequence step) waits for the
    /// chunked state pass (the prompt runs) as before #2895. By default the two share a disjoint-access group (each touches only its
    /// own runs' state and output rows), so they run side by side: the prompt's state pass fills only part of the GPU.
    /// </summary>
    public static bool DeltaSideBySide { get; } = ReadBool("SHARPLIGHT_DELTA_SIDE_BY_SIDE") ?? true;

    /// <summary>Rows of one sequence from which the chunked delta rule serves it.</summary>
    public static int DeltaChunkMinRows { get; } = ReadInt("SHARPLIGHT_DELTA_CHUNK_MIN") ?? 64;

    /// <summary>State columns per workgroup of the chunked delta rule's sequential pass (0 = chosen by the lowering).</summary>
    public static int DeltaChunkColumns { get; } = ReadInt("SHARPLIGHT_DELTA_CHUNK_BV") ?? 0;

    /// <summary>Forced operand parts of the chunked delta rule (1 or 2; 0 = from the precision policy).</summary>
    public static int DeltaChunkParts { get; } = ReadInt("SHARPLIGHT_DELTA_CHUNK_PARTS") ?? 0;

    /// <summary>
    /// True when chunked LinearAttention with grouped query heads computes what depends only on the key/value head once per
    /// key/value head (<c>SHARPLIGHT_DELTA_CHUNK_KV_SHARED=0</c>: once per query head).
    /// </summary>
    public static bool DeltaChunkKvShared { get; } = IsNotZero("SHARPLIGHT_DELTA_CHUNK_KV_SHARED");

    /// <summary>
    /// Value heads of one key head per prep workgroup of the chunked gated delta rule (<c>SHARPLIGHT_DELTA_CHUNK_PREP_HEADS</c>; 0 = the
    /// largest divisor of the value heads per key head up to four that fits the shared memory, 1 = one workgroup per value head; #1108).
    /// </summary>
    public static int DeltaChunkPrepHeads { get; } = ReadInt("SHARPLIGHT_DELTA_CHUNK_PREP_HEADS") ?? 0;

    /// <summary>
    /// The CUDA row form of the chunked gated delta rule's state pass (<c>delta_chunk_rows.cu</c>, #1116; <c>SHARPLIGHT_DELTA_CHUNK_ROWS</c>):
    /// unset = chosen by the lowering, 0 = off (<c>delta_chunk_state</c> only), 2 / 4 / 8 = always, with that many warps per block.
    /// </summary>
    public static int? DeltaChunkRows { get; } = FeatureToggles.ReadInt("SHARPLIGHT_DELTA_CHUNK_ROWS");

    /// <summary>
    /// The key-split row form of the CUDA delta rule state pass (<c>delta_chunk_rows.cu</c> <c>DCR_KSPLIT</c>, #1543;
    /// <c>SHARPLIGHT_DELTA_CHUNK_ROWS_SPLIT</c>): two warps per 16 state rows, each with half of the key columns. Unset = where the lowering
    /// chooses it (few head-runs), 0 = never, 2 = whenever the row form runs (with <see cref="DeltaChunkRows"/> warps per block if set).
    /// </summary>
    public static int? DeltaChunkRowsSplit { get; } = FeatureToggles.ReadInt("SHARPLIGHT_DELTA_CHUNK_ROWS_SPLIT");

    /// <summary>Threads per workgroup (128 or 256) of the sequential pass of the chunked delta rule (0 = by column block).</summary>
    public static int DeltaChunkThreads { get; } = ReadInt("SHARPLIGHT_DELTA_CHUNK_THREADS") ?? 0;

    /// <summary>
    /// Heads per workgroup of the chunked SSD scan's <c>delta_chunk_prep</c>, which computes C Bᵀ once for them (0 = chosen by the
    /// lowering per batch; rounded down to a divisor of the heads per B / C group).
    /// </summary>
    public static int SsdPrepHeads { get; } = ReadInt("SHARPLIGHT_SSD_PREP_HEADS") ?? 0;

    /// <summary>
    /// True (default) when the chunked SSD state pass may cut long single runs into segments that run in parallel
    /// (<c>SHARPLIGHT_SSD_SEGMENTS=0</c> off; see GraphLowerer.SsdSegmentsFor).
    /// </summary>
    public static bool SsdSegmented { get; } = FeatureToggles.ReadBool("SHARPLIGHT_SSD_SEGMENTS") != false;

    /// <summary>Forced segment count of the chunked SSD state pass (<c>SHARPLIGHT_SSD_SEGMENTS=n</c>, 1 = off; 0 = chosen by the lowering).</summary>
    public static int SsdSegments { get; } = FeatureToggles.ReadInt("SHARPLIGHT_SSD_SEGMENTS") is int segments and > 0 ? segments : 0;

    /// <summary>Chunks per workgroup of the segmented SSD pass's correction launch (<c>SHARPLIGHT_SSD_FIX_CHUNKS</c>, 0 = the lowering's default).</summary>
    public static int SsdFixChunks { get; } = ReadInt("SHARPLIGHT_SSD_FIX_CHUNKS") ?? 0;

    /// <summary>Subgroups (1, 2, 4 or 8; 16 output columns each) per workgroup of the segmented SSD pass's correction launch (<c>SHARPLIGHT_SSD_FIX_SG</c>, 0 = 8).</summary>
    public static int SsdFixSubgroups { get; } = ReadInt("SHARPLIGHT_SSD_FIX_SG") ?? 0;

    /// <summary>Rows of a single run from which the chunked SSD state pass runs segmented (0 = the lowering's default).</summary>
    public static int SsdSegmentMinRows { get; } = ReadInt("SHARPLIGHT_SSD_SEGMENT_MIN_ROWS") ?? 0;

    /// <summary>Whether prefill batches run the causal conv1d token-parallel (<c>SHARPLIGHT_CONV1D_PARALLEL=0</c> disables).</summary>
    public static bool Conv1dParallel { get; } = IsNotZero("SHARPLIGHT_CONV1D_PARALLEL");

    /// <summary>
    /// Whether the token-parallel conv1d feeding a chunked gated delta rule writes that rule's L2-normalized q / k operand planes
    /// itself, instead of <c>delta_chunk_qk</c> re-reading its f32 output (#1117; <c>SHARPLIGHT_CONV_QK_PLANES=0</c> disables).
    /// </summary>
    public static bool ConvQkPlanes { get; } = IsNotZero("SHARPLIGHT_CONV_QK_PLANES");

    /// <summary>
    /// Whether, under <c>MatrixPrecision.Reduced</c>, the causal conv1d feeding a gated delta rule's v stores those channels as bf16 at
    /// prefill sizes, and every delta rule kernel loads them so (#1248: halves the conv's v stores and the rule's v loads).
    /// <c>SHARPLIGHT_CONV_V_BF16=0</c> keeps them f32.
    /// </summary>
    public static bool ConvValueBf16 { get; } = IsNotZero("SHARPLIGHT_CONV_V_BF16");

    /// <summary>
    /// Whether a row norm writes the E4M3 rows of fp8 GEMMs (#1117) or the row-ranged f16 copy of f16 tensor-core GEMMs (#1147) that read
    /// several of its rows as one row of theirs through a reshape (the per-head gated RmsNorm of a gated DeltaNet layer before its output
    /// projection; <c>SHARPLIGHT_NORM_GROUPED_COPY=0</c> disables).
    /// </summary>
    public static bool NormGroupedCopy { get; } = IsNotZero("SHARPLIGHT_NORM_GROUPED_COPY");

    /// <summary>
    /// Whether a fused elementwise group without a row norm whose output only quantized GEMMs read at prefill sizes takes the row form and
    /// writes their activations itself: the E4M3 rows of fp8 GEMMs, the row-ranged f16 copy of f16 tensor-core GEMMs (#1148: a gated
    /// attention layer's attn · sigmoid(gate) before its output projection; <c>SHARPLIGHT_ELEMENTWISE_COPY=0</c> disables).
    /// </summary>
    public static bool ElementwiseCopy { get; } = IsNotZero("SHARPLIGHT_ELEMENTWISE_COPY");

    /// <summary>
    /// Whether a gated delta rule whose output only a fused row norm reads, and whose norm output the fp8 GEMMs read as E4M3 rows, stores its
    /// output as bf16 at prefill sizes (#1229: the gated DeltaNet layer's gated output norm; the norm then loads 2 bytes per value instead of 4);
    /// <c>SHARPLIGHT_DELTA_OUT_BF16=0</c> keeps the f32 output. <c>=1</c> also stores it when the norm output is the f16 copy of f16 GEMMs (bf16
    /// models) where <see cref="NormGateBf16"/>'s rule allows (under <c>MatrixPrecision.Reduced</c> by default): opt-in, since it saved no time
    /// on the RTX 4090, CUDA or Vulkan, Qwen3.5-0.8B, and raises the KL to Full (#1558, docs/benchmarks/1558.md).
    /// </summary>
    public static bool? DeltaOutputBf16 { get; } = ReadBool("SHARPLIGHT_DELTA_OUT_BF16");

    /// <summary>
    /// Whether a weight matmul whose output only the elementwise group of a fused row norm reads (through a reshape), and whose group output
    /// the fp8 GEMMs read as E4M3 rows, stores its output as bf16 at prefill sizes (#1247: the gated DeltaNet layer's z gate, read by the
    /// gated output norm's Silu / Sigmoid; on the CUDA FP8 GEMMs: gemm_fp8_native.cu and, on tensor copies (#1300), gemm_fp8_tma.cu's tiles,
    /// stream-K and multi-output forms, <c>Y16_MIN</c>). <c>SHARPLIGHT_GEMM_OUT_BF16=0</c>
    /// keeps the f32 output.
    /// </summary>
    public static bool GemmOutputBf16 { get; } = IsNotZero("SHARPLIGHT_GEMM_OUT_BF16");

    /// <summary>
    /// Whether an FP8 or bf16 weight matmul (CUDA's hand-written FP8 / f16 GEMMs, #1558: with a bias epilogue too) whose output only an attention
    /// layer's fused q / k norm + rope + cache write (<c>rope_qkv</c>) and plain fused elementwise groups read (the gated attention's output gate)
    /// stores that output as bf16 at prefill sizes, and those readers load it so (#1373: Qwen3.5 / 3.8's q / k / v projections; #1558: every
    /// bf16 LLM's; the q / k / v GEMM then writes 2 bytes per output instead of 4, as vLLM's bf16 GEMMs do). Unset: under <c>MatrixPrecision.Reduced</c> only (FP8 writers: every precision but Full, <see cref="Fp8OutputBf16"/>); <c>SHARPLIGHT_QKV_OUT_BF16=1</c> under every precision, <c>=0</c> never.
    /// Needs <see cref="GemmOutputBf16"/> too.
    /// Per load: <c>TaskLoadOptions.Performance.Bf16ProjectionOutputs</c> (<see cref="PerformanceOptions"/>, #1966); this switch is the process-wide override.
    /// </summary>
    public static bool? QkvOutputBf16 { get; } = ReadBool("SHARPLIGHT_QKV_OUT_BF16");

    /// <summary>
    /// Whether the z gate of a gated output norm whose group feeds f16 GEMMs (bf16 models: the gated DeltaNet layer's
    /// <c>RmsNorm+fused[Silu,Mul]</c> before the out projection's f16 copy) is stored as bf16 at prefill sizes by the hand-written f16 GEMM
    /// (#1301, <c>Y16_MIN</c> of gemm_f16_native.cu). Unset: under <c>MatrixPrecision.Reduced</c> only (the f16 copy keeps 10 mantissa bits,
    /// bf16 z 7); <c>SHARPLIGHT_NORM_GATE_BF16=1</c> under every precision, <c>=0</c> never. Groups feeding fp8 GEMMs store bf16 z under
    /// every precision regardless (#1247). Needs <see cref="GemmOutputBf16"/> too.
    /// </summary>
    public static bool? NormGateBf16 { get; } = ReadBool("SHARPLIGHT_NORM_GATE_BF16");

    /// <summary>
    /// Whether, under <c>MatrixPrecision.Reduced</c>, a weight matmul whose output only a causal conv1d reads (as its input x) stores that
    /// output as bf16 at prefill sizes, and every conv kernel loads it so (#1305: the gated DeltaNet layer's q / k / v in-projection; on the
    /// CUDA FP8 GEMMs as <see cref="GemmOutputBf16"/> and, #1558, the hand-written f16 GEMM of bf16 models, <c>Y16_MIN</c>; the conv reads
    /// 2 bytes per input instead of 4). Needs
    /// <see cref="GemmOutputBf16"/> too. <c>SHARPLIGHT_CONV_IN_BF16=0</c> keeps the f32 input.
    /// </summary>
    public static bool ConvInputBf16 { get; } = IsNotZero("SHARPLIGHT_CONV_IN_BF16");

    /// <summary>
    /// Whether CUDA's hand-written FP8 GEMMs (gemm_fp8_native.cu, gemm_fp8_tma.cu) store the outputs that <see cref="QkvOutputBf16"/> (an
    /// attention layer's q / k / v, read by <c>rope_qkv</c> and plain elementwise groups) and <see cref="ConvInputBf16"/> (a causal conv1d's input x,
    /// the gated DeltaNet in-projection) describe as bf16 at prefill sizes under every matrix precision except <c>MatrixPrecision.Full</c>, not only
    /// under <c>MatrixPrecision.Reduced</c> (#1914): their products already read E4M3 activations and weights (3 mantissa bits each), so the bf16
    /// rounding (8 significant bits) of the output is small against the product's own error, as in vLLM, whose FP8 GEMMs write bf16. q / k / v
    /// 652.6 → 630.4 µs and the in-projection 766.6 → 755.4 µs per 2,048-row launch on Qwen3.8-27B (docs/benchmarks/1899.md). Default on;
    /// <c>SHARPLIGHT_FP8_OUT_BF16=0</c> keeps those outputs f32 outside Reduced. <c>SHARPLIGHT_QKV_OUT_BF16</c> / <c>SHARPLIGHT_CONV_IN_BF16=0</c>
    /// still switch each reader off, and both need <see cref="GemmOutputBf16"/>.
    /// A load that sets <c>TaskLoadOptions.Performance.Bf16ProjectionOutputs</c> (<see cref="PerformanceOptions"/>, #1966) decides instead of this rule.
    /// </summary>
    public static bool Fp8OutputBf16 { get; } = IsNotZero("SHARPLIGHT_FP8_OUT_BF16");

    /// <summary>
    /// Whether CUDA's FP4 GEMM (gemm_fp4_native.cu, its single-product and q / k / v multi-output forms, <c>Y_BF16</c>) stores the outputs that
    /// <see cref="QkvOutputBf16"/> describes (an attention layer's q / k / v, read by <c>rope_qkv</c> and plain elementwise groups) as bf16 under
    /// every matrix precision except <c>MatrixPrecision.Full</c> (#1963; <see cref="Fp8OutputBf16"/>'s rule: the products read E2M1 activations
    /// and weights, and vLLM's FP4 GEMMs write bf16). From the GEMM's first row (every step: a row's q / k / v are the same alone and in a batch).
    /// Default on; <c>SHARPLIGHT_FP4_OUT_BF16=0</c> keeps them f32 outside Reduced. Needs <see cref="GemmOutputBf16"/> and <see cref="QkvOutputBf16"/>
    /// not 0. A load that sets <c>TaskLoadOptions.Performance.Bf16ProjectionOutputs</c> decides instead of this rule.
    /// </summary>
    public static bool Fp4OutputBf16 { get; } = IsNotZero("SHARPLIGHT_FP4_OUT_BF16");

    /// <summary>
    /// Whether a row norm read by fp8 GEMMs and f16 tensor-core GEMMs at once writes the E4M3 rows of the former and the f16 copy of the
    /// latter at prefill sizes (#1214: a gated DeltaNet layer's pre-norm; <c>SHARPLIGHT_NORM_MIXED_COPIES=0</c>: the readers convert
    /// the f32 rows themselves).
    /// </summary>
    public static bool NormMixedCopies { get; } = IsNotZero("SHARPLIGHT_NORM_MIXED_COPIES");

    /// <summary>
    /// Fewest output rows from which a dense Conv1d runs as an im2col copy and the GEMMs (#939; <c>SHARPLIGHT_CONV1D_GEMM_MIN_ROWS</c>,
    /// 0 = never, unset = the lowering's default).
    /// </summary>
    public static long? Conv1dGemmMinRows { get; } = ReadLong("SHARPLIGHT_CONV1D_GEMM_MIN_ROWS");

    /// <summary>
    /// Whether a pointwise SequenceConv2d (1×1, stride 1, one group) runs as transposes around the matmul kernels instead of the direct
    /// per-output kernel (#1420; <c>SHARPLIGHT_SEQCONV2D_GEMM=0</c> keeps the direct kernel).
    /// </summary>
    public static bool SequenceConv2dGemm { get; } = IsNotZero("SHARPLIGHT_SEQCONV2D_GEMM");

    /// <summary>
    /// Whether a dense ConvTranspose1d of a constant kernel runs as the matmul kernels and an overlap-add instead of the direct per-output
    /// kernel (#1869; <c>SHARPLIGHT_CONVT1D_GEMM=0</c> keeps the direct kernel).
    /// </summary>
    public static bool ConvTranspose1dGemm { get; } = IsNotZero("SHARPLIGHT_CONVT1D_GEMM");

    /// <summary>
    /// Whether the multi-sequence token-parallel causal conv1d writes the new states itself (#1927: the last workgroup of each channel
    /// group, after an arrival count) instead of a second launch, <c>conv1d_state</c> (<c>SHARPLIGHT_CONV1D_STATE_FUSED=0</c>).
    /// </summary>
    public static bool Conv1dStateFused { get; } = IsNotZero("SHARPLIGHT_CONV1D_STATE_FUSED");

    /// <summary>Tokens per thread of the token-parallel causal conv1d.</summary>
    public static int Conv1dTokens { get; } = ReadInt("SHARPLIGHT_CONV1D_TOKENS") ?? 8;

    /// <summary>
    /// Whether the CUDA provider runs the token-parallel causal conv1d's q / k planes form as the CUDA C++ kernel
    /// <c>conv_tokens_native.cu</c> (#2312; <c>SHARPLIGHT_CONV_TOKENS_NATIVE=0</c> keeps recurrent.slang's <c>conv1d_tokens</c>).
    /// </summary>
    public static bool ConvTokensNative { get; } = IsNotZero("SHARPLIGHT_CONV_TOKENS_NATIVE");

    /// <summary>
    /// Whether the CUDA provider runs the chunk preparation of the chunked gated delta rule (one part) as the CUDA C++ kernel
    /// <c>delta_chunk_prep_native.cu</c> (#2312; <c>SHARPLIGHT_DELTA_CHUNK_PREP_NATIVE=0</c> keeps chunked.slang's <c>delta_chunk_prep</c>).
    /// </summary>
    public static bool DeltaChunkPrepNative { get; } = IsNotZero("SHARPLIGHT_DELTA_CHUNK_PREP_NATIVE");

    /// <summary>Rows per lane of <c>conv_tokens_native.cu</c> (<c>SHARPLIGHT_CONV_TOKENS_NATIVE_ROWS</c>, default 4).</summary>
    public static int ConvTokensNativeRows { get; } = ReadInt("SHARPLIGHT_CONV_TOKENS_NATIVE_ROWS") ?? 4;

    /// <summary>Preferred lanes per row of the selective scan.</summary>
    public static int SsmLanesPerRow { get; } = ReadInt("SHARPLIGHT_SSM_LPR") ?? 8;

    /// <summary>Tokens whose x the modal scan (<c>modal.slang</c>, ModalScan) loads ahead per block (<c>SHARPLIGHT_MODAL_TB</c>, default 16).</summary>
    public static int ModalTokenBlock { get; } = ReadInt("SHARPLIGHT_MODAL_TB") ?? 16;

    /// <summary>Preferred lanes per state row of the RWKV recurrences.</summary>
    public static int WkvLanesPerRow { get; } = ReadInt("SHARPLIGHT_WKV_LPR") ?? 8;

    /// <summary>Preferred state rows per workgroup of the RWKV recurrences.</summary>
    public static long WkvRowsPerBlock { get; } = ReadLong("SHARPLIGHT_WKV_RB") ?? 16;

    /// <summary>(token, slot) items up to which a per-item expert matvec beats grouping by expert.</summary>
    public static int MoeMatvecMaxItems { get; } = ReadInt("SHARPLIGHT_MOE_MV_MAX") ?? 16;

    /// <summary>
    /// (token, slot) items up to which the per-item int-dot expert matvec beats grouping by expert; 0 (default) for half the expert
    /// count (16-128) with the tensor-core grouped GEMM (up to 80 items, at most 1.25 per expert, where the expert-grouped int8 MMA GEMM
    /// follows, #1658), 128 without.
    /// </summary>
    public static int MoeIntDotMaxItems { get; } = ReadInt("SHARPLIGHT_MOE_MMVQ_MAX") ?? 0;

    /// <summary>Forced expert-matmul token tile, or 0 for the heuristic.</summary>
    public static int MoeTile { get; } = ReadInt("SHARPLIGHT_MOE_TILE") ?? 0;

    /// <summary>
    /// Without tensor cores the 64-row scalar tile only pays off when experts see many rows: below this average the
    /// per-item matvec (which re-reads shared experts' weights from cache) is faster.
    /// </summary>
    public static int MoeScalarRows { get; } = ReadInt("SHARPLIGHT_MOE_SCALAR_ROWS") ?? 12;

    /// <summary>False selects moe_gemm_cm instead of the expert-grouped gemm_cm2 for tensor-core expert matmuls.</summary>
    public static bool MoeGemm2 { get; } = IsNotZero("SHARPLIGHT_MOE_GEMM2");

    /// <summary>
    /// True when the expert-grouped gemm_cm2 reads the routed activation rows as expert-sorted f16 rows gathered once per routing
    /// (shared by the projections reading the same x) instead of gathering and converting f32 rows in every column tile.
    /// </summary>
    public static bool MoeSortedHalfActivations { get; } = IsNotZero("SHARPLIGHT_MOE_X16");

    /// <summary>
    /// False (<c>SHARPLIGHT_MOE_SORTED_STORE=0</c>) keeps the f32 store of the gate / up expert GEMM on the hand-written grouped GEMM
    /// and the down projection's gather, instead of the gate / up GEMM storing the down projection's expert-sorted f16 rows.
    /// </summary>
    public static bool MoeSortedStore { get; } = IsNotZero("SHARPLIGHT_MOE_SORTED_STORE");

    /// <summary>
    /// False (<c>SHARPLIGHT_MOE_SORTED_STORE_CM2=0</c>) keeps the sorted f16 store (see <see cref="MoeSortedStore"/>) to the hand-written
    /// grouped GEMM: the dual gate / up gemm_cm2 then stores f32 rows per item and the down projection gathers them (#66).
    /// </summary>
    public static bool MoeSortedStoreCm2 { get; } = IsNotZero("SHARPLIGHT_MOE_SORTED_STORE_CM2");

    /// <summary>
    /// False (<c>SHARPLIGHT_MOE_SORTED_STORE_CM=0</c>) keeps Metal's dual gate / up <c>moe_gemm_cm</c> (tensor operations) on its f32 store
    /// per item, which the down projection gathers into expert-sorted f16 rows, instead of the dual store writing those rows (#1423).
    /// </summary>
    public static bool MoeSortedStoreCm { get; } = IsNotZero("SHARPLIGHT_MOE_SORTED_STORE_CM");

    /// <summary>
    /// False (<c>SHARPLIGHT_MOE_TOKEN_ROWS=0</c>) gathers the expert-sorted f16 rows of the gate / up GEMM's activations for the
    /// hand-written grouped GEMM instead of letting it read its items' token rows from the f16 copy another GEMM (the router) reads.
    /// </summary>
    public static bool MoeTokenRows { get; } = IsNotZero("SHARPLIGHT_MOE_TOKEN_ROWS");

    /// <summary>
    /// True when the expert-grouped gemm_cm2 with 64- or 128-row tiles leaves the tiles of at most half that many rows (an
    /// expert's last, partly filled tile) to a second launch with half-height tiles, which multiplies less padding.
    /// </summary>
    public static bool MoeSplitTiles { get; } = IsNotZero("SHARPLIGHT_MOE_SPLIT_TILES");

    /// <summary>
    /// True when a grouped expert product whose only reader adds the routed experts' bias rows adds them in the grouped GEMM's
    /// store, and the down projection of an expert sum applies its group (bias rows, router weights) there too (gemm_cm2, and
    /// <c>moe_gemm_cm</c> since #1141; <c>SHARPLIGHT_MOE_BIAS_EPILOGUE=0</c>: separate launches).
    /// </summary>
    public static bool MoeBiasEpilogue { get; } = IsNotZero("SHARPLIGHT_MOE_BIAS_EPILOGUE");

    /// <summary>
    /// Grouped expert GEMMs whose gate / up pairs (products feeding one elementwise group) run as one dual launch that stores the
    /// group: bit 0 the grouped gemm_cm2 (and Metal's <c>moe_gemm_cm</c> on tensor operations, #1141), bit 1 the expert-grouped skinny GEMM
    /// (<c>SHARPLIGHT_MOE_DUAL=n</c>, default 3; 0: two grouped GEMMs and the group's launch).
    /// </summary>
    public static int MoeDual { get; } = ReadInt("SHARPLIGHT_MOE_DUAL") ?? 3;

    /// <summary>
    /// Grouped expert GEMMs launched with the expert tiles along the grid's x (bit 0: the expert-grouped skinny GEMM, bit 1:
    /// gemm_cm2), so the tiles of one expert read each weight chunk at about the same time (<c>SHARPLIGHT_MOE_TILE_MAJOR=n</c>).
    /// </summary>
    public static int MoeTileMajor { get; } = ReadInt("SHARPLIGHT_MOE_TILE_MAJOR") ?? 0;

    /// <summary>
    /// Average (token, slot) items per expert up to which the expert-grouped skinny GEMM (16-row expert tiles) serves the grouped
    /// expert products (<c>SHARPLIGHT_MOE_SKINNY=n</c>; 0 keeps them on gemm_cm2), or null for the default.
    /// </summary>
    public static int? MoeSkinnyItemsPerExpert { get; } = ReadInt("SHARPLIGHT_MOE_SKINNY");

    /// <summary>
    /// Configuration of the wide expert tiles of the direct skinny GEMM (<c>SHARPLIGHT_MOE_WIDE=fm,fn,sg,ks,n</c>: token fragments,
    /// weight fragments per subgroup, subgroups, subgroups splitting K, items per expert up to which it serves; <c>0</c> disables
    /// them), or null for the default.
    /// </summary>
    public static int[]? MoeWideConfig { get; } = Read("SHARPLIGHT_MOE_WIDE")?.Split(',').Select(int.Parse).ToArray();

    /// <summary>
    /// False (<c>SHARPLIGHT_SPLITK_EPILOGUE=0</c>) keeps the elementwise group after an f16 tensor-core matmul (bias, residual) as
    /// its own launch instead of applying it in the split-K reduction.
    /// </summary>
    public static bool SplitKReduceEpilogue { get; } = IsNotZero("SHARPLIGHT_SPLITK_EPILOGUE");

    /// <summary>
    /// False (<c>SHARPLIGHT_UNSPLIT_GEMM_EPILOGUE=0</c>) keeps the elementwise group after an f16 tensor-core matmul as its own launch for
    /// the batches whose gemm_cm2 on the f16 activation copy does not split K, instead of applying it in that GEMM's store (#1707).
    /// </summary>
    public static bool UnsplitGemmEpilogue { get; } = IsNotZero("SHARPLIGHT_UNSPLIT_GEMM_EPILOGUE");

    /// <summary>
    /// False (<c>SHARPLIGHT_UNSPLIT_GEMM_EPILOGUE_DIRECT=0</c>) stages each accumulator of gemm_cm2's unsplit store epilogue (#1707) through
    /// shared memory on every device instead of applying the group on the accumulator registers where their layout is known (CUDA, Vulkan
    /// with the mma layout; #1745).
    /// </summary>
    public static bool UnsplitGemmEpilogueDirect { get; } = IsNotZero("SHARPLIGHT_UNSPLIT_GEMM_EPILOGUE_DIRECT");

    /// <summary>
    /// False (<c>SHARPLIGHT_FLAT_MATMUL_ROWS=0</c>) keeps a 16-bit-weight matmul's static leading axes ([B, T, K] of a fixed-batch encoder)
    /// as B leads of T rows instead of one [B·T, K] row axis (#1691), so the hand-written f16 GEMM (one row per lead) does not serve them.
    /// </summary>
    public static bool FlattenStaticMatMulRows { get; } = IsNotZero("SHARPLIGHT_FLAT_MATMUL_ROWS");

    /// <summary>
    /// False (<c>SHARPLIGHT_FLAT_SYMBOLIC_MATMUL_ROWS=0</c>) keeps a 16-bit-weight matmul's symbolic leading axis ([N, T, K] of a dynamic-batch
    /// encoder) as N leads of T rows instead of the symbolic row axis T·N (#1717); <see cref="FlattenStaticMatMulRows"/> off turns both off.
    /// </summary>
    public static bool FlattenSymbolicMatMulRows { get; } = IsNotZero("SHARPLIGHT_FLAT_SYMBOLIC_MATMUL_ROWS");

    /// <summary>
    /// False (<c>SHARPLIGHT_SKINNY_EPILOGUE=0</c>) keeps the elementwise group after a skinny GEMM (2-16 rows: a projection's bias,
    /// a residual add) as its own launch instead of applying it in the skinny GEMM's store.
    /// </summary>
    public static bool SkinnyEpilogue { get; } = IsNotZero("SHARPLIGHT_SKINNY_EPILOGUE");

    /// <summary>
    /// False (<c>SHARPLIGHT_SKINNY_INTDOT_EPILOGUE=0</c>) keeps a group folded after a matmul of int-dot weights (Q8_0 / K-quants; e.g. Gemma's
    /// logit soft cap after a Q8_0 LM head) as its own launch at the skinny GEMM's rows instead of applying it in that store (#2102).
    /// </summary>
    public static bool SkinnyIntDotEpilogue { get; } = IsNotZero("SHARPLIGHT_SKINNY_INTDOT_EPILOGUE");

    /// <summary>
    /// True (<c>SHARPLIGHT_SPLITK_FUSED=1</c>) runs the split-K reduction of gemm_cm2 and the fp8 GEMM in the last workgroup of each
    /// output tile (splitk.slang) instead of its own launch (<c>splitk_reduce</c>). Off by default: on the RTX PRO 4500 the last
    /// workgroup's serial read of the tile's slices cost more than the launch it saves (benchmarks.md section 61).
    /// </summary>
    public static bool SplitKFused { get; } = ReadBool("SHARPLIGHT_SPLITK_FUSED") is true;

    /// <summary>
    /// <c>SHARPLIGHT_GEMM_SG_SPLITK_FUSED=1|0</c>: the split-K <c>gemm_sg</c> on Metal with coherent device memory reduces in the last
    /// workgroup of each output tile (splitk.slang, #1436) for every form (1) or keeps the separate <c>splitk_reduce</c> launch (0).
    /// Unset: fused on the simdgroup-matrix form only (see <c>GraphLowerer.SmallMatrixSplitKFusedUsable</c>).
    /// </summary>
    public static bool? SmallMatrixSplitKFused { get; } = ReadBool("SHARPLIGHT_GEMM_SG_SPLITK_FUSED");

    /// <summary>
    /// True (<c>SHARPLIGHT_MULTI_FUSED=1</c>) reduces the multi-output GEMM in its last workgroups instead of a <c>splitk_reduce</c>
    /// launch over its partials.
    /// </summary>
    public static bool MultiGemmFused { get; } = ReadBool("SHARPLIGHT_MULTI_FUSED") is true;

    /// <summary>
    /// False (<c>SHARPLIGHT_MULTI_GEMM_TALL=0</c>) keeps the members of a q / k / v group on their own launches of the hand-written f16
    /// GEMM's prompt-sized tiles instead of one multi-output launch over their concatenated weight rows.
    /// </summary>
    public static bool MultiGemmTall { get; } = ReadBool("SHARPLIGHT_MULTI_GEMM_TALL") is not false;

    /// <summary>
    /// False (<c>SHARPLIGHT_MULTI_MATVEC=0</c>) keeps the members of a q / k / v group on their own single-row matvec launches instead
    /// of one multi-output matvec (matmul.slang <c>matvec_sk_multi</c>) for decode steps of one row.
    /// </summary>
    public static bool MultiMatvec { get; } = ReadBool("SHARPLIGHT_MULTI_MATVEC") is not false;

    /// <summary>
    /// False (<c>SHARPLIGHT_INTDOT_MULTI_MATVEC=0</c>) keeps the members of a q / k / v group on their own int-dot matvec launches
    /// (mmvq.slang <c>mmvq</c>) instead of one multi-output int-dot matvec (<c>mmvq_multi</c>, #470) for decode steps of one row and the
    /// row-invariant buckets of <c>SHARPLIGHT_MULTI_MATVEC_MAX_ROWS</c>; <c>SHARPLIGHT_MULTI_MATVEC=0</c> turns it off too.
    /// </summary>
    public static bool IntDotMultiMatvec { get; } = ReadBool("SHARPLIGHT_INTDOT_MULTI_MATVEC") is not false;

    /// <summary>
    /// <c>SHARPLIGHT_MULTI_MATVEC_MAX_ROWS=n</c>: the largest row-invariant bucket (rows of x) the multi-output split-K matvec serves
    /// (1: single rows only), or null for the default (GraphLowerer.MultiMatvecMaxRows).
    /// </summary>
    public static long? MultiMatvecMaxRows { get; } = ReadLong("SHARPLIGHT_MULTI_MATVEC_MAX_ROWS");

    /// <summary><c>SHARPLIGHT_MULTI_GEMM_MAX_ROWS=n</c>: the largest batch the split-K multi-output GEMM serves, or null for the default.</summary>
    public static long? MultiGemmMaxRows { get; } = ReadLong("SHARPLIGHT_MULTI_GEMM_MAX_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_MULTI_GEMM_VK_MIN_ROWS=n</c>: on targets without CUDA C++ (Vulkan), the multi-output gemm_cm2 also serves batches of
    /// at least n rows (default: none, see GraphLowerer.EmitMultiGemm). Where a member's own K split differs from the concatenation's,
    /// its outputs round differently.
    /// </summary>
    public static long? MultiGemmVulkanMinRows { get; } = ReadLong("SHARPLIGHT_MULTI_GEMM_VK_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_MULTI_GEMM_DENSE_MIN_ROWS=n</c>: the fewest rows the unsplit multi-output gemm_cm2 of q / k / v groups serves on
    /// targets without CUDA C++ (Vulkan; also bounded by the grid that fills a wave of tiles); 0 turns it off.
    /// </summary>
    public static long MultiGemmDenseMinRows { get; } = ReadLong("SHARPLIGHT_MULTI_GEMM_DENSE_MIN_ROWS") ?? 65;

    /// <summary>
    /// True (<c>SHARPLIGHT_NO_SLOT_SUM_FOLD=1</c>) keeps the routed expert sum of a MoE block a launch of its own instead of summing the
    /// slots in the residual Add + row norm that reads it.
    /// </summary>
    public static bool NoSlotSumFold { get; } = IsSet("SHARPLIGHT_NO_SLOT_SUM_FOLD");

    /// <summary><c>SHARPLIGHT_MULTI_DEBUG=1</c>: report on stderr why a multi-output group got no GEMM.</summary>
    public static bool MultiGemmDebug { get; } = ReadBool("SHARPLIGHT_MULTI_DEBUG") is true;

    /// <summary>
    /// False (<c>SHARPLIGHT_MULTI_GEMM=0</c>) lowers sibling projections sharing their activations (q / k / v) as separate GEMMs
    /// instead of one multi-output GEMM (splitk.slang, MULTI) at the row counts that split K.
    /// </summary>
    public static bool MultiGemm { get; } = IsNotZero("SHARPLIGHT_MULTI_GEMM");

    /// <summary>
    /// <c>SHARPLIGHT_SPLIT_FILL=1</c>: grids of one token tile row choose their K split by wave fill (see GraphLowerer.WaveFillSplit)
    /// instead of aiming for 4/3 waves.
    /// </summary>
    public static bool SplitWaveFill { get; } = ReadBool("SHARPLIGHT_SPLIT_FILL") is true;

    /// <summary><c>SHARPLIGHT_FP8_DUAL_SPLIT=1</c>: the dual fp8 GEMM splits K at decode sizes (see GraphLowerer.DualFp8Split).</summary>
    public static bool Fp8DualSplit { get; } = ReadBool("SHARPLIGHT_FP8_DUAL_SPLIT") is true;

    /// <summary><c>SHARPLIGHT_NATIVE_MOE_BN=n</c>: weight rows per tile of the grouped MXFP4 GEMM (experiment), or null for the chosen width.</summary>
    public static int? NativeMoeColumns { get; } = ReadInt("SHARPLIGHT_NATIVE_MOE_BN");

    /// <summary><c>SHARPLIGHT_NATIVE_MOE_SHORT=n</c>: the grouped MXFP4 GEMM routes 64-row tiles up to n items per expert (0: never), or null for the default.</summary>
    public static long? NativeMoeShortItems { get; } = ReadLong("SHARPLIGHT_NATIVE_MOE_SHORT");

    /// <summary><c>SHARPLIGHT_NATIVE_MOE_BLOCKS=1</c>: the short tiles of the grouped MXFP4 GEMM keep one block per SM, or null for the default.</summary>
    public static int? NativeMoeBlocks { get; } = ReadInt("SHARPLIGHT_NATIVE_MOE_BLOCKS");

    /// <summary>
    /// False (<c>SHARPLIGHT_NATIVE_MOE_Q4Z=0</c>) keeps Q4Z_G128 experts (GPTQ / AWQ int4) off the hand-written grouped GEMM
    /// (<c>gemm_moe_native.cu</c>, #1447): their batches run on the expert-grouped skinny GEMM and gemm_cm2 as before.
    /// </summary>
    public static bool NativeMoeQ4z { get; } = IsNotZero("SHARPLIGHT_NATIVE_MOE_Q4Z");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MOE_INT8=0|1</c>: Q4Z_G128 / Q4_K / Q5_K / Q6_K / Q4Z_G32 expert products (#1580, #1641) at prompt sizes on the expert-grouped
    /// int8 MMA GEMM (<c>gemm_mmq_native.cu</c> <c>MQN_MOE</c>, #1455) off, or on also where the default leaves it; null for the default
    /// (on wherever the int8 GEMM runs, <c>DeviceFeatures.NativeGemmInt8</c>: GeForce Ada, Blackwell 12.x; #1581, #1684, and since #2772 the
    /// full-rate RTX PRO parts too).
    /// </summary>
    public static bool? NativeMoeInt8 { get; } = ReadBool("SHARPLIGHT_NATIVE_MOE_INT8");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_MOE_INT8_MIN_ROWS=n</c>: average routed rows per expert from which the expert-grouped int8 MMA GEMM serves
    /// Q4Z_G128 / Q4_K / Q5_K / Q4Z_G32 expert products (#1455, #1580), or null for the default.
    /// </summary>
    public static long? NativeMoeInt8MinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_MOE_INT8_MIN_ROWS");

    /// <summary><c>SHARPLIGHT_NATIVE_MOE_TABLE=1</c>: the short dual tiles of the grouped MXFP4 GEMM keep the E8M0 factor table (three stages), or null for the default.</summary>
    public static int? NativeMoeTable { get; } = ReadInt("SHARPLIGHT_NATIVE_MOE_TABLE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_F16_DECODE_BN=n</c>: weight rows per tile of the hand-written f16 GEMM's decode form (32 or 64), or null for
    /// the default (chosen per matrix); 0 turns the decode form off (decode batches of f16 projections keep gemm_cm2 with split-K).
    /// </summary>
    public static int? NativeF16DecodeColumns { get; } = ReadInt("SHARPLIGHT_NATIVE_F16_DECODE_BN");

    /// <summary><c>SHARPLIGHT_NATIVE_F16_CONFIG=n</c>: the prompt tile configuration of the hand-written f16 GEMM (0, 1, 3 or 4, see gemm_f16_native.cu) for every batch it may serve, or null for the estimate per batch (comparisons).</summary>
    public static int? NativeF16Config { get; } = ReadInt("SHARPLIGHT_NATIVE_F16_CONFIG");

    /// <summary><c>SHARPLIGHT_NATIVE_FP8_PARTIAL=0</c>: the FP8 tensor-copy GEMM runs its full main loop on a token tile past the batch's last row too (comparisons), or null for the default (the partial form for batches a few rows past a tile).</summary>
    public static bool? NativeFp8Partial { get; } = ReadBool("SHARPLIGHT_NATIVE_FP8_PARTIAL");

    /// <summary><c>SHARPLIGHT_STREAM_K=0</c>: the hand-written GEMMs walk their tiles whole in every batch (comparisons), or null for the default (stream-K where the tiles do not fill whole waves, see <c>GraphLowerer.StreamK</c>).</summary>
    public static bool? StreamK { get; } = ReadBool("SHARPLIGHT_STREAM_K");

    /// <summary><c>SHARPLIGHT_STREAM_K_COST=x</c>: the cost in K steps of a block's stream-K fixup that the estimate assumes (tuning), or null for the default.</summary>
    public static double? StreamKCost { get; } = ReadDouble("SHARPLIGHT_STREAM_K_COST");

    /// <summary>
    /// <c>SHARPLIGHT_STREAM_K_FEWER=0</c>: the f16 GEMM's (and the FP8 tensor-copy GEMM's) stream-K launches run on the SMs' blocks only, as before
    /// #559 / #898 (comparisons).
    /// </summary>
    public static bool StreamKFewerBlocks { get; } = ReadBool("SHARPLIGHT_STREAM_K_FEWER") is not false;

    /// <summary>
    /// <c>SHARPLIGHT_STREAM_K_FEWER_FP8=0</c>: the FP8 tensor-copy GEMM's stream-K launches run on the SMs' blocks only, as before #898, while the
    /// f16 GEMM keeps fewer blocks (default: on unless <c>SHARPLIGHT_STREAM_K_FEWER=0</c>).
    /// </summary>
    public static bool? StreamKFewerBlocksFp8 { get; } = ReadBool("SHARPLIGHT_STREAM_K_FEWER_FP8");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_F16_TMA=0</c> keeps the prompt tiles of the hand-written f16 GEMM on asynchronous copies where the device has
    /// <c>tensor_copies</c> (default: tensor copies and persistent blocks, <c>H_TMA</c> of gemm_f16_native.cu; bit-identical per tile configuration, the tile choice differs).
    /// </summary>
    public static bool NativeF16Tma { get; } = IsNotZero("SHARPLIGHT_NATIVE_F16_TMA");

    /// <summary><c>SHARPLIGHT_NATIVE_F16_PARTIAL=0</c>: the hand-written f16 GEMM's prompt tiles run the full main loop on a token tile past the batch's last row too (comparisons), or null for the default (the partial loop).</summary>
    public static bool? NativeF16Partial { get; } = ReadBool("SHARPLIGHT_NATIVE_F16_PARTIAL");

    /// <summary><c>SHARPLIGHT_NATIVE_F16_SMALL_TILE=0</c>: the hand-written f16 GEMM's estimate leaves out its 64 x 128 prompt tile (H_CFG 4, #2887; comparisons).</summary>
    public static bool NativeF16SmallTile { get; } = IsNotZero("SHARPLIGHT_NATIVE_F16_SMALL_TILE");

    /// <summary><c>SHARPLIGHT_NATIVE_F16_SPEED4=x</c>: the relative speed the tensor-copy estimate assumes for the 64 x 128 tiles of the hand-written f16 GEMM (#2887), or null for the default.</summary>
    public static double? NativeF16Speed4 { get; } = ReadDouble("SHARPLIGHT_NATIVE_F16_SPEED4");

    /// <summary><c>SHARPLIGHT_NATIVE_F16_SPEED3=x</c>: the relative speed the estimate assumes for the 64 x 256 tiles of the hand-written f16 GEMM, or null for the default.</summary>
    public static double? NativeF16Speed3 { get; } = ReadDouble("SHARPLIGHT_NATIVE_F16_SPEED3");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_F16_DECODE_SK=0|1</c>: the hand-written f16 GEMM's decode form walks its weight tiles stream-K (<c>H_SK</c>, #2847)
    /// never (0) or whenever the tiles do not fill whole waves of the SMs (1), or null for the default (when they exceed a whole number of
    /// waves by at most a fifth of the SMs).
    /// </summary>
    public static bool? NativeF16DecodeStreamK { get; } = ReadBool("SHARPLIGHT_NATIVE_F16_DECODE_SK");

    /// <summary><c>SHARPLIGHT_NATIVE_F16_DECODE_MIN_ROWS=n</c>: fewest rows the hand-written f16 GEMM's decode form serves, or null for the default.</summary>
    public static long? NativeF16DecodeMinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_F16_DECODE_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_F16_DECODE_SLICES=n</c>: K slices of the hand-written f16 GEMM's K-split decode form (<c>H_DKS</c>, #1960) for
    /// decode batches of f16 products whose weight tiles fill few SMs (Gemma 4's per-layer-input products), or null for the default (the
    /// most slices of at least four K steps whose blocks fit one wave); 0 turns the form off (gemm_cm2's launches as before), 1 keeps one slice.
    /// </summary>
    public static int? NativeF16DecodeSlices { get; } = ReadInt("SHARPLIGHT_NATIVE_F16_DECODE_SLICES");

    /// <summary>
    /// False (<c>SHARPLIGHT_F16_SLICES_RANGE_FIX=0</c>) keeps the <c>f16_range_fixup</c> launch after a K-split decode f16 GEMM that writes a
    /// row-ranged f16 copy of its store epilogue's output (Gemma 4's per-layer-input gate), instead of the launch's last tile completing the
    /// flagged rows itself (#2362, <c>gemm_f16_native.cu</c>'s <c>H_EPI_F16_FIX</c>).
    /// </summary>
    public static bool NativeF16SlicesRangeFix { get; } = IsNotZero("SHARPLIGHT_F16_SLICES_RANGE_FIX");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_F16_NARROW=0|1</c>: prompt batches of narrow f16 products (at most 128 outputs) that gemm_cm2 would split over K
    /// never (0) or always (1) run on the narrow tiles of the hand-written f16 GEMM's decode form, or null for the estimate per batch (#1283).
    /// </summary>
    public static bool? NativeF16Narrow { get; } = ReadBool("SHARPLIGHT_NATIVE_F16_NARROW");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_F16_NARROW_KCHUNK=n</c>: 64-value K steps the narrow form of the hand-written f16 GEMM sums in the tensor cores'
    /// accumulator before adding them to the output's f32 sum (0: the whole K in the accumulator, as before #1349), or null for the default.
    /// </summary>
    public static long? NativeF16NarrowKChunk { get; } = ReadLong("SHARPLIGHT_NATIVE_F16_NARROW_KCHUNK");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_F16_MMA_ADD=1</c>: the prompt tiles of the hand-written f16 GEMM add each MMA's sums to their f32 accumulators
    /// (round to nearest) instead of accumulating the whole K in the tensor cores (#1358: 15-45x less error against exact sums, 3-9 % slower).
    /// </summary>
    public static bool NativeF16MmaAdd { get; } = ReadBool("SHARPLIGHT_NATIVE_F16_MMA_ADD") is true;

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MMA_ADD=1</c> (measurement): the FP4 GEMM (<c>gemm_fp4_native.cu</c> <c>F4_KADD</c>) adds each block-scaled
    /// MMA's sums to its f32 accumulators (round to nearest) instead of accumulating the whole K in the tensor cores (#1361).
    /// </summary>
    public static bool NativeFp4MmaAdd { get; } = ReadBool("SHARPLIGHT_NATIVE_FP4_MMA_ADD") is true;

    /// <summary>
    /// <c>SHARPLIGHT_FP8_MMA_ADD=1</c> (measurement): the block-scaled FP8 GEMM (<c>gemm_fp8_tma.cu</c> with <c>F8N_BLOCK_SCALED</c>,
    /// <c>F8N_KADD</c>) adds each MMA's sums to its f32 accumulators instead of accumulating the whole K in the tensor cores (#1361).
    /// </summary>
    public static bool Fp8MmaAdd { get; } = ReadBool("SHARPLIGHT_FP8_MMA_ADD") is true;

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_KQ_MIN_ROWS=n</c>: fewest rows the hand-written K-quant decode GEMM serves, or null for the default (the first batch past
    /// the matvec: 9, and on CUDA C++ 5 where the int-dot matvec stops at 4 rows, #599). Above 5 it keeps the skinny GEMM at 5-8 rows.
    /// </summary>
    public static long? NativeKQuantMinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_KQ_MIN_ROWS");

    /// <summary><c>SHARPLIGHT_NATIVE_KQ_BM=32|64</c>: token rows per tile of the hand-written K-quant decode GEMM, or null for the default.</summary>
    public static int? NativeKQuantTileRows { get; } = ReadInt("SHARPLIGHT_NATIVE_KQ_BM");

    /// <summary><c>SHARPLIGHT_NATIVE_KQ_WM=1|2</c>: warps along the token rows of the hand-written K-quant decode GEMM's tile, or null for the default (chosen per tile). 2 applies only to tiles whose half is a multiple of 16 rows (32 and 64); 16- and 48-row tiles keep 1.</summary>
    public static int? NativeKQuantWarpRows { get; } = ReadInt("SHARPLIGHT_NATIVE_KQ_WM");

    /// <summary>
    /// False (<c>SHARPLIGHT_NATIVE_KQ_Q4Z=0</c>) keeps the decode batches (9-64 rows) of Q4Z_G128 weights (GPTQ / AWQ int4) off the
    /// hand-written K-quant decode GEMM (<c>gemm_kq_native.cu</c>, #1448): they run on the skinny GEMM and split-K gemm_cm2 as before. Also
    /// Q4Z_G32's (AWQ / compressed-tensors int4, #1652): its 5-8 rows go back to the int-dot matvec, 9-32 to the skinny GEMM / split-K gemm_cm2,
    /// and Blackwell's int8 MMA GEMM starts at 65 rows again instead of 33.
    /// </summary>
    public static bool NativeKQuantQ4z { get; } = IsNotZero("SHARPLIGHT_NATIVE_KQ_Q4Z");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_KQ_DUAL=0</c>: K-quant gate / up pairs at decode batches run two hand-written K-quant GEMM launches and the
    /// elementwise launch instead of the GEMM's dual form.
    /// </summary>
    public static bool NativeKQuantDual { get; } = IsNotZero("SHARPLIGHT_NATIVE_KQ_DUAL");

    /// <summary>
    /// <c>SHARPLIGHT_COOP_KQ=0</c>: targets without CUDA C++ (Vulkan) keep K-quant decode batches of 9-64 rows on the generated gemm_cm2
    /// instead of the cooperative-matrix K-quant decode GEMM (<c>gemm_kq.slang</c>).
    /// </summary>
    public static bool CoopKQuant { get; } = IsNotZero("SHARPLIGHT_COOP_KQ");

    /// <summary><c>SHARPLIGHT_NATIVE_KQ_SPLIT=n</c>: K split of the hand-written K-quant decode GEMM, or null for the default (chosen per matrix and batch).</summary>
    public static int? NativeKQuantSplit { get; } = ReadInt("SHARPLIGHT_NATIVE_KQ_SPLIT");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_KQ_COLUMNS=64|128|256</c>: weight rows per block of the hand-written K-quant decode GEMM (CUDA C++), or null for the
    /// default (<c>=64</c>: the tiles before #2191; chosen per matrix and batch with the K split, <c>NativeKQuantTiling</c>).
    /// </summary>
    public static int? NativeKQuantColumns { get; } = ReadInt("SHARPLIGHT_NATIVE_KQ_COLUMNS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_KQ_PAIRS=0</c>: Q4Z weights (K a multiple of 512) are copied into the hand-written K-quant decode GEMM's ring one
    /// superblock window per row (136 / 160 / 148 bytes) instead of in superblock pairs (272 / 320 / 296 contiguous bytes, <c>KQ_SS</c> 2, #2055;
    /// Q4Z_G32C since #2430), and the
    /// tiling no longer prefers tiles the pair form fits.
    /// </summary>
    public static bool NativeKQuantPairs { get; } = IsNotZero("SHARPLIGHT_NATIVE_KQ_PAIRS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_KQ_FILL=0</c>: the hand-written K-quant decode GEMM's one-round tiling keeps the smallest K split whose grid
    /// fills half the SMs (#2191) instead of then taking the largest split of that tile still in one round (#2375).
    /// </summary>
    public static bool NativeKQuantFillRound { get; } = IsNotZero("SHARPLIGHT_NATIVE_KQ_FILL");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_DECODE_KERNEL=1</c> / <c>=0</c>: small batches of the hand-written FP8 GEMM's decode form (single matmuls, dual
    /// gate / up pairs and q / k / v multi-output groups) run on the register-streaming <c>gemm_fp8_decode.cu</c> / on
    /// <c>gemm_fp8_native.cu</c>'s 32-row token tiles; null for the default (on).
    /// </summary>
    public static bool? Fp8DecodeKernel { get; } = ReadBool("SHARPLIGHT_FP8_DECODE_KERNEL");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_DECODE_MAX_ROWS=16|32</c>: most rows the register-streaming FP8 decode GEMM (<c>gemm_fp8_decode.cu</c>) serves;
    /// null for the default (16).
    /// </summary>
    public static int? Fp8DecodeMaxRows { get; } = FeatureToggles.ReadInt("SHARPLIGHT_FP8_DECODE_MAX_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_SKINNY_DECODE=0</c> (#2193): the 2-8-row batches of block-scaled E4M3 weights that the skinny GEMM serves keep
    /// <c>gemm_sk</c> (f16 copy of x) instead of <c>gemm_fp8_decode.cu</c> on one 8-token fragment (E4M3 rows of x). Null: on where the CUDA
    /// C++ FP8 decode GEMM applies (GraphLowerer.SkinnyFp8Decode).
    /// </summary>
    public static bool? Fp8SkinnyDecode { get; } = ReadBool("SHARPLIGHT_FP8_SKINNY_DECODE");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_DECODE_STREAM=0</c> (#2193): the one-fragment launches of <c>gemm_fp8_decode.cu</c> load their weights straight into
    /// registers instead of through the warps' cp.async rings (<c>F8D_SMEM</c>, GraphLowerer.Fp8DecodeStreamed). Null: on.
    /// </summary>
    public static bool? Fp8DecodeStream { get; } = ReadBool("SHARPLIGHT_FP8_DECODE_STREAM");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_MOE_DECODE=0</c> (#2767): the expert-grouped skinny batches of block-scaled E4M3 expert stacks keep <c>gemm_sk</c> over
    /// the expert-sorted f16 rows instead of the expert-grouped form of <c>gemm_fp8_decode.cu</c> (<c>F8D_MOE</c>, E4M3 rows of x). Null: on
    /// where it applies (GraphLowerer.Fp8MoeDecodeItems).
    /// </summary>
    public static bool? Fp8MoeDecode { get; } = ReadBool("SHARPLIGHT_FP8_MOE_DECODE");

    /// <summary>
    /// Average (token, slot) items per expert up to which the expert-grouped FP8 decode GEMM serves the skinny batches
    /// (<c>SHARPLIGHT_FP8_MOE_DECODE_ITEMS=n</c>, #2767), or null for the default (GraphLowerer.Fp8MoeDecodeItemsPerExpert).
    /// </summary>
    public static int? Fp8MoeDecodeItemsPerExpert { get; } = ReadInt("SHARPLIGHT_FP8_MOE_DECODE_ITEMS");

    /// <summary>
    /// The launch shape of the expert-grouped FP8 decode GEMM (<c>SHARPLIGHT_FP8_MOE_DECODE_CONFIG=rf,ks,rt,depth,ct</c>, #2767: weight fragments
    /// per warp, warps splitting K, row tiles per block, K blocks in flight per warp, block tiles per block), for sweeps; null (unset or
    /// malformed) for the per-shape default (GraphLowerer.Fp8MoeDecodeConfig).
    /// </summary>
    public static int[]? Fp8MoeDecodeConfig { get; } = ParseInts(Read("SHARPLIGHT_FP8_MOE_DECODE_CONFIG"), 5);

    /// <summary>
    /// <c>SHARPLIGHT_FP8_MOE_PROMPT=0</c> (#2772): the expert-grouped batches above the skinny range of block-scaled E4M3 expert stacks keep the
    /// grouped <c>gemm_cm2</c> over the expert-sorted f16 rows instead of the expert-grouped form of <c>gemm_fp8_native.cu</c> (<c>F8N_MOE</c>,
    /// E4M3 rows of x). Null: on where it applies (GraphLowerer.Fp8MoePromptApplies).
    /// </summary>
    public static bool? Fp8MoePrompt { get; } = ReadBool("SHARPLIGHT_FP8_MOE_PROMPT");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_MOE_PROMPT_FSKIP=0</c> (#2772): the expert-grouped FP8 prompt GEMM runs the MMAs of its 16-row fragments past a routing
    /// tile's rows too (<c>F8N_FSKIP</c> 0; the same outputs).
    /// </summary>
    public static bool Fp8MoePromptFragmentSkip { get; } = IsNotZero("SHARPLIGHT_FP8_MOE_PROMPT_FSKIP");

    /// <summary>
    /// <c>SHARPLIGHT_Q4Z_MOE_DECODE=0</c> (#2768): batched decode steps of Q4Z_G32 expert stacks (AWQ / compressed-tensors int4, group 32) keep
    /// the grouped <c>gemm_cm2</c> over the expert-sorted f16 rows instead of the expert-grouped int4 decode GEMM (<c>gemm_q4z_moe_decode.cu</c>,
    /// 16-row routing tiles over f16 rows of x). Null: on where it applies (GraphLowerer.Q4zMoeDecodeItems).
    /// </summary>
    public static bool? Q4zMoeDecode { get; } = ReadBool("SHARPLIGHT_Q4Z_MOE_DECODE");

    /// <summary>
    /// Average (token, slot) items per expert up to which the expert-grouped int4 decode GEMM serves the batches
    /// (<c>SHARPLIGHT_Q4Z_MOE_DECODE_ITEMS=n</c>, #2768), or null for the default (GraphLowerer.Q4zMoeDecodeItemsPerExpert).
    /// </summary>
    public static int? Q4zMoeDecodeItemsPerExpert { get; } = ReadInt("SHARPLIGHT_Q4Z_MOE_DECODE_ITEMS");

    /// <summary>
    /// The launch shape of the expert-grouped int4 decode GEMM (<c>SHARPLIGHT_Q4Z_MOE_DECODE_CONFIG=rf,ks,rt,sg,stages,ct</c>, #2768: weight
    /// fragments per warp, warps splitting K, row tiles per block, 32-value blocks per ring stage (4, 8 or 16), ring stages, block tiles per
    /// block), for sweeps; null (unset or malformed) for the per-shape default (GraphLowerer.Q4zMoeDecodeConfig).
    /// </summary>
    public static int[]? Q4zMoeDecodeConfig { get; } = ParseInts(Read("SHARPLIGHT_Q4Z_MOE_DECODE_CONFIG"), 6);

    /// <summary>
    /// <c>SHARPLIGHT_Q4Z_MOE_DECODE_X_L1=0</c> (#2850): the expert-grouped int4 decode GEMM reads its f16 rows of x through L2 only
    /// (<c>ld.global.cg</c>, <c>Q4D_XCG</c> 1) instead of through L1, where the warps of a routing tile's blocks share them.
    /// </summary>
    public static bool Q4zMoeDecodeXL1 { get; } = IsNotZero("SHARPLIGHT_Q4Z_MOE_DECODE_X_L1");

    /// <summary>
    /// <c>SHARPLIGHT_Q4Z_MOE_DECODE_WS=1</c> (#2904): the expert-grouped int4 decode GEMM runs its warp-specialized form (<c>Q4D_WS</c>: a
    /// producer warp copies the weight stages of four consumer warps over the whole K, a persistent grid of two blocks per SM walks the
    /// (routing tile, block tile) items; results bit-identical). Null: off (the default form).
    /// </summary>
    public static bool? Q4zMoeDecodeWarpSpecialized { get; } = ReadBool("SHARPLIGHT_Q4Z_MOE_DECODE_WS");

    /// <summary>The <paramref name="count"/> comma-separated positive integers of <paramref name="text"/>, or null when it holds anything else.</summary>
    private static int[]? ParseInts(string? text, int count)
    {
        var parts = text?.Split(',');
        if (parts is null || parts.Length != count)
        {
            return null;
        }

        var values = new int[count];
        for (int i = 0; i < count; i++)
        {
            if (!int.TryParse(parts[i], System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out values[i]) || values[i] <= 0)
            {
                return null;
            }
        }

        return values;
    }

    /// <summary>
    /// <c>SHARPLIGHT_FP8_DECODE_SPLIT=0</c> (#1943): decode batches of a single FP8 product above the streaming GEMM's rows keep the decode form's
    /// tiles even where its column tiles leave SMs idle, instead of the K-split launch (GraphLowerer.NativeFp8DecodeSplit). Null: on.
    /// </summary>
    public static bool? Fp8DecodeSplit { get; } = ReadBool("SHARPLIGHT_FP8_DECODE_SPLIT");

    /// <summary><c>SHARPLIGHT_FP8_DECODE_SPLIT_ROWS=n</c> (#1943): fewest rows of a decode batch on the FP8 K-split launch (default 33).</summary>
    public static int? Fp8DecodeSplitRows { get; } = FeatureToggles.ReadInt("SHARPLIGHT_FP8_DECODE_SPLIT_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_DUAL_TAIL_SPLIT=0</c> (#1958): decode batches of the dual FP8 gate / up GEMM keep the decode form's tiles where the
    /// last wave of blocks is short, instead of the tail split (whole tiles in the full waves, K slices of the rest;
    /// GraphLowerer.NativeFp8DualTailSplit). Null: on.
    /// </summary>
    public static bool? Fp8DualTailSplit { get; } = ReadBool("SHARPLIGHT_FP8_DUAL_TAIL_SPLIT");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_DECODE_TWO_BLOCKS=0</c> (#2027): the 64-row decode tiles of the FP8 GEMMs keep their four-stage ring (one block per SM)
    /// where their blocks fill one to two waves, instead of two stages that put two blocks on each SM (GraphLowerer.NativeFp8TwoBlockDecode).
    /// Null: on.
    /// </summary>
    public static bool? Fp8DecodeTwoBlocks { get; } = ReadBool("SHARPLIGHT_FP8_DECODE_TWO_BLOCKS");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_BLOCK_SCALED=1|0</c>: where the device has <c>block_scaled_fp8</c>, run the 128-row tiles of the FP8 GEMM on the
    /// block-scaled MMA (<c>gemm_fp8_tma.cu</c> with <c>F8N_BLOCK_SCALED</c>) with power-of-two activation scales and E4M3 weights requantized to power-of-two scales at
    /// load (rows with one scale per row keep it, its mantissa applied in the epilogue, #1339) (1, the default since 2026-11-23 where a segment has such weights), or keep the f32 scales (0). Null: the default (on where it
    /// applies; a load turns it off with <c>TaskLoadOptions.BlockScaledFp8</c>, which disables the feature).
    /// </summary>
    public static bool? Fp8BlockScaled { get; } = FeatureToggles.ReadBool("SHARPLIGHT_FP8_BLOCK_SCALED");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_UE8M0_WEIGHTS=1</c> (diagnostic): requantize grouped E4M3 weights to power-of-two scales as the block-scaled mode
    /// does (rows with one scale are kept exactly, #1339), but keep the f32-scale kernels and activation scales (separates the weights' share of that mode's numerics change).
    /// </summary>
    public static bool Fp8Ue8m0WeightsOnly { get; } = ReadBool("SHARPLIGHT_FP8_UE8M0_WEIGHTS") is true;

    /// <summary>
    /// <c>SHARPLIGHT_FP8_QSTORE_MIN_ROWS=n</c>: in the block-scaled FP8 mode, the dual gate / up FP8 GEMM on 128-row tiles stores its
    /// readers' E4M3 rows from n rows on at every step (0: never). Unset: from 65 rows at the steps whose tile-pair walk takes no costly
    /// extra wave (<c>GraphLowerer.Fp8StoreServes</c>, #1779), from 1,536 rows under batch-invariant serving (#1697).
    /// </summary>
    public static long? Fp8StoreMinRows { get; } = ReadLong("SHARPLIGHT_FP8_QSTORE_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_FP8_DECODE_QSTORE=0|1|2</c> (#2348, GraphLowerer.Fp8DecodeStoreMaxRows): which decode forms of the dual gate / up FP8 GEMM
    /// store the readers' E4M3 rows beside their f32 rows instead of leaving them to a quantize_fp8 launch. 0: none; 1: the rows of
    /// <c>gemm_fp8_decode.cu</c> (up to 16); 2: also <c>gemm_fp8_native.cu</c>'s decode tiles and tail split (up to 64 rows; on the RTX
    /// 4090 level at 24-32 rows and +0.02-0.03 ms per step at 40-64, benchmarks/2421.md). Null: 1.
    /// </summary>
    public static int? Fp8DecodeStore { get; } = FeatureToggles.ReadInt("SHARPLIGHT_FP8_DECODE_QSTORE");

    /// <summary><c>SHARPLIGHT_NATIVE_FP4=0</c>: keep NVFP4 matmuls off the FP4 GEMM (<c>gemm_fp4_native.cu</c>) where the device has <c>block_scaled_fp4</c>.</summary>
    public static bool NativeFp4 { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_TMA=0</c> keeps the prompt tiles (above 64 rows) of the FP4 GEMM on per-thread asynchronous copies where the
    /// device has <c>tensor_copies</c> (default: tensor copies by a copy warp and persistent blocks, <c>F4_TMA</c> of gemm_fp4_native.cu; the
    /// same results bit for bit).
    /// </summary>
    public static bool NativeFp4Tma { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_TMA");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_WG=0</c> keeps one copy warp in the dense tensor-copy tiles of the FP4 GEMM (default: a producer warpgroup,
    /// <c>F4_WG</c> of gemm_fp4_native.cu, which gives its registers to the computing warps; #1340, the same results bit for bit). Off also
    /// turns off the 256-row tile (<c>SHARPLIGHT_NATIVE_FP4_WIDE</c>), which needs those registers.
    /// </summary>
    public static bool NativeFp4Warpgroup { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_WG");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_WIDE=0</c> keeps the FP4 GEMM's prompt batches above 256 rows on 128-row tiles (default: 256-row tiles where
    /// they take fewer rounds of the persistent blocks' work, #1340; the same results bit for bit).
    /// </summary>
    public static bool NativeFp4Wide { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_WIDE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_SK=0</c> keeps whole tiles in the FP4 GEMM's persistent prompt tiles (default: the single and multi-output
    /// forms split the K steps of their last tiles over all blocks where the whole tiles would leave much of the last round idle, <c>F4_SK</c>
    /// of gemm_fp4_native.cu, #1961; the same results bit for bit).
    /// </summary>
    public static bool NativeFp4StreamK { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_SK");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_SK_COST=r</c>: the rounds a stream-K split adds to the FP4 GEMM's 256-row tile when the lowering weighs it against
    /// the 128-row tile (default 0.4, #1986; GraphLowerer.Fp4StreamKSplitRounds). For measurements.
    /// </summary>
    public static double? NativeFp4StreamKCost { get; } = ReadDouble("SHARPLIGHT_NATIVE_FP4_SK_COST");

    /// <summary>
    /// <c>SHARPLIGHT_FP4_PLANAR=0</c> keeps NVFP4 / NVFP4_GS matrices in their stored blocks where the FP4 GEMM serves them (default: the
    /// planar 128-row groups of <c>WeightRepack.Nvfp4Planar</c>, #1188: K-contiguous codes and a scale plane, read like the FP4 activation
    /// rows; the same results bit for bit; expert stacks with N % 128 == 0 per expert since #1267).
    /// </summary>
    public static bool Fp4Planar { get; } = IsNotZero("SHARPLIGHT_FP4_PLANAR");

    /// <summary>
    /// <c>SHARPLIGHT_Q4Z_COMPACT=0</c> keeps Q4Z_G32 matrices in their stored 20-byte blocks on the CUDA provider (default: the compact
    /// 148-byte blocks of 256 values of <c>WeightRepack.Q4zG32Compact</c> where the zero points are integers and only MatMuls read the
    /// matrix, #2344: 7.5 % fewer bytes for the bandwidth-bound decode GEMMs; the same results bit for bit).
    /// </summary>
    public static bool Q4zCompact { get; } = IsNotZero("SHARPLIGHT_Q4Z_COMPACT");

    /// <summary>
    /// <c>SHARPLIGHT_Q4Z_MOE_COMPACT=0</c> keeps routed Q4Z_G32 expert stacks (the weights of MatMulId) in their stored 20-byte blocks on the
    /// CUDA provider (default: the compact blocks of <c>WeightRepack.Q4zG32Compact</c> as for dense matrices for rows of at least 1,024 values,
    /// GraphLowerer.Q4zMoeCompactMinK, #2903: 7.5 % less memory and fewer bytes for the expert kernels to stream; the same results bit for bit). <c>SHARPLIGHT_Q4Z_COMPACT=0</c> turns off both.
    /// </summary>
    public static bool Q4zMoeCompact { get; } = IsNotZero("SHARPLIGHT_Q4Z_MOE_COMPACT");

    /// <summary>
    /// <c>SHARPLIGHT_Q4Z_MOE_COMPACT_MIN_K=n</c> (#2903): the shortest expert rows (values) whose Q4Z_G32 stacks take the compact blocks, or null
    /// for the default (GraphLowerer.Q4zMoeCompactMinK).
    /// </summary>
    public static long? Q4zMoeCompactMinK { get; } = ReadLong("SHARPLIGHT_Q4Z_MOE_COMPACT_MIN_K");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_FP4_COPY=0</c>: row norms whose every reader is the FP4 GEMM keep writing f32 rows that <c>quantize_fp4</c> converts,
    /// instead of writing the FP4 activation rows themselves at prefill sizes (#1126).
    /// </summary>
    public static bool NormFp4Copy { get; } = IsNotZero("SHARPLIGHT_NORM_FP4_COPY");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_FP4_WIDE_MIN_ROWS=n</c>: the 1024-thread "wide" row norms of decode batches (up to the SM count) write the FP4
    /// GEMM's activation rows from n rows on (at least the norm copies' prefill steps), coding each 16-value group on four threads (#1209);
    /// unset: only above the SM count, smaller steps keep the f32 rows and <c>quantize_fp4</c> (#1126; no measurable gain on the RTX PRO 6000).
    /// </summary>
    public static long? NormFp4WideMinRows { get; } = ReadLong("SHARPLIGHT_NORM_FP4_WIDE_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_FP4_QSTORE_MIN_ROWS=n</c>: the dual gate / up FP4 GEMM stores its readers' FP4 activation rows (<c>F4_QOUT</c> of
    /// gemm_fp4_native.cu and <c>fp4_rescale.cu</c>) from n rows on (default 65, the 128-column tiles, also the minimum; #1126). 0: never, and the
    /// down projection's rows are coded by plain <c>quantize_fp4</c> at every step. Off from #1110 to #1476 (its codes differed from
    /// <c>quantize_fp4</c>'s); since #1476 every other step codes the rows as the store does (<c>Q4N_EXACT</c>), so a row computes alike at every step.
    /// </summary>
    public static long? Fp4StoreMinRows { get; } = ReadLong("SHARPLIGHT_FP4_QSTORE_MIN_ROWS");

    /// <summary>
    /// Whether the dense dual gate / up FP4 GEMM whose every reader takes its FP4 activation rows (the down projection) stores the SiLU·mul
    /// product as bf16 (<c>Y_BF16</c> of gemm_fp4_native.cu, round to nearest even) at every row count and <c>quantize_fp4</c> codes the down
    /// projection's FP4 rows from those bf16 rows (<c>Q4N_BF16</c>; #1572: half the bytes of the 403 MB f32 product per 8,192-row Qwen3-8B
    /// layer, written and read; the codes change slightly, the same at every row count). The expert-grouped dual GEMM of an MoE layer does the
    /// same for its per-item rows at every batch it serves (#1840). On under every precision (#1944, the owners' decision Q83; before: under
    /// <c>MatrixPrecision.Reduced</c> only); <c>SHARPLIGHT_FP4_DUAL_BF16=0</c> keeps the f32 product. The dense dual GEMM's FP4 row store
    /// (<c>F4_QOUT</c>, on from 65 rows since #1476) takes precedence where it applies.
    /// Per load: <c>TaskLoadOptions.Performance.Bf16GatedActivations</c> (<see cref="PerformanceOptions"/>, #1966); this switch is the process-wide override.
    /// </summary>
    public static bool? Fp4DualBf16 { get; } = ReadBool("SHARPLIGHT_FP4_DUAL_BF16");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_FP4_MIN_ROWS=n</c>: the prompt attention (<c>attn_prefill_native.cu</c>'s <c>FN_F4OUT</c>, then <c>fp4_rescale.cu</c>)
    /// writes the o projection's FP4 activation rows from n rows on instead of f32 rows that <c>quantize_fp4</c> converts (0: never; minimum 65;
    /// #1276). Unset: from 65 rows, also for batch-invariant loads (#1900: the other steps code the rows as the launch does, <c>Q4N_EXACT</c>).
    /// </summary>
    public static long? AttentionFp4MinRows { get; } = ReadLong("SHARPLIGHT_ATTN_FP4_MIN_ROWS");

    /// <summary><c>SHARPLIGHT_NATIVE_FP4_MOE=0</c>: keep NVFP4 expert products off the grouped FP4 GEMM (the dense ones keep it).</summary>
    public static bool NativeFp4Moe { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_TMA=n</c>: the grouped FP4 GEMM's (<c>F4_MOE</c> of gemm_fp4_native.cu) routing tiles of up to n rows run with
    /// a copy warp, tensor copies of the expert weights and persistent blocks where the device has <c>tensor_copies</c>, the larger ones on
    /// per-thread asynchronous copies with a block per (routing tile, weight tile); 0 keeps every tile on the latter (the same results bit for
    /// bit; null for the default, 32 for the dual gate / up and 128 for single products; #1160, #1354).
    /// </summary>
    public static int? NativeFp4MoeTma { get; } = ReadInt("SHARPLIGHT_NATIVE_FP4_MOE_TMA");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_TMA_SINGLE=n</c>: <see cref="NativeFp4MoeTma"/> for the single products only (the down projection), over it; their
    /// default is 128, every routing tile (#1354).
    /// </summary>
    public static int? NativeFp4MoeTmaSingle { get; } = ReadInt("SHARPLIGHT_NATIVE_FP4_MOE_TMA_SINGLE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=0|1|2</c>: the grouped single FP4 GEMM's (the down projection's) 128-row tensor-copy tile over planar weights
    /// as the plain persistent tile (0), with the routing tile's activation rows resident in shared memory (1, <c>F4_ARES</c>), or resident rows and two
    /// groups of warps taking turns over 128 x 64 tiles (2, <c>F4_PP</c>; null for the default; #1426, the same results bit for bit).
    /// </summary>
    public static int? NativeFp4MoeSingleForm { get; } = ReadInt("SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_FSKIP=0</c> keeps the products of the grouped single FP4 GEMM's 16-row fragments past a routing tile's rows
    /// (<c>F4_FSKIP</c> of gemm_fp4_native.cu, #1426; default: skipped, their outputs are never stored; the same results bit for bit).
    /// </summary>
    public static bool NativeFp4MoeFragmentSkip { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE_FSKIP");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_WEIGHT_HINT=0</c> drops the L2 evict-first policy of the grouped single FP4 GEMM's weight tensor copies (<c>F4_WHINT</c>
    /// of gemm_fp4_native.cu, #1426; default on: the expert stacks stream once per launch and no longer evict the rows it stores for their reader).
    /// </summary>
    public static bool NativeFp4MoeWeightHint { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE_WEIGHT_HINT");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_EPILOGUE_ROWS=0</c> keeps the per-tile row loads of the grouped single FP4 GEMM's resident-row forms' bf16 store
    /// (<c>F4_EROWS</c> of gemm_fp4_native.cu, #1953; default on: the output rows and activation scales once per routing tile, every row's epilogue
    /// value, with its router-weight load, before the first store; the same results bit for bit).
    /// </summary>
    public static bool NativeFp4MoeEpilogueRows { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE_EPILOGUE_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_ROW_OPERANDS=0</c> loads the generated epilogue's per-row operands (router weights) of the grouped single FP4
    /// GEMM's resident-row forms once per weight tile (<c>F4_EPIROW=0</c> of gemm_fp4_native.cu; default on, #1954: once per routing tile with the
    /// row metadata; the same results bit for bit).
    /// </summary>
    public static bool NativeFp4MoeRowOperands { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE_ROW_OPERANDS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_EARLY_RELEASE=0</c> releases each weight stage of the grouped single FP4 GEMM's resident-row forms after the
    /// warp's last products of it (<c>F4_RLOADS=0</c> of gemm_fp4_native.cu; default on, #1965: after its last fragment loads, so the copy warp
    /// refills the stage while the last products issue; the same results bit for bit).
    /// </summary>
    public static bool NativeFp4MoeEarlyRelease { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE_EARLY_RELEASE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_LANE_COLUMNS=0|1|2</c>: the bf16 store of the grouped single FP4 GEMM's resident-row forms (<c>F4_YT</c> of
    /// gemm_fp4_native.cu, #1954). The B fragments' weight rows are permuted so a lane's accumulators are consecutive output columns, stored
    /// without the quad's transpose: 2 (default) four columns per pair of fragments, two 8-byte stores per row; 1 eight columns, one 16-byte
    /// store (twice the shared-memory bank conflicts of the weight reads); 0 the quad transpose of #1426. The same results bit for bit.
    /// </summary>
    public static int NativeFp4MoeLaneColumns { get; } = ReadInt("SHARPLIGHT_NATIVE_FP4_MOE_LANE_COLUMNS") is { } c and >= 0 and <= 2 ? c : 2;

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_BF16_VEC=0</c> keeps the FP4 GEMM's single-product bf16 rows on 4-byte stores (<c>F4_YV=0</c> of gemm_fp4_native.cu; default:
    /// 16-byte stores after a transpose within each quad, #1426; the same bf16 words).
    /// </summary>
    public static bool NativeFp4Bf16Vector { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_BF16_VEC");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_TILE=16|32|128</c>: the grouped FP4 GEMM's routing tile rows at every batch instead of the rule by items per
    /// expert (a measurement override; #1160).
    /// </summary>
    public static int? NativeFp4MoeTile { get; } = ReadInt("SHARPLIGHT_NATIVE_FP4_MOE_TILE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_DUAL16_WIDE=0</c> gives the grouped dual FP4 GEMM's (gate / up) 16-row routing tiles with tensor copies 64 weight rows (32
    /// outputs) per block again instead of 128 (64 outputs; default since #2769: the same products bit for bit, fewer (routing tile, weight tile) pairs).
    /// </summary>
    public static bool NativeFp4MoeDual16Wide { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE_DUAL16_WIDE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS=0</c>: the grouped FP4 GEMM of an MoE layer's down projection stores its per-item rows as f32 instead
    /// of bf16 where the fused residual Add + RmsNorm sums them over the slots (#1354).
    /// </summary>
    public static bool NativeFp4MoeBf16Rows { get; } = IsNotZero("SHARPLIGHT_NATIVE_FP4_MOE_BF16_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=n</c>: the grouped dual gate / up FP4 GEMM stores the down projection's FP4 rows (<c>F4_QOUT</c>) from n
    /// items per expert on its 128-row routing tiles with tensor copies (<c>SHARPLIGHT_NATIVE_FP4_MOE_TMA=128</c>; 0 or null: never, the
    /// default, as it measured slower; #1160).
    /// </summary>
    public static int? NativeFp4MoeStorePerExpert { get; } = ReadInt("SHARPLIGHT_NATIVE_FP4_MOE_QSTORE");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP4_MIN_ROWS=n</c>: activation rows from which the FP4 GEMM serves dense NVFP4 matmuls, or null for the default
    /// (1, every row count: batch invariance, #1110; 9 = the integer-dot matvec with 8-bit activations up to 8 rows, as before #1110).
    /// </summary>
    public static long? NativeFp4MinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_FP4_MIN_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NATIVE_FP8_DEEP_STAGES=n</c>: most stages of the cp.async ring of <c>gemm_fp8_native.cu</c>'s 32-row decode tiles at the
    /// fewest rows (#1638; capped by one block's shared memory; 0 or 3: the three-stage ring), or null for the default (4).
    /// </summary>
    public static int? NativeFp8DeepStages { get; } = ReadInt("SHARPLIGHT_NATIVE_FP8_DEEP_STAGES");

    /// <summary><c>SHARPLIGHT_NATIVE_FP8_DEEP_MAX_ROWS=n</c>: most rows of that deeper ring (#1638), or null for the default (16).</summary>
    public static long? NativeFp8DeepMaxRows { get; } = ReadLong("SHARPLIGHT_NATIVE_FP8_DEEP_MAX_ROWS");

    /// <summary><c>SHARPLIGHT_NATIVE_FP8_DECODE_BN=n</c>: weight rows per tile of the hand-written FP8 GEMM at decode batches (at most 64 rows), or null for the default (128: no decode form).</summary>
    public static int? NativeFp8DecodeColumns { get; } = ReadInt("SHARPLIGHT_NATIVE_FP8_DECODE_BN");

    /// <summary><c>SHARPLIGHT_ATTN_STAGES=n</c>: stages of the key / value ring of the hand-written prefill attention, or null for the default.</summary>
    public static int? NativeAttentionStages { get; } = ReadInt("SHARPLIGHT_ATTN_STAGES");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_PV16=n</c>: the hand-written prefill attention sums P · V in f16 chunks of n 16-key steps (<c>FN_PV16</c>, #1548),
    /// <c>=0</c> in f32; null for the default (2 on devices with <c>half_rate_f32_accumulation</c> unless the precision is Full, else 0).
    /// </summary>
    public static int? NativeAttentionHalfPv { get; } = ReadInt("SHARPLIGHT_ATTN_PV16");

    /// <summary><c>SHARPLIGHT_ATTN_MR=n</c>: 16-row query fragments per warp (1 or 2) of the hand-written prefill attention, or null for the default.</summary>
    public static int? NativeAttentionFragments { get; } = ReadInt("SHARPLIGHT_ATTN_MR");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_HG=1</c> runs the query heads of a KV head in one block of the hand-written prefill attention (<c>FN_HG</c>)
    /// wherever it can, <c>=0</c> nowhere; unset, the lowering's rule.
    /// </summary>
    public static bool? NativeAttentionHeadGroups { get; } = ReadBool("SHARPLIGHT_ATTN_HG");

    /// <summary>
    /// <c>SHARPLIGHT_ATTN_TAIL=0</c>: single-sequence prompt passes of the hand-written prefill attention keep the plain grid instead of
    /// splitting the key ranges of the last wave's query tiles (<c>FN_TAIL</c>); <c>=1</c>: they split whatever gain the model of the
    /// block scheduler predicts for the GPU (A/B runs); unset, the lowering's rule.
    /// </summary>
    public static bool? NativeAttentionTail { get; } = ReadBool("SHARPLIGHT_ATTN_TAIL");

    /// <summary><c>SHARPLIGHT_NORM_THREADS=n</c>: threads per workgroup of the fused row norms (experiments), or null for the default.</summary>
    public static int? RowNormThreads { get; } = ReadInt("SHARPLIGHT_NORM_THREADS");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_SUBGROUP_ROWS=n</c>: rows per workgroup of the CUDA row norms over short rows that run one 32-lane subgroup per
    /// row (#1215; 0 keeps one workgroup per row), or null for the default (<c>GraphLowerer.RowNormSubgroupRows</c>).
    /// </summary>
    public static int? RowNormSubgroupRows { get; } = ReadInt("SHARPLIGHT_NORM_SUBGROUP_ROWS");

    /// <summary>
    /// <c>SHARPLIGHT_NORM_FP8_THREADS=n</c>: threads per workgroup of the CUDA row norms with an E4M3 copy that take neither the subgroup
    /// rows nor the wide workgroups, where the row's quads (4 values) fill whole rounds of n threads (#2436, <c>GraphLowerer.RowNormFp8Threads</c>;
    /// 0 keeps the usual 256 threads), or null for the default (a thread per quad where 256 threads leave a partial round).
    /// </summary>
    public static int? RowNormFp8Threads { get; } = ReadInt("SHARPLIGHT_NORM_FP8_THREADS");

    /// <summary>False (<c>SHARPLIGHT_NORM_WIDE=0</c>): fused row norms of decode-size steps keep 256-thread workgroups instead of 1024.</summary>
    public static bool RowNormWide { get; } = IsNotZero("SHARPLIGHT_NORM_WIDE");

    /// <summary>
    /// False (<c>SHARPLIGHT_NORM_INVARIANT=0</c>): the 256-thread form of row norms that also take 1024-thread workgroups sums in its own
    /// order instead of the wide form's (#1453: the two forms then differ in the last bit, so a row's norm changes with the step's rows).
    /// </summary>
    public static bool RowNormInvariant { get; } = IsNotZero("SHARPLIGHT_NORM_INVARIANT");

    /// <summary><c>SHARPLIGHT_MULTI_SPLIT=n</c>: the K split of every multi-output GEMM (experiments), or null for the chosen one.</summary>
    public static int? MultiGemmSplit { get; } = ReadInt("SHARPLIGHT_MULTI_SPLIT");

    /// <summary>
    /// False (<c>SHARPLIGHT_NATIVE_GEMM_BIAS=0</c>) keeps matmuls with a bias row on the generated GEMMs at prefill sizes instead of the
    /// hand-written f16 GEMM with the bias in its store.
    /// </summary>
    public static bool NativeGemmBias { get; } = IsNotZero("SHARPLIGHT_NATIVE_GEMM_BIAS");

    /// <summary>
    /// False (<c>SHARPLIGHT_NATIVE_GEMM_EPILOGUE=0</c>) keeps f16-weight matmuls with a folded elementwise group (bias + GELU, bias + residual)
    /// on the generated GEMMs instead of the hand-written f16 GEMM with the group in its store (<c>H_EPI1</c>, #1691).
    /// </summary>
    public static bool NativeGemmEpilogue { get; } = IsNotZero("SHARPLIGHT_NATIVE_GEMM_EPILOGUE");

    /// <summary>
    /// False (<c>SHARPLIGHT_NATIVE_STREAM_MIX=0</c>) keeps the stream mix of gated hyper-connections (a sum over column slices of an f16-weight
    /// product's group times slices of the streams) as its own launch after the product's GEMM, instead of the hand-written f16 GEMM's
    /// <c>H_MIX</c> store writing the mix (#2819).
    /// </summary>
    public static bool NativeStreamMix { get; } = IsNotZero("SHARPLIGHT_NATIVE_STREAM_MIX");

    /// <summary>First row count of the hand-written f16 GEMM's stream-mix store (<c>SHARPLIGHT_NATIVE_STREAM_MIX_MIN_ROWS</c>, #2819).</summary>
    public static long? NativeStreamMixMinRows { get; } = ReadLong("SHARPLIGHT_NATIVE_STREAM_MIX_MIN_ROWS");

    /// <summary>The only tile configuration (<c>H_CFG</c> 0, 1 or 3) of the stream-mix store (<c>SHARPLIGHT_NATIVE_STREAM_MIX_CONFIG</c>, #2819); else the estimate's.</summary>
    public static int? NativeStreamMixConfig { get; } = ReadInt("SHARPLIGHT_NATIVE_STREAM_MIX_CONFIG");

    /// <summary>
    /// False (<c>SHARPLIGHT_NATIVE_EPILOGUE_CHOICE=0</c>) runs a fixed-batch f16-weight matmul with a folded group on the hand-written f16 GEMM
    /// at every row count from 1,024 (as #1691 did) instead of only where it is estimated faster than gemm_cm2 + the group's own launch (#1706).
    /// </summary>
    public static bool NativeEpilogueChoice { get; } = IsNotZero("SHARPLIGHT_NATIVE_EPILOGUE_CHOICE");

    /// <summary>
    /// False (<c>SHARPLIGHT_NATIVE_F16_WAVE_COST=0</c>) estimates the hand-written f16 GEMM's tiles without tensor copies as before #1706:
    /// a token tile past the batch's last row costs a full one, no K or store term, the speeds of the RTX PRO 4500 fit.
    /// </summary>
    public static bool NativeF16WaveCost { get; } = IsNotZero("SHARPLIGHT_NATIVE_F16_WAVE_COST");

    /// <summary>
    /// False (<c>SHARPLIGHT_HALF_WEIGHT_EPILOGUES=0</c>) folds no elementwise group into f16 / bf16 weight matmuls (as before #1691): the
    /// group runs as its own launch after the product.
    /// </summary>
    public static bool HalfWeightEpilogues { get; } = IsNotZero("SHARPLIGHT_HALF_WEIGHT_EPILOGUES");

    /// <summary>
    /// False (<c>SHARPLIGHT_SG_EPILOGUE=0</c>): the unsplit <c>gemm_sg</c> on tensor operations and its <c>splitk_reduce</c> do not apply a
    /// folded elementwise group (bias, GELU, residual of f16 / bf16 weights) in their store; the group runs as its own launch (before #1757).
    /// </summary>
    public static bool SmallMatrixEpilogue { get; } = IsNotZero("SHARPLIGHT_SG_EPILOGUE");

    /// <summary>
    /// False (<c>SHARPLIGHT_SG_CACHE_STORE=0</c>): Metal's <c>gemm_sg</c> on tensor operations writes f32 rows for a value projection and the
    /// cache write's launch copies them into the f16 KV cache, instead of the GEMM's store writing the cache rows (<c>Y_HALF_RT</c>, #2426).
    /// </summary>
    public static bool SmallMatrixCacheStore { get; } = IsNotZero("SHARPLIGHT_SG_CACHE_STORE");

    /// <summary>
    /// False (<c>SHARPLIGHT_GEMM_SG_DUAL_Y16_ONLY=0</c>): Metal's dual <c>gemm_sg</c> (gate / up with the epilogue in its store) writes the f32
    /// rows of its output at every step, also where every reader takes the f16 copy it writes (<c>DUAL_Y16</c> 2, #2318).
    /// </summary>
    public static bool DualSmallMatrixHalfOnly { get; } = IsNotZero("SHARPLIGHT_GEMM_SG_DUAL_Y16_ONLY");

    /// <summary>
    /// False (<c>SHARPLIGHT_SG_RESIDUAL=0</c>): Metal's <c>gemm_sg</c> on tensor operations does not add the residual of a fused
    /// <c>[Add]+RmsNorm</c> in its store (#2318, <c>GraphLowerer.UseResidualSmallGemm</c>); the norm's launch adds it (as before).
    /// </summary>
    public static bool SmallMatrixResidual { get; } = IsNotZero("SHARPLIGHT_SG_RESIDUAL");

    /// <summary>
    /// False (<c>SHARPLIGHT_SIMT_SPLIT_CAP=0</c>): where the split-K partials live in the activation arena (WebGPU, #2453) the SIMT GEMM's
    /// K split of a batch below the largest is not capped at the partial bytes the largest batch needs (as before #2470).
    /// </summary>
    public static bool SimtSplitCap { get; } = IsNotZero("SHARPLIGHT_SIMT_SPLIT_CAP");

    /// <summary>
    /// False (<c>SHARPLIGHT_SPLITK_Y0=0</c>): where the split-K partials live in the activation arena (WebGPU, #2453) the SIMT GEMM's K
    /// slice 0 goes to the partials like the others (as before #2700) instead of into the output, which the reduction then completes in place.
    /// </summary>
    public static bool SplitKSliceZeroInOutput { get; } = IsNotZero("SHARPLIGHT_SPLITK_Y0");

    /// <summary>
    /// False (<c>SHARPLIGHT_SPLIT_REDUCE_COST=0</c>): the many-tile K split rule ignores its reduction's cost (as before #1691), so short-K
    /// products of many tiles split K in two where the half waves save 10 %.
    /// </summary>
    public static bool SplitReduceCost { get; } = IsNotZero("SHARPLIGHT_SPLIT_REDUCE_COST");

    /// <summary>
    /// <c>SHARPLIGHT_PART_TILE_MAX_WHOLE=n</c>: most whole 128-row gemm_cm2 tiles before a part-filled last one for which the K split assumes the
    /// deeper part-tile wave (#791; default 2, #1691); a large n restores the earlier rule (any number).
    /// </summary>
    public static long? PartTileMaxWholeTiles { get; } = ReadLong("SHARPLIGHT_PART_TILE_MAX_WHOLE");

    /// <summary>
    /// False (<c>SHARPLIGHT_RESIDUAL_GEMM=0</c>) keeps the residual add of a fused <c>[Add]+RmsNorm</c> in the norm's launch instead of the
    /// producing weight matmul's store (#1149, <c>GraphLowerer.FoldResidualMatMuls</c>).
    /// </summary>
    public static bool ResidualGemm { get; } = IsNotZero("SHARPLIGHT_RESIDUAL_GEMM");

    /// <summary>
    /// <c>SHARPLIGHT_RESIDUAL_BF16=1</c>: a bf16 residual stream at prompt sizes (#1483, <c>GraphLowerer.ResidualBf16MinRows</c>) — the residual
    /// GEMM stores of #1149 (and the FP4 GEMM's <c>F4_RES</c>, #1944) read and write the residual as bf16 and the row norms load it so; a precision
    /// change (an 8-bit mantissa for the hidden state between layers). Unset (#1944): the FP8 / NVFP4 residual stores under Strict / Fast / Reduced
    /// (wikitext-2 PPL within noise on Qwen3-8B-FP4 / -FP8), the f16 / bf16-weight store only under Fast / Reduced (under Strict dense BF16 models
    /// keep the f32 stream: #1483 measured 10-19x the KL to Full), none under <c>MatrixPrecision.Full</c> or for batch-invariant loads;
    /// <c>=0</c> f32 for every store under every precision, <c>=1</c> bf16 for every store under every precision.
    /// Metal's <c>gemm_sg</c> residual store on tensor operations (#2427, <c>GraphLowerer.SmallMatrixResidualBf16</c>): f32 when unset, bf16 with <c>=1</c>.
    /// Per load: <c>TaskLoadOptions.Performance.Bf16ResidualStream</c> (<see cref="PerformanceOptions"/>, #1966); this switch is the process-wide override.
    /// </summary>
    public static bool? ResidualBf16 { get; } = ReadBool("SHARPLIGHT_RESIDUAL_BF16");

    /// <summary>Opt-in (<c>SHARPLIGHT_FP8_SHORT_TILES=1</c>): the fp8 GEMM takes 64-row tiles above 64 rows where they pad fewer rows.</summary>
    public static bool Fp8ShortTiles { get; } = IsSet("SHARPLIGHT_FP8_SHORT_TILES");

    /// <summary>Rows up to which the int8 / fp8 GEMMs take 64-row tiles (<c>SHARPLIGHT_MMQ_SHORT_MAX_ROWS</c>), or null for the default.</summary>
    public static long? MmqShortTileMaxRows { get; } = ReadLong("SHARPLIGHT_MMQ_SHORT_MAX_ROWS");

    /// <summary>Whether the int8 GEMM picks 64- or 128-row tiles above 64 rows by its cost model (<c>SHARPLIGHT_MMQ_TILE_COST=0</c> off, #1739).</summary>
    public static bool MmqTileCost { get; } = IsNotZero("SHARPLIGHT_MMQ_TILE_COST");

    /// <summary>
    /// <c>SHARPLIGHT_MMQ_INTEGER=0</c>: the Slang int8 GEMM scales every 32-value block also for integer products (weights with unit block
    /// scales times integer codes), instead of summing int32 over all of K (#1704).
    /// </summary>
    public static bool MmqInteger { get; } = IsNotZero("SHARPLIGHT_MMQ_INTEGER");

    /// <summary>
    /// <c>SHARPLIGHT_MMQ_EPILOGUE=0</c>: the Slang int8 GEMM (Vulkan) stores the products of integer products and the elementwise group after
    /// them (scale vector, output quantize / dequantize, bias, activation, residual) runs as its own launch (#1704).
    /// </summary>
    public static bool MmqEpilogue { get; } = IsNotZero("SHARPLIGHT_MMQ_EPILOGUE");

    /// <summary>
    /// False (<c>SHARPLIGHT_MMQ_CUDA_EPILOGUE=0</c>): on CUDA the Slang int8 GEMM (the row counts below the hand-written int8 GEMM's, e.g.
    /// 33-127 rows of a Q8_0 LM head on Blackwell) stores the product and the group folded after it (Gemma's logit soft cap) runs as its own
    /// launch, as before #2102.
    /// </summary>
    public static bool MmqCudaEpilogue { get; } = IsNotZero("SHARPLIGHT_MMQ_CUDA_EPILOGUE");

    /// <summary>
    /// <c>SHARPLIGHT_MMQ_SLICED_EPILOGUE=0</c>: on Vulkan, a product whose columns are sliced into the members of a QDQ encoder's merged
    /// q / k / v projection stores its own group's output and each member's group (output quantize / dequantize, bias) runs as its own
    /// launch, instead of the Slang int8 GEMM (and its split-K reduction) storing every member's group output (<c>MM_EPI_YSPLIT</c>, #1746).
    /// </summary>
    public static bool MmqSlicedEpilogue { get; } = IsNotZero("SHARPLIGHT_MMQ_SLICED_EPILOGUE");

    /// <summary>
    /// <c>SHARPLIGHT_MMQ_REDUCE_EPILOGUE=0</c>: the split-K launches of the Slang int8 GEMM's integer products reduce into the product and
    /// the elementwise group after it runs as its own launch, instead of the reduction (<c>splitk_reduce</c>) applying it (#1746).
    /// </summary>
    public static bool MmqReduceEpilogue { get; } = IsNotZero("SHARPLIGHT_MMQ_REDUCE_EPILOGUE");

    /// <summary><c>SHARPLIGHT_MMQ_PAIRS=0</c>: the Slang int8 GEMM stores its accumulators one element at a time, not as 8-byte column pairs (#1704).</summary>
    public static bool MmqStorePairs { get; } = IsNotZero("SHARPLIGHT_MMQ_PAIRS");

    /// <summary>
    /// <c>SHARPLIGHT_MMQ_SPLIT_STORE=0</c>: the Slang int8 GEMM's store epilogue (Vulkan) writes only f32 rows, and an f32-weights split-f16
    /// GEMM reading them (a QDQ file's unquantized MLP down projection) converts them in a <c>split_rows</c> launch of its own, instead of
    /// the store also writing them as block-scaled f16 rows (<c>Y_SPLIT</c>, #1747).
    /// </summary>
    public static bool MmqSplitStore { get; } = IsNotZero("SHARPLIGHT_MMQ_SPLIT_STORE");

    /// <summary><c>SHARPLIGHT_SPLIT_TILE64_MAX_ROWS=n</c>: largest batch the split-f16 GEMM runs with 64-token tiles (GraphLowerer.SplitHalfTile64MaxRows).</summary>
    public static long? SplitHalfTile64MaxRows { get; } = ReadLong("SHARPLIGHT_SPLIT_TILE64_MAX_ROWS");

    /// <summary><c>SHARPLIGHT_SPLIT_TILE64_MAX_WORKGROUPS=n</c>: 128-token split-f16 grids of at least n workgroups keep 128-token tiles (GraphLowerer.SplitHalfTile64MaxWorkgroups).</summary>
    public static long? SplitHalfTile64MaxWorkgroups { get; } = ReadLong("SHARPLIGHT_SPLIT_TILE64_MAX_WORKGROUPS");

    /// <summary>
    /// <c>SHARPLIGHT_SPLIT_TILE64_MAX_WEIGHTS=n</c>: largest weights (N · K values) the split-f16 GEMM runs on 64-token tiles at every row count
    /// (GraphLowerer.SplitHalfTile64MaxWeights, #1747; 0 keeps the row / workgroup rule only).
    /// </summary>
    public static long? SplitHalfTile64MaxWeights { get; } = ReadLong("SHARPLIGHT_SPLIT_TILE64_MAX_WEIGHTS");

    /// <summary>Disables the tensor-core expert matmul.</summary>
    public static bool MoeNoCoop { get; } = IsSet("SHARPLIGHT_MOE_NO_COOP");

    /// <summary>Disables the cooperative-matrix convolution (conv_cm).</summary>
    public static bool ConvNoMatrix { get; } = IsSet("SHARPLIGHT_CONV_NO_MATRIX");

    /// <summary>
    /// Whether reduced-precision convolutions may run over channels-last 16-bit activations (conv_cl, the default where it applies);
    /// <c>SHARPLIGHT_CONV_CHANNELS_LAST=0</c> keeps them on conv_cm with f32 activations.
    /// </summary>
    public static bool ConvChannelsLast { get; } = IsNotZero("SHARPLIGHT_CONV_CHANNELS_LAST");

    /// <summary>
    /// Whether fast-precision convolutions (<c>MatrixPrecision.Fast</c>) run conv_cl's scaled form over channels-last f16 activations
    /// with per-item exponents where it applies: unset, on CUDA C++ targets only (slower at batch 1 on NVIDIA Vulkan, benchmarks §265); <c>SHARPLIGHT_CONV_CL_SCALED=1</c>
    /// on every target, <c>=0</c> nowhere (conv_cm's scaled form with f32 activations).
    /// </summary>
    public static bool? ConvChannelsLastScaled { get; } = FeatureToggles.ReadBool("SHARPLIGHT_CONV_CL_SCALED");

    /// <summary>
    /// Whether the channels-last 16-bit input of reduced precision's plain conv_cl convolutions is written once per value (#575,
    /// benchmarks §313): by the value's producer (conv_cl / conv_cm store or split-K reduce, conv_dw, pool, resize: <c>YS_PLAIN</c>),
    /// else by the first reader's stage, shared by the value's other readers. <c>SHARPLIGHT_CONV_CL_SHARED=0</c>: every conv stages its
    /// own input (as before); <c>=stage</c>: shared stagings only; <c>=both</c>: producers store the f32 output too.
    /// </summary>
    public static bool ConvChannelsLastShared { get; } = Read("SHARPLIGHT_CONV_CL_SHARED") != "0";

    /// <summary>Whether producers write their plain conv_cl readers' input (see <see cref="ConvChannelsLastShared"/>).</summary>
    public static bool ConvChannelsLastProducers { get; } = Read("SHARPLIGHT_CONV_CL_SHARED") is not ("0" or "stage");

    /// <summary>Whether a producer whose output only plain conv_cl convolutions read stores the 16-bit form alone (see <see cref="ConvChannelsLastShared"/>).</summary>
    public static bool ConvChannelsLastSkipF32 { get; } = Read("SHARPLIGHT_CONV_CL_SHARED") is not "both";

    /// <summary>
    /// Whether the scaled channels-last input of conv_cl's scaled form is written once per value (#542, benchmarks §260): by the
    /// conv_cl convolution producing it (its store or split-K reduce, <c>YS</c>), else by the first scaled reader's stage, shared by
    /// the value's other scaled readers. <c>SHARPLIGHT_CONV_CL_SCALED_SHARED=0</c>: every scaled conv stages its own input (as before);
    /// <c>=stage</c>: shared stagings only, no producer writes the form.
    /// </summary>
    public static bool ConvChannelsLastScaledShared { get; } = Read("SHARPLIGHT_CONV_CL_SCALED_SHARED") != "0";

    /// <summary>Whether conv_cl producers write their scaled readers' input (see <see cref="ConvChannelsLastScaledShared"/>).</summary>
    public static bool ConvChannelsLastScaledProducers { get; } = Read("SHARPLIGHT_CONV_CL_SCALED_SHARED") is not ("0" or "stage");

    /// <summary>
    /// Whether a conv_cl producer whose output only scaled conv_cl convolutions read stores the scaled form alone (<c>YS_ONLY</c>,
    /// #542); <c>SHARPLIGHT_CONV_CL_SCALED_SHARED=both</c> stores the f32 output too.
    /// </summary>
    public static bool ConvChannelsLastScaledSkipF32 { get; } = Read("SHARPLIGHT_CONV_CL_SCALED_SHARED") is not "both";

    /// <summary>
    /// Whether channel concatenations read only by scaled conv_cl convolutions get a scaled channels-last form that the parts'
    /// producers write into their channel ranges (#567, yolov10n's C2f / SPPF concatenations): conv_cl, its split-K reduce, conv_dw
    /// and pool store there (<c>YS_PS</c> / <c>YS_EN</c>), other parts are staged into it; such concatenations may have more than
    /// two parts. <c>SHARPLIGHT_CONV_CL_SCALED_CONCAT=0</c>: two-part concatenations staged part by part only (as before).
    /// </summary>
    public static bool ConvChannelsLastScaledConcat { get; } = IsNotZero("SHARPLIGHT_CONV_CL_SCALED_CONCAT");

    /// <summary>
    /// Channels per workgroup tile of the scaled output form that conv_dw and pool write for scaled conv_cl readers (#566):
    /// <c>SHARPLIGHT_CONV_YS_TILE_C=8</c> forces 8 channels x 32 pixels; unset, 16 x 16 where the channels allow.
    /// </summary>
    public static int ConvScaledOutputTileChannels { get; } = ReadInt("SHARPLIGHT_CONV_YS_TILE_C") is { } c ? c : 16;

    /// <summary>
    /// Tuning override of conv_cl's tile: <c>SHARPLIGHT_CONV_CL_TILE=warpsM,warpsN,fragN[,tileK]</c> (subgroup rows and columns,
    /// 16-pixel fragments per subgroup, K per step: 32 double-buffered or 64 single-buffered); unset, the lowering chooses.
    /// </summary>
    public static int[]? ConvChannelsLastTile { get; } = Read("SHARPLIGHT_CONV_CL_TILE")?.Split(',').Select(v => int.Parse(v, CultureInfo.InvariantCulture)).ToArray();

    /// <summary>
    /// Small tiles for plain conv_cl grids that would not fill the device (#906): <c>SHARPLIGHT_CONV_CL_SMALL_TILES=0</c> keeps the
    /// 64-pixel tiles and the target's K step there (as before).
    /// </summary>
    public static bool ConvChannelsLastSmallTiles { get; } = IsNotZero("SHARPLIGHT_CONV_CL_SMALL_TILES");

    /// <summary>
    /// K per step of conv_cl's scaled form: <c>SHARPLIGHT_CONV_CL_SCALED_TBK=32|64</c> (32 double-buffered or 64 single-buffered); unset,
    /// the lowering chooses (64 from 64-value reductions).
    /// </summary>
    public static int? ConvChannelsLastScaledTileK { get; } = ReadInt("SHARPLIGHT_CONV_CL_SCALED_TBK");

    /// <summary>Keeps conv_cm's channel-major reduction order for the split-f16 forms (no tap-major weights).</summary>
    public static bool ConvNoTapMajor { get; } = IsSet("SHARPLIGHT_CONV_NO_TAP_MAJOR");

    /// <summary>One output per thread in the depthwise conv (conv_dw) instead of up to 4 of a row.</summary>
    public static bool ConvDwSingle { get; } = IsSet("SHARPLIGHT_CONV_DW_SINGLE");

    /// <summary>First rows of the decoded codebook panel (<c>SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS</c>, 0: never), null: the default.</summary>
    public static int? CodebookPanelMinRows { get; } = ReadInt("SHARPLIGHT_CODEBOOK_PANEL_MIN_ROWS");

    /// <summary>Two alternating slots for the decoded codebook panels (<c>SHARPLIGHT_CODEBOOK_PANEL_SLOTS</c>), null: the target's default (#635).</summary>
    public static bool? CodebookPanelSlots { get; } = ReadBool("SHARPLIGHT_CODEBOOK_PANEL_SLOTS");

    /// <summary>
    /// Most rows of the batches whose codebook (AQLM 1x16) products the hand-written f16 GEMM decodes in its weight tile loads instead of
    /// reading a decoded panel (<c>SHARPLIGHT_CODEBOOK_TILE_DECODE_MAX_ROWS=n</c>, 0: never), null: the default (#1321).
    /// </summary>
    public static int? CodebookTileDecodeMaxRows { get; } = ReadInt("SHARPLIGHT_CODEBOOK_TILE_DECODE_MAX_ROWS");

    private static string? Read(string name) => FeatureToggles.Read(name);
    private static bool? ReadBool(string name) => FeatureToggles.ReadBool(name);
    private static int? ReadInt(string name) => FeatureToggles.ReadInt(name);
    private static long? ReadLong(string name) => FeatureToggles.ReadLong(name);
    private static double? ReadDouble(string name) => FeatureToggles.ReadDouble(name);

    private static bool IsSet(string name) => ReadBool(name) is true;

    private static bool IsNotZero(string name) => ReadBool(name) is not false;
}
