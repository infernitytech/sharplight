using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Keys per tile of <c>attn_prefill_native.cu</c> (<c>FN_BC</c>) for head size <paramref name="headSize"/>: 64, 32 above 128, where
    /// a warp's output accumulators take 128 registers and a 64-key stage would take 64 KiB of shared memory, and 16 above 256, where
    /// warp pairs split the head dimensions (<c>FN_DS</c>) and a 32-key stage of 512-wide rows would take 64 KiB.
    /// </summary>
    private static int NativeAttentionKeys(long headSize) => headSize > 256 ? 16 : headSize > 128 ? 32 : 64;

    /// <summary>
    /// Bytes of the score exchange of <c>attn_prefill_native.cu</c> behind its stages: above head size 256 each warp of the
    /// <see cref="NativeAttentionWarps"/> publishes its partial 16 x <see cref="NativeAttentionKeys"/> scores (f32) to its partner.
    /// </summary>
    private static int NativeAttentionExchangeBytes(AttentionPlan plan)
    {
        long headSize = Math.Max(plan.D, plan.DV);
        return headSize > 256 ? NativeAttentionWarps(headSize) * NativeAttentionFragments(headSize) * 16 * NativeAttentionKeys(headSize) * 4 : 0;
    }

    /// <summary>
    /// Warps of an <c>attn_prefill_native.cu</c> block for head size <paramref name="headSize"/> (16 query rows each): 4 up to 64, where
    /// a 32 KB two-stage ring lets three blocks share an SM, and 8 above, where the 64 KB ring leaves room for one block, which then
    /// needs the warps itself (RTX PRO 4500, 2048 causal queries, head size 128: 4 warps 0.39 ms, 8 warps 0.27 ms per layer).
    /// </summary>
    private static int NativeAttentionWarps(long headSize) => headSize <= 64 ? 4 : 8;

    /// <summary>
    /// 16-row query fragments per warp of <c>attn_prefill_native.cu</c> (<c>FN_MR</c>) for head size <paramref name="headSize"/>: two up to
    /// 64, where each key and value fragment then feeds twice the MMAs (255 registers, two blocks per SM), one above (two would spill).
    /// RTX PRO 4500, gpt-oss-20b shapes (bench/s58_attn, 2048 causal queries after n_past keys): n_past 0 0.254 → 0.248 ms, 14,336
    /// 3.54 → 3.29 ms, 63,488 15.8 → 14.1 ms, 126,976 31.5 → 28.0 ms; sliding-window layers unchanged. <c>SHARPLIGHT_ATTN_MR=n</c> sets it.
    /// </summary>
    private static int NativeAttentionFragments(long headSize) => DiagnosticSwitches.NativeAttentionFragments ?? (headSize <= 64 ? 2 : 1);

    /// <summary>
    /// 16-key steps per f16 chunk of the P · V products of <c>attn_prefill_native.cu</c> (<c>FN_PV16</c>, #1548), 0 for f32 sums: 2 on devices
    /// whose f32-accumulating f16 MMAs run at half rate (<see cref="DeviceFeatures.HalfRateF32Accumulation"/>, GeForce cards), unless the
    /// precision is <see cref="MatrixPrecision.Full"/>. Each chunk of 32 keys sums its products in an f16 accumulator and is then added to
    /// the f32 output accumulators. RTX 5090, 8,192 causal rows of 32 / 8 heads at head size 128 (bench/s58_attn): 2.46 → 2.08 ms; mean
    /// error 1.3e-5 → 5e-5 (the reference rounded to f16: 4.7e-5, to bf16: 3.7e-4; docs/benchmarks/1548.md). The bound of a chunk is
    /// 32 times the largest value magnitude (probabilities ≤ 1), so values above ~2,000 can overflow it: a block whose accumulators turn
    /// non-finite runs its key loop again with the chunks' probabilities times 2^-5 (#2456, docs/benchmarks/2456.md), so values up to
    /// f16's 65,504 give finite outputs at no cost to the blocks that do not overflow. <c>SHARPLIGHT_ATTN_PV16=n</c> sets it.
    /// </summary>
    private int NativeAttentionHalfPv()
        => Math.Max(0, DiagnosticSwitches.NativeAttentionHalfPv
                       ?? (_opt.Has(DeviceFeatures.HalfRateF32Accumulation) && _opt.Compile.MatrixPrecision != MatrixPrecision.Full ? 2 : 0));

    /// <summary>
    /// Stages of the key / value ring of <c>attn_prefill_native.cu</c> (<c>FN_STAGES</c>): three above head size 64, where one block has
    /// the SM to itself and a tile's copy takes about as long as its multiplication, when they fit the shared memory; else two (at head
    /// size 64 a third stage would leave room for two blocks per SM instead of three). <c>SHARPLIGHT_ATTN_STAGES=n</c> sets the count.
    /// </summary>
    private int NativeAttentionStages(AttentionPlan plan)
    {
        bool registers = NativeAttentionFp8Registers(plan);
        int stages = DiagnosticSwitches.NativeAttentionStages ?? (Math.Max(plan.D, plan.DV) > 64 || registers ? 3 : 2);
        int least = registers ? 3 : 2;
        return stages > least && NativeAttentionSharedBytes(plan, stages, registers) > _opt.MaxSharedMemory ? least : Math.Max(stages, least);
    }

    /// <summary>
    /// True when <c>attn_prefill_native.cu</c> reads <paramref name="plan"/>'s f8e4m3_b32 keys from the raw stages in registers and converts
    /// the values one tile ahead (<c>FN_F8REG</c>, #1076): one barrier per key tile instead of two; it needs three stages (the next tile's
    /// raw rows complete while the current one is multiplied) and their shared memory. <c>SHARPLIGHT_NATIVE_ATTN_F8_REG=0</c> keeps the
    /// converted f16 tile.
    /// </summary>
    private bool NativeAttentionFp8Registers(AttentionPlan plan)
        => DiagnosticSwitches.NativeAttentionFp8Registers && NativeAttentionFp8(plan) && NativeAttentionSharedBytes(plan, 3, registers: true) <= _opt.MaxSharedMemory;

    /// <summary>
    /// Bytes of one stage of <c>attn_prefill_native.cu</c>: a key and a value tile in f16, or their raw rows
    /// (<see cref="NativeAttentionRawBlockBytes"/> per 32 values).
    /// </summary>
    private static int NativeAttentionStageBytes(AttentionPlan plan, bool registers)
    {
        long keys = NativeAttentionKeys(Math.Max(plan.D, plan.DV));
        int block = NativeAttentionRawBlockBytes(plan);
        // FN_F8REG pads raw key rows of head sizes 256 and 512, and f8e4m3 rows (D bytes), by 16 bytes (FN_KRS).
        long keyPad = registers && (plan.D >= 256 || plan.K.Type == DataType.F8E4M3) ? 16 : 0;
        return (int)(block > 0 ? keys * ((plan.D + plan.DV) / 32 * block + keyPad) : keys * (plan.D + plan.DV) * 2);
    }

    /// <summary>
    /// Bytes per 32-value block of the raw cache rows <c>attn_prefill_native.cu</c> stages and converts (<c>FN_RAW</c>): 36 for
    /// f8e4m3_b32 and 32 for f8e4m3 (<see cref="NativeAttentionFp8"/>), 34 for q8_0 (<see cref="NativeAttentionQ8"/>), 0 for f16 caches.
    /// </summary>
    private static int NativeAttentionRawBlockBytes(AttentionPlan plan)
        => NativeAttentionFp8(plan) ? (plan.K.Type == DataType.F8E4M3 ? 32 : 36) : NativeAttentionQ8(plan) ? 34 : 0;

    /// <summary>
    /// True when <paramref name="plan"/>'s key and value caches are both f8e4m3_b32 or both f8e4m3 (per-tensor FP8 without a scale, #1956),
    /// the FP8 caches the native attention kernels read as raw rows.
    /// </summary>
    private static bool Fp8KvCaches(AttentionPlan plan)
        => (plan.K.Type == DataType.F8E4M3_B32 || plan.K.Type == DataType.F8E4M3) && plan.V.Type == plan.K.Type;

    /// <summary>The <c>FN_KVF8</c> / <c>ND_KVF8</c> form of <paramref name="plan"/>'s FP8 caches: 1 for f8e4m3_b32, 2 for f8e4m3.</summary>
    private static string Fp8KvForm(AttentionPlan plan) => plan.K.Type == DataType.F8E4M3 ? "2" : "1";

    /// <summary>
    /// Dynamic shared memory of <c>attn_prefill_native.cu</c> with <paramref name="stages"/> stages: the stages, the score exchange and,
    /// for raw f8e4m3_b32 / q8_0 rows, the converted f16 tile (after the raw stages, at a 128-byte boundary; the exchange behind it), or
    /// with <paramref name="registers"/> (<c>FN_F8REG</c>) two f16 value tiles in its place.
    /// </summary>
    private static int NativeAttentionSharedBytes(AttentionPlan plan, int stages, bool registers = false)
    {
        int raw = NativeAttentionStageBytes(plan, registers) * stages;
        long keys = NativeAttentionKeys(Math.Max(plan.D, plan.DV));
        long converted = registers ? 2 * keys * plan.DV * 2 : keys * (plan.D + plan.DV) * 2;
        int tile = NativeAttentionRawBlockBytes(plan) > 0 ? (raw + 127) / 128 * 128 - raw + (int)converted : 0;
        return raw + tile + NativeAttentionExchangeBytes(plan);
    }

    /// <summary>Dynamic shared memory of <c>attn_prefill_native.cu</c> with <see cref="NativeAttentionStages"/> stages.</summary>
    private int NativeAttentionSharedBytes(AttentionPlan plan) => NativeAttentionSharedBytes(plan, NativeAttentionStages(plan), NativeAttentionFp8Registers(plan));

    /// <summary>
    /// True when <paramref name="plan"/>'s key and value caches are both f8e4m3_b32 or both f8e4m3 (<see cref="Fp8KvCaches"/>), which
    /// <c>attn_prefill_native.cu</c> reads as raw rows (<c>FN_KVF8</c>) unless <c>SHARPLIGHT_NATIVE_ATTN_F8=0</c>.
    /// </summary>
    private static bool NativeAttentionFp8(AttentionPlan plan) => DiagnosticSwitches.NativeAttentionFp8 && Fp8KvCaches(plan);

    /// <summary>
    /// True when <paramref name="plan"/>'s key and value caches are both q8_0, which <c>attn_prefill_native.cu</c> reads as raw rows
    /// (<c>FN_KVQ8</c>) unless <c>SHARPLIGHT_NATIVE_ATTN_Q8=0</c>: head sizes and value row strides that are multiples of 128, so the
    /// 34-byte blocks of a row add up to whole 8-byte copies (16-byte ones at 256 and 512). Before, head size 512 (Gemma 4's global
    /// layers) ran its q8_0 prompts on the per-(head, query) kernel.
    /// </summary>
    private static bool NativeAttentionQ8(AttentionPlan plan)
        => DiagnosticSwitches.NativeAttentionQ8 && plan.K.Type == DataType.Q8_0 && plan.V.Type == DataType.Q8_0
           && plan.D % 128 == 0 && plan.DV % 128 == 0 && plan.V.Shape[2] % 128 == 0;

    /// <summary>
    /// True when causal attention of many queries against a KV cache runs on the hand-written flash-attention kernel
    /// (<see cref="DeviceFeatures.NativeAttention"/>, <c>attn_prefill_native.cu</c>) instead of <c>fa</c> / <c>fe</c>: f16 caches (raw
    /// f8e4m3_b32 rows, <see cref="NativeAttentionFp8"/>, or q8_0 rows, <see cref="NativeAttentionQ8"/>), head sizes
    /// that are multiples of 64 up to 256 or of 128 up to 512, grouped-query heads, optionally a sliding window, chunks, a soft cap and sinks, single-sequence or multi-sequence (also
    /// paged); no score biases, spans, masks, selections, compressed entries or relative biases. <c>SHARPLIGHT_NATIVE_ATTN=2</c> keeps
    /// the attentions <c>fe</c> serves (plain causal) on <c>fe</c>, <c>=0</c> all on the generated kernels.
    /// </summary>
    private bool NativeFlashAttention(AttentionPlan plan)
    {
        var a = plan.Node.Attributes;
        int mode = DiagnosticSwitches.NativeAttention;
        long split = Math.Max(plan.D, plan.DV) > 256 ? 2 : 1;
        bool types = (plan.K.Type == DataType.F16 && plan.V.Type == DataType.F16) || NativeAttentionRawBlockBytes(plan) > 0;
        bool shapes = types && plan.D % (64 * split) == 0 && plan.DV % (64 * split) == 0
                      && plan.D <= 512 && plan.DV <= 512 && plan.HQ % plan.HKV == 0 && plan.V.Shape[2] % 8 == 0
                      && plan.Q.Strides[0] % 2 == 0 && plan.Q.Strides[1] % 2 == 0 && plan.Q.ByteOffset % 8 == 0;
        bool form = !plan.Full && (plan.Seq is null || plan.Runs is not null) && plan.Spans is null && plan.Mask is null && plan.Selection is null
                    && plan.Compressed is null && plan.RelativeBias is null && a.Get("causal", true)
                    && a.Get<float[]?>("alibi_slopes", null) is null && a.Get<float[]?>("position_bias", null) is null;
        return mode > 0 && _opt.Has(DeviceFeatures.NativeAttention) && _compiler.CompilesCuda(_opt.Target) && shapes && form
               && NativeAttentionSharedBytes(plan, 2) <= _opt.MaxSharedMemory && (mode == 1 || !CausalFlash(plan));
    }

    /// <summary>
    /// The launch variant of <c>attn_prefill_native.cu</c> for the bindings <paramref name="when"/> selects: grid (query heads, query tiles):
    /// with runs, ceil(rows / tile rows) + runs, a bound on the tiles of all runs together, which the kernel enumerates (no empty blocks for
    /// the tiles a short run does not have). <paramref name="mixRun"/> &gt; 0 skips runs shorter than that (mixed steps, where split-K decoding takes them).
    /// </summary>
    private KernelVariant NativeFlashVariant(AttentionPlan plan, Func<Bindings, bool> when, long mixRun = 0, bool headBlocks = false, bool tail = false,
        bool queryHalf = false, bool fp4Out = false, IReadOnlyDictionary<string, string>? epilogue = null)
    {
        var q = plan.Q;
        var runs = plan.Runs;
        int warps = NativeAttentionWarps(Math.Max(plan.D, plan.DV));
        int fragments = NativeAttentionFragments(Math.Max(plan.D, plan.DV));
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var name in (string[])["HQ", "HKV", "D", "DV", "VRS", "QS0", "QS1", "SCALE", "WINDOW", "CHUNK", "HAS_SOFTCAP", "SOFTCAP", "HAS_SINKS",
                     "MULTI_SEQ", "SLOT_CTX", "PAGED", "PAGE_BS", "PAGE_MB", "RT_N_PAST"])
        {
            macros[name] = plan.Macros[name];
        }

        macros["MIX_RUN"] = mixRun.ToString(CultureInfo.InvariantCulture);
        if (plan.Macros.TryGetValue("LOOKAHEAD", out var lookahead))
        {
            macros["LOOKAHEAD"] = lookahead;
        }

        if (plan.Macros.TryGetValue("LOOK_BLOCK", out var lookBlock))
        {
            macros["LOOK_BLOCK"] = lookBlock;
        }

        macros["FN_WARPS"] = warps.ToString(CultureInfo.InvariantCulture);
        macros["FN_STAGES"] = NativeAttentionStages(plan).ToString(CultureInfo.InvariantCulture);
        macros["FN_MR"] = fragments.ToString(CultureInfo.InvariantCulture);
        macros["FN_BC"] = NativeAttentionKeys(Math.Max(plan.D, plan.DV)).ToString(CultureInfo.InvariantCulture);
        macros["FN_PV16"] = NativeAttentionHalfPv().ToString(CultureInfo.InvariantCulture);
        bool headGroups = headBlocks && NativeAttentionHeadGroups(plan);
        macros["FN_HG"] = headGroups ? "1" : "0";
        if (NativeAttentionFp8(plan))
        {
            macros["FN_KVF8"] = Fp8KvForm(plan);
            macros["FN_F8REG"] = NativeAttentionFp8Registers(plan) ? "1" : "0";
        }
        else if (NativeAttentionQ8(plan))
        {
            macros["FN_KVQ8"] = "1";
        }

        if (queryHalf)
        {
            macros["FN_Q16"] = "1";
        }

        if (fp4Out)
        {
            // #1276: the o projection's FP4 rows (E2M1 conversions of the family-specific architecture).
            macros["FN_F4OUT"] = "1";
            macros["SL_FAMILY_ARCH"] = "1";
        }

        foreach (var (name, value) in epilogue ?? new Dictionary<string, string>())
        {
            // #1480: the output gate (FN_GATE) and the E4M3 rows (FN_F8OUT) of PlanAttentionGate.
            macros[name] = value;
        }

        if (tail)
        {
            macros["FN_TAIL"] = "1";
            macros["FN_SLOTS"] = _opt.ComputeUnits.ToString(CultureInfo.InvariantCulture);
        }

        var kernel = _compiler.CompileCuda("attn_prefill_native.cu", "", "attn_prefill_native", warps * 32, NativeAttentionSharedBytes(plan), _opt.Target,
            macros, _opt.Cache, null, _opt.Compile.CancellationToken);
        // Above head size 256 two warps share each row group (FN_DS); with head groups the warps share their rows.
        uint rows = (uint)(16 * (headGroups ? 1 : warps) * fragments / (Math.Max(plan.D, plan.DV) > 256 ? 2 : 1));
        uint heads = (uint)(headGroups ? plan.HQ / warps : plan.HQ);
        return runs is null
            ? new KernelVariant(when, kernel, b => new Grid(heads, Grid.Div(Rows(b, q), rows), 1))
            : new KernelVariant(when, kernel, b => new Grid(heads, Grid.Div(Rows(b, q), rows) + (uint)Rows(b, runs), 1));
    }

    /// <summary>Query tiles (128 rows) of a grid the tail split of <c>attn_prefill_native.cu</c> plans at most (<c>FN_TAIL_TILES</c>).</summary>
    private const int NativeTailMaxTiles = 64;

    /// <summary>Fewest query tiles of a pass the tail split plans (<c>FN_TAIL_MIN_TILES</c>; shorter passes keep the plain grid).</summary>
    private const int NativeTailMinTiles = 16;

    /// <summary>Most waves (blocks per SM) of a pass that takes the tail split: longer grids lose less to their last wave than the plan costs.</summary>
    private const int NativeTailMaxWaves = 8;

    /// <summary>
    /// Least gain <see cref="TailSplitModel"/> must predict for a pass to take the tail split: the model leaves out 3-5 points at head
    /// sizes up to 128 (the tail kernel alone, splitting nothing, is 1-2 % slower there) and 0-4 above. Calibrated on 188 and 82 SMs
    /// (benchmarks §242).
    /// </summary>
    private static double NativeTailMinGain(long headSize) => headSize <= 128 ? 0.05 : 0.04;

    /// <summary>True when passes of <paramref name="tiles"/> query tiles take the tail split on this GPU (see <see cref="NativeTailMinGain"/>).</summary>
    private bool NativeTailPays(AttentionPlan plan, long tiles)
    {
        long headSize = Math.Max(plan.D, plan.DV);
        return DiagnosticSwitches.NativeAttentionTail
               ?? TailSplitModel.Gain((int)_opt.ComputeUnits, (int)plan.HQ, (int)tiles, NativeAttentionKeys(headSize)) >= NativeTailMinGain(headSize);
    }

    /// <summary>
    /// Longest grid (query tiles) for which <paramref name="plan"/>'s single-sequence prompt passes take the tail split of
    /// <c>attn_prefill_native.cu</c> (<c>FN_TAIL</c>), or 0 where they never do. The blocks of a pass start in grid order, longest query
    /// tiles first; with few waves (RTX PRO 6000: a 2,048-row pass of 32 heads is 512 blocks on 188 SMs, 2.7 waves) the last wave
    /// leaves SMs idle. The tail split gives the shortest tiles' key ranges to 2-4 blocks each (partials merged by the last one), chosen
    /// on the device from n_past by a model of the block scheduler. It needs one block per SM (8 warps: head sizes above 64 up to
    /// 256), f16 caches (not the raw f8e4m3_b32 / q8_0 rows), no window or chunk (the short uniform blocks of a window lose more to the plan than to the tail), the plain grid
    /// (no head groups) and the SM count; it serves passes of <see cref="NativeTailMinTiles"/> tiles up to the smaller of
    /// <see cref="NativeTailMaxTiles"/> and <see cref="NativeTailMaxWaves"/> waves where <see cref="NativeTailPays"/>: the gain follows how
    /// much of the last wave the plain grid leaves idle, so it depends on heads, tiles and SMs (RTX PRO 6000, 2,048 rows: 40 heads, 3.4
    /// waves, -4 to -6 % from 6K keys; 32 heads, 2.7 waves, +1 to +4 %). RTX PRO 4500 (82 SMs), Qwen3-8B shapes, 2,048 rows:
    /// n_past 0 0.260 → 0.264 ms, 2,048 0.721 → 0.705, 6,144 1.634 → 1.563, 14,336 3.509 → 3.324; head size 256 at 6,144: 3.381 → 3.123.
    /// </summary>
    private long NativeTailTiles(AttentionPlan plan, bool headGroups)
    {
        long headSize = Math.Max(plan.D, plan.DV);
        if (DiagnosticSwitches.NativeAttentionTail == false || plan.Runs is not null || plan.Seq is not null || headGroups || _opt.ComputeUnits <= 0
            || NativeAttentionRawBlockBytes(plan) > 0 || headSize <= 64 || headSize > 256 || NativeAttentionWarps(headSize) != 8 || NativeAttentionFragments(headSize) != 1
            || plan.Macros["WINDOW"] != "0" || plan.Macros["CHUNK"] != "0" || plan.Macros.ContainsKey("LOOKAHEAD"))
        {
            return 0;
        }

        long rows = plan.Q.Symbol is null ? plan.Q.Shape[0] : Bound(Dim.Sym(plan.Q.Symbol));
        long tiles = Math.Min(Math.Min((rows + 127) / 128, NativeTailMaxTiles), NativeTailMaxWaves * (long)_opt.ComputeUnits / plan.HQ);
        while (tiles >= NativeTailMinTiles && !NativeTailPays(plan, tiles))
        {
            tiles--;
        }

        return tiles >= NativeTailMinTiles ? tiles : 0;
    }

    /// <summary>Extra grid rows of the tail split for a pass of <paramref name="tiles"/> query tiles (the kernel's cap on extra pieces).</summary>
    private static long NativeTailExtraRows(long tiles) => (tiles + 1) / 2;

    /// <summary>
    /// Scratch of the tail split for grids up to <paramref name="tiles"/> query tiles: a partial (O of 8 warps' 16 rows, then the row
    /// maxima and sums per thread) for each piece of a split tile, at most twice the extra rows per head.
    /// </summary>
    private static long NativeTailScratchBytes(AttentionPlan plan, long tiles) => 2 * NativeTailExtraRows(tiles) * plan.HQ * 256 * (plan.DV / 2 + 4) * 4;

    /// <summary>Arrival counters of the tail split for grids up to <paramref name="tiles"/> query tiles: one per split tile and head.</summary>
    private static long NativeTailCounters(AttentionPlan plan, long tiles) => NativeTailExtraRows(tiles) * plan.HQ;

    /// <summary>
    /// The tail-split variant of <c>attn_prefill_native.cu</c> (see <see cref="NativeTailTiles"/>) for bindings <paramref name="when"/>
    /// selects whose pass has <see cref="NativeTailMinTiles"/> to <paramref name="tiles"/> query tiles and gains from the split
    /// (<see cref="NativeTailPays"/>); grid y = tiles + extra rows.
    /// </summary>
    private KernelVariant NativeTailVariant(AttentionPlan plan, Func<Bindings, bool> when, long tiles, bool queryHalf = false, bool fp4Out = false,
        IReadOnlyDictionary<string, string>? epilogue = null)
    {
        var q = plan.Q;
        var plain = NativeFlashVariant(plan, when, tail: true, queryHalf: queryHalf, fp4Out: fp4Out, epilogue: epilogue);
        var pays = new bool[tiles + 1];
        for (int n = NativeTailMinTiles; n <= tiles; n++)
        {
            pays[n] = NativeTailPays(plan, n);
        }

        return new KernelVariant(b => when(b) && Grid.Div(Rows(b, q), 128) <= tiles && pays[Grid.Div(Rows(b, q), 128)], plain.Kernel,
            b =>
            {
                long n = Grid.Div(Rows(b, q), 128);
                return new Grid((uint)plan.HQ, (uint)(n + NativeTailExtraRows(n)), 1);
            });
    }

    /// <summary>
    /// True when <c>attn_prefill_native.cu</c> can run the query heads of a KV head in one block (<c>FN_HG</c>): one row group per warp
    /// (head size at most 256) and a multiple of <see cref="NativeAttentionWarps"/> query heads per KV head. The lowering takes it for
    /// multi-sequence runs (serving's prompt and mixed steps). RTX PRO 4500, gpt-oss-20b, 8 prompts of 256 rows: 72.3 → 69.2 µs per
    /// layer, the step 116.24 → 116.10 ms; <c>SHARPLIGHT_ATTN_HG=0</c> / <c>=1</c> turns it off / on everywhere.
    /// </summary>
    private static bool NativeAttentionHeadGroups(AttentionPlan plan)
    {
        long headSize = Math.Max(plan.D, plan.DV);
        return headSize <= 256 && plan.HQ % plan.HKV == 0 && plan.HQ / plan.HKV % NativeAttentionWarps(headSize) == 0;
    }

    /// <summary>Warps of an <c>attn_decode_native.cu</c> block (each runs its own key tiles and softmax).</summary>
    private const int NativeDecodeWarps = 4;

    /// <summary>
    /// Waves of blocks per SM the split count of the wide form of <c>attn_decode_native.cu</c> (head sizes 256 and 512) aims for: its
    /// ring takes most of an SM's shared memory, so one block runs per SM and the split count is chosen so that the blocks of a launch
    /// fill whole waves (a 3.1-wave grid of 256 blocks would leave most SMs idle in its last wave).
    /// </summary>
    private const int NativeWideDecodeWaves = 2;

    /// <summary>
    /// True when the split-K decode attention of <paramref name="plan"/> runs on the hand-written tensor-core kernel
    /// (<see cref="DeviceFeatures.NativeAttention"/>, <c>attn_decode_native.cu</c>) in place of <c>decode</c>: f16 caches (q8_0 caches too at
    /// head sizes 256 / 512, <see cref="NativeWideDecodeQ8"/>; f8e4m3_b32 / f8e4m3 caches at 64 / 128, <see cref="NativeDecodeFp8"/>), equal key and
    /// value head sizes of 64, 128, 256 or 512 (the wide form above 128 when its ring fits the shared memory), at most 8 heads per block,
    /// the forms <see cref="NativeFlashAttention"/> serves (no score biases, spans, masks, selections, compressed entries or relative
    /// biases). The fused combine of narrow groups keeps <c>decode</c> only with <c>SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1</c> (#679).
    /// <c>SHARPLIGHT_NATIVE_DECODE=0</c> keeps <c>decode</c> everywhere, <c>SHARPLIGHT_NATIVE_DECODE_WIDE=0</c> for head sizes above 128.
    /// </summary>
    private bool NativeDecodeAttention(AttentionPlan plan, DecodeAttentionPlan decode)
        => NativeDecodeForm(plan) && long.Parse(decode.Macros["HPW"], CultureInfo.InvariantCulture) <= 8;

    /// <summary>The conditions of <see cref="NativeDecodeAttention"/> that do not depend on the split plan.</summary>
    private bool NativeDecodeForm(AttentionPlan plan)
    {
        var a = plan.Node.Attributes;
        bool wide = plan.D is 256 or 512;
        bool q8 = NativeWideDecodeQ8(plan);
        bool f8 = NativeDecodeFp8(plan);
        bool shapes = ((plan.K.Type == DataType.F16 && plan.V.Type == DataType.F16) || (q8 && wide) || (f8 && !wide)) && plan.D == plan.DV && (plan.D is 64 or 128 || wide)
                      && plan.V.Shape[2] % 8 == 0 && plan.Q.Strides[0] % 2 == 0 && plan.Q.Strides[1] % 2 == 0 && plan.Q.ByteOffset % 8 == 0
                      && (!wide || (DiagnosticSwitches.NativeWideDecodeAttention && NativeWideDecodeStages(q8) >= 2));
        bool form = !plan.Full && !plan.Cross && plan.Spans is null && plan.Mask is null && plan.Selection is null && plan.Compressed is null
                    && plan.RelativeBias is null && a.Get<float[]?>("alibi_slopes", null) is null && a.Get<float[]?>("position_bias", null) is null
                    && !plan.Macros.ContainsKey("ROW_WINDOW");   // per-row windows: attention.slang's decode
        return DiagnosticSwitches.NativeDecodeAttention && DiagnosticSwitches.NativeAttention > 0 && _opt.Has(DeviceFeatures.NativeAttention)
               && _compiler.CompilesCuda(_opt.Target) && shapes && form;
    }

    /// <summary>True when <paramref name="plan"/>'s decode rows run the wide form of <c>attn_decode_native.cu</c> (head sizes 256 and 512).</summary>
    private bool NativeWideDecodeAttention(AttentionPlan plan) => plan.D > 128 && NativeDecodeForm(plan);

    /// <summary>
    /// Ring stages of the wide form of <c>attn_decode_native.cu</c> (<c>NWD_ST</c>): three (two tiles in flight while one is computed,
    /// 97 KiB) where the device's shared memory takes them, else two (65 KiB), else 0 (the form does not fit; <c>decode</c> serves).
    /// </summary>
    private int NativeWideDecodeStages(bool q8)
    {
        for (int stages = 3; stages >= 2; stages--)
        {
            if (NativeWideDecodeSharedBytes(stages, q8) <= _opt.MaxSharedMemory)
            {
                return stages;
            }
        }

        return 0;
    }

    /// <summary>
    /// Dynamic shared memory of the wide form with <paramref name="stages"/> stages: 32 KiB of keys and values per stage, the scores; with
    /// <paramref name="q8"/> (q8_0 caches, <c>ND_KVQ8</c>) the raw rows of a tile per stage (8192 values at 34 bytes per 32: 17 KiB) and one
    /// converted f16 tile (32 KiB).
    /// </summary>
    private static int NativeWideDecodeSharedBytes(int stages, bool q8)
        => (q8 ? stages * 2 * 8192 / 32 * 34 + 32768 : stages * 32768) + NativeDecodeWarps * 32 * 8;

    /// <summary>
    /// True when <paramref name="plan"/>'s key and value caches are both q8_0, which the wide form takes (<c>ND_KVQ8</c>) unless
    /// <c>SHARPLIGHT_NATIVE_DECODE_Q8=0</c>.
    /// </summary>
    private static bool NativeWideDecodeQ8(AttentionPlan plan)
        => DiagnosticSwitches.NativeWideDecodeQ8 && plan.K.Type == DataType.Q8_0 && plan.V.Type == DataType.Q8_0;

    /// <summary>
    /// True when <paramref name="plan"/>'s key and value caches are both f8e4m3_b32 or both f8e4m3 (<see cref="Fp8KvCaches"/>), which the
    /// form for head sizes 64 and 128 reads (<c>ND_KVF8</c> 1 / 2) unless <c>SHARPLIGHT_NATIVE_DECODE_F8=0</c>.
    /// </summary>
    private static bool NativeDecodeFp8(AttentionPlan plan) => DiagnosticSwitches.NativeDecodeFp8 && Fp8KvCaches(plan);

    /// <summary>
    /// <c>attn_decode_native.cu</c> for the macros <paramref name="decodeMacros"/> of <c>decode</c> (the plan's and the split rule's); it
    /// takes the launch grid and the argument block of <c>decode</c>.
    /// </summary>
    private CompiledKernel NativeDecodeKernel(AttentionPlan plan, Dictionary<string, string> decodeMacros)
    {
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var name in (string[])["HQ", "HKV", "D", "VRS", "QS0", "QS1", "SCALE", "WINDOW", "CHUNK", "HAS_SOFTCAP", "SOFTCAP", "HAS_SINKS",
                     "MULTI_SEQ", "SLOT_CTX", "PAGED", "PAGE_BS", "PAGE_MB", "RT_N_PAST", "MIX_RUN", "HPW", "DEC_BC", "DEC_MIN_KEYS", "DEC_MAX_SPLITS",
                     "DEC_TARGET_WG", "DEC_INVARIANT_ROWS", "DEC_SPLIT_ROWS", "DEC_ONE_RANGE_WG", "DEC_MIX_PARTS", "DEC_MIX_ONE_RANGE_WG", "O_H16"])
        {
            if (decodeMacros.TryGetValue(name, out var value))
            {
                macros[name] = value;
            }
        }

        macros["ND_WARPS"] = NativeDecodeWarps.ToString(CultureInfo.InvariantCulture);
        if (DiagnosticSwitches.AttentionDecodePrefetch is { } prefetch)
        {
            macros["ND_PF"] = prefetch.ToString(CultureInfo.InvariantCulture);
        }

        if (NativeDecodeFp8(plan))
        {
            macros["ND_KVF8"] = Fp8KvForm(plan);
        }

        int shared = 0;
        if (plan.D > 128)
        {
            bool q8 = NativeWideDecodeQ8(plan);
            int stages = NativeWideDecodeStages(q8);
            macros["NWD_ST"] = stages.ToString(CultureInfo.InvariantCulture);
            if (q8)
            {
                macros["ND_KVQ8"] = "1";
            }

            shared = NativeWideDecodeSharedBytes(stages, q8);
        }

        return _compiler.CompileCuda("attn_decode_native.cu", "", "attn_decode_native", NativeDecodeWarps * 32, shared, _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
    }
}
