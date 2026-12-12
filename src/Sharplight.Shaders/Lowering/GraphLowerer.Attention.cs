using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Queries up to which decode attention splits the keys over several workgroups (flash decoding).</summary>
    private const long SplitMaxRows = 4;

    /// <summary><see cref="SplitMaxRows"/>, at least <see cref="InvariantRows"/>: row-invariant steps stay on the kernel of single rows.</summary>
    private long SplitRows => Math.Max(SplitMaxRows, InvariantRows);

    /// <summary>
    /// Query rows up to which <paramref name="plan"/> runs <c>main</c> with key splits: <see cref="SplitRows"/>, for bidirectional / cross attention
    /// <see cref="SplitMaxRows"/>, where their flash kernels take over (<see cref="FlashWhen"/>).
    /// </summary>
    private long SplitRowsOf(AttentionPlan plan) => plan.Full ? SplitMaxRows : SplitRows;

    /// <summary>Workgroups that key-split flash attention aims for (a few per compute unit on large GPUs).</summary>
    private const long FlashTargetWorkgroups = 768;

    /// <summary>Fewest keys per key range of bidirectional attention on <c>fe</c>'s encoder tiles (see <see cref="FlashKeySplits"/>).</summary>
    private const long EncoderRangeKeys = 256;

    /// <summary>Fixed cost of an encoder-tile <c>fe</c> workgroup in key tiles (<see cref="EncoderKeyRanges"/>).</summary>
    private const double EncoderTileOverhead = 2.0;

    /// <summary>Slowdown per further workgroup resident on the busiest compute unit (<see cref="EncoderKeyRanges"/>).</summary>
    private const double EncoderUnitLoad = 0.35;

    /// <summary>Cost in key tiles of a ranged workgroup's f32 partial rows (<see cref="EncoderKeyRanges"/>).</summary>
    private const double EncoderRangeStore = 0.024;

    /// <summary>Fixed cost of the combine launch in key tiles (<see cref="EncoderKeyRanges"/>).</summary>
    private const double EncoderCombineFixed = 0.84;

    /// <summary>Cost of the combine per query block in key tiles (<see cref="EncoderKeyRanges"/>).</summary>
    private const double EncoderCombineBlock = 0.035;

    /// <summary>Multi-sequence query rows (batched decode) up to which split-K decoding replaces the per-head kernel.</summary>
    private const long DecodeMaxSequenceRows = 64;

    /// <summary>
    /// Mixed multi-sequence steps (decode rows next to prompt chunks): runs of at least this many rows go to flash attention,
    /// shorter ones (decode rows, speculative verification rows) to split-K decoding.
    /// </summary>
    private const long MixedFlashMinRunRows = Runtime.CompileOptions.BatchInvariantFlashRunRows;

    /// <summary>
    /// Causal rows of one run from which flash attention takes the launch under the general rule (<see cref="FlashWhen"/>), in single-sequence
    /// compiles as in multi-sequence ones: a session's prompt of 5-7 rows ran flash attention while the one-slot multi-sequence decoder ran
    /// split-K decoding, so their logits differed on devices without a compute-unit count or with few units (llvmpipe, RADV iGPU, #885).
    /// </summary>
    private const long RunFlashRows = 8;

    /// <summary>
    /// Mean rows per run below which a multi-sequence step beyond the decode kernel's rows takes the mixed form (split-K decoding for
    /// the short runs, flash attention for the long ones; see <see cref="MixedAttention"/>). Flash attention gives each decode row
    /// a whole query tile per head group: RTX PRO 4500, Qwen3-8B-FP8, 64 decode rows next to 6 prompts of 250 rows, the flash launch
    /// alone took 266 µs per layer against 54 µs for the 6 prompts (benchmarks.md §90). The bound used to be 8 rows per run, so
    /// serving's mixed steps (tens of decode rows next to prompt chunks of hundreds) all ran flash.
    /// </summary>
    private const long MixedMaxMeanRunRows = 64;

    private BufferDecl? _attnScratch;

    /// <summary>
    /// Largest merged width (query heads per decode workgroup times DV) for which split-K decoding merges its partials in the last
    /// workgroup of each row. That workgroup merges its heads one after another, which at long contexts costs more than the
    /// combine launch it saves when the share is wide (RTX PRO 4500, decode at 4096 tokens: Gemma-3-1B, 4 x 256, -6 %; Qwen3-8B
    /// and Mistral-7B, 4 x 128, -1 %), while narrow ones gain (Qwen3-0.6B, 2 x 128: 1.48 -> 1.42 ms GPU per step at 16 tokens,
    /// unchanged at 4096; OLMoE, 1 x 128, +2.7 % at 4096). Where the hand-written CUDA decode kernel serves the shape, it wins over the fused
    /// combine and takes the rows instead (#679, see <see cref="FusedDecodeCombine"/>).
    /// </summary>
    private const long FusedDecodeCombineMaxWidth = 256;

    /// <summary>Split arrival counters of the decode kernel's fused combine (see <see cref="DecodeArrivals"/>).</summary>
    private BufferDecl? _decodeArrivals;

    /// <summary>Index of the runtime scalar holding the cache position of a stateful node.</summary>
    private int Slot(Node n) => _scalarSlots[n.Attributes.Get("offset", WellKnown.PastScalar)];

    /// <summary>Multi-sequence ops: cache rows per sequence slot (cache rows / attribute <c>slots</c>; 0 for a paged cache).</summary>
    private static long SlotContext(Node n, TensorRef cache)
    {
        if (n.Attributes.Get("block_size", 0L) > 0)
        {
            return 0;
        }

        long slots = n.Attributes.Get("slots", 1L);
        if (slots < 1 || cache.Shape[0] % slots != 0)
        {
            throw new NotSupportedException($"{n.Op.Name}: cache rows {cache.Shape[0]} not divisible by {slots} slots.");
        }

        return cache.Shape[0] / slots;
    }

    private TensorRef DenseInput(Value v, string name) => EnsureDense(Ref(v), name);

    /// <summary>
    /// The block table [slots, blocks per slot] of a paged multi-sequence op (input <paramref name="index"/>, attribute
    /// <c>block_size</c>), or null for a contiguous cache.
    /// </summary>
    private TensorRef? PageTable(Node n, int index)
        => n.Attributes.Get("block_size", 0L) > 0 && n.Inputs.Length > index ? DenseInput(n.Inputs[index], "kv-pages") : null;

    /// <summary>The PAGED / PAGE_BS / PAGE_MB kernel macros of a paged op (see common.slang).</summary>
    private static (string, object)[] PageMacros(Node n, TensorRef? pages)
        => [("PAGED", pages is not null), ("PAGE_BS", pages is null ? 1 : n.Attributes.Get("block_size", 0L)), ("PAGE_MB", pages is null ? 1 : pages.Shape[1])];

    /// <summary>
    /// Whether a KV-cache type is one of the quantized formats the attention kernels read as 32-value blocks: q8_0, q4_0, f8e4m3_b32 and
    /// f8e4m3 (one E4M3 code per value without a scale, read as 32-byte blocks with d = 1, #1956).
    /// </summary>
    internal static bool IsQuantizedKv(DataType type)
        => type == DataType.Q8_0 || type == DataType.Q4_0 || type == DataType.F8E4M3_B32 || type == DataType.F8E4M3;

    /// <summary>The <c>KV_FMT</c> / <c>DST_FMT</c> kernel id (the <c>FMT_*</c> ids of common.slang) of a KV-cache type.</summary>
    private static int KvFormat(DataType type) => s_weightFormats.TryGetValue(type, out int id) && (type == DataType.F32 || type == DataType.F16 || IsQuantizedKv(type))
        ? id
        : throw new NotSupportedException($"KV cache type {type}");

    private static KernelArg[] SeqArgs(params TensorRef?[] tables) => [.. tables.OfType<TensorRef>().Select(t => (KernelArg)Pointer(t))];

    /// <summary>Whether a CachedAttention node's window counts from each row's own position (<see cref="StandardOps.RowWindowAttribute"/>, ROW_WINDOW).</summary>
    private static bool RowWindow(Node n) => n.Op.Name == "CachedAttention" && n.Attributes.Get(StandardOps.RowWindowAttribute, false);

    /// <summary>
    /// The window that bounds a decode row's key span for the split plans (<see cref="DecodeAttentionPlan.SingleRange"/>), or 0: per-row windows
    /// (ROW_WINDOW) span the window plus the row's later rows of its run, so they have no such bound.
    /// </summary>
    private static long SplitWindow(AttentionPlan plan)
        => plan.Macros.ContainsKey("ROW_WINDOW") ? 0 : long.Parse(plan.Macros.GetValueOrDefault("WINDOW", "0"), CultureInfo.InvariantCulture);

    /// <summary>The present tables of <paramref name="tables"/> (kernel inputs to track).</summary>
    private static TensorRef[] PresentTables(params TensorRef?[] tables) => [.. tables.OfType<TensorRef>()];

    private void LowerCacheWrite(Node n)
    {
        if (_ropeQkv.TryGetValue(n, out var layer))
        {
            if (!LowerRopeQkv(layer.QueryRope, n, layer.ValueWrite))
            {
                LowerRope(layer.QueryRope);
                LowerRopeIntoCache(_absorbedRope[n.Inputs[1]], n);
                if (_absorbedNorms.GetValueOrDefault(layer.ValueWrite.Inputs[1]) is { } valueNorm)
                {
                    LowerNorm(valueNorm, mode: 0);
                }

                LowerPlainCacheWrite(layer.ValueWrite);
            }

            return;
        }

        if (_absorbedRope.TryGetValue(n.Inputs[1], out var rope))
        {
            LowerRopeIntoCache(rope, n);
            return;
        }

        LowerPlainCacheWrite(n);
    }

    /// <summary>
    /// An absorbed rope and its cache write outside a merged <c>rope_qkv</c> launch: rope_row stores into f16 / f32 caches; a quantized
    /// (f8e4m3_b32) cache gets the rotated rows from the rope, then cache_write_q.
    /// </summary>
    private void LowerRopeIntoCache(Node rope, Node cacheWrite)
    {
        if (IsQuantizedKv(cacheWrite.Inputs[0].Type))
        {
            LowerRope(rope);
            LowerPlainCacheWrite(cacheWrite);
            return;
        }

        LowerRope(rope, cacheWrite: cacheWrite);
    }

    /// <summary>A cache write of rows as they are (no rope): <c>cache_write</c>, or <c>cache_write_q</c> into a quantized cache.</summary>
    private void LowerPlainCacheWrite(Node n)
    {
        var state = Ref(n.Inputs[0]);
        var x = Ref(n.Inputs[1]);
        x = PrepareRows3(x, "cache", out long r1, out long s0, out long s1);
        long inner = x.Shape[^1];
        bool f16 = state.Type == DataType.F16;
        bool quantized = IsQuantizedKv(state.Type);
        if (!f16 && !quantized && state.Type != DataType.F32)
        {
            throw new NotSupportedException($"Cache type {state.Type}");
        }

        var seq = n.Inputs.Length > 2 ? DenseInput(n.Inputs[2], "seq-rows") : null;
        var pages = PageTable(n, 3);
        long compression = n.Attributes.Get("compression", 1L);
        if (compression > 1 && quantized)
        {
            throw new NotSupportedException("A compressed cache must be f32 or f16.");
        }

        var macros = Macros([("R1", r1), ("INNER", inner), ("S0", s0), ("S1", s1), ("DST_F16", f16), ("RT_N_PAST", seq is null ? Slot(n) : 0),
            ("MULTI_SEQ", seq is not null), ("SLOT_CTX", seq is null || compression > 1 ? 0 : SlotContext(n, state)), .. PageMacros(n, pages),
            ("KV_COMP", compression), ("COMP_SLOT_CTX", seq is null || compression == 1 ? 0 : SlotContext(n, state))]);
        macros["DST_FMT"] = KvFormat(state.Type).ToString(CultureInfo.InvariantCulture);
        var k = Lib("data.slang", quantized ? "cache_write_q" : "cache_write", macros);
        // The quantizing kernel writes one 32-value block per thread, an f16 cache with even rows one 32-bit word (two values, CW_WORDS, #2290).
        long perThread = quantized ? 32 : f16 && r1 * inner % 2 == 0 ? 2 : 1;
        var tx = x;
        var variant = Always(k, b => new Grid(Grid.Div(Rows(b, tx) * r1 * inner / perThread, 128)));
        if (_cacheStores.TryGetValue(n, out var store))
        {
            // #2426: the producing GEMM's store wrote these rows of the cache at the steps it served (SmallMatrixCacheStore), when the
            // rows read here are its output's (else its f32 rows stay and this launch runs at every step).
            var y = store.Copy.Y;
            if (x.Buffer == y.Buffer && x.ByteOffset == y.ByteOffset && x.Type == DataType.F32 && x.Symbol == y.Symbol && s0 == store.Copy.Columns
                && s1 == inner && r1 * inner == store.Copy.Columns && seq is null && pages is null && compression == 1 && f16 && _launchCondition is null)
            {
                store.Copy.Taken.Add((n, 1));
                variant = variant with { When = b => !(store.Copy.HalfOnly && store.Served(b)) };
            }
            else
            {
                store.Copy.Failed = true;
            }
        }

        Emit($"cache_write {state.Buffer.Name}", [n],
            [variant],
            [Pointer(x), Pointer(state), new PointerArg(_runtime, 0), .. SeqArgs(seq, pages), TokenArg(x),
             .. state.Type == DataType.F8E4M3 ? (KernelArg[])[new FloatArg(InverseKvScale(n.Inputs[0]))] : []],
            [x, .. PresentTables(seq, pages)], [state]);
    }

    private void LowerAttention(Node n)
    {
        var plan = PlanAttention(n);
        if (plan.Lookahead is not { } lookahead)
        {
            LowerAttentionPlan(plan);
            return;
        }

        // Rows that see later rows of their pass (Gemma 3's image rows): passes without them (the lookahead input bound to one entry: text
        // prompts, decode and verification steps) run the usual kernels; passes with them, which come once per image, the per-(head, query)
        // kernel with the per-row key limit. The usual kernels get the plan without the lookahead, so they are chosen exactly as for the
        // graph without media rows (#1258: with it Metal's fm was ruled out and every text prompt of Gemma 4 with a projector loaded ran
        // the per-(head, query) kernel in its sliding-window layers, ~1/3 slower prefill).
        string symbol = lookahead.Symbol ?? throw new NotSupportedException("CachedAttention: the lookahead input needs a symbolic length.");
        var outer = _launchCondition;
        try
        {
            _launchCondition = b => (outer is null || outer(b)) && b[symbol] <= 1;
            LowerAttentionPlan(plan.With(lookahead: null, plan.Macros));
            _launchCondition = b => (outer is null || outer(b)) && b[symbol] > 1;
            EmitLookaheadAttention(plan, lookahead);
        }
        finally
        {
            _launchCondition = outer;
        }
    }

    /// <summary>
    /// Attention of a pass with rows that look ahead (<c>LOOKAHEAD</c>: row t sees keys up to its position plus lookahead[t]; with a window and
    /// <c>lookahead_block</c> (<c>LOOK_BLOCK</c>) also the earlier rows of its block beyond the window). Flash attention where the plain pass would take it (the hand-written CUDA kernel, <c>fe</c> with
    /// <c>FE_CAUSAL</c> or <c>fa</c>, on Metal <c>fm</c> where <see cref="Frag8Flash"/> holds apart from the lookahead (#718: head sizes up to
    /// 512, where <c>fa</c>'s tiles do not fit), each with the per-row key limit; the block's key range ends at its last row's limit), else and for
    /// passes of few rows the per-(head, query) kernel, sliced like the scalar kernel's on devices with a submission budget. Split-K decoding
    /// and the mixed form (decode rows next to prompt chunks) have no lookahead: such steps run the flash kernel on every run, or the
    /// per-(head, query) kernel when the runs are short (see <see cref="FlashWhen"/>). <c>SHARPLIGHT_ATTN_LOOKAHEAD_FLASH=0</c> keeps
    /// every lookahead pass on the per-(head, query) kernel.
    /// </summary>
    private void EmitLookaheadAttention(AttentionPlan plan, TensorRef lookahead)
    {
        var q = plan.Q;
        var a = plan.Node.Attributes;
        var macros = new Dictionary<string, string>(plan.Macros) { ["LOOKAHEAD"] = "1" };
        if (a.Get("lookahead_block", false) && a.Get("window", 0) > 0)
        {
            macros["LOOK_BLOCK"] = "1";
        }

        var look = plan.With(plan.Lookahead, macros);
        bool form = DiagnosticSwitches.AttentionLookaheadFlash && plan.Selection is null && plan.Compressed is null && plan.RelativeBias is null
                    && plan.Sinks is not { Rank: 2 } && a.Get("chunk", 0) == 0 && MqaAttention(plan) is null;
        bool frag8 = form && Frag8Flash(look, lookahead: true);
        bool wide = form && !frag8 && !CanUseFlashAttention(look) && WideFlashAttention(look);
        bool flash = frag8 || (form && (wide || CanUseFlashAttention(look)));
        long maxRows = q.Symbol is null ? q.Shape[0] : Bound(Dim.Sym(q.Symbol));
        long sliceRows = SliceRows(look, flash, maxRows);
        var kernel = Lib("attention.slang", "main", macros);
        // fm's scratch (its f16 query copy, then its f16 copy of a quantized cache, converted first) before the variants that read its offsets.
        var lookPart = frag8 ? Frag8FlashQueryScratch(look, maxRows, null) : null;
        bool converted = false;
        if (frag8 && Frag8FlashKvScratch(look, lookPart) is { } kvPart)
        {
            lookPart = kvPart;
            converted = true;
            EmitFrag8KvConversion(look, lookPart, lookahead);
        }

        for (long firstRow = 0; firstRow < maxRows; firstRow += sliceRows)
        {
            long first = firstRow;
            var variants = new List<KernelVariant>();
            if (first == 0 && frag8)
            {
                if (converted)
                {
                    variants.Add(Frag8FlashVariant(look, Frag8ConvertWhen(look), macros, convert: true));
                }

                variants.Add(Frag8FlashVariant(look, FlashWhen(look), macros));
            }
            else if (first == 0 && flash)
            {
                bool native = NativeFlashAttention(look);
                if (native)
                {
                    variants.Add(NativeFlashVariant(look, FlashWhen(look), headBlocks: DiagnosticSwitches.NativeAttentionHeadGroups ?? plan.Runs is not null));
                }

                if (!wide || !native)
                {
                    variants.Add(FlashVariant(look, keySplits: 1));
                }
            }

            variants.Add(new KernelVariant(b => Rows(b, q) > first, kernel, b => Grid.Rows(plan.HQ, Math.Min(sliceRows, Rows(b, q) - first))));
            EmitAttentionLaunch(look, variants, lookPart ?? plan.Output, first, split: lookPart is not null, lookahead: lookahead, readsPart: converted);
        }
    }

    private void LowerAttentionPlan(AttentionPlan plan)
    {
        if (DisentangledFlash(plan))
        {
            EmitDisentangledFlashAttention(plan);
            return;
        }

        if (ShortContextDensePlan(plan) is { } dense)
        {
            // #2849: steps whose rows all see few positions run the selection's dense equivalent, the others the selection kernels.
            var outer = _launchCondition;
            _stepSymbols.Add(WellKnown.ShortContextStepSymbol);
            try
            {
                _launchCondition = b => (outer?.Invoke(b) ?? true) && b[WellKnown.ShortContextStepSymbol] != 0;
                LowerAttentionPlan(dense);
                _launchCondition = b => (outer?.Invoke(b) ?? true) && b[WellKnown.ShortContextStepSymbol] == 0;
                EmitSelectedAttention(plan);
            }
            finally
            {
                _launchCondition = outer;
            }

            return;
        }

        if (plan.Selection is not null || plan.Compressed is not null || plan.RelativeBias is not null || plan.Disentangled is not null || plan.Sinks is { Rank: 2 })
        {
            // The relative biases and per-row sinks are read by the per-(head, query) kernel only.
            EmitSelectedAttention(plan);
            return;
        }

        if (MqaAttention(plan) is { } mqa)
        {
            EmitMqaAttention(plan, mqa);
            return;
        }

        var q = plan.Q;
        var o = plan.Output;

        // Head sizes above the generated kernels' 256 (Gemma 4's 512) take flash attention only where the hand-written kernel or the
        // register-softmax fe with split head dimensions serves them; their other row counts keep the per-(head, query) kernel.
        bool wide = !CanUseFlashAttention(plan) && WideFlashAttention(plan);
        bool flash = wide || CanUseFlashAttention(plan) || Frag8Flash(plan);
        bool simtFlash = !flash && SimtEncoderFlash(plan);
        long maxRows = q.Symbol is null ? q.Shape[0] : Bound(Dim.Sym(q.Symbol));
        long sliceRows = SliceRows(plan, flash || simtFlash, maxRows);
        int slices = (int)((maxRows + sliceRows - 1) / sliceRows);

        // Few queries (decode): one workgroup per (head, query) leaves most of the GPU idle, so the keys are split
        // across several workgroups (flash decoding) and merged by a small combine kernel. Preferred: the GQA-grouped
        // split-K kernel with a run-time split count; otherwise SPLITS fixed key ranges per head.
        var decode = DecodeAttention(plan, flash, sliceRows);
        int splits = (int)Math.Clamp((256 + plan.HQ - 1) / plan.HQ, 1, 32);
        bool split = decode is null && (!plan.Full || SplitFullAttention(plan, maxRows)) && splits > 1 && DiagnosticSwitches.AttentionSplit;
        int keySplits = (flash || simtFlash) && slices == 1 && !wide ? FlashKeySplits(plan, maxRows) : 1;
        // Few-row bidirectional / cross attention may split keys both ways: main's ranges up to SplitMaxRows rows, the flash kernel's above
        // (one scratch buffer, each combine for its own rows).
        // Causal key ranges of the prompt rows (CausalKeyRanges) next to split-K decoding: one scratch for whichever of them a step runs.
        var part = decode is not null && keySplits > 1 ? AttentionScratch(Math.Max(DecodeScratch(plan, decode, maxRows).Shape[0] * 4, keySplits * maxRows * plan.HQ * (plan.DV + 2) * 4))
            : decode is not null ? DecodeScratch(plan, decode, maxRows)
            : split && keySplits > 1 ? AttentionScratch(Math.Max(SplitScratch(plan, splits).Shape[0] * 4, keySplits * maxRows * plan.HQ * (plan.DV + 2) * 4))
            : split ? SplitScratch(plan, splits)
            : keySplits > 1 ? AttentionScratch(keySplits * maxRows * plan.HQ * (plan.DV + 2) * 4) : o;
        // The tail split of the hand-written prefill kernel shares the scratch (one buffer, grown to the largest use) and the counters.
        bool nativeHeadGroups = DiagnosticSwitches.NativeAttentionHeadGroups ?? plan.Runs is not null;
        long tailTiles = flash && slices == 1 && keySplits == 1 && NativeFlashAttention(plan) ? NativeTailTiles(plan, nativeHeadGroups) : 0;
        if (tailTiles > 0)
        {
            bool scratch = decode is not null || split || keySplits > 1;
            part = AttentionScratch(Math.Max(scratch ? part.Shape[0] * 4 : 0, NativeTailScratchBytes(plan, tailTiles)));
        }

        // Steps of many sequences beyond the decode kernel's rows that are not long runs only (decode rows next to prompt
        // chunks): split-K decoding for the short runs, then flash attention for the long ones. Their decode rows' partials (#1762) go into
        // the scratch too (from its start: the combine merges them before the flash launch).
        long mixedParts = flash && slices == 1 && decode is not null ? MixedSplitParts(plan, decode, maxRows) : 0;
        if (mixedParts > 0)
        {
            part = AttentionScratch(Math.Max(ReferenceEquals(part, o) ? 0 : part.Shape[0] * 4, mixedParts * plan.HQ * (plan.DV + 4) * 4));
        }

        var mixed = flash && slices == 1 && decode is not null ? MixedAttention(plan, decode, mixedParts) : null;
        // The mixed form's flash half is fm where the hand-written kernel doesn't serve the plan (see MixedAttention); it reads the f16 copy too.
        var fmMixedWhen = mixed is not null && !NativeFlashAttention(plan) ? mixed.Value.Decode.When : null;

        // fm's f16 query copy (FM_TQD 2) goes into the same scratch behind the other uses (the split partials of a mixed step stay live across
        // the fm launch until their combine).
        bool fmScratch = false, fmConverted = false;
        if (flash && Frag8Flash(plan) && Frag8FlashQueryScratch(plan, maxRows, ReferenceEquals(part, o) ? null : part) is { } fmPart)
        {
            part = fmPart;
            fmScratch = true;
        }

        // ... and its f16 copy of a quantized cache behind that, converted before the attention launch.
        if (flash && Frag8Flash(plan) && Frag8FlashKvScratch(plan, ReferenceEquals(part, o) ? null : part) is { } kvPart)
        {
            part = kvPart;
            fmScratch = fmConverted = true;
            EmitFrag8KvConversion(plan, part, mixedWhen: fmMixedWhen);
        }

        // Split-K decoding merges the partials in the last workgroup of each row instead of a combine launch, where that
        // workgroup's share (its heads one after another) stays small; see FusedDecodeCombineMaxWidth.
        // A few-row form (DecodeAttentionPlan.FewRows) decides on its own heads per workgroup; both forms' launches share the counters.
        bool fusable = decode is not null && decode.Kernel == "decode" && (keySplits == 1 || CausalKeyRanges(plan) > 1) && !plan.Cross;
        bool Fused(DecodeAttentionPlan? form) => fusable && form is not null && FusedDecodeCombine(plan, long.Parse(form.Macros["HPW"], CultureInfo.InvariantCulture));
        var few = decode?.FewRows;
        bool decodeFused = decode is { PerRun: false } && Fused(decode), fewFused = Fused(few);
        long counters = Math.Max(decodeFused ? Math.Min(maxRows, decode!.MaxRows) * decode.Groups : 0, fewFused ? Math.Min(maxRows, few!.MaxRows) * few.Groups : 0);
        var arrivals = decodeFused || fewFused ? DecodeArrivals(Math.Max(counters, tailTiles > 0 ? NativeTailCounters(plan, tailTiles) : 0)) : null;
        var tailArrivals = tailTiles > 0 ? arrivals ?? DecodeArrivals(NativeTailCounters(plan, tailTiles)) : null;
        var splitMacros = new Dictionary<string, string>(plan.Macros) { ["SPLITS"] = splits.ToString(CultureInfo.InvariantCulture) };
        // #2370: the decode forms write the o projection's plain f16 rows (a launch of its own: one more pointer).
        var decodeHalf = PlanDecodeHalfOutput(plan, decode, decodeFused, fewFused, slices);

        if (mixed is not null)
        {
            EmitAttentionLaunch(plan, [mixed.Value.Decode], part, 0, true, runCount: mixed.Value.Combine is null ? null : plan.Runs);
            if (mixed.Value.Combine is { } mixedCombine)
            {
                EmitMixedDecodeCombine(plan, part, mixedCombine);
            }
        }

        var scalarKernel = Lib("attention.slang", "main", plan.Macros);
        AttentionSplitStore? combineCodes = null;
        var registerHalves = new List<DecodeHalfStore>();
        for (int slice = 0; slice < slices; slice++)
        {
            long firstRow = slice * sliceRows;
            var variants = new List<KernelVariant>();
            if (mixed is not null)
            {
                if (fmConverted && fmMixedWhen is not null)
                {
                    // Its converted form first, for steps whose long runs fit the copy (#1218).
                    var mix = new Dictionary<string, string>(plan.Macros) { ["MIX_RUN"] = MixedFlashMinRunRows.ToString(CultureInfo.InvariantCulture) };
                    variants.Add(SkipWithoutLongRuns(Frag8FlashVariant(plan, Frag8MixedConvertWhen(plan, fmMixedWhen), mix, convert: true), q, plan.Runs!));
                }

                variants.Add(mixed.Value.Flash);
            }

            if (slice == 0 && few is not null)
            {
                variants.Add(DecodeVariant(plan, few, fewFused));
            }

            if (slice == 0 && decode is { PerRun: false })
            {
                variants.Add(DecodeVariant(plan, decode, decodeFused));
            }

            if (slice == 0 && split)
            {
                long splitRows = SplitRowsOf(plan);
                // `main` with SPLITS keeps its rows on grid y unfolded (z = the key ranges): only few rows take it (#2472).
                Debug.Assert(splitRows <= Grid.RowFold, "SPLITS rows past the grid's y limit");
                variants.Add(new KernelVariant(b => Rows(b, q) <= splitRows, Lib("attention.slang", "main", splitMacros),
                    b => new Grid((uint)plan.HQ, (uint)Rows(b, q), (uint)splits)));
            }

            KernelVariant? flashVariant = null;
            var nativeVariants = new Dictionary<KernelVariant, Func<KernelVariant>>(ReferenceEqualityComparer.Instance);
            // The FN_F4OUT forms of the native variants and of their FN_Q16 twins, by kernel (#1276, PlanAttentionFp4).
            var fp4Forms = new Dictionary<CompiledKernel, Func<KernelVariant>>(ReferenceEqualityComparer.Instance);
            // #1480: their forms with an epilogue's macros (the output gate, PlanAttentionGate), by kernel.
            var gateForms = new Dictionary<CompiledKernel, Func<IReadOnlyDictionary<string, string>, KernelVariant>>(ReferenceEqualityComparer.Instance);
            // #2426: the FMR_OH forms (by mode) of fm's register variants over an f16 cache and of their FMR_QH twins, by kernel.
            var registerHalfForms = new Dictionary<CompiledKernel, Func<int, KernelVariant>>(ReferenceEqualityComparer.Instance);
            if (slice == 0 && flash)
            {
                bool native = keySplits == 1 && NativeFlashAttention(plan);
                if (native && tailTiles > 0)
                {
                    var tail = NativeTailVariant(plan, FlashWhen(plan), tailTiles);
                    fp4Forms[tail.Kernel] = () => NativeTailVariant(plan, FlashWhen(plan), tailTiles, fp4Out: true);
                    gateForms[tail.Kernel] = m => NativeTailVariant(plan, FlashWhen(plan), tailTiles, epilogue: m);
                    nativeVariants[tail] = () =>
                    {
                        var twin = NativeTailVariant(plan, FlashWhen(plan), tailTiles, queryHalf: true);
                        fp4Forms[twin.Kernel] = () => NativeTailVariant(plan, FlashWhen(plan), tailTiles, queryHalf: true, fp4Out: true);
                        gateForms[twin.Kernel] = m => NativeTailVariant(plan, FlashWhen(plan), tailTiles, queryHalf: true, epilogue: m);
                        return twin;
                    };
                    variants.Add(tail);
                }

                if (native)
                {
                    var plain = NativeFlashVariant(plan, FlashWhen(plan), headBlocks: nativeHeadGroups);
                    fp4Forms[plain.Kernel] = () => NativeFlashVariant(plan, FlashWhen(plan), headBlocks: nativeHeadGroups, fp4Out: true);
                    gateForms[plain.Kernel] = m => NativeFlashVariant(plan, FlashWhen(plan), headBlocks: nativeHeadGroups, epilogue: m);
                    nativeVariants[plain] = () =>
                    {
                        var twin = NativeFlashVariant(plan, FlashWhen(plan), headBlocks: nativeHeadGroups, queryHalf: true);
                        fp4Forms[twin.Kernel] = () => NativeFlashVariant(plan, FlashWhen(plan), headBlocks: nativeHeadGroups, queryHalf: true, fp4Out: true);
                        gateForms[twin.Kernel] = m => NativeFlashVariant(plan, FlashWhen(plan), headBlocks: nativeHeadGroups, queryHalf: true, epilogue: m);
                        return twin;
                    };
                    variants.Add(plain);
                }

                if (fmConverted)
                {
                    if (Frag8RegisterVariant(plan, Frag8ConvertWhen(plan), plan.Macros, convert: true) is { } registerConverted)
                    {
                        // #2426: its twin reading the f16 query words the rope stores (AddQueryHalfVariants below).
                        nativeVariants[registerConverted] = () => Frag8RegisterVariant(plan, Frag8ConvertWhen(plan), WithMacros(plan.Macros, ("FMR_QH", 1)), convert: true)!;
                        variants.Add(registerConverted);
                    }

                    variants.Add(Frag8FlashVariant(plan, Frag8ConvertWhen(plan), plan.Macros, convert: true));
                }

                if (!wide || !native)
                {
                    if (Frag8Flash(plan) && Frag8RegisterVariant(plan, FlashWhen(plan), plan.Macros) is { } registerVariant)
                    {
                        // #2426: its twin reading the f16 query words the rope stores (AddQueryHalfVariants below), and the forms of
                        // both that store the o projection's f16 rows (PlanFrag8HalfOutput).
                        registerHalfForms[registerVariant.Kernel] = mode => Frag8RegisterVariant(plan, FlashWhen(plan), WithMacros(plan.Macros, ("FMR_OH", mode)))!;
                        nativeVariants[registerVariant] = () =>
                        {
                            var twin = Frag8RegisterVariant(plan, FlashWhen(plan), WithMacros(plan.Macros, ("FMR_QH", 1)))!;
                            registerHalfForms[twin.Kernel] = mode => Frag8RegisterVariant(plan, FlashWhen(plan), WithMacros(plan.Macros, ("FMR_QH", 1), ("FMR_OH", mode)))!;
                            return twin;
                        };
                        variants.Add(registerVariant);
                    }

                    flashVariant = FlashVariant(plan, keySplits);
                    variants.Add(flashVariant);
                }
            }

            if (slice == 0 && simtFlash)
            {
                variants.Add(SimtFlashVariant(plan, keySplits));
            }

            if (slices == 1)
            {
                variants.Add(Always(scalarKernel, b => Grid.Rows(plan.HQ, Rows(b, q))));
            }
            else
            {
                variants.Add(new KernelVariant(b => Rows(b, q) > firstRow, scalarKernel,
                    b => Grid.Rows(plan.HQ, Math.Min(sliceRows, Rows(b, q) - firstRow))));
            }

            AttentionFp4Store? fp4 = null;
            AttentionGateStore? gate = null;
            if (slices == 1)
            {
                // #1571: the f16 query rows rope_qkv stores at the steps this launch runs attn_prefill_native.cu (not with the mixed step's decode launch).
                // #2426: or those the rope stores at the steps this launch runs fm's register form.
                variants = AddQueryHalfVariants(plan, variants, [.. nativeVariants.Keys], v => nativeVariants[v](), mixed?.Decode.When);
                // #1276: the o projection's FP4 rows from the native variants' FN_F4OUT forms, in a launch of their own.
                (variants, fp4) = PlanAttentionFp4(plan, variants, fp4Forms, mixed?.Decode.When);
                if (fp4 is null)
                {
                    // #1480: the output gate's product (f32 or E4M3 rows) from the native variants' FN_GATE forms, in launches of their own.
                    (variants, gate) = PlanAttentionGate(plan, variants, gateForms, mixed?.Decode.When);
                }
            }

            // #1720: fe reads the queries from the fused projection's f16 copy (a launch of its own: the query pointer differs), when the
            // launch selects fe exactly at FlashWhen's steps (only the few-row main forms and the scalar kernel beside it).
            AttentionPlan? queryHalf = null;
            Func<Bindings, bool>? queryWhen = null;
            if (slices == 1 && fp4 is null && gate is null && decode is null && mixed is null && tailTiles == 0 && !fmScratch && flashVariant is { Kernel.EntryPoint: "fe" } fe
                && variants.Count >= 2 && variants[^2] == fe && variants.Take(variants.Count - 2).All(v => v.Kernel.EntryPoint == "main"))
            {
                queryHalf = QueryHalfPlan(plan);
                queryWhen = fe.When;
            }

            // #1712: fe writes the o projection's split rows (a launch of its own: the rows' pointer is one more parameter).
            AttentionSplitStore? splitOut = null;
            if (slices == 1 && fp4 is null && gate is null && decode is null && mixed is null && tailTiles == 0 && !fmScratch)
            {
                (variants, splitOut) = PlanAttentionSplitOutput(plan, variants, flashVariant, keySplits);
                if (splitOut is null)
                {
                    // #1715: or the codes of the static quantization reading the output, as the int8 GEMM's integer q8_1 rows.
                    (variants, splitOut) = PlanAttentionQ8Output(plan, variants, flashVariant, keySplits);
                    if (splitOut is { InCombine: true })
                    {
                        // #1741: the combine below writes the codes (key ranges); fe's launch stays as it is.
                        combineCodes = splitOut;
                        splitOut = null;
                    }
                    else if (splitOut is null)
                    {
                        // #1748: or the plain f16 rows of an f16 tensor-core o projection.
                        (variants, splitOut) = PlanAttentionHalfOutput(plan, variants, flashVariant, keySplits);
                    }
                }
            }

            // #1813: fa in one key range writes the o projection's row-ranged f16 input itself (a launch of its own: two more pointers).
            (List<KernelVariant> Variants, (TensorRef Half, TensorRef Rows, TensorRef Flags, Func<long, bool> Written) Copy)? halfOut = null;
            if (slices == 1 && fp4 is null && gate is null && decode is null && mixed is null && tailTiles == 0 && !fmScratch && splitOut is null && combineCodes is null
                && queryHalf is null)
            {
                (variants, halfOut) = PlanFlashHalfCopy(plan, variants, flashVariant, keySplits);
            }

            // #2426: fm's register form writes the o projection's plain f16 rows (a launch of its own: one more pointer).
            DecodeHalfStore? registerHalf = null;
            if (slices == 1 && decodeHalf is null && fp4 is null && gate is null && splitOut is null && combineCodes is null && queryHalf is null && halfOut is null)
            {
                (variants, registerHalf) = PlanFrag8HalfOutput(plan, variants, registerHalfForms);
            }

            bool splitLaunch = split || decode is not null || keySplits > 1 || tailTiles > 0 || fmScratch;
            var launchArrivals = slice == 0 ? tailArrivals ?? arrivals : null;
            var queryForms = queryHalf is null ? null : QueryHalfForms(plan, queryHalf, queryWhen!, keySplits, ref variants, splitOut);
            if (decodeHalf is not null)
            {
                var stores = decodeHalf.Stores;
                variants = [.. variants.Select(v => v with { When = b => v.When(b) && !stores(b) })];
            }

            EmitAttentionLaunch(plan, variants, part, firstRow, splitLaunch, launchArrivals, readsPart: fmConverted);
            if (decodeHalf is not null)
            {
                EmitAttentionLaunch(plan, decodeHalf.Variants, part, firstRow, splitLaunch, launchArrivals, splitRows: decodeHalf.Copy);
            }

            if (registerHalf is not null)
            {
                EmitAttentionLaunch(plan, registerHalf.Variants, part, firstRow, splitLaunch, launchArrivals, readsPart: fmConverted, splitRows: registerHalf.Copy);
                registerHalves.Add(registerHalf);
            }

            if (queryForms is not null)
            {
                EmitAttentionLaunch(queryHalf!, queryForms.Value.Plain, part, firstRow, splitLaunch, launchArrivals);
            }

            if (splitOut is not null)
            {
                EmitAttentionLaunch(plan, queryForms?.SplitOut ?? splitOut.Variants, part, firstRow, splitLaunch, splitRows: splitOut.Copy, codeScale: splitOut.CodeScale);
                if (queryForms is not null)
                {
                    EmitAttentionLaunch(queryHalf!, queryForms.Value.SplitOutHalf!, part, firstRow, splitLaunch, splitRows: splitOut.Copy, codeScale: splitOut.CodeScale);
                }
            }

            if (halfOut is { } ho)
            {
                var copy = ho.Copy;
                var stores = ho.Variants[0].When;
                var storesAll = ho.Variants[1].When;
                EmitAttentionLaunch(plan, ho.Variants, part, firstRow, splitLaunch, halfOut: (copy.Half, copy.Flags));
                EmitRangeFixup($"attention {plan.Node.Output.Name}", [plan.Node], copy.Rows, copy.Half, copy.Flags, plan.HQ * plan.DV, b => Rows(b, q),
                    TokenArg(q), b => stores(b) || storesAll(b), fromHalf: true);
            }

            if (fp4 is not null)
            {
                EmitAttentionFp4(plan, fp4, part, splitLaunch, slice == 0 ? tailArrivals ?? arrivals : null);
            }

            if (gate is not null)
            {
                EmitAttentionGate(plan, gate, part, splitLaunch, slice == 0 ? tailArrivals ?? arrivals : null);
            }
        }

        if (keySplits > 1)
        {
            // Only after the flash variant: the decode and mixed variants come first in the launch, and their rows leave other partials.
            // The mixed flash variant takes the same key ranges (see MixedAttention), merged by a combine that skips the decode rows.
            var flashWhen = FlashWhen(plan);
            var mixedWhen = mixed?.Decode.When;
            EmitFlashCombine(plan, part, keySplits,
                b => flashWhen(b) && (decode is null || !decode.When(b)) && (mixedWhen is null || !mixedWhen(b)), mixedWhen,
                decode is null && mixed is null && plan.Runs is null ? FlashRowsWhen(plan) : null, combineCodes);
            if (split)
            {
                EmitAttentionCombine(plan, part, splitMacros);
            }
            else if (decode is not null)
            {
                EmitDecodeCombines(plan, part, decode, decodeFused, fewFused, decodeHalf);
            }
        }
        else if (decode is not null && (!decodeFused || (few is not null && !fewFused)))
        {
            EmitDecodeCombines(plan, part, decode, decodeFused, fewFused, decodeHalf);
        }
        else if (split)
        {
            EmitAttentionCombine(plan, part, splitMacros);
        }

        if (decodeHalf is not null)
        {
            EmitDecodeHalfConversion(plan, decodeHalf);
        }

        foreach (var registerHalf in registerHalves)
        {
            // #2426: the steps of the copy that another form than fm's register form ran (several runs, the mixed form).
            EmitDecodeHalfConversion(plan, registerHalf);
        }
    }

    /// <summary>
    /// Resolves the operands of an Attention / CachedAttention node and builds the kernel macros. Bidirectional attention reads
    /// f32 K / V with wider row strides (e.g. slices of a fused Q / K / V projection) in place when the kernels that serve it
    /// (the encoder flash kernel) takes strided rows; otherwise they are copied to dense rows.
    /// </summary>
    private AttentionPlan PlanAttention(Node n)
    {
        // "Attention": bidirectional self-attention over K/V given as plain tensors (vision encoders), every query sees all T keys.
        bool full = n.Op.Name == "Attention";
        var q = Ref(n.Inputs[0]);
        var k = Ref(n.Inputs[1]);
        var v = Ref(n.Inputs[2]);
        if (q.Rank != 3 || q.Strides[2] != 1)
        {
            q = DenseTemp(q, "attn-q");
        }

        if (full)
        {
            // K / V columns of a fused Q / K / V projection stored as f16 rows by its GEMM (#1705): read as an f16 cache.
            (k, v) = KvHalfViews(n, q, k, v);
        }

        bool stridedKv = full && DiagnosticSwitches.AttentionStridedKv && StridedKvReadable(k) && StridedKvReadable(v);
        if (full && !stridedKv)
        {
            (k, v) = FullAttentionKv(k, v);
        }

        var output = Produce(n.Output);
        bool hasSinks = !full && n.Attributes.Get("sinks", false);
        bool hasSelection = !full && n.Attributes.Get("selection", false);
        long compression = full ? 1 : n.Attributes.Get("compression", 1L);
        bool hasCompressed = !full && n.Attributes.Has("compression");
        // inputs: q, k, v, [sinks], [compressed cache], [selection], [relative bias], [lookahead], [rows, runs, [block table]]
        int sinksInputs = (hasSinks ? 1 : 0) + (hasCompressed ? 1 : 0) + (hasSelection ? 1 : 0);
        // attention sinks f32, [HQ] or one logit per query row and head [T, HQ]
        TensorRef? sinks = !hasSinks ? null : n.Inputs[3].Rank == 2 ? DenseInput(n.Inputs[3], "attn-sinks") : Ref(n.Inputs[3]);
        TensorRef? compressed = hasCompressed ? Ref(n.Inputs[hasSinks ? 4 : 3]) : null;   // compressed cache [entries, HKV, VRS]
        TensorRef? selection = hasSelection ? DenseInput(n.Inputs[2 + sinksInputs], "attn-selection") : null;   // sparse attention: [T, K] or [T, Hs, K] key positions
        // inputs after the selection: [relative bias [T, HQ, E]], then the multi-sequence tables
        int relativeExtent = full ? 0 : n.Attributes.Get("relative_bias", 0);
        TensorRef? relativeBias = relativeExtent > 0 ? DenseInput(n.Inputs[3 + sinksInputs], "attn-relative-bias") : null;
        var positionBias = PositionBiasTable(n);
        sinksInputs += relativeBias is null ? 0 : 1;
        // then [lookahead i32 [A]] (rows of the pass each row also sees after its own)
        TensorRef? lookahead = !full && n.Attributes.Get("lookahead", false) ? DenseInput(n.Inputs[3 + sinksInputs], "attn-lookahead") : null;
        sinksInputs += lookahead is null ? 0 : 1;
        long HQ = q.Shape[1];
        long D = q.Shape[2];
        long HKV = k.Shape[1];
        long valueRowStride = v.Shape[2];
        long DV = n.Attributes.Get("v_dims", 0L) is > 0 and var valueDims ? valueDims : valueRowStride;   // v_dims: values are a row prefix
        if (k.Type != v.Type)
        {
            throw new NotSupportedException("K and V caches must have the same type.");
        }

        int window = n.Attributes.Get("window", 0);
        float softcap = n.Attributes.Get("softcap", 0f);
        TensorRef? seq = null;
        TensorRef? runs = null;
        TensorRef? spans = null;
        TensorRef? mask = null;
        TensorRef? pages = null;
        bool causal = full && n.Attributes.Get("causal", false);
        // "Attention" with a disentangled relative bias (DeBERTa): the bias is the last input, the column table a constant buffer.
        long[]? disentangledIndex = full ? DisentangledAttention.Index(n) : null;
        TensorRef? disentangled = disentangledIndex is null ? null : DenseInput(n.Inputs[^1], "attn-disentangled");
        TensorRef? disentangledTable = disentangledIndex is null ? null : DisentangledTable(n, disentangledIndex);
        if (full && DisentangledAttention.LeadingInputs(n) > 3)
        {
            if (n.Inputs[3].Type == DataType.I32)
            {
                spans = DenseInput(n.Inputs[3], "attn-spans");
            }
            else
            {
                mask = DenseInput(n.Inputs[3], "attn-mask");
            }
        }

        // Batched form: equal-length sequences attend within themselves (query rows / SEQ_ROWS sequences).
        long sequenceRows = full ? BatchedAttention.SequenceRows(n) : 0;
        long sequenceKeys = sequenceRows > 0 ? BatchedAttention.SequenceKeys(n) : 0;

        // Cross-attention (keys of another sequence, e.g. an encoder's output): the kernels take the key count as a parameter.
        bool cross = full && spans is null && sequenceRows == 0 && n.Inputs[0].Shape[0] != n.Inputs[1].Shape[0];

        if (!full && n.Inputs.Length > 3 + sinksInputs)
        {
            seq = DenseInput(n.Inputs[3 + sinksInputs], "seq-rows");
            runs = n.Inputs.Length > 4 + sinksInputs
                ? DenseInput(n.Inputs[4 + sinksInputs], "seq-runs")
                : throw new NotSupportedException("Multi-sequence attention needs the runs table.");
            pages = PageTable(n, 5 + sinksInputs);
        }

        if (!full && RowWindow(n) && seq is null)
        {
            throw new NotSupportedException("CachedAttention row_window needs the multi-sequence form.");
        }

        if (!full && !n.Attributes.Get("causal", true) && seq is null)
        {
            // Bidirectional cached attention reaches the kernels through the multi-sequence run-end rows table only.
            throw new NotSupportedException("Bidirectional cached attention (causal false) needs the multi-sequence form.");
        }

        var macros = Macros(
            [.. PageMacros(n, pages),
            ("MULTI_SEQ", seq is not null), ("SLOT_CTX", seq is null ? 0 : SlotContext(n, k)), ("HQ", HQ), ("HKV", HKV), ("D", D), ("DV", DV), ("VRS", valueRowStride),
            ("QS0", q.Strides[0]), ("QS1", q.Strides[1]), ("SCALE", n.Attributes.Get("scale", 1f)), ("KV_F16", k.Type == DataType.F16), ("KV_FMT", KvFormat(k.Type)),
            ("FULL_ATTN", full), ("RT_N_PAST", full || seq is not null ? 0 : Slot(n)), ("WINDOW", window), ("CHUNK", n.Attributes.Get("chunk", 0)),
            ("HAS_SOFTCAP", softcap > 0), ("SOFTCAP", softcap > 0 ? softcap : 1f), ("HAS_SINKS", sinks is not null), ("SINK_ROWS", sinks is { Rank: 2 }),
            ("SPANS", spans is not null), ("SPAN_PREFIX", spans is not null && PrefixSpans.Has(n)), ("CAUSAL", causal), ("CROSS_ATTN", cross), ("SELECTED", selection?.Shape[^1] ?? 0), ("SEL_HEADS", selection is { Shape.Length: 3 } ? selection.Shape[1] : 1),
            ("SEQ_ROWS", sequenceRows), ("SEQ_KEYS", sequenceKeys), ("HAS_MASK", mask is not null), ("MASK_PER_ROW", mask is not null && n.Inputs[3].Rank == 2),
            ("MASK_SEQ", mask is not null && BatchedAttention.HasSequenceMask(n)), ("MASK_HEADS", mask is not null && BatchedAttention.HasHeadMask(n)),
            .. AlibiMacros(n), ("REL_BIAS", relativeExtent), ("DIS_BIAS", disentangled is null ? 0 : disentangled.Shape[2] / 2),
            ("DIS_RANGE", disentangledIndex is null ? 0 : (disentangledIndex.Length - 1) / 2),
            ("COMP_ATTN", compressed is not null), ("KV_COMP", compression), ("COMP_SLOT_CTX", seq is null || compressed is null ? 0 : SlotContext(n, compressed)),
            .. RowWindow(n) && seq is not null ? [("ROW_WINDOW", (object)true)] : Array.Empty<(string, object)>()]);
        if (compressed is not null && compressed.Type != k.Type)
        {
            throw new NotSupportedException("The compressed cache must have the key cache's type.");
        }

        if (stridedKv)
        {
            macros["KV_KS0"] = k.Strides[0].ToString(CultureInfo.InvariantCulture);
            macros["KV_KS1"] = k.Strides[1].ToString(CultureInfo.InvariantCulture);
            macros["KV_VS0"] = v.Strides[0].ToString(CultureInfo.InvariantCulture);
            macros["KV_VS1"] = v.Strides[1].ToString(CultureInfo.InvariantCulture);
        }

        AttentionPlan Build() => new AttentionPlan
        {
            Node = n,
            Full = full,
            Q = q,
            K = k,
            V = v,
            Output = output,
            Sinks = sinks,
            Seq = seq,
            Runs = runs,
            Pages = pages,
            Spans = spans,
            Mask = mask,
            SequenceRows = sequenceRows,
            Selection = selection,
            RelativeBias = relativeBias,
            PositionBias = positionBias,
            Disentangled = disentangled,
            DisentangledIndex = disentangledTable,
            Compressed = compressed,
            Lookahead = lookahead,
            Cross = cross,
            HQ = HQ,
            HKV = HKV,
            D = D,
            DV = DV,
            Macros = macros,
        };
        var plan = Build();
        if (stridedKv && (!CanUseFlashAttention(plan) || !(EncoderFlash(plan) || StridedFlashTiles(plan)) || MqaAttention(plan) is not null))
        {
            // Another kernel serves this attention: dense K / V rows (the plan's other operands are unchanged).
            (k, v) = FullAttentionKv(k, v);
            foreach (var key in (string[])["KV_KS0", "KV_KS1", "KV_VS0", "KV_VS1"])
            {
                macros.Remove(key);
            }

            plan = Build();
        }

        return plan;
    }

    /// <summary>
    /// True when bidirectional attention's flash kernel is <c>fa</c> reading strided K / V rows in place (<c>KV_STRIDED</c>, #1797):
    /// devices with 8x8 fragments only (<see cref="SmallFragments"/>: Metal, where <c>fe</c> does not run), so the K / V slices of a fused
    /// projection (or its f16 K / V copy, <see cref="ProducerKvHalfCopy"/>) need no dense copy; <c>SHARPLIGHT_ATTN_FA_STRIDED_KV=0</c>
    /// keeps the copies.
    /// </summary>
    private bool StridedFlashTiles(AttentionPlan plan)
        => StridedKvFlash && plan.Full && (!Frag8Flash(plan) || Frag8FullFlash(plan)) && !CausalFlash(plan);

    /// <summary>True when bidirectional attention's <c>fa</c> may read strided K / V rows (<see cref="StridedFlashTiles"/>; the device and switches only).</summary>
    private bool StridedKvFlash => DiagnosticSwitches.AttentionFlashStridedKv && DiagnosticSwitches.AttentionStridedKv && SmallFragments;

    /// <summary>
    /// Dense K / V rows for bidirectional / cross attention: f16 K and V stay f16 (made dense where strided), as the kernels read any KV_FMT
    /// (an encoder-decoder's cached cross-attention states, #1419); anything else becomes dense f32.
    /// </summary>
    private (TensorRef K, TensorRef V) FullAttentionKv(TensorRef k, TensorRef v)
        => k.Type == DataType.F16 && v.Type == DataType.F16
            ? (EnsureDense(k, "attn-k"), EnsureDense(v, "attn-v"))
            : (AsDenseF32(k, "attn-k"), AsDenseF32(v, "attn-v"));

    /// <summary>
    /// True when the strided-K/V kernels can read <paramref name="t"/> in place: f32 or f16 (#1705, <see cref="KvHalfViews"/>) [T, H, D]
    /// with unit element stride, row and head strides in 8-value groups and 16-byte alignment.
    /// </summary>
    private static bool StridedKvReadable(TensorRef t)
        => t.Rank == 3 && (t.Type == DataType.F32 || t.Type == DataType.F16) && t.Strides[2] == 1 && t.Strides[1] % 8 == 0 && t.Strides[0] % 8 == 0 && t.ByteOffset % 16 == 0
           && t.Shape[2] % 8 == 0;

    /// <summary>
    /// The HAS_ALIBI / ALIBI_SLOPES and HAS_POS_BIAS / POS_BIAS_RANGE kernel macros of an attention node: its <c>alibi_slopes</c> become a
    /// constant array of the kernel (round-trip float literals, one per head), its <c>position_bias</c> table the buffer of
    /// <see cref="PositionBiasTable"/>.
    /// </summary>
    private static (string, object)[] AlibiMacros(Node n)
    {
        (string, object)[] positionBias = n.Attributes.Get<float[]?>("position_bias", null) is not null
            ? [("HAS_POS_BIAS", true), ("POS_BIAS_RANGE", n.Attributes.Get("position_bias_range", 0))]
            : [("HAS_POS_BIAS", false)];
        if (n.Attributes.Get<float[]?>("alibi_slopes", null) is not { } slopes)
        {
            return [("HAS_ALIBI", false), .. positionBias];
        }

        return [("HAS_ALIBI", true), ("ALIBI_SLOPES", Literals(slopes)), .. positionBias];
    }

    /// <summary>
    /// The <c>position_bias</c> table of an attention node ([HQ, 2R + 1] f32, <c>p.posb</c>) as a read-only device buffer uploaded with the
    /// weights, or null without one. Not a constant array of the kernel: NVIDIA's Vulkan compiler copies a dynamically indexed constant
    /// array into every thread's local memory (16 KB per thread for T5-large's 16 heads x 257 distances), and kernels with that much
    /// local memory corrupted other allocations and lost the device (#88).
    /// </summary>
    private TensorRef? PositionBiasTable(Node n)
    {
        if (n.Attributes.Get<float[]?>("position_bias", null) is not { } table)
        {
            return null;
        }

        byte[] bytes = MemoryMarshal.AsBytes(table.AsSpan()).ToArray();
        var buffer = NewBuffer(BufferKind.Weight, $"const:position-bias {n.Output.Name}", bytes.Length, init: bytes);
        return new TensorRef(buffer, 0, DataType.F32, [table.Length], [1], null);
    }

    /// <summary>
    /// The column table of a disentangled relative bias (i32 [2R + 1], <c>p.disi</c>) as a read-only device buffer uploaded with the weights
    /// (a buffer for the reason given at <see cref="PositionBiasTable"/>).
    /// </summary>
    private TensorRef DisentangledTable(Node n, long[] index)
    {
        var columns = index.Select(c => checked((int)c)).ToArray();
        byte[] bytes = MemoryMarshal.AsBytes(columns.AsSpan()).ToArray();
        var buffer = NewBuffer(BufferKind.Weight, $"const:disentangled-index {n.Output.Name}", bytes.Length, init: bytes);
        return new TensorRef(buffer, 0, DataType.I32, [columns.Length], [1], null);
    }

    /// <summary>A Slang initializer list of round-trip float literals.</summary>
    private static string Literals(float[] values) => "{ " + string.Join(", ", values.Select(s => F(s) + "f")) + " }";   // "4.0f": "4f" is no float literal

    /// <summary>The shared f32 scratch buffer of split attention, grown to at least <paramref name="bytes"/>.</summary>
    private TensorRef AttentionScratch(long bytes)
    {
        _attnScratch ??= NewBuffer(BufferKind.Activations, "attn-split", 0);
        _attnScratch.Bytes = Math.Max(_attnScratch.Bytes, bytes);
        return new TensorRef(_attnScratch, 0, DataType.F32, [bytes / 4], [1], null);
    }

    /// <summary>
    /// Whether bidirectional or cross attention (<see cref="AttentionPlan.Full"/>) of a few query rows splits its keys over several
    /// workgroups like decode attention (<c>main</c> with SPLITS, then <c>combine</c>): a speech decoder's step (one query row per head
    /// against Whisper's 1500 encoder rows) otherwise runs one workgroup per head, 20 for large-v3-turbo, 0.35 ms per layer and step on the
    /// Apple M6 (#939). Only plans whose key range <c>main</c> derives per row (no selection or compressed cache), with batches that can be
    /// that small; <c>SHARPLIGHT_ATTN_SPLIT_FULL=0</c> turns it off.
    /// </summary>
    private bool SplitFullAttention(AttentionPlan plan, long maxRows)
        => DiagnosticSwitches.AttentionSplitFull && plan.Selection is null && plan.Compressed is null && (plan.Q.Symbol is not null || maxRows <= SplitRowsOf(plan));

    /// <summary>Scratch for the partial results of split-key decode attention: (max, sum, accumulator) per split.</summary>
    private TensorRef SplitScratch(AttentionPlan plan, int splits)
    {
        long rowsMax = plan.Q.Shape[0];
        long bytes = splits * Math.Min(rowsMax, SplitRowsOf(plan)) * plan.HQ * (plan.DV + 2) * 4;
        return AttentionScratch(bytes);
    }

    /// <summary>
    /// True when causal attention with padded head sizes above 256, which <c>fa</c> does not take, has a flash kernel: the hand-written
    /// one (<see cref="NativeFlashAttention"/>, warp pairs splitting the head dimensions) or the register-softmax <c>fe</c> with split
    /// head dimensions (<see cref="CausalWideFlash"/>).
    /// </summary>
    private bool WideFlashAttention(AttentionPlan plan)
        => !plan.Full && plan.Node.Attributes.Get("causal", true) && (NativeFlashAttention(plan) || CausalWideFlash(plan));

    /// <summary>True when <c>fe</c> serves causal attention with padded head sizes above 256 (register softmax, <c>FE_DS</c> = 2).</summary>
    private bool CausalWideFlash(AttentionPlan plan)
        => CausalFlash(plan) && RegisterSoftmax(plan) && FeDimensionSplit(plan) > 1 && _opt.Has(DeviceFeatures.MatrixF16) && _opt.Has(DeviceFeatures.Float16);

    /// <summary>
    /// Whether causal prompt rows run the flash attention on workgroup-scope cooperative matrices (attention.slang <c>fc2</c>,
    /// <see cref="DeviceFeatures.MatrixWorkgroup"/>) instead of <c>fe</c>: where <see cref="CausalWideFlash"/> holds (padded head sizes above
    /// 256: Gemma 4's global layers), over f16 or q8_0 caches whose head sizes split into whole operands (paged: key tiles inside one page or of whole pages of at least 16 rows), without a
    /// window, lookahead, mask or sinks, when <c>SHARPLIGHT_ATTN_CM2=1</c>. Off by default: on the RTX PRO 6000 (driver 610.57) it is 3.3x (f16) /
    /// 4.0x (q8_0) slower than <c>fe</c> at Gemma 4 31B's global layers (docs/benchmarks.md section 149).
    /// </summary>
    private bool WorkgroupMatrixFlash(AttentionPlan plan)
    {
        int[] tile = DiagnosticSwitches.AttentionWorkgroupMatrixTile;
        bool kv = (plan.K.Type == DataType.F16 || plan.K.Type == DataType.Q8_0) && plan.V.Type == plan.K.Type;
        return DiagnosticSwitches.AttentionWorkgroupMatrix && _opt.Has(DeviceFeatures.MatrixWorkgroup) && CausalWideFlash(plan) && kv
               && (plan.Pages is null || PagesFit(plan.Node.Attributes.Get("block_size", 0L), tile[1])) && plan.Sinks is null && plan.Mask is null && !plan.Macros.ContainsKey("LOOKAHEAD")
               && plan.Node.Attributes.Get("window", 0) == 0 && plan.D % tile[2] == 0 && plan.DV % tile[3] == 0;
    }

    /// <summary>Whether <c>fc2</c>'s key tiles of <paramref name="keys"/> rows lie inside one page or cover whole pages of at least 16 rows.</summary>
    private static bool PagesFit(long blockSize, int keys) => blockSize >= 16 && (blockSize % keys == 0 || keys % blockSize == 0);

    /// <summary>The <c>fc2</c> macros (tile from <see cref="DiagnosticSwitches.AttentionWorkgroupMatrixTile"/>) and its queries per workgroup.</summary>
    private static (Dictionary<string, string> Macros, int BlockRows) WorkgroupMatrixFlashMacros(Dictionary<string, string> macros)
    {
        int[] tile = DiagnosticSwitches.AttentionWorkgroupMatrixTile;
        var m = new Dictionary<string, string>(macros)
        {
            ["FC_BR"] = tile[0].ToString(CultureInfo.InvariantCulture),
            ["FC_BC"] = tile[1].ToString(CultureInfo.InvariantCulture),
            ["FC_DK"] = tile[2].ToString(CultureInfo.InvariantCulture),
            ["FC_DC"] = tile[3].ToString(CultureInfo.InvariantCulture),
        };
        foreach (var (name, value) in DiagnosticSwitches.AttentionExtraMacros)
        {
            m[name] = value;
        }

        return (m, tile[0]);
    }

    /// <summary>
    /// Many queries (prefill, vision encoders): tensor-core flash attention (f16 Q/K/V/P) when the device and shapes allow
    /// it. Head sizes are padded in the kernel; the padded tiles must fit shared memory. f32 caches keep the exact kernel
    /// unless reduced precision is allowed; quantized caches are converted to f16 tiles.
    /// </summary>
    private bool CanUseFlashAttention(AttentionPlan plan)
    {
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedDV = (plan.DV + 63) / 64 * 64;
        long paddedKV = Math.Max(paddedD, paddedDV);
        long halfTiles = 32 * (paddedD + 8) * 2 + 32 * (paddedKV + 8) * 2 + 32 * 40 * 2;
        // The f32 scores and the P·V staging (FA_TM: the row factors instead, the accumulators stay in registers).
        long sharedBytes = halfTiles * (SplitFlash(plan) ? 2 : 1) + 32 * 32 * 4 + (FlashTensorOps ? 32 * 4 : 32 * 64 * 4);
        bool typeAllowed = plan.K.Type == DataType.F16 || IsQuantizedKv(plan.K.Type)
                           || (plan.K.Type == DataType.F32 && (ReducedPrecision(plan) || FastMatrixProducts || SplitFlash(plan)));
        return DiagnosticSwitches.AttentionFlash && (_opt.Has(DeviceFeatures.MatrixF16) || SmallFragments) && _opt.Has(DeviceFeatures.Float16)
               && _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32 && typeAllowed
               && plan.D % 8 == 0 && plan.DV % 8 == 0 && paddedD <= 256 && paddedDV <= 256
               && plan.HQ % plan.HKV == 0 && sharedBytes <= _opt.MaxSharedMemory
               && (plan.Full || plan.Node.Attributes.Get("causal", true));   // the multi-sequence flash kernel takes its limits from the runs table
    }

    /// <summary>
    /// Devices with a submission budget: the scalar kernel's cost grows with queries x keys, so a long batch is cut into row
    /// slices (launches that are skipped when the batch is shorter) of roughly budget milliseconds each (assuming ~3e9 key-dim
    /// multiply-adds per second, a slow integrated GPU; a faster device just gets a few extra cheap launches).
    /// </summary>
    private long SliceRows(AttentionPlan plan, bool flash, long maxRows)
    {
        if (flash || _opt.SubmissionBudgetMs <= 0)
        {
            return maxRows;
        }

        long maxKeys = plan.Full ? maxRows : _opt.Compile.ContextLength;
        long workPerRow = Math.Max(1, plan.HQ * maxKeys * (plan.D + plan.DV));
        return Math.Clamp((long)(_opt.SubmissionBudgetMs * 3e6) / workPerRow, Math.Min(8, maxRows), maxRows);
    }

    /// <summary>
    /// Tensor-core flash attention. Multi-sequence: fa blocks never straddle sequences (grid z = runs); for short runs
    /// (batched decode) the per-query kernels win.
    /// </summary>
    /// <param name="plan">The attention.</param>
    /// <param name="keySplits">Key ranges per query block.</param>
    /// <param name="extra">Further macros of <c>fe</c> (<c>O_SPLIT</c>, <see cref="PlanAttentionSplitOutput"/>), or null.</param>
    private KernelVariant FlashVariant(AttentionPlan plan, int keySplits, Dictionary<string, string>? extra = null)
    {
        var q = plan.Q;
        var runs = plan.Runs;
        var macros = new Dictionary<string, string>(plan.Macros) { ["FA_SPLIT"] = SplitFlash(plan) ? "1" : "0", ["FA_KSPLIT"] = keySplits.ToString(CultureInfo.InvariantCulture) };
        AddSmallFragmentFlashMacros(macros);

        if (Frag8Flash(plan))
        {
            return Frag8FlashVariant(plan, FlashWhen(plan), plan.Macros);
        }

        bool causal = CausalFlash(plan);
        bool encoder = causal || EncoderFlash(plan);
        if (causal)
        {
            macros["FE_CAUSAL"] = "1";
        }

        if (causal && keySplits > 1)
        {
            AddCausalKeyRangeMacros(plan, macros);
        }

        if (keySplits == 1 && plan.SequenceRows == 0 && WorkgroupMatrixFlash(plan))
        {
            var (cm2, rows) = WorkgroupMatrixFlashMacros(macros);
            var cm2Kernel = Lib("attention.slang", "fc2", cm2);
            return new KernelVariant(FlashWhen(plan), cm2Kernel, b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), rows), runs is null ? 1u : (uint)Rows(b, runs)));
        }

        if (encoder && RegisterSoftmax(plan))
        {
            macros["FE_REG"] = "1";
            macros["FE_BR"] = FeBlockRows(plan).ToString(CultureInfo.InvariantCulture);
            macros["FE_BC"] = FeRegisterKeys(plan).ToString(CultureInfo.InvariantCulture);
            macros["FE_DS"] = FeDimensionSplit(plan).ToString(CultureInfo.InvariantCulture);
            macros["FE_QPASS"] = FeQueryPasses(plan).ToString(CultureInfo.InvariantCulture);
            macros["FE_KVSHARE"] = FeSharedTiles(plan) ? "1" : "0";
        }

        foreach (var (name, value) in encoder ? DiagnosticSwitches.AttentionExtraMacros : new Dictionary<string, string>())
        {
            macros[name] = value;
        }

        foreach (var (name, value) in extra ?? [])
        {
            macros[name] = value;
        }

        var kernel = Lib("attention.slang", encoder ? "fe" : "fa", macros);
        uint blockRows = encoder ? (uint)FeBlockRows(plan) : 32u;
        if (plan.SequenceRows > 0)
        {
            long sequenceRows = plan.SequenceRows;
            return new KernelVariant(FlashWhen(plan), kernel,
                b => Grid.Sequences(plan.HQ, Grid.Div(sequenceRows, blockRows), Rows(b, q) / sequenceRows * keySplits));
        }

        if (runs is null)
        {
            return new KernelVariant(FlashWhen(plan), kernel, b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), blockRows), (uint)keySplits));
        }

        return new KernelVariant(FlashWhen(plan), kernel, b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), blockRows), (uint)(Rows(b, runs) * keySplits)));
    }

    /// <summary>
    /// Whether causal prompt rows run <c>fm</c> (attention.slang: flash attention on 8x8 simdgroup matrices whose scores, probabilities and
    /// output accumulators stay in fragments, read and rescaled per lane through MSL's <c>thread_elements</c>; #656): on devices with 8x8 fragments
    /// only (<see cref="SmallFragments"/>) compiling MSL, for plain causal attention (sliding windows, runs of a multi-sequence step, paged caches
    /// and per-head sinks included; no chunks, masks, score biases or soft caps; lookahead only with <paramref name="lookahead"/>, set by
    /// <see cref="EmitLookaheadAttention"/>, whose passes bind the per-row limits) over f16, q8_0, q4_0 or f8e4m3_b32 caches (f32 with
    /// reduced precision, as <c>fa</c>) with head sizes that are multiples of 8, padded up to 512, unless <c>SHARPLIGHT_ATTN_FM=0</c>. It takes
    /// 32 KiB of threadgroup memory at most, where <c>fa</c>'s 32-query tiles need 48 KiB at head size 256: before it Gemma 4's 256- and
    /// 512-wide heads ran the per-(head, query) kernel on Metal. Apple M6, Gemma 4 12B QAT q4_0, q8_0 cache: see docs/macos.md "Flash attention on 8x8 fragments".
    /// </summary>
    private bool Frag8Flash(AttentionPlan plan, bool lookahead = false)
    {
        var a = plan.Node.Attributes;
        bool plain = Frag8FullFlash(plan) || !plan.Full && (plan.Seq is null || plan.Runs is not null) && plan.Spans is null && plan.Sinks is not { Rank: 2 }
                     && plan.Selection is null && plan.Compressed is null && plan.RelativeBias is null && plan.PositionBias is null && plan.Mask is null
                     && plan.Disentangled is null && (lookahead || (plan.Lookahead is null && !plan.Macros.ContainsKey("LOOKAHEAD"))) && a.Get("causal", true)
                     && a.Get("chunk", 0) == 0 && a.Get("softcap", 0f) <= 0 && a.Get<float[]?>("alibi_slopes", null) is null
                     && a.Get<float[]?>("position_bias", null) is null;
        bool typeAllowed = (plan.K.Type == DataType.F16 || IsQuantizedKv(plan.K.Type) || (plan.K.Type == DataType.F32 && (ReducedPrecision(plan) || FastMatrixProducts)))
                           && plan.V.Type == plan.K.Type;
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedDV = (plan.DV + 15) / 16 * 16;
        return DiagnosticSwitches.AttentionFrag8Flash && SmallFragments && _opt.Target == ShaderTarget.Metal && _opt.Has(DeviceFeatures.Float16)
               && _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32 && plain && typeAllowed && plan.D % 8 == 0 && plan.DV % 8 == 0
               && paddedD <= 512 && paddedDV <= 512 && plan.HQ % plan.HKV == 0 && Frag8FlashKeys(plan) > 0;
    }

    /// <summary>
    /// Whether bidirectional attention takes <c>fm</c>'s FULL_ATTN form (#1440) instead of <c>fa</c> FA_FRAG8: plain self-attention of one sequence
    /// (no mask, window, spans, sinks, score biases, soft cap, batched or cross form; K / V dense or strided) on devices with 8x8 fragments and
    /// no Metal 4 tensor operations (M1-M4, whose <c>fa</c> stages scores, probabilities and outputs through ~24 KiB of threadgroup memory and
    /// five barriers per key tile; <c>fm</c> keeps them in fragments in ~7 KiB at head size 64), unless <c>SHARPLIGHT_ATTN_FM_FULL=0</c>.
    /// The tensor-op devices keep <c>fa</c> FA_TM. The rest of <see cref="Frag8Flash"/>'s conditions (types, head sizes) apply.
    /// Apple M6 on the M1-M4 kernels, Whisper large-v3 shape: see docs/benchmarks/1440.md.
    /// </summary>
    private bool Frag8FullFlash(AttentionPlan plan)
    {
        var a = plan.Node.Attributes;
        return DiagnosticSwitches.AttentionFrag8FullFlash && plan.Full && !_opt.Has(DeviceFeatures.MatrixTensorOps) && !plan.Cross
               && plan.Spans is null && plan.SequenceRows == 0 && plan.Seq is null && plan.Runs is null && plan.Sinks is null && plan.Mask is null
               && plan.Selection is null && plan.Compressed is null && plan.RelativeBias is null && plan.PositionBias is null && plan.Disentangled is null
               && a.Get("window", 0) == 0 && !a.Get("causal", false) && a.Get("softcap", 0f) <= 0 && a.Get<float[]?>("alibi_slopes", null) is null
               && a.Get<float[]?>("position_bias", null) is null;
    }

    /// <summary>Subgroups of <c>fm</c> sharing a row group (<c>FM_DS</c>): 2 above padded head size 256 (each with half the head dimensions), else 1.</summary>
    private static int Frag8FlashSplit(AttentionPlan plan) => (plan.D + 15) / 16 * 16 > 256 || (plan.DV + 15) / 16 * 16 > 256 ? 2 : 1;

    /// <summary>Queries per <c>fm</c> workgroup: 8 per row group of its 4 subgroups.</summary>
    private static int Frag8FlashRows(AttentionPlan plan) => 8 * (4 / Frag8FlashSplit(plan));

    /// <summary>Whether <c>fm</c> keeps its query fragments in registers (<c>FM_QREG</c>) instead of threadgroup memory: off unless <c>SHARPLIGHT_ATTN_FM_CFG</c> sets it.</summary>
    private static bool Frag8FlashQueryRegisters => DiagnosticSwitches.AttentionFrag8FlashConfig is { Length: > 1 } c && c[1] != 0;

    /// <summary>
    /// Keys per <c>fm</c> tile (<c>FM_BK</c>): the most of 32, 16, 8 (or <c>SHARPLIGHT_ATTN_FM_CFG</c>'s and its halves) whose staged queries,
    /// K / V tile and score exchange fit the threadgroup memory; 0 when none does.
    /// </summary>
    private int Frag8FlashKeys(AttentionPlan plan)
    {
        int first = DiagnosticSwitches.AttentionFrag8FlashConfig is { Length: > 0 } c ? c[0] : 32;
        for (int keys = first; keys >= 8; keys /= 2)
        {
            if (Frag8FlashSharedBytes(plan, keys) <= _opt.MaxSharedMemory)
            {
                return keys;
            }
        }

        return 0;
    }

    /// <summary>Threadgroup memory of <c>fm</c> with <paramref name="keys"/> keys per tile (attention.slang <c>FM_BUF</c> halves and <c>fmX</c>).</summary>
    private static long Frag8FlashSharedBytes(AttentionPlan plan, int keys)
    {
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedDV = (plan.DV + 15) / 16 * 16;
        long queries = Frag8FlashRows(plan) * (paddedD + 8);
        long tile = keys * (Math.Max(paddedD, paddedDV) + 8);
        long halves = Frag8FlashQueryRegisters ? Math.Max(queries, tile) : queries + tile;
        long exchange = Frag8FlashSplit(plan) > 1 ? 4 * (keys / 8) * 32 * 8 : 0;
        return halves * 2 + exchange;
    }

    /// <summary>
    /// Tile of <c>fm</c>'s tensor form (<c>FM_TM</c>, 8 SIMD-groups): queries per workgroup, keys per tile, and whether the queries are read as
    /// f32 from device memory by the score product (<c>FM_TQD</c>) instead of being staged as f16 in threadgroup memory.
    /// </summary>
    private readonly record struct Frag8TensorTile(int Queries, int Keys, Frag8TensorQueries DeviceQueries, bool DeviceKv = false, bool ConvertKv = false,
        int ScoreSlices = 1);

    /// <summary>
    /// The tile of <c>fm</c>'s tensor form (<c>FM_TM</c>, #854: S = Q·Kᵀ and O += P·V as Metal 4 <c>matmul2d</c>, the softmax on the scores in
    /// threadgroup memory) on devices with <see cref="DeviceFeatures.MatrixTensorOps"/> unless <c>SHARPLIGHT_ATTN_FM_TM=0</c>, or null for the
    /// simdgroup-matrix form; <paramref name="convert"/> for the variant of single-run prompt steps, which reads a quantized cache's f16 copy
    /// (see <see cref="Frag8WithDeviceKv"/>). 8 SIMD-groups. Where K / V come from device memory (#910: f16 caches, converted copies) 32 queries
    /// staged as f16 with 32-key tiles; staged K / V take 16-key tiles, 64 or 32 staged queries where they fit beside the tile; above that (padded
    /// head sizes above 256) 32 queries read from their f16 copy in device memory, with 64- or 32-key tiles where K / V come from device memory
    /// too (#1217, the score product split by <see cref="Frag8WithScoreSlices"/>), else 16 (<c>SHARPLIGHT_ATTN_FM_TM_CFG</c> fixes one).
    /// Apple M6, pp2048 in 512-row passes, profiled attention: #854 (q8_0 caches) Gemma 4 12B QAT q4_0 605 → 393 ms, Llama-3.1-8B 288 → 220;
    /// #910 (benchmarks §348) the f16 query copy at head size 512 23.4 → 15.7 ms per layer over the 4 passes; K / V from device memory with
    /// 32-key tiles, against staged: Gemma 4 q8_0 329 → 262 ms (conversion included), f16 354 → 271, Llama-3.1-8B q8_0 240 → 133, f16 214 → 134.
    /// #1217 at head size 512 (Gemma 4 12B, per layer): 32 x 16 13.9 ms, split score product 9.1, 32 x 32 with 4 slices 7.0, 32 x 64 with 2 6.3.
    /// 32-key tiles over staged K / V, 4 or 16 SIMD-groups, and 64 queries at head size 512 (128 accumulators per thread, 24-29 ms even split)
    /// were slower. #2277 (docs/benchmarks/2277.md): once the softmax of a tile needs no cross-lane reductions (attention.slang
    /// <c>fmt_softmax</c>), 32 staged queries take 64-key tiles where the sliced scores fit beside them (head sizes up to 128).
    /// </summary>
    private Frag8TensorTile? Frag8FlashTensorTile(AttentionPlan plan, bool convert = false)
    {
        if (!DiagnosticSwitches.AttentionFrag8FlashTensorOps || !_opt.Has(DeviceFeatures.MatrixTensorOps))
        {
            return null;
        }

        if (DiagnosticSwitches.AttentionFrag8FlashTensorConfig is { Length: >= 2 } c)
        {
            var fixedTile = new Frag8TensorTile(c[0], c[1], c.Length > 2 ? (Frag8TensorQueries)Math.Clamp(c[2], 0, 2) : Frag8TensorQueries.Staged);
            fixedTile = Frag8WithScoreSlices(plan, Frag8WithDeviceKv(plan, fixedTile, convert));
            if (Frag8TensorTileValid(fixedTile) && Frag8FlashTensorSharedBytes(plan, fixedTile) <= _opt.MaxSharedMemory)
            {
                return fixedTile;
            }
        }

        // #2277: 64-key tiles for staged queries where K / V come from device memory and the tile's sliced scores fit (head sizes up to 128).
        if (Frag8WithScoreSlices(plan, Frag8WithDeviceKv(plan, new(32, 64, Frag8TensorQueries.Staged), convert)) is { DeviceKv: true, ScoreSlices: > 1 } wide
            && Frag8FlashTensorSharedBytes(plan, wide) <= _opt.MaxSharedMemory)
        {
            return wide;
        }

        foreach (var candidate in (ReadOnlySpan<Frag8TensorTile>)[new(32, 32, Frag8TensorQueries.Staged), new(64, 16, Frag8TensorQueries.Staged),
                     new(32, 16, Frag8TensorQueries.Staged), new(32, 64, Frag8TensorQueries.DeviceF16), new(32, 32, Frag8TensorQueries.DeviceF16),
                     new(32, 16, Frag8TensorQueries.DeviceF16)])
        {
            // 32-key tiles only where K / V come from device memory (staged, they were slower than 16 everywhere).
            var tile = Frag8WithScoreSlices(plan, Frag8WithDeviceKv(plan, candidate, convert));
            if ((tile.Keys <= 16 || tile.DeviceKv) && Frag8TensorTileValid(tile) && Frag8FlashTensorSharedBytes(plan, tile) <= _opt.MaxSharedMemory)
            {
                return tile;
            }
        }

        return null;
    }

    /// <summary>
    /// Whether <c>fm</c>'s tensor form reads its K / V tiles from device memory (attention.slang <c>FMT_KVDEV</c>, #910) instead of staging them,
    /// with staged or f16-copied queries, unless <c>SHARPLIGHT_ATTN_FM_TM_KVDEV=0</c>: f16 caches themselves (contiguous, or paged in blocks of
    /// whole key tiles), and with <paramref name="convert"/> (the variant of prompt steps whose runs fit the copy, see <see cref="Frag8ConvertWhen"/>)
    /// the f16 copy that <c>fm_kv16</c> writes first (<c>FMT_KVCONV</c>, unless <c>SHARPLIGHT_ATTN_FM_TM_KVCONV=0</c>) of any other cache, and
    /// (#1218, unless <c>SHARPLIGHT_ATTN_FM_TM_KVCONV_F16=0</c>) of paged f16 caches whose blocks don't hold a whole tile (the serving default
    /// of 16 rows), which otherwise read 16-key tiles from the cache (docs/benchmarks/1218.md: Gemma 4 12B's global layers, 4 x 4,096-token
    /// prompts, 1,828 → 1,136 ms of attention, Llama-3.1-8B's 4,229 → 3,013). With a sliding window the copy covers the window's rows again in
    /// every pass, so (#1431) those steps copy only where their runs are long against the window (<see cref="Frag8WindowCopyWhen"/>; #1218's
    /// window layers, 4 x 4,096-token prompts, 1,483 → 1,599 ms where every step copied).
    /// </summary>
    private Frag8TensorTile Frag8WithDeviceKv(AttentionPlan plan, Frag8TensorTile t, bool convert)
    {
        if (!DiagnosticSwitches.AttentionFrag8FlashTensorDeviceKv || t.DeviceQueries == Frag8TensorQueries.DeviceF32)
        {
            return t;
        }

        convert = convert && DiagnosticSwitches.AttentionFrag8FlashTensorConvertKv && Frag8KvScratchBytes(plan) is > 0 and <= Frag8KvScratchMaxBytes;
        if (plan.K.Type == DataType.F16 && plan.V.Type == DataType.F16)
        {
            bool wholeTiles = plan.Pages is null || plan.Node.Attributes.Get("block_size", 0L) % t.Keys == 0;
            convert = convert && !wholeTiles && DiagnosticSwitches.AttentionFrag8FlashTensorConvertF16
                && (plan.Macros.GetValueOrDefault("WINDOW", "0") == "0" || Frag8F16WindowCopyShare(plan) > 0);
            return t with { DeviceKv = wholeTiles || convert, ConvertKv = convert };
        }

        return t with { DeviceKv = convert, ConvertKv = convert };
    }

    /// <summary>
    /// The score product's reduction split into slices over the SIMD-groups (attention.slang <c>FMT_QKS</c>, #1217) where K comes from device
    /// memory (<see cref="Frag8TensorTile.DeviceKv"/>; staged queries or their f16 copy): slice g of <c>8 / slices</c> SIMD-groups multiplies
    /// dimensions [g·D / slices, (g + 1)·D / slices) into its own score rows, which the softmax sums. As one product of all 8 SIMD-groups each
    /// output fragment ran the whole reduction in sequence. 2 slices (4 for 32-key tiles above head size 256) where the split tile's scores fit
    /// the threadgroup memory, else 1; <c>SHARPLIGHT_ATTN_FM_TM_QKS</c> overrides the count. Apple M6, pp2048, profiled attention: Gemma 4 12B
    /// head size 512 13.9 → 6.2 ms per layer (with 64-key tiles), its head-size-256 layers 2.65 → 2.41 ms, Llama-3.1-8B 129 → 122 ms.
    /// </summary>
    private Frag8TensorTile Frag8WithScoreSlices(AttentionPlan plan, Frag8TensorTile t)
    {
        int slices = DiagnosticSwitches.AttentionFrag8FlashTensorScoreSlices ?? (plan.D > 256 && t.Keys == 32 ? 4 : 2);
        bool split = t.DeviceQueries != Frag8TensorQueries.DeviceF32 && t.DeviceKv && slices is 2 or 4 or 8 && plan.D % (16 * slices) == 0;
        var sliced = t with { ScoreSlices = slices };
        return split && Frag8FlashTensorSharedBytes(plan, sliced) <= _opt.MaxSharedMemory ? sliced : t;
    }

    /// <summary>
    /// Largest f16 copy <c>fm</c> converts K / V into: one run's region (<see cref="Frag8KvScratchBytes"/>; larger caches stay staged), and the
    /// regions of all runs of a step together (<see cref="Frag8KvRuns"/>, at least one).
    /// </summary>
    private const long Frag8KvScratchMaxBytes = 256L << 20;

    /// <summary>
    /// Bytes of one run's region of the f16 copy of a cache (attention.slang <c>fm_kv16</c>: the K and V rows of one sequence's whole context, by
    /// key position) for causal attention over a cache, else 0.
    /// </summary>
    private long Frag8KvScratchBytes(AttentionPlan plan)
    {
        if (plan.Full)
        {
            return 0;
        }

        long rows = plan.Pages is not null ? plan.Pages.Shape[1] * plan.Node.Attributes.Get("block_size", 0L)
            : plan.Seq is not null ? long.Parse(plan.Macros["SLOT_CTX"], CultureInfo.InvariantCulture)
            : plan.K.Symbol is null ? plan.K.Shape[0] : Bound(Dim.Sym(plan.K.Symbol));
        long vrs = long.Parse(plan.Macros["VRS"], CultureInfo.InvariantCulture);
        return rows * plan.HKV * (plan.D + vrs) * 2;
    }

    /// <summary>Key rows of one run's region of the f16 copy (<see cref="Frag8KvScratchBytes"/>).</summary>
    private long Frag8KvRows(AttentionPlan plan)
        => Frag8KvScratchBytes(plan) / (plan.HKV * (plan.D + long.Parse(plan.Macros["VRS"], CultureInfo.InvariantCulture)) * 2);

    /// <summary>
    /// Runs of a step whose rows the f16 copy holds (#1218), one region of <see cref="Frag8KvScratchBytes"/> each, which a run finds by counting
    /// the converted runs before it in the runs table (attention.slang <c>fm_kv16</c>): as many as the step can have that fit
    /// <see cref="Frag8KvScratchMaxBytes"/> together (at least one), at most <c>SHARPLIGHT_ATTN_FM_TM_KVCONV_RUNS</c>; 1 without a runs table.
    /// </summary>
    private long Frag8KvRuns(AttentionPlan plan)
    {
        if (plan.Runs is not { } runs)
        {
            return 1;
        }

        long maxRuns = runs.Symbol is null ? runs.Shape[0] : Bound(Dim.Sym(runs.Symbol));
        long fit = Math.Min(Frag8KvScratchMaxBytes / Math.Max(1, Frag8KvScratchBytes(plan)), DiagnosticSwitches.AttentionFrag8FlashTensorConvertRuns ?? long.MaxValue);
        return Math.Max(1, Math.Min(fit, maxRuns));
    }

    /// <summary>Whether each SIMD-group of the tile owns whole passes of score rows (attention.slang <c>FMT_IT</c>) and the keys are a multiple of 16 (<c>matmul2d</c>'s K).</summary>
    private static bool Frag8TensorTileValid(Frag8TensorTile t)
    {
        int lanesPerRow = Math.Min(16, t.Keys), rowsPerPass = 32 / lanesPerRow, rowsPerGroup = t.Queries / 8;
        return t.Queries % 8 == 0 && rowsPerGroup >= rowsPerPass && rowsPerGroup % rowsPerPass == 0 && t.Keys % 16 == 0;
    }

    /// <summary>Threadgroup memory of <c>fm</c>'s tensor form (attention.slang <c>fmQ</c>, <c>fmKV</c>, <c>fmS</c>, <c>fmP</c>, <c>fmR</c>).</summary>
    private static long Frag8FlashTensorSharedBytes(AttentionPlan plan, Frag8TensorTile t)
    {
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedKv = Math.Max(paddedD, (plan.DV + 15) / 16 * 16);
        long queries = t.DeviceQueries != Frag8TensorQueries.Staged ? 0 : 2L * t.Queries * (paddedD + 8);
        return queries + 2L * (t.DeviceKv ? 1 : t.Keys) * (paddedKv + 8) + (4L * t.ScoreSlices + 2) * t.Queries * t.Keys + 4L * t.Queries;
    }

    /// <summary>
    /// The scratch of <c>fm</c>'s f16 query copy (<see cref="Frag8TensorQueries.DeviceF16"/>: [rows, HQ, padded D] f16, each workgroup writes
    /// its own block), grown into <paramref name="shared"/> (the launch's split scratch) when there is one, or null when the tile needs none.
    /// </summary>
    private TensorRef? Frag8FlashQueryScratch(AttentionPlan plan, long maxRows, TensorRef? shared)
    {
        if (Frag8FlashTensorTile(plan) is not { DeviceQueries: Frag8TensorQueries.DeviceF16 }
            && Frag8FlashTensorTile(plan, convert: true) is not { DeviceQueries: Frag8TensorQueries.DeviceF16 })
        {
            return null;
        }

        long offset = shared is null ? 0 : (shared.Shape[0] * 4 + 15) / 16 * 16;
        plan.Frag8QueryOffset = offset;
        return AttentionScratch(offset + maxRows * plan.HQ * ((plan.D + 15) / 16 * 16) * 2);
    }

    /// <summary>
    /// The scratch of <c>fm</c>'s f16 copy of a cache (<c>FMT_KVCONV</c>: K rows then V rows, [run region, key position, HKV, D / VRS], see
    /// <see cref="Frag8KvRuns"/>) behind the launch's other scratch uses (<paramref name="shared"/>), or null when no tile converts.
    /// </summary>
    private TensorRef? Frag8FlashKvScratch(AttentionPlan plan, TensorRef? shared)
    {
        if (Frag8FlashTensorTile(plan, convert: true) is not { ConvertKv: true })
        {
            return null;
        }

        long offset = shared is null ? 0 : (shared.Shape[0] * 4 + 15) / 16 * 16;
        long bytes = Frag8KvRuns(plan) * Frag8KvScratchBytes(plan);
        long kBytes = bytes / (plan.D + long.Parse(plan.Macros["VRS"], CultureInfo.InvariantCulture)) * plan.D;
        plan.Frag8KvOffset = offset;
        plan.Frag8ValueOffset = offset + (kBytes + 15) / 16 * 16;
        return AttentionScratch(plan.Frag8ValueOffset + bytes - kBytes);
    }

    /// <summary>
    /// The conversion pass of <c>fm</c> (attention.slang <c>fm_kv16</c>): the rows the prompt pass reads as f16 into the scratch, each run's into its
    /// region, under the converted variants' conditions: <paramref name="mixedWhen"/> (the mixed form's flash half, which converts only the runs of
    /// at least <see cref="MixedFlashMinRunRows"/> rows it serves, <see cref="Frag8MixedConvertWhen"/>), else <see cref="Frag8ConvertWhen"/>
    /// (decode steps and steps of more runs than <see cref="Frag8KvRuns"/> convert nothing). Grid (workgroups, runs): 512 workgroups for a single
    /// run, 128 per run otherwise.
    /// </summary>
    private void EmitFrag8KvConversion(AttentionPlan plan, TensorRef part, TensorRef? lookahead = null, Func<Bindings, bool>? mixedWhen = null)
    {
        var tile = Frag8FlashTensorTile(plan, convert: true)!.Value;
        var macros = new Dictionary<string, string>(plan.Macros)
        {
            ["KERNEL_FM"] = "1",   // fm_kv16 lives in fm's section
            ["FM_TM"] = "1",
            ["FM_TQ"] = tile.Queries.ToString(CultureInfo.InvariantCulture),
            ["FM_BK"] = tile.Keys.ToString(CultureInfo.InvariantCulture),
            ["FMT_KVDEV"] = "1",
            ["FMT_KVCONV"] = "1",
            ["FM_KOFF"] = (plan.Frag8KvOffset / 2).ToString(CultureInfo.InvariantCulture),
            ["FM_VOFF"] = (plan.Frag8ValueOffset / 2).ToString(CultureInfo.InvariantCulture),
            ["FM_SLOT_ROWS"] = Frag8KvRows(plan).ToString(CultureInfo.InvariantCulture),
            ["FMT_CONV_RUNS"] = Frag8KvRuns(plan).ToString(CultureInfo.InvariantCulture),
        };
        var runs = plan.Runs;
        var when = Frag8ConvertWhen(plan);
        var variants = new List<KernelVariant>();
        if (mixedWhen is not null)
        {
            var mixed = new Dictionary<string, string>(macros) { ["MIX_RUN"] = MixedFlashMinRunRows.ToString(CultureInfo.InvariantCulture), ["FMT_CONV_GROUPS"] = "128" };
            variants.Add(new KernelVariant(Frag8MixedConvertWhen(plan, mixedWhen), Lib("attention.slang", "fm_kv16", mixed), b => new Grid(128, (uint)Rows(b, runs!))));
        }

        if (runs is not null && Frag8KvRuns(plan) > 1)
        {
            var several = new Dictionary<string, string>(macros) { ["FMT_CONV_GROUPS"] = "128" };
            variants.Add(new KernelVariant(b => Rows(b, runs) == 1 && when(b), Lib("attention.slang", "fm_kv16", macros), _ => new Grid(512)));
            variants.Add(new KernelVariant(when, Lib("attention.slang", "fm_kv16", several), b => new Grid(128, (uint)Rows(b, runs))));
        }
        else
        {
            variants.Add(new KernelVariant(when, Lib("attention.slang", "fm_kv16", macros), _ => new Grid(512)));
        }

        Emit($"attention {plan.Node.Output.Name} kv16", [plan.Node], variants,
            [Pointer(plan.Q), Pointer(plan.K), Pointer(plan.V), Pointer(plan.Output), Pointer(part), Pointer(plan.Output), new PointerArg(_runtime, 0),
             .. SeqArgs(plan.Seq, plan.Runs, plan.Pages, plan.Spans, plan.Selection, plan.Compressed, plan.Mask, plan.RelativeBias, plan.PositionBias, plan.Disentangled, plan.DisentangledIndex, lookahead),
             TokenArg(plan.Q), new UIntArg(0), .. plan.Cross ? (KernelArg[])[TokenArg(plan.K)] : [], Pointer(plan.Output), .. KvScaleArgs(plan)],
            [plan.K, plan.V, .. lookahead is null ? [] : (TensorRef[])[lookahead]], [part]);
    }

    /// <summary>
    /// When the converted <c>fm</c> variant and its conversion pass run: the flash variant's prompt steps with at most <see cref="Frag8KvRuns"/>
    /// runs (the copy holds a region per run; before #1218 single runs only).
    /// </summary>
    private Func<Bindings, bool> Frag8ConvertWhen(AttentionPlan plan)
    {
        var when = Frag8WindowCopyWhen(plan, FlashWhen(plan));
        var runs = plan.Runs;
        long regions = Frag8KvRuns(plan);
        return runs is null ? when : b => when(b) && Rows(b, runs) <= regions;
    }

    /// <summary>
    /// <paramref name="when"/>, for the f16 copy of an f16 cache with a sliding window (#1431) only in steps whose runs are long against the
    /// window: at least window / <see cref="Frag8F16WindowCopyShare"/> query rows per run. The copy covers each run's window again (its cost
    /// scales with runs × (window + run rows)), what it gains (32-key tiles instead of the cache's 16-row blocks) with the query rows. Apple M6,
    /// Gemma 4 12B window layers (window 1,024): one 512-row run per pass 3.35 → 2.42 ms per layer plus 0.44 ms of copy (docs/benchmarks/1431.md),
    /// four runs of ~128 rows (#1218's serving bench) 1,483 → 1,193 ms plus 406 ms of copy, a break-even near window / 5 rows per run.
    /// Unchanged for every other plan.
    /// </summary>
    private Func<Bindings, bool> Frag8WindowCopyWhen(AttentionPlan plan, Func<Bindings, bool> when)
    {
        long window = long.Parse(plan.Macros.GetValueOrDefault("WINDOW", "0"), CultureInfo.InvariantCulture);
        if (window == 0 || plan.K.Type != DataType.F16 || plan.V.Type != DataType.F16)
        {
            return when;
        }

        var q = plan.Q;
        var runs = plan.Runs;
        long share = Frag8F16WindowCopyShare(plan);
        return b => when(b) && Rows(b, q) * share >= (runs is null ? 1 : Rows(b, runs)) * window;
    }

    /// <summary>
    /// The window share of <see cref="Frag8WindowCopyWhen"/>: f16 caches with a sliding window copy their rows where the step has at least
    /// window / this many query rows per run (<c>SHARPLIGHT_ATTN_FM_TM_KVCONV_F16_WINDOW</c>, default 4; 0 never copies them, as before #1431).
    /// Per-row windows (ROW_WINDOW) never copy.
    /// </summary>
    private static long Frag8F16WindowCopyShare(AttentionPlan plan)
        => plan.Macros.ContainsKey("ROW_WINDOW") ? 0 : Math.Max(0, DiagnosticSwitches.AttentionFrag8FlashTensorConvertF16WindowShare ?? 4);

    /// <summary>
    /// When the converted variant of the mixed form's flash half (decode rows next to prompt chunks, <paramref name="mixedWhen"/>) and its
    /// conversion pass run: where the step's runs of at least <see cref="MixedFlashMinRunRows"/> rows, at most rows / that many, fit the copy's
    /// regions (#1218).
    /// </summary>
    private Func<Bindings, bool> Frag8MixedConvertWhen(AttentionPlan plan, Func<Bindings, bool> mixedWhen)
    {
        var q = plan.Q;
        long regions = Frag8KvRuns(plan);
        var when = Frag8WindowCopyWhen(plan, mixedWhen);
        return b => when(b) && Rows(b, q) / MixedFlashMinRunRows <= regions;
    }

    /// <summary>Query rows per workgroup and keys per tile of <c>fm</c>'s register form (<see cref="Frag8RegisterVariant"/>).</summary>
    private const int Frag8RegisterRows = 64;

    /// <summary>
    /// <c>fm</c>'s register form (attention.slang <c>FMT_REG</c>, #2425; the form of MLX's attention kernel) for the steps of
    /// <paramref name="when"/> that are one run of at least <see cref="Frag8RegisterRows"/> rows, or null where it does not apply: every
    /// SIMD-group works alone on 16 query rows, with queries, scores, softmax state and accumulators in registers and both products as
    /// <c>matmul2d</c> of one SIMD-group on cooperative input tensors (4 SIMD-groups per workgroup, 64-key tiles, no threadgroup memory).
    /// It takes the plans whose tensor form reads K / V from device memory (<see cref="Frag8WithDeviceKv"/>) at a fixed stride (a contiguous
    /// f16 cache, or with <paramref name="convert"/> the f16 copy of any other), without window or lookahead, head sizes that are multiples
    /// of 16 up to 128 (values: of 32), unless <c>SHARPLIGHT_ATTN_FM_REG=0</c>. Steps of several runs, shorter steps and the mixed form keep
    /// the threadgroup form (a run of fewer rows than a tile may have fewer keys than the tile reads), and so do batch-invariant compiles
    /// (<see cref="Runtime.CompileOptions.BatchInvariant"/>: the two forms sum in different orders, and this one follows the step's runs).
    /// Added in front of the threadgroup variant of the same <paramref name="when"/>.
    /// Apple M6 (docs/benchmarks/2425.md): 28 ps per query-key pair at head size 128 against 33.4.
    /// </summary>
    private KernelVariant? Frag8RegisterVariant(AttentionPlan plan, Func<Bindings, bool> when, Dictionary<string, string> baseMacros, bool convert = false)
    {
        if (!DiagnosticSwitches.AttentionFrag8FlashRegisters || _opt.Compile.BatchInvariant || Frag8FlashTensorTile(plan, convert) is not { DeviceKv: true } tile
            || tile.ConvertKv != convert || (plan.Pages is not null && !tile.ConvertKv)
            || plan.D % 16 != 0 || plan.DV % 32 != 0 || plan.D > 128 || plan.DV > 128
            || baseMacros.GetValueOrDefault("WINDOW", "0") != "0" || baseMacros.ContainsKey("ROW_WINDOW")
            || baseMacros.GetValueOrDefault("LOOKAHEAD", "0") != "0" || baseMacros.GetValueOrDefault("MIX_RUN", "0") != "0")
        {
            return null;
        }

        var macros = new Dictionary<string, string>(baseMacros)
        {
            ["FM_TM"] = "1",
            ["FMT_REG"] = "1",
            ["FM_TQ"] = Frag8RegisterRows.ToString(CultureInfo.InvariantCulture),
            ["FM_BK"] = Frag8RegisterRows.ToString(CultureInfo.InvariantCulture),
            ["FMT_KVDEV"] = "1",
        };
        if (tile.ConvertKv)
        {
            macros["FMT_KVCONV"] = "1";
            macros["FM_KOFF"] = (plan.Frag8KvOffset / 2).ToString(CultureInfo.InvariantCulture);
            macros["FM_VOFF"] = (plan.Frag8ValueOffset / 2).ToString(CultureInfo.InvariantCulture);
            macros["FM_SLOT_ROWS"] = Frag8KvRows(plan).ToString(CultureInfo.InvariantCulture);
        }

        var q = plan.Q;
        var runs = plan.Runs;
        return new KernelVariant(b => when(b) && Rows(b, q) >= Frag8RegisterRows && (runs is null || Rows(b, runs) == 1),
            Lib("attention.slang", "fm", macros),
            b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), Frag8RegisterRows), runs is null ? 1u : (uint)Rows(b, runs)));
    }

    /// <summary>Queries per <c>fm</c> workgroup in either form.</summary>
    private int Frag8FlashWorkgroupRows(AttentionPlan plan, bool convert = false)
        => Frag8FlashTensorTile(plan, convert) is { } t ? t.Queries : Frag8FlashRows(plan);

    /// <summary>
    /// The <c>fm</c> variant (see <see cref="Frag8Flash"/>) for <paramref name="when"/>: grid (heads, query blocks, runs); with
    /// <paramref name="convert"/> the one reading the f16 copy of a quantized cache (<see cref="EmitFrag8KvConversion"/>).
    /// </summary>
    private KernelVariant Frag8FlashVariant(AttentionPlan plan, Func<Bindings, bool> when, Dictionary<string, string> baseMacros, bool convert = false)
    {
        var q = plan.Q;
        var runs = plan.Runs;
        var macros = new Dictionary<string, string>(baseMacros);
        if (Frag8FlashTensorTile(plan, convert) is { } tile)
        {
            macros["FM_TM"] = "1";
            macros["FM_TQ"] = tile.Queries.ToString(CultureInfo.InvariantCulture);
            macros["FM_BK"] = tile.Keys.ToString(CultureInfo.InvariantCulture);
            macros["FM_TQD"] = ((int)tile.DeviceQueries).ToString(CultureInfo.InvariantCulture);
            if (tile.ConvertKv)
            {
                macros["FMT_KVCONV"] = "1";
                macros["FM_KOFF"] = (plan.Frag8KvOffset / 2).ToString(CultureInfo.InvariantCulture);
                macros["FM_VOFF"] = (plan.Frag8ValueOffset / 2).ToString(CultureInfo.InvariantCulture);
                macros["FM_SLOT_ROWS"] = Frag8KvRows(plan).ToString(CultureInfo.InvariantCulture);
            }

            if (tile.DeviceQueries == Frag8TensorQueries.DeviceF16)
            {
                macros["FM_QOFF"] = (plan.Frag8QueryOffset / 2).ToString(CultureInfo.InvariantCulture);
            }

            macros["FMT_PF"] = DiagnosticSwitches.AttentionFrag8FlashTensorPrefetch ? "1" : "0";
            macros["FMT_KVDEV"] = tile.DeviceKv ? "1" : "0";
            macros["FMT_QKS"] = tile.ScoreSlices.ToString(CultureInfo.InvariantCulture);
        }

        else
        {
            macros["FM_DS"] = Frag8FlashSplit(plan).ToString(CultureInfo.InvariantCulture);
            macros["FM_BK"] = Frag8FlashKeys(plan).ToString(CultureInfo.InvariantCulture);
            macros["FM_QREG"] = Frag8FlashQueryRegisters ? "1" : "0";
        }

        var kernel = Lib("attention.slang", "fm", macros);
        uint rows = (uint)Frag8FlashWorkgroupRows(plan, convert);
        return new KernelVariant(when, kernel, b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), rows), runs is null ? 1u : (uint)Rows(b, runs)));
    }

    /// <summary>
    /// Whether flash attention runs the encoder kernel <c>fe</c> (64 queries per workgroup, each subgroup keeping its query
    /// fragments and output accumulators in registers): plain bidirectional attention over f32 or f16 K/V (an optional
    /// additive mask, batched or cross form, packed sequences in spans, DeBERTa's disentangled bias) with padded head sizes up to 128,
    /// unless <c>SHARPLIGHT_ATTN_FE=0</c>.
    /// </summary>
    private bool EncoderFlash(AttentionPlan plan)
    {
        var a = plan.Node.Attributes;
        bool plain = plan.Full && (plan.Spans is null || (!plan.Cross && plan.SequenceRows == 0 && !PrefixSpans.Has(plan.Node))) && plan.Sinks is null && plan.Runs is null && plan.Selection is null
                     && a.Get("window", 0) == 0 && !a.Get("causal", false) && a.Get("softcap", 0f) <= 0
                     && a.Get<float[]?>("alibi_slopes", null) is null && a.Get<float[]?>("position_bias", null) is null;
        return DiagnosticSwitches.AttentionEncoderFlash && plain && FlashTileFits(plan) && !SmallFragments;
    }

    /// <summary>
    /// Whether causal prefill attention against a single sequence's KV cache runs <c>fe</c> in its causal form (FE_CAUSAL: 64
    /// queries per workgroup, query fragments and output accumulators in registers, K/V tiles fetched one tile ahead, blocks
    /// only read the keys their last query sees) instead of <c>fa</c> (32 queries, scores and outputs staged through shared
    /// memory, five workgroup barriers per key tile): plain causal attention over f32 or f16 K/V (with the register softmax also q8_0,
    /// see <see cref="FlashTileFits"/>) with padded head sizes up to 128, unless <c>SHARPLIGHT_ATTN_FE_CAUSAL=0</c> (its sums round differently from <c>fa</c>'s). RTX PRO 4500, pp2048 in
    /// 512-token chunks: Qwen3-0.6B Q8_0 +38 %, Qwen3-8B +7.5 %, Llama-3.2-1B +7 %, Mistral-7B +6 %. Multi-sequence steps run
    /// it per run (also in mixed steps), with the tiles of the single-sequence form, so a prompt's rows sum alike in the session
    /// and the batch decoder (speculative decoding reproduces plain decoding). Sliding windows run it too (its key loop starts at
    /// the block's first window; <c>SHARPLIGHT_ATTN_FE_WINDOW=0</c> keeps them on <c>fa</c>: Gemma 4 31B on Vulkan, 50 window layers at
    /// head size 256, pp2048 1551 → 1613-1629 tok/s, docs/benchmarks.md section 74); per-head sinks (gpt-oss) run it too, the sink
    /// joining each row's denominator at the output (<c>SHARPLIGHT_ATTN_FE_SINKS=0</c> keeps them on <c>fa</c>); chunks, score biases, soft caps and
    /// per-row sinks keep <c>fa</c>.
    /// </summary>
    private bool CausalFlash(AttentionPlan plan)
    {
        var a = plan.Node.Attributes;
        bool plain = !plan.Full && (plan.Seq is null || plan.Runs is not null) && plan.Spans is null
                     && (plan.Sinks is null || (plan.Sinks.Rank == 1 && DiagnosticSwitches.AttentionCausalFlashSinks)) && plan.Selection is null
                     && plan.Compressed is null && plan.RelativeBias is null && a.Get("causal", true) && (a.Get("window", 0) == 0 || DiagnosticSwitches.AttentionCausalFlashWindow)
                     && a.Get("chunk", 0) == 0 && a.Get("softcap", 0f) <= 0 && a.Get<float[]?>("alibi_slopes", null) is null
                     && a.Get<float[]?>("position_bias", null) is null;
        return DiagnosticSwitches.AttentionCausalFlash && plain && FlashTileFits(plan) && !SmallFragments;
    }

    /// <summary>
    /// True when the matrix kernels run on 8x8 fragments (<see cref="DeviceFeatures.MatrixF16Small"/> without
    /// <see cref="DeviceFeatures.MatrixF16"/>: Metal): the kernels with such a form (<c>fa</c> FA_FRAG8, <c>conv_cm</c> CONV_FRAG8,
    /// <c>moe_gemm_cm</c> MOE_FRAG8 on 32- and 64-row tiles, <c>gemm_sg</c>) take it; <c>fe</c> and <c>gemm_cm2</c> are not used, and causal
    /// prompt rows run <c>fm</c> (see <see cref="Frag8Flash"/>).
    /// </summary>
    private bool SmallFragments => !_opt.Has(DeviceFeatures.MatrixF16) && _opt.Has(DeviceFeatures.MatrixF16Small);

    /// <summary>Whether <c>fa</c> runs its tensor form FA_TM (see <see cref="AddSmallFragmentFlashMacros"/>).</summary>
    private bool FlashTensorOps => SmallFragments && DiagnosticSwitches.AttentionFlashTensorOps && _opt.Has(DeviceFeatures.MatrixTensorOps)
                                   && _opt.Target == ShaderTarget.Metal;

    /// <summary>
    /// <c>fa</c>'s form on devices with 8x8 fragments only (<see cref="SmallFragments"/>): FA_FRAG8, and on devices with
    /// <see cref="DeviceFeatures.MatrixTensorOps"/> compiling MSL its tensor form FA_TM (#1140: S = Q·Kᵀ and O += P·V as Metal 4 <c>matmul2d</c>
    /// of the workgroup's 4 SIMD-groups, the output accumulators carried in registers; the split-f16 form included) unless
    /// <c>SHARPLIGHT_ATTN_FA_TM=0</c>. Apple M6: see docs/benchmarks/1140.md.
    /// </summary>
    private void AddSmallFragmentFlashMacros(Dictionary<string, string> macros)
    {
        if (!SmallFragments)
        {
            return;
        }

        macros["FA_FRAG8"] = "1";
        if (FlashTensorOps)
        {
            macros["FA_TM"] = "1";
        }
    }

    /// <summary>
    /// Whether <c>fe</c> runs its softmax on the score fragments in registers (FE_REG: 64-key tiles, no score / probability staging,
    /// no subgroup barriers in the key loop): on devices whose fragments have the MMA element layout
    /// (<see cref="DeviceFeatures.MatrixMmaLayout"/>, verified by the kernel), with single f16 products (not FA_SPLIT), unless
    /// <c>SHARPLIGHT_ATTN_FE_REG=0</c>. Its row sums add the probabilities in another order than the staged softmax.
    /// </summary>
    private bool RegisterSoftmax(AttentionPlan plan)
        => DiagnosticSwitches.AttentionRegisterSoftmax && _opt.Has(DeviceFeatures.MatrixMmaLayout) && !SplitFlash(plan);

    /// <summary>
    /// Queries per <c>fe</c> workgroup: <see cref="DiagnosticSwitches.AttentionRegisterSoftmaxRows"/> (default 128, 8 subgroups) with
    /// the register softmax, whose subgroups need no shared memory of their own, so a K / V tile serves twice the queries; else 64.
    /// Head sizes above 128 take 64 with the register softmax too: the query rows are staged through the shared memory once, and
    /// 128 rows of 256 values would not fit the 48 KiB Vulkan offers. So do bidirectional attention and causal prefill over f16 caches
    /// (f32 caches on CUDA; <see cref="NarrowTiles"/>).
    /// </summary>
    private int FeBlockRows(AttentionPlan plan)
        => !RegisterSoftmax(plan) ? 64
            : FeDimensionSplit(plan) > 1 ? DiagnosticSwitches.AttentionSplitHeadRows
            : WideFlashHead(plan) || NarrowTiles(plan) ? Math.Min(64, DiagnosticSwitches.AttentionRegisterSoftmaxRows) : DiagnosticSwitches.AttentionRegisterSoftmaxRows;

    /// <summary>
    /// Whether bidirectional attention (image / text encoders, FULL_ATTN) takes <c>fe</c>'s register softmax in 64-query blocks with 32-key
    /// tiles instead of the 128-query blocks with 64-key tiles of causal prefill, unless <c>SHARPLIGHT_ATTN_FE_ENCODER_TILES=0</c> (#1693).
    /// Encoders read f32 K / V (slices of the fused Q / K / V projection), whose prefetched tiles take twice the registers of an f16 cache:
    /// 128 x 64 ran one 256-thread workgroup per SM (168 registers), 64 x 32 runs several, and short sequences pad less (197 keys: 224
    /// instead of 256). RTX 5090, f32 ONNX files, per layer: ViT-B/16 batch 8 (197 tokens) 26.7 -> 16.5 µs without key ranges,
    /// DINOv2-L batch 8 (257) 43.1 -> 32.8 µs, DINOv2-L at 896 px (4,097) batch 8 4,116 -> 3,518 µs (docs/benchmarks/1693.md).
    /// </summary>
    private static bool EncoderTiles(AttentionPlan plan) => plan.Full && DiagnosticSwitches.AttentionEncoderTiles;

    /// <summary>
    /// Whether causal prefill (FE_CAUSAL) takes <c>fe</c>'s register softmax in 64-query blocks with 32-key tiles instead of 128 x 64
    /// (#1713), unless <c>SHARPLIGHT_ATTN_FE_CAUSAL_TILES=0</c>: over f16 caches, and over f32 caches on CUDA (f32 caches reach the
    /// register softmax only under fast or reduced matrix precision; strict precision runs the split-f16 form in 64-query blocks anyway).
    /// Half the threads per workgroup at the same registers per thread (head size 128: 253-255 registers either way on NVIDIA Vulkan)
    /// let two workgroups share an SM where 128 x 64 ran one. RTX 4090, <c>fe</c> + combine over a whole prompt of 512 / 2,048 / 8,192
    /// tokens: Vulkan f16 cache Qwen3-8B (head size 128) -21 / -10 / -6 %, Llama-3.2-1B (64) -21 / -8 / -1 %; CUDA f32 cache (fast) -19 /
    /// -10 / -11 % and -16 / -20 / -7 %. Vulkan f32 caches keep 128 x 64: -8 / +3 / +4 % and +7 / -5 / -3 % (docs/benchmarks/1713.md).
    /// CUDA runs f16 caches on its hand-written prefill kernel unless <c>SHARPLIGHT_NATIVE_ATTN=0</c>. The causal key ranges
    /// (<see cref="CausalKeyRanges"/>, <c>FE_KCHUNK</c>) split per block of <see cref="FeBlockRows"/> rows, so they follow.
    /// </summary>
    private bool CausalTiles(AttentionPlan plan)
        => !plan.Full && plan.V.Type == plan.K.Type && DiagnosticSwitches.AttentionCausalTiles
           && (plan.K.Type == DataType.F16 || (plan.K.Type == DataType.F32 && _compiler.CompilesCuda(_opt.Target)));

    /// <summary>Whether <c>fe</c>'s register softmax takes 64-query blocks with 32-key tiles: <see cref="EncoderTiles"/> or <see cref="CausalTiles"/>.</summary>
    private bool NarrowTiles(AttentionPlan plan) => EncoderTiles(plan) || CausalTiles(plan);

    /// <summary>
    /// Passes in which <c>fe</c> with the register softmax stages its block's queries (<c>FE_QPASS</c>): 1 when the staged rows fit beside
    /// nothing else in the K / V buffer (the larger of the two is allocated), else 2 (head size 512 with 64-query blocks: 33 KiB per pass,
    /// the size of a 16-key K / V tile pair or of one 32-key tile).
    /// </summary>
    private int FeQueryPasses(AttentionPlan plan)
    {
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedDV = (plan.DV + 15) / 16 * 16;
        long keys = FeRegisterKeys(plan);
        long kv = FeSharedTiles(plan) ? keys * (Math.Max(paddedD, paddedDV) + 8) : keys * (paddedD + 8) + keys * (paddedDV + 8);
        int rows = FeBlockRows(plan);
        return rows * (paddedD + 8) > kv && rows % 32 == 0 ? 2 : 1;
    }

    /// <summary>
    /// Keys per tile of <c>fe</c> with the register softmax (<c>FE_BC</c>): 64, 32 for head sizes above 128, bidirectional attention and
    /// causal prefill over f16 caches (f32 on CUDA; <see cref="NarrowTiles"/>), and above 256
    /// <see cref="DiagnosticSwitches.AttentionSplitHeadKeys"/> (32: K and V take turns in one buffer, <see cref="FeSharedTiles"/>; 16: both
    /// tiles at once; see <see cref="FlashTileFits"/>).
    /// </summary>
    private int FeRegisterKeys(AttentionPlan plan)
        => FeDimensionSplit(plan) > 1 ? (DiagnosticSwitches.AttentionSplitHeadKeys >= 32 ? 32 : 16) : WideFlashHead(plan) || NarrowTiles(plan) ? 32 : 64;

    /// <summary>
    /// Whether the K and V tiles of <c>fe</c> take turns in one shared buffer that the score exchange of split head dimensions also reuses
    /// (<c>FE_KVSHARE</c>): head sizes above 256 with 32-key tiles (Gemma 4's 512: 32.5 KiB per tile, two of them and the 16 KiB exchange
    /// would not fit 48 KiB).
    /// </summary>
    private bool FeSharedTiles(AttentionPlan plan) => FeDimensionSplit(plan) > 1 && FeRegisterKeys(plan) == 32;

    /// <summary>
    /// Subgroups sharing a row group of <c>fe</c> with the register softmax (<c>FE_DS</c>): 2 above padded head size 256 (Gemma 4's
    /// 512), each with half the head dimensions, so a subgroup's registers stay those of head size 256; else 1.
    /// </summary>
    private static int FeDimensionSplit(AttentionPlan plan) => (plan.D + 15) / 16 * 16 > 256 || (plan.DV + 15) / 16 * 16 > 256 ? 2 : 1;

    /// <summary>True when the padded key or value head size of <paramref name="plan"/> exceeds 128 (Gemma's 256, Qwen3.5's 256).</summary>
    private static bool WideFlashHead(AttentionPlan plan) => (plan.D + 15) / 16 * 16 > 128 || (plan.DV + 15) / 16 * 16 > 128;

    /// <summary>
    /// K/V types, head sizes and shared memory of <c>fe</c> (f32 or f16 K/V, padded head sizes up to 128; up to 512 with the register
    /// softmax: 32-key tiles and 64-query blocks up to 256, above that 16-key tiles (32 with <see cref="FeSharedTiles"/>) and split head
    /// dimensions). The register softmax also takes q8_0 and f8e4m3_b32 caches (head sizes that are multiples of 32; each value d · q
    /// rounded once to f16 in the tile, as the CUDA prefill kernel's FN_KVQ8), unless <c>SHARPLIGHT_ATTN_FE_Q8=0</c>. Without it, f8e4m3_b32
    /// caches at head size 512 (Gemma 4's global layers) had only the per-(head, query) kernel on Vulkan: unsloth/gemma-4-E4B-it-NVFP4
    /// prefill fell from 13.4K tok/s at 512 tokens to 944 at 32K (#1325).
    /// </summary>
    private bool FlashTileFits(AttentionPlan plan)
    {
        bool kv = (plan.K.Type == DataType.F32 || plan.K.Type == DataType.F16) && plan.V.Type == plan.K.Type;
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedDV = (plan.DV + 15) / 16 * 16;
        if (RegisterSoftmax(plan))
        {
            // FE_BC-key K / V tiles (or the staged Q), and the score exchange of split heads (FE_KVSHARE: one tile at a time, the
            // exchange in the same buffer). q8_0 and f8e4m3_b32 rows are converted into the f16 tiles (whole 32-value blocks per row).
            bool q8 = DiagnosticSwitches.AttentionFeQ8 && FeByteQuantizedKv(plan.K.Type) && plan.V.Type == plan.K.Type
                      && plan.D % 32 == 0 && plan.DV % 32 == 0;
            long keys = FeRegisterKeys(plan);
            int split = FeDimensionSplit(plan);
            long exchangeBytes = split > 1 ? FeBlockRows(plan) / 16 * split * keys * 16 * 4 : 0;
            long queryHalves = FeBlockRows(plan) / FeQueryPasses(plan) * (paddedD + 8);
            long tileBytes = FeSharedTiles(plan)
                ? Math.Max(Math.Max(keys * (Math.Max(paddedD, paddedDV) + 8), queryHalves) * 2, exchangeBytes)
                : Math.Max(keys * (paddedD + 8) + keys * (paddedDV + 8), queryHalves) * 2 + exchangeBytes;
            long maxHead = DiagnosticSwitches.AttentionWideRegisterSoftmax ? 512 : 128;
            bool wholeHalves = split == 1 || (paddedD % 32 == 0 && paddedDV % 32 == 0);
            return (kv || q8) && paddedD <= maxHead && paddedDV <= maxHead && wholeHalves && tileBytes <= _opt.MaxSharedMemory;
        }

        long parts = SplitFlash(plan) ? 2 : 1;
        long kvHalves = parts * (32 * (paddedD + 8) + 32 * (paddedDV + 8));
        long buffer = Math.Max(kvHalves, parts * 64 * (paddedD + 8)) * 2;
        long sharedBytes = buffer + 4 * 16 * 36 * 4 + 4 * 16 * 40 * 2 * parts + 4 * 256 * 4;
        return kv && paddedD <= 128 && paddedDV <= 128 && sharedBytes <= _opt.MaxSharedMemory;
    }

    /// <summary>The byte-per-value block cache types <c>fe</c> converts into its f16 tiles: q8_0, f8e4m3_b32 and f8e4m3 (not q4_0).</summary>
    private static bool FeByteQuantizedKv(DataType type) => type == DataType.Q8_0 || type == DataType.F8E4M3_B32 || type == DataType.F8E4M3;

    /// <summary>
    /// Whether bidirectional attention on a device without the tensor-core flash kernels runs the f32 encoder flash kernel
    /// <c>fes</c> (64 queries per workgroup, <see cref="SimtFlashLanes"/> lanes per query, K/V tiles shared): the forms <c>fe</c> serves
    /// (see <see cref="EncoderFlash"/>) with head sizes that are multiples of 8 up to 64, multiples of 8 up to 128 (two lanes per query)
    /// and of 16 up to 256 (four lanes) where the device has subgroup operations, unless <c>SHARPLIGHT_ATTN_FES=0</c>.
    /// The per-query kernel re-reads every key for each query (vit-base on an integrated GPU: 16.5 ms per layer).
    /// </summary>
    private bool SimtEncoderFlash(AttentionPlan plan)
    {
        var a = plan.Node.Attributes;
        bool plain = plan.Full && plan.Spans is null && plan.Sinks is null && plan.Runs is null && plan.Selection is null
                     && a.Get("window", 0) == 0 && !a.Get("causal", false) && a.Get("softcap", 0f) <= 0
                     && a.Get<float[]?>("alibi_slopes", null) is null && a.Get<float[]?>("position_bias", null) is null;
        bool kv = (plan.K.Type == DataType.F32 || plan.K.Type == DataType.F16) && plan.V.Type == plan.K.Type;
        int lanes = SimtFlashLanes(plan);
        // Several lanes per query sum their partial scores by subgroup shuffles: the subgroup must hold a query's lanes.
        bool lanesFit = lanes == 1 || (_opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize >= lanes);
        long sharedBytes = SimtFlashKeys(plan) * (plan.D + plan.DV) * 4;
        return DiagnosticSwitches.AttentionSimtFlash && plain && kv && plan.HQ % plan.HKV == 0 && plan.D % (4 * lanes) == 0
               && plan.D % 8 == 0 && plan.DV % (4 * lanes) == 0 && plan.DV % 8 == 0 && plan.D <= 256 && plan.DV <= 256 && lanesFit
               && sharedBytes <= _opt.MaxSharedMemory;
    }

    /// <summary>
    /// Lanes per query of <c>fes</c> (<c>FS_DS</c>): 1 for head sizes up to 64, 2 up to 128, 4 up to 256, so every lane keeps at most
    /// 16 float4s of the query and of the output accumulators in registers.
    /// </summary>
    private static int SimtFlashLanes(AttentionPlan plan)
    {
        long d = Math.Max(plan.D, plan.DV);
        return d <= 64 ? 1 : d <= 128 ? 2 : 4;
    }

    /// <summary>Keys per K/V tile of <c>fes</c> (<c>FS_BC</c>): 32, 16 above D + DV = 256 (the tiles stay within 32 KiB).</summary>
    private static long SimtFlashKeys(AttentionPlan plan) => plan.D + plan.DV > 256 ? 16 : 32;

    /// <summary>The <c>fes</c> variant (see <see cref="SimtEncoderFlash"/>): grid (heads, 64-query blocks, sequences x key ranges).</summary>
    private KernelVariant SimtFlashVariant(AttentionPlan plan, int keySplits)
    {
        var q = plan.Q;
        var macros = new Dictionary<string, string>(plan.Macros)
        {
            ["FA_KSPLIT"] = keySplits.ToString(CultureInfo.InvariantCulture),
            ["FS_DS"] = SimtFlashLanes(plan).ToString(CultureInfo.InvariantCulture),
            ["FS_BC"] = SimtFlashKeys(plan).ToString(CultureInfo.InvariantCulture),
        };
        var kernel = Lib("attention.slang", "fes", macros);
        if (plan.SequenceRows > 0)
        {
            long sequenceRows = plan.SequenceRows;
            return new KernelVariant(FlashWhen(plan), kernel,
                b => Grid.Sequences(plan.HQ, Grid.Div(sequenceRows, 64), Rows(b, q) / sequenceRows * keySplits));
        }

        return new KernelVariant(FlashWhen(plan), kernel, b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), 64), (uint)keySplits));
    }

    /// <summary>
    /// Whether flash attention over f32 K/V runs in the split-f16 form (FA_SPLIT: hi·hi + hi·lo + lo·hi products, near-f32
    /// accuracy): under strict precision, unless disabled with <c>SHARPLIGHT_ATTN_SPLIT_F16=0</c>. Each query row, key row and V
    /// tile whose largest magnitude is outside [2^-6, 2^15) is scaled by a power of two into f16's range before the split, so any
    /// magnitude keeps its accuracy (in range they are split unscaled, as validated). Reduced precision
    /// and fast matrix precision use single f16 products.
    /// </summary>
    private bool SplitFlash(AttentionPlan plan)
        => plan.K.Type == DataType.F32 && !ReducedPrecision(plan) && !FastMatrixProducts && DiagnosticSwitches.AttentionSplitHalf;

    /// <summary>Whether f16 products are allowed: by the compile options or by the node (<see cref="StandardOps.F16ProductsAttribute"/>).</summary>
    private bool ReducedPrecision(AttentionPlan plan)
        => HalfActivations || plan.Node.Attributes.Get(StandardOps.F16ProductsAttribute, false);

    /// <summary>
    /// Key ranges per query block of bidirectional flash attention (FA_KSPLIT): enough workgroups for about
    /// <see cref="FlashTargetWorkgroups"/>, at least two key tiles per range, at most 8 ranges (<c>fe</c>'s encoder tiles: the
    /// estimate of <see cref="EncoderKeyRanges"/>; <c>fa</c> on 8x8 fragments with single f16 products, <see cref="MetalFlashKeySplits"/>); 1 when the attention has spans,
    /// a window, causal masking or sinks, or when <c>SHARPLIGHT_ATTN_FA_KSPLIT=0</c>. Causal prompt attention on <c>fe</c> takes the
    /// adaptive key ranges of <see cref="CausalKeyRanges"/> instead.
    /// </summary>
    private int FlashKeySplits(AttentionPlan plan, long maxRows)
    {
        var a = plan.Node.Attributes;
        if (CausalKeyRanges(plan) is > 1 and var ranges)
        {
            return ranges;
        }

        if (!plan.Full || plan.Spans is not null || plan.Sinks is not null || a.Get("window", 0) > 0 || a.Get("causal", false)
            || !DiagnosticSwitches.AttentionFlashKeySplit || Frag8Flash(plan))
        {
            return 1;
        }

        long sequences = plan.SequenceRows > 0 ? Math.Max(1, maxRows / plan.SequenceRows) : 1;
        long rowsPerSequence = plan.SequenceRows > 0 ? plan.SequenceRows : maxRows;
        long keys = plan.SequenceRows > 0 ? BatchedAttention.SequenceKeys(plan.Node) : plan.K.Symbol is null ? plan.K.Shape[0] : Bound(Dim.Sym(plan.K.Symbol));
        long blockRows = EncoderFlash(plan) ? FeBlockRows(plan) : !CanUseFlashAttention(plan) ? 64 : 32;
        long workgroups = plan.HQ * ((rowsPerSequence + blockRows - 1) / blockRows) * sequences;
        if (EncoderFlash(plan) && RegisterSoftmax(plan) && EncoderTiles(plan))
        {
            // fe's encoder tiles (#1693): key ranges of at least EncoderRangeKeys keys, as many as the cost estimate of
            // EncoderKeyRanges picks (#1822).
            if (DiagnosticSwitches.AttentionEncoderRanges is int forced)
            {
                return (int)Math.Clamp(Math.Min(forced, (keys + 31) / 32 / 2), 1, 8);
            }

            long units = _opt.ComputeUnits > 0 ? _opt.ComputeUnits : FlashTargetWorkgroups / 4;
            return EncoderKeyRanges(workgroups, keys, units);
        }

        if (SmallFragments && !EncoderFlash(plan) && !SplitFlash(plan))
        {
            return MetalFlashKeySplits(workgroups, keys);
        }

        long wanted = (FlashTargetWorkgroups + workgroups - 1) / workgroups;
        return (int)Math.Clamp(Math.Min(wanted, (keys + 31) / 32 / 2), 1, 8);
    }

    /// <summary>
    /// Key ranges per query block of bidirectional <c>fe</c> on encoder tiles (64-query blocks, 32-key tiles): the count of 1 to 8,
    /// with at least <see cref="EncoderRangeKeys"/> keys per range, of least estimated time in key-tile units (#1822). A workgroup costs
    /// <see cref="EncoderTileOverhead"/> + its tiles, stretched by <see cref="EncoderUnitLoad"/> per further workgroup on the busiest
    /// compute unit (<c>ceil(workgroups / units)</c>); ranges add <see cref="EncoderRangeStore"/> per workgroup for the f32 partial rows
    /// and the combine (<see cref="EncoderCombineFixed"/> + <see cref="EncoderCombineBlock"/> per block). So blocks just below the
    /// compute units stay in one range (the combine costs more than the second wave of short ranges saves: DINOv2-B at 336 px batch 1,
    /// 120 blocks on the RTX 4090's 128 SMs, fe 18.0 µs per layer vs 20.2 + combine 4.0 µs in 2 ranges; DINOv2-L, 160 blocks on the
    /// RTX 5090's 170 SMs, 23.3 vs 16.7 + 8.6 µs), while blocks just above them split to avoid a tail wave (DINOv2-S at 518 px, 132
    /// blocks on 128 SMs: 51.0 vs 37.2 + 4.4 µs in 4 ranges) and few blocks over long keys take many (cross attention, 8 blocks over
    /// 4,096 keys: 8 ranges). The constants are a least-squares fit of fe and combine times over DINOv2-S/B/L at 336-518 px, batch 1-8,
    /// on the RTX 4090 (CUDA, head size 64; docs/benchmarks/1822.md).
    /// </summary>
    internal static int EncoderKeyRanges(long blocks, long keys, long units)
    {
        long tiles = (keys + 31) / 32;
        long most = Math.Clamp(keys / EncoderRangeKeys, 1, 8);
        int best = 1;
        double bestCost = double.MaxValue;
        for (int ranges = 1; ranges <= most; ranges++)
        {
            long workgroups = blocks * ranges;
            long perUnit = (workgroups + units - 1) / units;
            double cost = (EncoderTileOverhead + (tiles + ranges - 1) / ranges) * (1 + EncoderUnitLoad * (perUnit - 1));
            if (ranges > 1)
            {
                cost += EncoderRangeStore * workgroups + EncoderCombineFixed + EncoderCombineBlock * blocks;
            }

            if (cost < bestCost)
            {
                best = ranges;
                bestCost = cost;
            }
        }

        return best;
    }

    /// <summary>
    /// Key ranges of bidirectional <c>fa</c> on devices with 8x8 fragments only (<see cref="SmallFragments"/>: Apple GPUs, #1813): as
    /// <c>fe</c>'s encoder tiles did before #1822's estimate (<see cref="EncoderKeyRanges"/>), only while its <paramref name="workgroups"/> leave GPU cores (<see cref="LoweringOptions.GpuCores"/>, 8 when
    /// unknown) idle, with at least <see cref="EncoderRangeKeys"/> keys per range. The fixed <see cref="FlashTargetWorkgroups"/> split
    /// ViT-B/16's 197 keys into 2-3 ranges on the 12-core M6, and the combine re-reads every range's partial rows: per step (12 layers, fp16,
    /// fast precision) ViT-B/16 batch 1 attention 451 + combine 94 µs vs 392 µs in one range, batch 8 2,959 + 735 vs 2,592 µs, DINOv2-L
    /// batch 1 1,810 + 386 vs 1,549 µs (docs/benchmarks/1813.md). Single f16 products only: the split-f16 form (strict precision) keeps the
    /// fixed target, whose shorter ranges sum fewer tiles per f32 chain (Whisper-sized 1,500 keys, 6 heads: max error 1.1e-6 with 3 ranges,
    /// 1.6e-6 in one; <c>TensorOpsFlashAttentionTests</c>' 2e-5 · rms bar).
    /// </summary>
    private int MetalFlashKeySplits(long workgroups, long keys)
    {
        long units = _opt.GpuCores > 0 ? _opt.GpuCores : 8;
        long fill = (units + workgroups - 1) / workgroups;
        return (int)Math.Clamp(Math.Min(fill, keys / EncoderRangeKeys), 1, 8);
    }

    /// <summary>
    /// Most key ranges per query block of causal prompt attention on <c>fe</c> (<c>FE_KCHUNK</c>, adaptive key ranges), or 1 where it keeps
    /// one workgroup per block. At long contexts the blocks of a pass read nearly the same keys, so a grid of few waves loses its last
    /// one (RTX PRO 6000, Qwen3.8-27B at 2,048 rows: 24 heads x 32 blocks on 2 x 188 workgroup slots, 2.04 waves run as 3); the kernel
    /// splits each block's keys into ranges of about <see cref="DiagnosticSwitches.AttentionCausalKeyChunk"/> keys from its n_past (blocks
    /// of one range write their output directly, and the combine skips their rows), so short contexts keep the unsplit form. On the
    /// generated kernel only (not the hand-written CUDA kernel, which has its own tail split; no windows or sinks), up to as many ranges as
    /// the compiled context needs, at most <see cref="DiagnosticSwitches.AttentionCausalKeyRanges"/> (#1332). Multi-sequence steps (contiguous
    /// or paged caches) split each run's blocks alike, in prompt-only and mixed steps (<see cref="MixedAttention"/>), so a prompt's rows
    /// sum alike in the session and the batch decoder (#1362).
    /// </summary>
    private int CausalKeyRanges(AttentionPlan plan)
    {
        long chunk = DiagnosticSwitches.AttentionCausalKeyChunk;
        bool form = chunk > 0 && !plan.Full && (plan.Seq is null || plan.Runs is not null) && plan.Sinks is null
                    && plan.Node.Attributes.Get("window", 0) == 0 && !plan.Macros.ContainsKey("LOOKAHEAD");
        if (!form || !CanUseFlashAttention(plan) || !CausalFlash(plan) || Frag8Flash(plan) || NativeFlashAttention(plan) || WorkgroupMatrixFlash(plan))
        {
            return 1;
        }

        long ranges = (_opt.Compile.ContextLength + chunk - 1) / chunk;
        return (int)Math.Clamp(ranges, 1, DiagnosticSwitches.AttentionCausalKeyRanges);
    }

    /// <summary>The <c>FE_KCHUNK</c> macro (with the block rows the combine needs) of causal flash attention split into key ranges.</summary>
    private void AddCausalKeyRangeMacros(AttentionPlan plan, Dictionary<string, string> macros)
    {
        macros["FE_KCHUNK"] = DiagnosticSwitches.AttentionCausalKeyChunk.ToString(CultureInfo.InvariantCulture);
        macros["FE_BR"] = FeBlockRows(plan).ToString(CultureInfo.InvariantCulture);
    }

    /// <summary>Merges the key-range partials of split flash attention into the output.</summary>
    /// <param name="plan">The attention.</param>
    /// <param name="part">The partials' scratch.</param>
    /// <param name="keySplits">Key ranges per block (the most of them with adaptive key ranges).</param>
    /// <param name="when">Steps whose flash variant wrote partials.</param>
    /// <param name="mixedWhen">Steps of the mixed form (<see cref="MixedAttention"/>), whose flash variant wrote partials of the long runs'
    /// rows only (adaptive key ranges), or null.</param>
    /// <param name="flashRows">The step row counts <paramref name="when"/> holds for, when it depends on them alone (no decode or mixed form;
    /// the o projection's f16 copy, <see cref="AttentionHalfCopy"/>), or null.</param>
    /// <param name="codes">The integer q8_1 codes the combine writes at its steps instead of the f32 launch (<see cref="PlanAttentionQ8Output"/>,
    /// #1741), or null.</param>
    private void EmitFlashCombine(AttentionPlan plan, TensorRef part, int keySplits, Func<Bindings, bool> when, Func<Bindings, bool>? mixedWhen = null,
        Func<long, bool>? flashRows = null, AttentionSplitStore? codes = null)
    {
        var q = plan.Q;
        var o = plan.Output;
        if (codes is not null)
        {
            // The codes' forms (O_Q8 1 / 2, fixed key ranges only) at their steps, the plain combine at the others.
            var plain = when;
            when = b => plain(b) && !codes.Stores(b);
            Emit($"attention {plan.Node.Output.Name} combine →int8 q8", [plan.Node], codes.Variants,
                [Pointer(part), Pointer(o), Pointer(o), Pointer(codes.Copy), TokenArg(q), new FloatArg(codes.CodeScale!.Value)], [part], [o, codes.Copy]);
        }

        var macros = new Dictionary<string, string>(plan.Macros) { ["SPLITS"] = keySplits.ToString(CultureInfo.InvariantCulture) };
        bool causal = CausalKeyRanges(plan) > 1;
        if (causal)
        {
            AddCausalKeyRangeMacros(plan, macros);
        }

        // Adaptive key ranges of a multi-sequence step: the combine finds each row's block in the runs table.
        var seq = causal && plan.Runs is not null ? plan.Seq : null;
        var runs = seq is not null ? plan.Runs : null;
        KernelArg[] args = [Pointer(part), Pointer(o), Pointer(o), .. causal ? (KernelArg[])[new PointerArg(_runtime, 0)] : [], .. SeqArgs(seq, runs), TokenArg(q)];
        var variants = new List<KernelVariant>();
        if (causal && runs is not null && mixedWhen is not null)
        {
            var mixedMacros = new Dictionary<string, string>(macros) { ["MIX_RUN"] = MixedFlashMinRunRows.ToString(CultureInfo.InvariantCulture) };
            // No blocks where the flash half has none (no run can be long, see SkipWithoutLongRuns).
            variants.Add(SkipWithoutLongRuns(new KernelVariant(mixedWhen, Lib("attention.slang", "combine", mixedMacros), b => Grid.Rows(plan.HQ, Rows(b, q))), q, runs));
        }

        if (!causal && mixedWhen is null && codes is null && AttentionHalfCopy(plan, flashRows) is { } copy)
        {
            // #1797: the o projection's row-ranged f16 input from the combine.
            EmitFlashCombineHalfCopy(plan, part, macros, when, copy);
            return;
        }

        variants.Add(new KernelVariant(when, Lib("attention.slang", "combine", macros), b => Grid.Rows(plan.HQ, Rows(b, q))));
        Emit($"attention {plan.Node.Output.Name} combine", [plan.Node], variants, args, [part, .. PresentTables(seq, runs)], [o]);
    }

    /// <summary>The <c>combine</c> of <paramref name="keySplits"/> fixed key ranges with <paramref name="extra"/> macros (one workgroup per head and row).</summary>
    private KernelVariant FlashCombineVariant(AttentionPlan plan, int keySplits, Func<Bindings, bool> when, Dictionary<string, string> extra)
    {
        var macros = new Dictionary<string, string>(plan.Macros) { ["SPLITS"] = keySplits.ToString(CultureInfo.InvariantCulture) };
        foreach (var (name, value) in extra)
        {
            macros[name] = value;
        }

        var q = plan.Q;
        return new KernelVariant(when, Lib("attention.slang", "combine", macros), b => Grid.Rows(plan.HQ, Rows(b, q)));
    }

    /// <summary>
    /// Bindings for which the flash variant is chosen (when the device supports it). Causal attention keeps rows up to
    /// <see cref="InvariantRows"/> on the kernel of single rows: flash attention rounds differently, so a verification step of
    /// 8 rows (one run) would not reproduce the single-row logits (#450). With split-K decoding, steps of fewer than
    /// <see cref="AttentionPlan.FlashRows"/> rows stay on it too (<see cref="FlashRowsFor"/>, #546).
    /// </summary>
    private Func<Bindings, bool> FlashWhen(AttentionPlan plan)
    {
        var q = plan.Q;
        var runs = plan.Runs;
        long fewRows = plan.Full ? SplitMaxRows : SplitRows;
        long flashRows = plan.FlashRows;
        if (runs is null)
        {
            var rows = FlashRowsWhen(plan);
            return b => rows(Rows(b, q));
        }

        return b => DiagnosticSwitches.AttentionSequenceFlash && Rows(b, q) > fewRows && Rows(b, q) >= RunFlashRows * Rows(b, runs)
                    && Rows(b, q) >= flashRows;
    }

    /// <summary>The step row counts for which <see cref="FlashWhen"/> selects the flash variant of <paramref name="plan"/> without a runs table.</summary>
    private Func<long, bool> FlashRowsWhen(AttentionPlan plan)
    {
        long fewRows = plan.Full ? SplitMaxRows : SplitRows;
        long from = plan.Full ? plan.FlashRows : Math.Max(plan.FlashRows, RunFlashRows);
        return rows => rows > fewRows && rows >= from;
    }

    /// <summary>
    /// Rows of a step (all runs together) from which causal attention takes flash attention instead of split-K decoding, or 0 for the general
    /// rule (<see cref="FlashWhen"/>: 8 rows per run). Flash attention gives a head's whole key range to one workgroup per run and query
    /// tile, so a few rows take as long as a tile of them and most of a large GPU idles; split-K decoding spreads the keys, and its time
    /// grows with rows x (heads, and key / value heads: each reads K / V once). Both grow with the context, so the row count at which they
    /// meet hardly depends on it (from about 1000 keys; at 256 keys decode costs 0 to 9 % of a step, 0.1-0.3 ms). Measured on 188 SMs in
    /// rows (benchmarks.md §292): Vulkan 24 at 32 heads / 8 KV heads, 40 at 28 / 4, 38 at 16 / 8, beyond 64 at 4 / 1; CUDA 20-30, 46, -, beyond 64.
    /// The rule stays at or below these and follows the compute units (below 8 rows or without a count: the general rule). On CUDA only
    /// the hand-written decode kernel gains beyond 8 rows; <c>decode</c> does not (it serves only shapes the hand-written kernel cannot, or
    /// with <c>SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1</c>).
    /// </summary>
    private long FlashRowsFor(AttentionPlan plan, long headsPerGroup)
    {
        if (DiagnosticSwitches.AttentionFlashRows is { } forced)
        {
            return Math.Min(forced, DecodeMaxSequenceRows + 1);
        }

        bool native = NativeDecodeForm(plan) && headsPerGroup <= 8 && !FusedDecodeCombine(plan, headsPerGroup);
        if (_opt.ComputeUnits <= 0 || (_opt.Target == ShaderTarget.Ptx && !native))
        {
            return 0;
        }

        long rows = 16L * _opt.ComputeUnits / (3 * (2 * plan.HKV + plan.HQ));
        return rows <= 8 ? 0 : Math.Min(rows, DecodeMaxSequenceRows + 1);
    }

    /// <summary>
    /// Whether split-K decoding of <paramref name="plan"/> with <paramref name="headsPerGroup"/> query heads per workgroup merges its partials
    /// itself (<see cref="FusedDecodeCombineMaxWidth"/>): not where the hand-written CUDA decode kernel serves the rows, which is faster than
    /// <c>decode</c> with the fused combine at every row count (#679, benchmarks.md §294; <c>SHARPLIGHT_ATTN_DECODE_FUSED_NATIVE=1</c> keeps the fused combine).
    /// Without cross-workgroup fences, Metal's coherent device memory serves the hand-off (<see cref="DeviceFeatures.CoherentDeviceMemory"/>, #934).
    /// </summary>
    private bool FusedDecodeCombine(AttentionPlan plan, long headsPerGroup)
        => DiagnosticSwitches.AttentionDecodeFusedCombine && (_opt.CrossWorkgroupFences || (_opt.Target == ShaderTarget.Metal && _opt.Has(DeviceFeatures.CoherentDeviceMemory)))
           && headsPerGroup * plan.DV <= (DiagnosticSwitches.AttentionDecodeFusedWidth ?? FusedDecodeCombineMaxWidth)
           && (DiagnosticSwitches.AttentionDecodeFusedOverNative || !(NativeDecodeForm(plan) && headsPerGroup <= 8));

    /// <summary>
    /// Split-K flash decoding (<c>decode</c> in attention.slang): one workgroup per (GQA group, query row, key range), so
    /// K/V rows are read once per group; the number of key ranges follows each row's context length at run time (short
    /// contexts run one range and skip the combine). Needs subgroup shuffles/reductions and head sizes that are multiples
    /// of 8; returns null when it does not apply (the per-head kernels are the fallback). On the Apple M6 batched decode of 8-64 rows reads the
    /// cache at 82-97 % of the device's read bandwidth with the default configuration; no split / batch alternative won consistently (#920, benchmarks.md §323).
    /// </summary>
    /// <summary>
    /// Key rows each lane group of the decode attention takes per batch (<c>DEC_R</c>) unless <c>SHARPLIGHT_ATTN_DECODE_CFG</c> sets
    /// it: 1 on SPIR-V and MSL (batched decode spreads over more workgroups, see <see cref="DecodeAttention"/>), 4 on PTX, where the
    /// CUDA form keeps more loads in flight per lane (RTX PRO 4500, Qwen3-0.6B single-sequence decode: 1.68 → 1.51 ms of GPU time
    /// per step; batched steps see benchmarks section 53). MSL with 2 rows (#2473, <c>SHARPLIGHT_ATTN_DECODE_MACROS=DEC_R=2</c>): the lane
    /// group rescales its sums once per batch, so the launch draws less at depth (Apple M6, Qwen3-4B alone at 16,384 keys 7.7 → 6.9 W
    /// at the same launch time, the model 29.89 → 29.88 tok/s at 7.8 → 7.3 W), but a short context's launch takes 9.5 instead of 8.1 µs
    /// (depth 0 and 4,096: 0.1-0.25 % fewer tok/s), so 1 stays (docs/benchmarks/2473.md) and long key ranges take two rows through
    /// <see cref="DecodeLongRowsPerBatch"/> (#2479).
    /// </summary>
    private long DecodeRowsPerBatch => _opt.Target == ShaderTarget.Ptx ? 4 : 1;

    /// <summary>
    /// Key rows each lane group takes per batch in long key ranges (<c>DEC_LONG_R</c>, with <see cref="DecodeLongRangeKeys"/>), or 0 for
    /// <see cref="DecodeRowsPerBatch"/> everywhere: 2 on MSL where a batch has one row (#2479, docs/benchmarks/2479.md). A range of at
    /// least <see cref="DecodeLongRangeKeys"/> keys runs whole batches of that many rows without masks, then its last keys in batches of
    /// <c>DEC_R</c> rows; the key ranges themselves (<c>DEC_BC</c>, <c>DEC_MIN_KEYS</c>, the split count) stay <c>DEC_R</c>'s, so
    /// <see cref="DecodeAttentionPlan"/> does not know the form. The lane group rescales its sums once per batch, which is a good part
    /// of what the memory-bound launch draws power for: Apple M6, Qwen3-4B 4-bit at depth 4,096 / 8,192 / 16,384 48.31 → 48.42 /
    /// 39.96 → 40.12 / 29.60 → 29.89 tok/s at 7.2 → 6.9 / 7.3 → 6.9 / 7.4 → 6.7 W (rotated medians). Short ranges keep one row: a launch that runs
    /// two-row batches in ranges of 130-170 keys takes 1-1.5 µs longer (depth 0: 60.99 → 60.81 tok/s with the form in every range).
    /// </summary>
    private long DecodeLongRowsPerBatch => _opt.Target == ShaderTarget.Metal ? 2 : 0;

    /// <summary>Keys of a key range from which the decode attention takes <see cref="DecodeLongRowsPerBatch"/> rows per batch (<c>DEC_LONG_KEYS</c>).</summary>
    private const long DecodeLongRangeKeys = 512;

    /// <summary>
    /// The decode attention's split configuration for head size <paramref name="headSize"/> (<c>SHARPLIGHT_ATTN_DECODE_CFG</c>: workgroups
    /// the split count aims for, minimum keys per range, maximum ranges): the switch's, or its default 1024 / 128 / 64 on SPIR-V and MSL.
    /// On PTX 512 / 128 / 64, so that batched decode at 64 sequences runs one key range per row and skips the combine (RTX PRO 4500,
    /// 64 sequences at depth 256: gpt-oss-20b 18.15 → 17.93 ms, Qwen3-8B-FP8 18.00 → 17.56 ms per step; 16 sequences at 3500-token
    /// contexts: Qwen3-8B-FP8 23.54 → 23.15 ms, gpt-oss-20b 14.13 → 14.23 ms, benchmarks.md §58), and up to head size 64 1024 / 256 / 128:
    /// the 256-key minimum keeps short batched contexts on one range per row while long contexts spread over twice the workgroups
    /// (gpt-oss-20b at 128K keys, 1 / 4 streams 9.99 / 25.52 → 9.42 / 24.69 ms per step, at 32K 4 streams 11.88 → 11.66 ms; at head
    /// size 128 the same configuration cost Qwen3-8B-FP8 1.5-4.4 %, benchmarks.md §65.4). On SPIR-V and MSL head sizes of 256 and more
    /// (a whole subgroup per key row) take two rows per lane group and batch (the fourth entry, <c>DEC_R</c>), so a lane keeps as many
    /// loads in flight as at head size 128: Qwen3.8 27B at 128K keys on Vulkan 39.43 → 37.72 ms per step (four rows 37.54; on PTX two rows
    /// cost 2 %, benchmarks.md §74).
    /// </summary>
    private static int[] DecodeConfig(ShaderTarget target, long headSize)
        => DiagnosticSwitches.AttentionDecodeConfigSet ? DiagnosticSwitches.AttentionDecodeConfig
            : target != ShaderTarget.Ptx ? (headSize >= 256 ? [.. DiagnosticSwitches.AttentionDecodeConfig, 2] : DiagnosticSwitches.AttentionDecodeConfig)
            : headSize <= 64 ? [1024, 256, 128] : [512, 128, 64];

    /// <summary>Workgroups the split count of the decode attention aims for (<c>DEC_TARGET_WG</c>, see <see cref="DecodeConfig"/>).</summary>
    private static long DecodeTargetWorkgroups(int[] cfg) => cfg[0];

    private DecodeAttentionPlan? DecodeAttention(AttentionPlan plan, bool flash, long sliceRows)
    {
        const long threads = 128;
        int sg = _opt.SubgroupSize;
        if (plan.Full || !DiagnosticSwitches.AttentionDecode || !_opt.Has(DeviceFeatures.SubgroupOps) || sg < 1 || sg > threads || threads % sg != 0
            || plan.HQ % plan.HKV != 0 || plan.D % 8 != 0 || plan.DV % 8 != 0 || plan.D > 512 || plan.DV > 512)
        {
            return null;
        }

        long group = plan.HQ / plan.HKV;
        long headsPerGroup = Math.Clamp(DiagnosticSwitches.AttentionDecodeHeadsPerGroup ?? 8, 1, group);
        while (group % headsPerGroup != 0)
        {
            headsPerGroup--;
        }

        // KLANES lanes own one key row and the matching value row (8 dims per lane and 16-byte load); each lane group
        // takes DEC_R rows per batch: one (until round 10: about 8 loads per lane in flight, e.g. 4 rows at D = 128). The
        // smaller batch shortens the minimum key range per split, so batched decode spreads over more workgroups, and fewer
        // registers stay live per lane (RTX PRO 4500, 2048-token contexts: Gemma-3-1B 4.25 / 6.80 → 4.02 / 6.28 ms per step at
        // 16 / 64 sequences, Qwen3-0.6B 22.22 → 20.80 ms at 64; 256-token contexts at 64 sequences: gpt-oss-20b 16.86 → 16.52,
        // Qwen3-8B-FP8 17.23 → 17.04 ms; single sequences unchanged).
        long keyLanes = Math.Min((long)BitOperations.RoundUpToPowerOf2((ulong)Math.Max(plan.D, plan.DV) / 8), sg);
        var extra = DiagnosticSwitches.AttentionDecodeExtraMacros;
        if (extra.TryGetValue("KLANES", out string? lanes))
        {
            keyLanes = long.Parse(lanes, CultureInfo.InvariantCulture);
        }

        long valueSlices = (plan.DV / 8 + keyLanes - 1) / keyLanes;
        int[] cfg = DecodeConfig(_opt.Target, Math.Max(plan.D, plan.DV));
        if (!DiagnosticSwitches.AttentionDecodeConfigSet && _opt.ComputeUnits > 0 && NativeWideDecodeAttention(plan))
        {
            // The wide native form runs one block per SM: splits that fill whole waves (see NativeWideDecodeWaves).
            cfg = [_opt.ComputeUnits * NativeWideDecodeWaves, cfg[1], cfg[2]];
        }

        // Batch-invariant serving: every row splits as a single row does, its partials for all rows of a step in the scratch.
        // (One launch over all rows: the mixed form needs a single slice.)
        long stepRows = plan.Q.Symbol is null ? plan.Q.Shape[0] : Bound(Dim.Sym(plan.Q.Symbol));
        bool perRun = flash && PerRunAttention(plan) && sliceRows >= stepRows;
        long perRunRows = Math.Max(1, stepRows);
        if (perRun)
        {
            long splitCap = PerRunDecodeScratchBytes / Math.Max(1, perRunRows * plan.HQ * (plan.DV + 4) * 4);
            cfg = [cfg[0], cfg[1], (int)Math.Clamp(splitCap, 1, cfg[2]), .. cfg[3..]];
        }

        long rowsPerBatch = cfg.Length > 3 ? cfg[3] : DecodeRowsPerBatch;
        if (extra.TryGetValue("DEC_R", out string? rowsText))
        {
            rowsPerBatch = long.Parse(rowsText, CultureInfo.InvariantCulture);
        }

        long batch = rowsPerBatch * threads / keyLanes;
        long subgroups = threads / sg;
        // The subgroups' merged states take 4 bytes per head and value: wide heads take fewer heads per workgroup where they do not
        // fit (Gemma 4's 512-wide global heads, 8 per KV head, in Vulkan's 48 KiB: 4 heads per workgroup).
        long SharedBytes(long heads) => 4 * subgroups * heads * (2 + valueSlices * keyLanes * 8);
        while (SharedBytes(headsPerGroup) > _opt.MaxSharedMemory && headsPerGroup > 1)
        {
            headsPerGroup--;
            while (group % headsPerGroup != 0)
            {
                headsPerGroup--;
            }
        }

        if (SharedBytes(headsPerGroup) > _opt.MaxSharedMemory)
        {
            return null;
        }

        // Fewer than 8 workgroups per key range (few KV heads, e.g. Gemma-3-1B's single one): shorter ranges, so short
        // (sliding-window) contexts still spread over enough workgroups. Where a few-row form takes the launches of up to
        // FewRowDecodeMaxRows rows, the full group's launches have more rows' workgroups per key range than that, each with many heads:
        // longer ranges instead (FewRowFullFormKeys).
        long fewHeads = FewRowDecodeHeads(group, headsPerGroup);
        long groups = plan.HKV * (group / headsPerGroup);
        long MinKeys(long workgroups, long factor)
        {
            long target = factor > 1 ? cfg[1] * factor : Math.Clamp(cfg[1] * workgroups / 8, 1, cfg[1]);
            return Math.Max(batch, (target + batch - 1) / batch * batch);
        }

        long minKeys = MinKeys(groups, fewHeads > 0 ? FewRowFullFormKeys : 1);

        var q = plan.Q;
        plan.FlashRows = flash ? FlashRowsFor(plan, headsPerGroup) : 0;
        // A session's rows go to flash attention from where a one-run multi-sequence step's do (FlashWhen); without flash attention (subgroups
        // other than 32 lanes: RADV's 64, llvmpipe's 8) split-K decoding serves as many rows as in multi-sequence compiles, so the session's
        // prompt chunks of up to 64 rows compute the one-slot decoder's logits (#885; they took the per-(head, query) kernel above 4 rows).
        long maxRows = plan.Seq is null && flash ? Math.Max(SplitRows, Math.Max(plan.FlashRows, RunFlashRows) - 1) : Math.Min(DecodeMaxSequenceRows, sliceRows);
        // Sliding-window layers whose window fits one key range never split (decode_split_keys: a range has DEC_MIN_KEYS keys at least).
        long window = SplitWindow(plan);
        var flashWhen = flash ? FlashWhen(plan) : null;
        if (TensorCoreWideDecode(plan, maxRows, flashWhen) is { } wide)
        {
            return wide;
        }

        if (perRun)
        {
            // Every step's short runs, whatever its rows (see PerRunAttention).
            maxRows = perRunRows;
        }

        long invariantRows = perRun ? maxRows : InvariantRows;
        DecodeAttentionPlan Form(long heads, long workgroups, long keys, long rows, long target, long wave, Func<Bindings, bool> when, DecodeAttentionPlan? fewRows)
        {
            var macros = new Dictionary<string, string>(plan.Macros);
            (string Name, long Value)[] decodeMacros =
            [
                ("HPW", heads), ("KLANES", keyLanes), ("DEC_WG", threads), ("DEC_R", rowsPerBatch), ("DEC_BC", batch),
                ("DEC_MAX_SPLITS", cfg[2]), ("DEC_MIN_KEYS", keys), ("DEC_TARGET_WG", target),
                .. DecodeLongRowsPerBatch > rowsPerBatch ? [("DEC_LONG_R", DecodeLongRowsPerBatch), ("DEC_LONG_KEYS", DecodeLongRangeKeys)] : Array.Empty<(string, long)>(),
            ];
            foreach (var (name, value) in decodeMacros)
            {
                macros[name] = value.ToString(CultureInfo.InvariantCulture);
            }

            foreach (var (name, value) in extra)
            {
                if (name is not ("KLANES" or "DEC_R"))
                {
                    macros[name] = value;
                }
            }

            if (invariantRows > 1)
            {
                macros["DEC_INVARIANT_ROWS"] = invariantRows.ToString(CultureInfo.InvariantCulture);
            }

            // Workgroups that share a KV head (SharedKvWaveGroups or more per KV head) keep the wave target beyond the wave too.
            bool waveAll = wave > 0 && group / heads >= SharedKvWaveGroups;
            if (wave > 0)
            {
                macros["DEC_WAVE_WG"] = wave.ToString(CultureInfo.InvariantCulture);
                if (waveAll)
                {
                    macros["DEC_WAVE_ALL"] = "1";
                }
            }

            var (rowWave, rowLongWave, rowLongKeys) = wave > 0 ? SingleRowDecodeWorkgroups(Math.Max(plan.D, plan.DV)) : default;
            if (rowWave > 0)
            {
                macros["DEC_ROW_WG"] = rowWave.ToString(CultureInfo.InvariantCulture);
                if (rowLongWave > 0)
                {
                    macros["DEC_ROW_LONG_WG"] = rowLongWave.ToString(CultureInfo.InvariantCulture);
                    macros["DEC_ROW_LONG_KEYS"] = rowLongKeys.ToString(CultureInfo.InvariantCulture);
                }
            }

            if (perRun)
            {
                macros["MIX_RUN"] = MixedFlashMinRunRows.ToString(CultureInfo.InvariantCulture);
            }

            long oneRange = perRun ? 0 : NativeDecodeOneRangeWorkgroups(plan, heads);
            if (oneRange > 0)
            {
                macros["DEC_ONE_RANGE_WG"] = oneRange.ToString(CultureInfo.InvariantCulture);
            }

            return new DecodeAttentionPlan
            {
                Macros = macros,
                Groups = workgroups,
                MaxRows = rows,
                TargetWorkgroups = target,
                WaveWorkgroups = wave,
                WaveAtEveryRow = waveAll,
                RowWorkgroups = rowWave,
                MaxSplitCount = cfg[2],
                InvariantRows = invariantRows,
                SingleRange = window > 0 && window <= keys,
                OneRangeWorkgroups = oneRange,
                When = when,
                FewRows = fewRows,
                PerRun = perRun,
            };
        }

        Func<Bindings, bool> when = perRun ? _ => true : b => Rows(b, q) <= maxRows && (flashWhen is null || !flashWhen(b));
        DecodeAttentionPlan? few = null;
        if (fewHeads > 0 && !perRun)
        {
            // Up to InvariantRows rows too: those launches split each row as a single-row launch does, so they take the single rows' form.
            long fewRows = Math.Min(maxRows, Math.Max(FewRowDecodeMaxRows, InvariantRows));
            long fewGroups = plan.HKV * (group / fewHeads);
            long fewWave = WaveDecodeWorkgroups(DiagnosticSwitches.AttentionDecodeFewWavePerCore ?? FewRowDecodeWorkgroupsPerCore);
            few = Form(fewHeads, fewGroups, MinKeys(fewGroups, 1), fewRows, fewWave > 0 ? fewWave : DecodeTargetWorkgroups(cfg), 0, b => Rows(b, q) <= fewRows && when(b), null);
        }

        // The single form aims for one wave while the launch's rows fit in it (DEC_WAVE_WG), the configured target above. Next to a few-row
        // form the full group serves only launches of more than FewRowDecodeMaxRows rows: the configured target alone.
        long wave = few is null ? WaveDecodeWorkgroups(DiagnosticSwitches.AttentionDecodeWavePerCore ?? SingleDecodeWorkgroupsPerCore) : 0;
        return Form(headsPerGroup, groups, minKeys, maxRows, DecodeTargetWorkgroups(cfg), wave, when, few);
    }

    /// <summary>
    /// One wave of resident decode workgroups on an Apple GPU, <paramref name="perCore"/> per GPU core (<see cref="LoweringOptions.GpuCores"/>),
    /// so a row's key ranges all run at once; 0 where the core count is unknown (other providers, profiles of known families) or
    /// <c>SHARPLIGHT_ATTN_DECODE_CFG</c> is set (the configured target then applies). The few-row form aims for it at every row count
    /// (<see cref="FewRowDecodeWorkgroupsPerCore"/>); the single form, where no few-row form serves its rows, while its rows fit in it
    /// (<see cref="SingleDecodeWorkgroupsPerCore"/>, <see cref="DecodeAttentionPlan.WaveWorkgroups"/>).
    /// </summary>
    private long WaveDecodeWorkgroups(long perCore)
        => _opt.GpuCores > 0 && !DiagnosticSwitches.AttentionDecodeConfigSet ? _opt.GpuCores * perCore : 0;

    /// <summary>
    /// Workgroups per GPU core the few-row decode form aims for (<see cref="WaveDecodeWorkgroups"/>; its workgroups take one query
    /// head each in the measured case). Qwen2.5-0.5B (14 heads, one per workgroup) on the 12-core Apple M6 at depth 8,192: 64 ranges of 128
    /// keys (896 workgroups) 76 µs of attention per layer, 4 ranges 66, 6 ranges (84 workgroups, the 96 target) 39, 7 ranges (98: just over
    /// a wave) 4.43 against 4.0 ms per step, 8 ranges 56 µs, 12 ranges 52; single-row decode 4.83 → 4.0 GPU ms per step, at depth 2,048 19 →
    /// 13 µs per layer; 8 / 16 rows at depth 4,000 11.6 / 27.2 → 9.7 / 22.5 ms per step (benchmarks/1405.md).
    /// </summary>
    private const long FewRowDecodeWorkgroupsPerCore = 8;

    /// <summary>
    /// Workgroups per GPU core the single decode form aims for where no few-row form serves its rows and the launch's rows fit in one wave (<see cref="WaveDecodeWorkgroups"/>;
    /// GQA groups of up to 4 heads, all in one workgroup, head sizes 128-512). Apple M6 (12 cores), decode attention per layer (split kernel +
    /// combine) at depth 4,096 / 16,384, 1024 → 48 workgroups: Qwen3-0.6B 129 → 119 / 480 → 462 µs, Llama-3.1-8B 140 → 125 / 486 → 474,
    /// Gemma 4 12B's global layers (head size 512) 180 → 120 / 963 → 482; 24-48 level, 64-96 in between, 192-384 like 1024. Launches whose
    /// rows go beyond the wave keep the configured target: Llama-3.1-8B's 8 rows at depth 4,000 took 70.6 ms per step with one 4,000-key
    /// range per row (64 workgroups) against 68.2 with 16 ranges (benchmarks/1478.md); except where workgroups share KV heads
    /// (<see cref="SharedKvWaveGroups"/>). Single rows of head sizes up to 64 have their own targets (<see cref="SingleRowDecodeWorkgroups"/>).
    /// </summary>
    private const long SingleDecodeWorkgroupsPerCore = 4;

    /// <summary>
    /// Workgroups a single-row launch of the single decode form aims for on an Apple GPU (<c>DEC_ROW_WG</c>,
    /// <see cref="DecodeAttentionPlan.RowWorkgroups"/>), those it aims for once each of its key ranges then holds <c>Keys</c> keys
    /// (<c>DEC_ROW_LONG_WG</c> / <c>DEC_ROW_LONG_KEYS</c>), or zeros where the wave of <see cref="SingleDecodeWorkgroupsPerCore"/> serves single
    /// rows too: head sizes up to <see cref="SingleRowDecodeMaxHeadSize"/> take <see cref="SingleRowDecodeWorkgroupsPerCore"/> workgroups per
    /// GPU core, and <see cref="SingleRowLongDecodeWorkgroupsPerCore"/> from <see cref="SingleRowLongRangeKeys"/> keys per range (#2541).
    /// <c>SHARPLIGHT_ATTN_DECODE_ROW_WAVE</c> sets the three for every head size.
    /// </summary>
    private (long Workgroups, long LongWorkgroups, long Keys) SingleRowDecodeWorkgroups(long headSize)
    {
        if (DiagnosticSwitches.AttentionDecodeRowWave is { } set)
        {
            return (set[0], set.Length > 1 ? set[1] : 0, set.Length > 2 ? set[2] : SingleRowLongRangeKeys);
        }

        return headSize <= SingleRowDecodeMaxHeadSize && WaveDecodeWorkgroups(1) is > 0 and var cores
            ? (cores * SingleRowDecodeWorkgroupsPerCore, cores * SingleRowLongDecodeWorkgroupsPerCore, SingleRowLongRangeKeys)
            : default;
    }

    /// <summary>
    /// Workgroups per GPU core a single-row launch of the single decode form aims for at head sizes up to
    /// <see cref="SingleRowDecodeMaxHeadSize"/> (<see cref="SingleRowDecodeWorkgroups"/>). SmolLM2-135M (9 heads on 3 KV heads of 64, 3 workgroups
    /// per key range) on the 12-core Apple M6, single-row decode with 16 / 8 / 4 ranges (4 / 2 / 1 workgroups per core): depth 1,024 536 /
    /// 548 / 531 tok/s, 2,048 486 / 502 / 482, 3,072 445 / 464 / 457, 4,096 405 / 405 / 426, 8,192 305 / 307 / 332. The launch itself takes
    /// the same time with any of them (29.1 / 29.5 / 30.2 µs per layer at 4,096): with one workgroup per core the GPU stays in its highest
    /// performance state (P13 against P10.6-11), which this clock-bound model follows. Adopted rule against the wave of 4 per core: +2.0 /
    /// +2.9 / +4.2 / +3.3 / +6.4 % at 1,024 / 2,048 / 3,072 / 4,096 / 8,192, level at depth 0; SmolLM2-360M (5 workgroups per range) +1.8 /
    /// +0.3 / +1.0 % at 1,024 / 4,096 / 8,192. Launches of 2 and 4 rows lose with fewer workgroups (4 rows at depth 4,096: 2.79 ms per step
    /// with 48 workgroups, 3.00 with 24), so they keep <see cref="SingleDecodeWorkgroupsPerCore"/>; head size 128 was not measured
    /// (benchmarks/2541.md).
    /// </summary>
    private const long SingleRowDecodeWorkgroupsPerCore = 2;

    /// <summary>Workgroups per GPU core such a launch aims for from <see cref="SingleRowLongRangeKeys"/> keys per range.</summary>
    private const long SingleRowLongDecodeWorkgroupsPerCore = 1;

    /// <summary>Keys per range from which a single-row launch takes <see cref="SingleRowLongDecodeWorkgroupsPerCore"/> workgroups per core.</summary>
    private const long SingleRowLongRangeKeys = 1024;

    /// <summary>Largest head size whose single decode form has single-row targets of its own (<see cref="SingleRowDecodeWorkgroups"/>).</summary>
    private const long SingleRowDecodeMaxHeadSize = 64;

    /// <summary>
    /// Workgroups per KV head (GQA group / query heads per workgroup) from which the single decode form aims at the wave at every row count
    /// (<see cref="DecodeAttentionPlan.WaveAtEveryRow"/>, <c>DEC_WAVE_ALL</c>), i.e. one key range per row once the launch's rows go beyond it:
    /// where several workgroups read the same keys, splitting a row slows the split kernel itself instead of spreading memory reads. Gemma 4
    /// 12B's global layers (16 heads on one 512-wide KV head, 2 per workgroup: 8 workgroups per KV head) on the 12-core Apple M6 at depth
    /// 4,000, 8 rows: 1.22 ms per layer with one range per row, 1.77 with 2 ranges, 1.90 with 16 (the 1024 target); 91.2 → 84.1 ms per step.
    /// Llama-3.1-8B at the same launch with 1 head per workgroup (4 per KV head) 97.3 → 83.1 ms with one range per row, with 2 heads (2 per KV
    /// head) 67.6 → 68.1, with its default 4 (one per KV head) 68.7 → 70.8: below 4 workgroups per KV head the configured target stays
    /// (benchmarks/1556.md).
    /// </summary>
    private const long SharedKvWaveGroups = 4;

    /// <summary>
    /// Query rows up to which a launch takes the few-row form of the decode attention (<see cref="FewRowDecodeHeads"/>): at 16 rows
    /// Qwen2.5-0.5B's one head per workgroup and its seven heads per workgroup are level, from 32 rows the seven heads win (benchmarks/1005.md).
    /// </summary>
    private const long FewRowDecodeMaxRows = 16;

    /// <summary>
    /// Query heads per workgroup of the few-row form of the decode attention (<see cref="DecodeAttentionPlan.FewRows"/>), or 0 for none: on
    /// Metal, where a GQA group would put more than <see cref="FewRowDecodeMaxHeads"/> heads into one workgroup, the largest divisor of the
    /// group up to that. One row's workgroups each keep fewer heads' queries and accumulators live and the key ranges spread over more
    /// workgroups, while every head reads the cache rows itself (from the GPU's caches at few rows; batches of many rows read too much
    /// and keep the whole group: Qwen2.5-0.5B, 7 heads per KV head, 64 rows at depth 1,500 25.4 against 45.2 ms per step).
    /// Qwen2.5-0.5B on the Apple M6, 1 against 7 heads per workgroup: single-row decode at depth 512 4.37 → 3.29 GPU ms per step
    /// (220 → 287 tok/s, llama.cpp 267), at 8192 6.9 → 4.9 ms; 16 rows at depth 700 20.1 → 8.1 ms (benchmarks/1005.md). Groups of 2-6 heads
    /// (Qwen3-0.6B, Llama-3.1-8B, Gemma 4 12B, Qwen3.8-27B) measure level with any heads per workgroup. Not on NVIDIA (RTX 4090, Vulkan and
    /// CUDA's <c>attn_decode_native</c>): there the 7-head merge costs a few µs per layer, and one head per workgroup, which reads the cache
    /// once per head, is level at 1-4 rows and slower beyond: Qwen2.5-7B single rows at depth 8,192 on CUDA 5.94 → 6.16 GPU ms per step,
    /// 64 rows at depth 1,500 Vulkan 18.93 → 21.28, CUDA 15.78 → 17.63 (benchmarks/1404.md). <c>SHARPLIGHT_ATTN_DECODE_HPW</c>
    /// caps the heads per workgroup of every form instead.
    /// </summary>
    private long FewRowDecodeHeads(long group, long headsPerGroup)
    {
        if (_opt.Target != ShaderTarget.Metal || DiagnosticSwitches.AttentionDecodeHeadsPerGroup is not null || !DiagnosticSwitches.AttentionDecodeFewRows
            || headsPerGroup <= FewRowDecodeMaxHeads)
        {
            return 0;
        }

        long heads = FewRowDecodeMaxHeads;
        while (group % heads != 0)
        {
            heads--;
        }

        return heads;
    }

    /// <summary>
    /// Minimum keys per range of the full-group decode form next to a few-row form, in multiples of the configured minimum (128 by default):
    /// its launches of more than <see cref="FewRowDecodeMaxRows"/> rows run fewer, longer workgroups. Qwen2.5-0.5B on the Apple M6 at
    /// depth 1,500, 32 / 64 rows: 32 keys (the few-KV-heads shortening) 38.5 / 32.0 ms per step, 128 keys 30.0 / 32.0, 512 keys 17.3 / 23.3
    /// (benchmarks/1005.md).
    /// </summary>
    private const long FewRowFullFormKeys = 4;

    /// <summary>Most query heads per workgroup of the few-row decode form (<see cref="FewRowDecodeHeads"/>).</summary>
    private const long FewRowDecodeMaxHeads = 4;

    /// <summary>
    /// Workgroups per key range from which the hand-written CUDA decode kernel of head size 64 (or 128 with at least
    /// <see cref="NativeDecodeOneRangeMinHeads128"/> query heads per block) runs one key range per row (<c>DEC_ONE_RANGE_WG</c>,
    /// <see cref="NativeDecodeOneRangeBlocksPerSm"/> per SM), or 0 where another kernel serves the rows, the device has no compute-unit
    /// count or <c>SHARPLIGHT_ATTN_DECODE_ONE_RANGE=0</c>.
    /// </summary>
    private long NativeDecodeOneRangeWorkgroups(AttentionPlan plan, long headsPerGroup)
    {
        long perSm = DiagnosticSwitches.AttentionDecodeOneRange ?? NativeDecodeOneRangeBlocksPerSm;
        bool native = (plan.D == 64 || (plan.D == 128 && headsPerGroup >= NativeDecodeOneRangeMinHeads128)) && NativeDecodeForm(plan) && headsPerGroup <= 8
                      && !FusedDecodeCombine(plan, headsPerGroup);
        return native && perSm > 0 && _opt.ComputeUnits > 0 ? perSm * _opt.ComputeUnits : 0;
    }

    /// <summary>
    /// Blocks per SM of the hand-written CUDA decode kernel at head size 64 (4 warps, 112-116 registers: 4 resident per SM) from which
    /// launches run one key range per row and skip the combine launch (#713, benchmarks.md §307; one instead of two since #896, §307.1).
    /// From one block per SM the kernel already reads the cache at the device's bandwidth and more key ranges add nothing or lose (RTX
    /// 4090, Llama-3.2-1B's shape, 12-64 rows at 4096 / 16384 keys: one range 892-932 GB/s, the fastest or within 2 %; RTX PRO 4500,
    /// 12-32 rows: 762-810 GB/s with 1-8 ranges), while the combine launch costs ~6-12 µs per layer: Llama-3.2-1B at 16 / 24 / 32 / 64
    /// sequences x 4096 keys on the RTX 4090, split → one range: 4.57 / 6.60 / 7.72 / 12.58 → 4.46 / 6.48 / 7.59 / 12.38 ms per step, ahead of
    /// <c>decode</c> with the fused combine (7.73 / 12.54 at 32 / 64). On the RTX PRO 6000 (188 SMs: from 24 rows of Llama-3.2-1B) 64
    /// sequences is where the fused combine beat the native kernel by 2-10 % (§294), not re-measured yet (#1401). Not at head size 128
    /// (Qwen3-0.6B, 32 sequences: one range 20.83 → 21.2 ms; its 256 blocks are just over one wave of resident blocks there, and at 64
    /// sequences the PTX split target already gives one range).
    /// </summary>
    private const int NativeDecodeOneRangeBlocksPerSm = 1;

    /// <summary>
    /// Fewest query heads per block (<c>HPW</c>) for which the hand-written CUDA decode kernel of head size 128 takes the one-range rule of
    /// <see cref="NativeDecodeOneRangeWorkgroups"/> (#1448). RTX 4090 (128 SMs), BatchBench GPU ms per step, split → one range: Qwen3-30B-A3B-GPTQ-Int4
    /// (8 heads per block) at 64 rows x ~300 keys 17.22 → 16.81 and x 768 keys 19.88 → 19.38, at 32 rows x 768 keys 14.30 → 14.07;
    /// Llama-3.1-8B bf16 (4 heads per block) at 32 rows x 1,400 keys 25.99 → 25.70, at 16 rows 20.60 → 20.46. The kernel's time is unchanged
    /// (one range at one block per SM: +1-2 µs), the combine launch (5-11 µs per layer) is gone. Qwen3-0.6B's 2-head blocks keep the split:
    /// on the RTX PRO 4500 its 32 rows x 4,096 keys lost on one range (#713, above), although the RTX 4090 gains there too (18.23 → 18.08).
    /// docs/benchmarks/1448.md.
    /// </summary>
    private const long NativeDecodeOneRangeMinHeads128 = 4;

    /// <summary>
    /// The kernel of <paramref name="decode"/>'s decode rows for the macros <paramref name="macros"/>: its tensor-core <c>fa_mqa</c> form, the
    /// hand-written CUDA kernel (not with the fused combine, <paramref name="fusedCombine"/>), or <c>decode</c>.
    /// </summary>
    private CompiledKernel DecodeKernel(AttentionPlan plan, DecodeAttentionPlan decode, Dictionary<string, string> macros, bool fusedCombine)
        => decode.Kernel != "decode" ? Lib("attention.slang", decode.Kernel, macros)
            : !fusedCombine && NativeDecodeAttention(plan, decode) ? NativeDecodeKernel(plan, macros)
            : Lib("attention.slang", "decode", macros);

    /// <summary>Scratch for the partials of split-K decoding (only rows that run more than one key range use it), its few-row form's included.</summary>
    private TensorRef DecodeScratch(AttentionPlan plan, DecodeAttentionPlan decode, long maxRows)
    {
        long partials = 1;
        foreach (var form in decode.FewRows is { } few ? [decode, few] : (DecodeAttentionPlan[])[decode])
        {
            for (long rows = 1; rows <= Math.Min(maxRows, form.MaxRows); rows++)
            {
                long splits = form.MaxSplits(rows);
                if (splits > 1)
                {
                    partials = Math.Max(partials, splits * rows);
                }
            }
        }

        long bytes = partials * plan.HQ * (plan.DV + 4) * 4;   // DEC_PS floats per partial
        return AttentionScratch(bytes);
    }

    /// <summary>
    /// Whether attention with a disentangled bias (DeBERTa, see <see cref="DisentangledAttention"/>) runs on <c>fe</c> where
    /// <see cref="EncoderFlash"/> applies, else on <c>fa</c> (DIS_BIAS: the
    /// bias added to each visible score of the softmax pass): bidirectional self-attention over one sequence, packed spans or the batched form
    /// (as many key as query rows per sequence), where flash attention applies, unless <c>SHARPLIGHT_ATTN_DIS_FLASH=0</c>.
    /// </summary>
    private bool DisentangledFlash(AttentionPlan plan)
        => plan.Disentangled is not null && DiagnosticSwitches.AttentionDisentangledFlash && plan.Full && !plan.Cross
           && plan.Runs is null && plan.Selection is null && plan.Compressed is null && plan.RelativeBias is null && plan.Sinks is null
           && plan.Node.Attributes.Get("softcap", 0f) <= 0 && CanUseFlashAttention(plan);

    /// <summary>
    /// Disentangled attention on <c>fe</c> or <c>fa</c> (see <see cref="DisentangledFlash"/>): one launch over all rows, without key splits;
    /// passes of few rows take the per-(head, query) kernel.
    /// </summary>
    private void EmitDisentangledFlashAttention(AttentionPlan plan)
    {
        var q = plan.Q;
        var scalar = Always(Lib("attention.slang", "main", plan.Macros), b => Grid.Rows(plan.HQ, Rows(b, q)));
        if (EncoderFlash(plan))
        {
            EmitAttentionLaunch(plan, [FlashVariant(plan, keySplits: 1), scalar], plan.Output, 0, split: false);
            return;
        }

        var macros = new Dictionary<string, string>(plan.Macros) { ["FA_SPLIT"] = SplitFlash(plan) ? "1" : "0", ["FA_KSPLIT"] = "1" };
        AddSmallFragmentFlashMacros(macros);

        var kernel = Lib("attention.slang", "fa", macros);
        long sequenceRows = plan.SequenceRows;
        var flash = sequenceRows > 0
            ? new KernelVariant(FlashWhen(plan), kernel, b => Grid.Sequences(plan.HQ, Grid.Div(sequenceRows, 32), Rows(b, q) / sequenceRows))   // grid z: the sequences
            : new KernelVariant(FlashWhen(plan), kernel, b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), 32), 1));
        EmitAttentionLaunch(plan, [flash, scalar], plan.Output, 0, split: false);
    }

    /// <summary>
    /// Emits one attention launch. <paramref name="arrivals"/> (the split counters of the decode kernel's fused combine, see
    /// <see cref="DecodeArrivals"/>) is the last pointer of every attention kernel's parameters; launches without it pass the
    /// output, which those kernels never read through it.
    /// </summary>
    private void EmitAttentionLaunch(AttentionPlan plan, List<KernelVariant> variants, TensorRef part, long firstRow, bool split, TensorRef? arrivals = null,
        TensorRef? lookahead = null, bool readsPart = false, AttentionFp4Store? fp4 = null, TensorRef? splitRows = null, float? codeScale = null,
        (TensorRef Half, TensorRef Flags)? halfOut = null, (TensorRef Gate, TensorRef Written)? gate = null, TensorRef? runCount = null)
    {
        var o = plan.Output;
        var sinks = plan.Sinks;
        var seq = plan.Seq;
        var spans = plan.Spans;
        // The FN_F4OUT launch (#1276) writes the FP4 rows where the f32 launch writes o, and the groups' scales (a last pointer).
        // The FN_GATE launch (#1480) writes the gated product's f32 or E4M3 rows there and reads the gate (a last pointer).
        var written = fp4?.Copy ?? gate?.Written ?? o;
        // The O_SPLIT launch (#1712) also writes the o projection's split rows (its last pointer), the O_Q8 launch (#1715) the codes'
        // integer q8_1 rows (its last pointer) with the quantization scale (its last scalar).
        // The O_F16 launch (#1813) the o projection's row-ranged f16 rows and their flags (its last two pointers).
        TensorRef[] outputs = [written, .. split ? (TensorRef[])[part] : [], .. fp4 is null ? [] : (TensorRef[])[fp4.Scales], .. splitRows is null ? [] : (TensorRef[])[splitRows],
            .. halfOut is { } h ? (TensorRef[])[h.Half, h.Flags] : []];
        string form = halfOut is not null ? " →ranged f16" : gate is { } gf ? gf.Written.Type == DataType.U8 ? " ·gate →fp8" : " ·gate"
            : splitRows is null ? "" : codeScale is not null ? " →int8 q8" : splitRows.Type == DataType.F16 ? " →f16" : " →block-split";
        string query = plan.Macros.ContainsKey("Q_F16") ? " f16 q" : "";
        Emit($"attention {plan.Node.Output.Name}{(fp4 is null ? "" : " fp4")}{query}{form}", [plan.Node],
            variants,
            [Pointer(plan.Q), Pointer(plan.K), Pointer(plan.V), Pointer(written), Pointer(part), Pointer(sinks ?? o), new PointerArg(_runtime, 0),
             .. SeqArgs(seq, plan.Runs, plan.Pages, spans, plan.Selection, plan.Compressed, plan.Mask, plan.RelativeBias, plan.PositionBias, plan.Disentangled, plan.DisentangledIndex, lookahead), TokenArg(plan.Q), new UIntArg((uint)firstRow), .. plan.Cross ? (KernelArg[])[TokenArg(plan.K)] : [],
             Pointer(arrivals ?? o), .. fp4 is null ? [] : (KernelArg[])[Pointer(fp4.Scales)], .. splitRows is null ? [] : (KernelArg[])[Pointer(splitRows)],
             .. halfOut is { } hp ? (KernelArg[])[Pointer(hp.Half), Pointer(hp.Flags)] : [],
             .. gate is { } gp ? (KernelArg[])[Pointer(gp.Gate)] : [],
             .. codeScale is { } scale ? (KernelArg[])[new FloatArg(scale)] : [],
             .. runCount is null ? [] : (KernelArg[])[TokenArg(runCount)], .. KvScaleArgs(plan)],
            [plan.Q, plan.K, plan.V, .. gate is { } gr ? (TensorRef[])[gr.Gate] : [], .. readsPart ? (TensorRef[])[part] : [], .. sinks is null ? [] : (TensorRef[])[sinks], .. PresentTables(seq, plan.Runs, plan.Pages, spans, plan.Selection, plan.Compressed, plan.Mask, plan.RelativeBias, plan.PositionBias, plan.Disentangled, plan.DisentangledIndex, lookahead)],
            arrivals is null ? outputs : [.. outputs, arrivals]);
    }

    /// <summary>
    /// Arrival counters ([rows, workgroups per row and key range] u32) of split-K decoding with the fused combine: zero when
    /// created, and every launch leaves them zero (the last workgroup of a row resets its counter). One buffer serves every
    /// attention node of the program, which run one after another.
    /// </summary>
    private TensorRef DecodeArrivals(long counters)
    {
        long bytes = Math.Max(16, counters * 4);
        if (_decodeArrivals is null || _decodeArrivals.Bytes < bytes)
        {
            _decodeArrivals = NewBuffer(BufferKind.Weight, "const:decode-arrivals", bytes, init: new byte[bytes]);
        }

        return new TensorRef(_decodeArrivals, 0, DataType.U32, [bytes / 4], [1], null);
    }

    /// <summary>
    /// Sparse attention (a selection input): the per-(head, query) kernel visits only the selected key positions, so its cost follows the selection
    /// width instead of the context. Compressed attention (a window of keys plus compressed entries) runs on the same kernel. Long batches are sliced like the scalar kernel's on devices with a submission budget.
    /// </summary>
    private void EmitSelectedAttention(AttentionPlan plan)
    {
        var q = plan.Q;
        long maxRows = q.Symbol is null ? q.Shape[0] : Bound(Dim.Sym(q.Symbol));
        long sliceRows = maxRows;
        if (_opt.SubmissionBudgetMs > 0)
        {
            long entries = plan.Selection?.Shape[^1] ?? (plan.RelativeBias is null && plan.Disentangled is null ? 0 : Math.Max(plan.Node.Attributes.Get("window", 0), plan.K.Shape[0]));
            long keys = plan.Compressed is null ? entries : entries + plan.Node.Attributes.Get("window", 0)
                + (plan.Selection is null ? plan.Compressed.Shape[0] : 0);
            long workPerRow = Math.Max(1, plan.HQ * Math.Max(1, keys) * (plan.D + plan.DV));
            sliceRows = Math.Clamp((long)(_opt.SubmissionBudgetMs * 3e6) / workPerRow, Math.Min(8, maxRows), maxRows);
        }

        bool sparseFlash = SparseFlash(plan);
        if (sparseFlash)
        {
            sliceRows = maxRows;   // fsel's cost follows the selection, not the context: no slices
        }

        var kernel = Lib("attention.slang", "main", plan.Macros);
        // Batch-invariant compiles keep one form for every row count (a row's result must not depend on the step's other rows): fsel where
        // it applies, else `main` without splits, as before #2659.
        int splits = _opt.Compile.BatchInvariant ? 1 : SelectedSplits(plan);
        long splitRows = splits > 1 ? SelectedSplitRows(plan, splits, maxRows) : 0;
        bool compact = sparseFlash && SparseFlashCompact(plan);
        var fselSplits = compact && !_opt.Compile.BatchInvariant ? SparseFlashSplits(plan, maxRows) : [];
        if (fselSplits.Count > 0 && splits > 1)
        {
            // Decode rows past the row-invariant ones take fsel's split form: its workgroups share a KV head's keys among the group's heads.
            splitRows = Math.Min(splitRows, SplitRowsOf(plan));
        }

        var splitMacros = new Dictionary<string, string>(plan.Macros) { ["SPLITS"] = splits.ToString(CultureInfo.InvariantCulture) };
        long partRows = Math.Max(splits > 1 ? splits * splitRows : 0, fselSplits.Count == 0 ? 0 : fselSplits.Max(f => f.Splits * f.Rows));
        bool split = partRows > 0;
        var part = split ? AttentionScratch(partRows * plan.HQ * (plan.DV + 2) * 4) : plan.Output;
        for (long firstRow = 0; firstRow < maxRows; firstRow += sliceRows)
        {
            long first = firstRow;
            var variants = new List<KernelVariant>();
            if (first == 0 && splits > 1 && splitRows > 0)
            {
                // Few rows (decode): the selection's entries split over SPLITS workgroups per (head, row), merged by `combine` (#2659).
                Debug.Assert(splitRows <= Grid.RowFold, "SPLITS rows past the grid's y limit");
                variants.Add(new KernelVariant(b => Rows(b, q) <= splitRows, Lib("attention.slang", "main", splitMacros),
                    b => new Grid((uint)plan.HQ, (uint)Rows(b, q), (uint)splits)));
            }

            if (sparseFlash)
            {
                // More rows (prompts): the tensor-core form, one workgroup per (row, KV head).
                var fselMacros = new Dictionary<string, string>(plan.Macros)
                {
                    ["FSL_BC"] = (DiagnosticSwitches.AttentionSparseFlashKeys ?? SparseFlashKeys).ToString(CultureInfo.InvariantCulture),
                    // One pass with the online maximum where the accumulators' element order is known (rows rescaled in registers).
                    ["FSL_ONEPASS"] = DiagnosticSwitches.AttentionSparseFlashOnePass && (_compiler.CompilesCuda(_opt.Target) || _opt.Has(DeviceFeatures.MatrixMmaLayout)) ? "1" : "0",
                    ["FSL_COMPACT"] = compact ? "1" : "0",
                };
                if (first == 0)
                {
                    // Decode rows (#2773): the listed entries' tiles split over FSL_SPLITS workgroups per (row, KV head), merged by `combine`.
                    foreach (var (rows, fs) in fselSplits)
                    {
                        var m = new Dictionary<string, string>(fselMacros) { ["FSL_SPLITS"] = fs.ToString(CultureInfo.InvariantCulture) };
                        variants.Add(new KernelVariant(b => Rows(b, q) <= rows, Lib("attention.slang", "fsel", m),
                            b => new Grid((uint)plan.HKV, (uint)Rows(b, q), (uint)fs)));
                    }
                }

                if (SparseFlashRows(plan) is (> 1 and var r, var mmaRows))
                {
                    // Prompt rows (#2886): one workgroup per (r consecutive rows, KV head) over the union of their selections.
                    var rowsMacros = new Dictionary<string, string>(fselMacros)
                    {
                        ["FSL_COMPACT"] = "0", ["FSL_ROWS"] = r.ToString(CultureInfo.InvariantCulture), ["FSL_M"] = mmaRows.ToString(CultureInfo.InvariantCulture),
                        ["FSR_WORDS"] = (DiagnosticSwitches.AttentionSparseFlashWindowWords ?? SparseFlashRowsWords).ToString(CultureInfo.InvariantCulture),
                    };
                    if (InvariantRows > 0)
                    {
                        // Row-invariant passes (speculative verification rows, #2923): one row per workgroup of the same form (FSR_SOLO), which
                        // is what a pass of that row alone computes; the union would make a row's sums follow the other rows' selections.
                        long invariant = InvariantRows;
                        var soloMacros = new Dictionary<string, string>(rowsMacros) { ["FSR_SOLO"] = "1" };
                        variants.Add(new KernelVariant(b => Rows(b, q) <= invariant, Lib("attention.slang", "fsel", soloMacros), b => Grid.Rows(plan.HKV, Rows(b, q))));
                    }

                    variants.Add(new KernelVariant(b => Rows(b, q) > 0, Lib("attention.slang", "fsel", rowsMacros), b => Grid.Rows(plan.HKV, (Rows(b, q) + r - 1) / r)));
                }
                else
                {
                    variants.Add(new KernelVariant(b => Rows(b, q) > 0, Lib("attention.slang", "fsel", fselMacros), b => Grid.Rows(plan.HKV, Rows(b, q))));
                }
            }
            else
            {
                variants.Add(new KernelVariant(b => Rows(b, q) > first, kernel, b => Grid.Rows(plan.HQ, Math.Min(sliceRows, Rows(b, q) - first))));
            }

            EmitAttentionLaunch(plan, variants, first == 0 && split ? part : plan.Output, first, split: first == 0 && split);
            if (first == 0 && split)
            {
                EmitSelectedCombine(plan, part, splits > 1 ? splitMacros : null, splitRows, fselSplits);
            }
        }
    }

    /// <summary>
    /// The dense causal twin of a sparse multi-sequence attention (<see cref="ShortContextDense"/>): the plan without its selection, which
    /// steps bound <see cref="WellKnown.ShortContextStepSymbol"/> 1 run instead of the selection kernels; null when the node has none.
    /// </summary>
    private AttentionPlan? ShortContextDensePlan(AttentionPlan plan)
    {
        if (plan.Selection is null || plan.Runs is null || plan.Full || !ShortContextDense(plan.Node))
        {
            return null;
        }

        var macros = new Dictionary<string, string>(plan.Macros) { ["SELECTED"] = "0", ["SEL_HEADS"] = "1" };
        return plan.WithoutSelection(macros);
    }

    /// <summary>
    /// Whether a multi-sequence CachedAttention <paramref name="n"/> reads an IndexerTopK selection that holds every position a row sees
    /// while it sees at most <see cref="WellKnown.ShortContextRows"/> (#2849): a budget of at least that many positions over all of the row's
    /// visible positions (single positions, or complete groups with the tail; no candidates, compression or own-group rule), and nothing
    /// else that only the selection kernels read (compressed cache, score biases, per-row sinks, lookahead, windows, chunks). Steps bound
    /// <see cref="WellKnown.ShortContextStepSymbol"/> 1 run it as dense causal attention, whose flash kernels share each key tile among the
    /// query rows (Qwen4-35B-A3B, one 1,000-token prompt: <c>fsel</c> 522 µs per layer, which gathers a row's keys for that row alone,
    /// against 80 µs), and skip the selection (<see cref="ShortContextSkipsIndexer"/>). False for batch-invariant compiles or with
    /// <c>SHARPLIGHT_ATTN_SHORT_DENSE=0</c>. Decided on the node alone, so the indexer and the attention agree.
    /// </summary>
    private bool ShortContextDense(Node n)
    {
        var a = n.Attributes;
        if (!DiagnosticSwitches.AttentionShortContextDense || _opt.Compile.BatchInvariant || n.Op.Name != "CachedAttention" || !a.Get("selection", false)
            || a.Has("compression") || a.Get("relative_bias", 0) > 0 || a.Get<float[]?>("position_bias", null) is not null
            || a.Get<float[]?>("alibi_slopes", null) is not null || a.Get("lookahead", false) || a.Get("window", 0) != 0 || a.Get("chunk", 0) != 0
            || RowWindow(n) || !a.Get("causal", true))
        {
            return false;
        }

        bool sinks = a.Get("sinks", false);
        int index = 3 + (sinks ? 1 : 0);
        // inputs: q, k, v, [sinks], selection, then the multi-sequence tables (rows, runs)
        if ((sinks && n.Inputs[3].Rank != 1) || n.Inputs.Length < index + 3 || n.Inputs[index].Producer is not { Op.Name: "IndexerTopK" } indexer)
        {
            return false;
        }

        var selection = IndexerSelection.From(indexer.Attributes);
        return selection.CandidateGroup == 0 && !selection.OwnGroup && !indexer.Attributes.Has("compression")
               && (selection.Group == 1 || (selection.CompleteGroups && selection.Tail)) && selection.Budget >= WellKnown.ShortContextRows;
    }

    /// <summary>
    /// Whether the IndexerTopK <paramref name="indexer"/> runs only in steps bound <see cref="WellKnown.ShortContextStepSymbol"/> 0 (#2849):
    /// every reader of its selection is a <see cref="ShortContextDense"/> attention of this segment, which does not read it in the other steps.
    /// </summary>
    private bool ShortContextSkipsIndexer(Node indexer)
    {
        var output = indexer.Output;
        if (_segmentOutputs.Contains(output) || RootOf(output) != output)
        {
            return false;
        }

        var readers = ReadersOfRoot(output);
        if (readers.Count == 0)
        {
            return false;
        }

        foreach (var r in readers)
        {
            if (!ShortContextDense(r.Node) || r.Input != 3 + (r.Node.Attributes.Get("sinks", false) ? 1 : 0))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Key splits of few-row sparse attention (#2659): one per WG-entry chunk of the selection (at most 32), so a decode row's ~2K selected
    /// keys (Qwen4's QSA budget) spread over HQ · chunks workgroups instead of HQ, which left the GPU idle (124 µs per layer at depth 512,
    /// 305 µs past the budget on the RTX PRO 6000). 1 (no split) for compressed attention (its compressed entries follow the selected keys
    /// in one softmax), per-row sinks (the combine reads [HQ] sinks), selections of fewer than two chunks, or <c>SHARPLIGHT_ATTN_SPLIT=0</c>.
    /// </summary>
    private int SelectedSplits(AttentionPlan plan)
    {
        if (plan.Selection is null || plan.Compressed is not null || plan.Sinks is { Rank: 2 } || plan.Disentangled is not null || !DiagnosticSwitches.AttentionSplit)
        {
            return 1;
        }

        long wg = plan.Macros.TryGetValue("WG", out var w) ? long.Parse(w, CultureInfo.InvariantCulture) : 128;
        long chunks = (plan.Selection.Shape[^1] + wg - 1) / wg;
        return (int)Math.Clamp(chunks, 1, 32);
    }

    /// <summary>
    /// Whether sparse attention runs its passes of more than <see cref="SplitRowsOf"/> rows on the tensor-core <c>fsel</c> kernel (#2659): one
    /// workgroup per (row, KV head) whose query heads (at most 16) share the row's selected keys, gathered into shared memory, instead of
    /// one scalar workgroup per (head, row) (Qwen4-35B-A3B's second 2,048-row pass of a 4K prompt: 14.9 ms per layer on the RTX PRO 6000).
    /// Plain causal selections only (no compressed cache, score biases, masks, per-row sinks, lookahead or spans), on 16x16 f16 matrix
    /// fragments of 32-wide subgroups (CUDA, Vulkan), with fa's cache types and head sizes; <c>SHARPLIGHT_ATTN_SPARSE_FLASH=0</c> turns it off.
    /// </summary>
    private const int SparseFlashKeys = 16;

    private bool SparseFlash(AttentionPlan plan)
    {
        var a = plan.Node.Attributes;
        int selectionHeads = plan.Selection is { Rank: 3 } s ? (int)s.Shape[1] : 1;
        bool plain = plan.Selection is not null && plan.Compressed is null && plan.RelativeBias is null && plan.Disentangled is null
                     && plan.PositionBias is null && plan.Mask is null && plan.Sinks is not { Rank: 2 } && plan.Spans is null && plan.Lookahead is null
                     && !plan.Full && !plan.Cross && a.Get<float[]?>("alibi_slopes", null) is null && a.Get<float[]?>("position_bias", null) is null;
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedDV = (plan.DV + 63) / 64 * 64;
        long sharedBytes = SparseFlashSharedBytes(plan);
        bool typeAllowed = (plan.K.Type == DataType.F16 || IsQuantizedKv(plan.K.Type) || (plan.K.Type == DataType.F32 && (ReducedPrecision(plan) || FastMatrixProducts)))
                           && plan.V.Type == plan.K.Type;
        bool target = _opt.Target is ShaderTarget.CudaSource or ShaderTarget.Ptx or ShaderTarget.SpirV;
        return DiagnosticSwitches.AttentionSparseFlash && DiagnosticSwitches.AttentionFlash && plain && target && typeAllowed
               && _opt.Has(DeviceFeatures.MatrixF16) && _opt.Has(DeviceFeatures.Float16) && _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32
               && plan.HQ % plan.HKV == 0 && plan.HQ / plan.HKV <= 16 && plan.HKV % selectionHeads == 0
               && plan.D % 8 == 0 && plan.DV % 8 == 0 && paddedD <= 256 && paddedDV <= 256 && sharedBytes <= _opt.MaxSharedMemory;
    }

    /// <summary>
    /// fsel's rows form (#2886; <c>FSL_ROWS</c>, <c>FSL_M</c>) for passes past its split forms: (rows per workgroup, MMA rows), or (1, 16) for
    /// one workgroup per (row, KV head). A workgroup takes the R = M / G consecutive rows whose G query heads fill M = <see cref="SparseFlashRowsDefault"/>
    /// MMA rows (<c>SHARPLIGHT_ATTN_FSEL_ROWS</c>) and attends the union of their selections, so a key tile is gathered once for R rows instead
    /// of once per row. The union counts a position once, so the form needs a selection of distinct positions: an IndexerTopK output.
    /// Not in batch-invariant compiles (a row's sums would follow the other rows' selections), nor for G above M / 2; passes of up to
    /// <see cref="InvariantRows"/> rows run it with one row per workgroup (<c>FSR_SOLO</c>, #2923).
    /// </summary>
    private (int Rows, int MmaRows) SparseFlashRows(AttentionPlan plan)
    {
        int mma = DiagnosticSwitches.AttentionSparseFlashRows ?? SparseFlashRowsDefault;
        long g = plan.HQ / plan.HKV;
        int index = 3 + (plan.Node.Attributes.Get("sinks", false) ? 1 : 0);
        bool distinct = plan.Node.Inputs.Length > index && plan.Node.Inputs[index].Producer is { Op.Name: "IndexerTopK" };
        if (mma == 0 || _opt.Compile.BatchInvariant || !distinct || g > mma / 2)
        {
            return (1, 16);
        }

        int rows = (int)Math.Min(8, mma / g);
        long bytes = SparseFlashSharedBytes(plan, mma, rowsForm: true) + (rows + 2) * (DiagnosticSwitches.AttentionSparseFlashWindowWords ?? SparseFlashRowsWords) * 4L
                     + 4 * (DiagnosticSwitches.AttentionSparseFlashKeys ?? SparseFlashKeys) * 4 + 16;
        return bytes <= Math.Min(_opt.MaxSharedMemory, 48 * 1024) ? (rows, mma) : (1, 16);
    }

    /// <summary>MMA rows of <see cref="SparseFlashRows"/> by default.</summary>
    private const int SparseFlashRowsDefault = 32;

    /// <summary>
    /// Bitmap words of the rows form's union window (<c>FSR_WORDS</c>: 4,096 positions). 128 rather than 256 (#2687): with the rows form's
    /// narrow score buffer the workgroup fits 33 KB, so three share an SM (Qwen4-35B-A3B on the RTX PRO 6000: fsel -18 % at 2K-4K deep,
    /// -15 % to 16K; 64 words gain nothing more).
    /// </summary>
    private const int SparseFlashRowsWords = 128;

    /// <summary>
    /// fsel's shared memory without <c>FSL_COMPACT</c>'s list: Q, the K / V tile, the scores / output staging, P, the tile's positions, the flags
    /// and the two row factors. The rows form's (<paramref name="rowsForm"/>) score buffer is only as wide as the tile's scores (<c>FSL_SSW</c>:
    /// twice the tile at most, the head-dim split), since it stages the output 16 dims at a time.
    /// </summary>
    private static long SparseFlashSharedBytes(AttentionPlan plan, long mmaRows = 16, bool rowsForm = false)
    {
        long paddedD = (plan.D + 15) / 16 * 16;
        long paddedDV = (plan.DV + 63) / 64 * 64;
        long keys = DiagnosticSwitches.AttentionSparseFlashKeys ?? SparseFlashKeys;
        bool headDimSplit = mmaRows == 16 && keys == 16 && 2 * keys <= paddedDV / 4 && paddedD % 32 == 0;   // FSR_DS 2
        long scoreStride = rowsForm ? (headDimSplit ? 2 : 1) * keys : Math.Max(keys, paddedDV / 4);
        return mmaRows * (paddedD + 8) * 2 + keys * (Math.Max(paddedD, paddedDV) + 8) * 2 + mmaRows * scoreStride * 4 + mmaRows * (keys + 8) * 2
               + keys * 4 + 16 + 2 * mmaRows * 4;
    }

    /// <summary>
    /// Rows up to which sparse attention takes the split form (<see cref="SelectedSplits"/>): at least <see cref="SplitRowsOf"/> (row-invariant
    /// rows stay on the single rows' kernel), beyond that the decode rows of multi-sequence steps and verification passes while their partials
    /// fit <see cref="SelectedSplitScratchBytes"/> (Qwen4-35B-A3B: 57 rows), at most <see cref="SelectedSplitMaxRows"/>. Each row's result does
    /// not depend on the other rows of the pass.
    /// </summary>
    private long SelectedSplitRows(AttentionPlan plan, int splits, long maxRows)
    {
        long perRow = splits * plan.HQ * (plan.DV + 2) * 4;
        long rows = Math.Clamp(SelectedSplitScratchBytes / perRow, SplitRowsOf(plan), SelectedSplitMaxRows);
        return Math.Min(maxRows, rows);
    }

    /// <summary>Scratch that the split form of sparse attention may take for rows beyond <see cref="SplitRowsOf"/> (see <see cref="SelectedSplitRows"/>).</summary>
    private const long SelectedSplitScratchBytes = 16L << 20;

    /// <summary>Most rows of the split form of sparse attention (see <see cref="SelectedSplitRows"/>).</summary>
    private const long SelectedSplitMaxRows = 64;

    /// <summary>
    /// Merges the selection splits' partials of <see cref="EmitSelectedAttention"/>: `main`'s (<paramref name="splitMacros"/>, passes of up to
    /// <paramref name="splitRows"/> rows) and fsel's (<paramref name="fselSplits"/>: up to Rows rows in Splits ranges).
    /// </summary>
    private void EmitSelectedCombine(AttentionPlan plan, TensorRef part, Dictionary<string, string>? splitMacros, long splitRows,
        IReadOnlyList<(long Rows, int Splits)> fselSplits)
    {
        var q = plan.Q;
        var o = plan.Output;
        var sinks = plan.Sinks;
        var variants = new List<KernelVariant>();
        if (splitMacros is not null && splitRows > 0)
        {
            variants.Add(new KernelVariant(b => Rows(b, q) <= splitRows, Lib("attention.slang", "combine", splitMacros), b => Grid.Rows(plan.HQ, Rows(b, q))));
        }

        foreach (var (rows, fs) in fselSplits)
        {
            var m = new Dictionary<string, string>(plan.Macros) { ["SPLITS"] = fs.ToString(CultureInfo.InvariantCulture) };
            variants.Add(new KernelVariant(b => Rows(b, q) <= rows, Lib("attention.slang", "combine", m), b => Grid.Rows(plan.HQ, Rows(b, q))));
        }

        Emit($"attention {plan.Node.Output.Name} combine", [plan.Node], variants,
            [Pointer(part), Pointer(o), Pointer(sinks ?? o), TokenArg(q)],
            sinks is null ? [part] : [part, sinks], [o]);
    }

    /// <summary>
    /// Whether <c>fsel</c> lists a row's valid selection entries in shared memory first (<c>FSL_COMPACT</c>, #2773): its key loop then visits
    /// only full tiles instead of every tile of the selection (Qwen4-35B-A3B 256 tokens deep: 16 of 128). Needs the list (4 bytes per
    /// entry, at most 32 per thread) beside <see cref="SparseFlash"/>'s tiles; <c>SHARPLIGHT_ATTN_FSEL_COMPACT=0</c> turns it off.
    /// </summary>
    private bool SparseFlashCompact(AttentionPlan plan)
    {
        long selected = plan.Selection!.Shape[^1];
        long listBytes = (selected + 127) / 128 * 128 * 4 + 16;
        return DiagnosticSwitches.AttentionSparseFlashCompact && selected <= 32 * 128 && SparseFlashSharedBytes(plan) + listBytes <= Math.Min(_opt.MaxSharedMemory, 48 * 1024);
    }

    /// <summary>
    /// fsel's split forms for decode rows (#2773; with <see cref="SparseFlashCompact"/>): (rows up to, splits) in ascending rows. A form with
    /// S splits takes rows while HKV · rows · S stays within <see cref="FlashTargetWorkgroups"/>, with at least two 16-key tiles of a full
    /// selection per split; rows up to <see cref="SplitRowsOf"/> (the row-invariant ones) stay on `main`'s split form.
    /// <c>SHARPLIGHT_ATTN_FSEL_SPLIT=0</c> keeps one workgroup per (row, KV head).
    /// </summary>
    private List<(long Rows, int Splits)> SparseFlashSplits(AttentionPlan plan, long maxRows)
    {
        var forms = new List<(long Rows, int Splits)>();
        if (!DiagnosticSwitches.AttentionSplit || !DiagnosticSwitches.AttentionSparseFlashSplit)
        {
            return forms;
        }

        long tiles = plan.Selection!.Shape[^1] / (DiagnosticSwitches.AttentionSparseFlashKeys ?? SparseFlashKeys);
        long below = SplitRowsOf(plan);
        foreach (int s in (int[])[16, 8, 4, 2])
        {
            long rows = Math.Min(maxRows, FlashTargetWorkgroups / (plan.HKV * s));
            if (s * 2 <= tiles && rows > below)
            {
                forms.Add((rows, s));
                below = rows;
            }
        }

        return forms;
    }

    /// <summary>Merges the per-split partial results of the fixed-split attention kernel into the output.</summary>
    private void EmitAttentionCombine(AttentionPlan plan, TensorRef part, Dictionary<string, string> splitMacros)
    {
        var q = plan.Q;
        var o = plan.Output;
        var sinks = plan.Sinks;
        Emit($"attention {plan.Node.Output.Name} combine", [plan.Node],
            [new KernelVariant(b => Rows(b, q) <= SplitRowsOf(plan), Lib("attention.slang", "combine", splitMacros), b => Grid.Rows(plan.HQ, Rows(b, q)))],
            [Pointer(part), Pointer(o), Pointer(sinks ?? o), TokenArg(q)],
            sinks is null ? [part] : [part, sinks], [o]);
    }

    /// <summary>
    /// The variants of a mixed multi-sequence step (see <see cref="MixedFlashMinRunRows"/>), or null when the attention has no
    /// run table or mixing is switched off (<c>SHARPLIGHT_ATTN_MIXED=0</c>). They apply above the decode kernel's row limit
    /// when a step has more than one run and fewer than <see cref="MixedMaxMeanRunRows"/> rows per run on average: decode rows next
    /// to prompt chunks. A step whose runs are all short or all long just skips the other kernel's
    /// workgroups. Beyond <see cref="DecodeAttentionPlan.MaxRows"/> rows the decode kernel runs one key range per row
    /// (<c>DEC_SPLIT_ROWS</c>) and writes its output directly, so no combine is needed, unless <paramref name="mixedParts"/> (see
    /// <see cref="MixedSplitParts"/>) splits the decode rows' keys by the step's runs: then <c>Combine</c> merges their partials.
    /// </summary>
    private (KernelVariant Decode, KernelVariant Flash, KernelVariant? Combine)? MixedAttention(AttentionPlan plan, DecodeAttentionPlan decode, long mixedParts)
    {
        var q = plan.Q;
        var runs = plan.Runs;
        if (runs is null || !DiagnosticSwitches.AttentionMixed)
        {
            return null;
        }

        long meanRun = DiagnosticSwitches.AttentionMixedRunRows ?? MixedMaxMeanRunRows;
        // Batch-invariant serving: the mixed form at every step, its decode rows split as single rows (and merged by the decode combine).
        Func<Bindings, bool> when = decode.PerRun ? _ => true : b => Rows(b, q) > decode.MaxRows && Rows(b, runs) > 1 && Rows(b, q) < meanRun * Rows(b, runs);
        var decodeMacros = new Dictionary<string, string>(decode.Macros)
        {
            ["MIX_RUN"] = MixedFlashMinRunRows.ToString(CultureInfo.InvariantCulture),
        };
        if (!decode.PerRun)
        {
            decodeMacros["DEC_SPLIT_ROWS"] = decode.MaxRows.ToString(CultureInfo.InvariantCulture);
        }

        bool runSplit = !decode.PerRun && mixedParts > 0;
        long mixOneRange = 0;
        if (runSplit)
        {
            decodeMacros["DEC_MIX_PARTS"] = mixedParts.ToString(CultureInfo.InvariantCulture);
            mixOneRange = decode.Kernel == "decode" && NativeDecodeAttention(plan, decode) ? NativeMixedSplitWorkgroups() : 0;
            if (mixOneRange > 0)
            {
                decodeMacros["DEC_MIX_ONE_RANGE_WG"] = mixOneRange.ToString(CultureInfo.InvariantCulture);
            }
        }

        var flashMacros = new Dictionary<string, string>(plan.Macros) { ["MIX_RUN"] = MixedFlashMinRunRows.ToString(CultureInfo.InvariantCulture) };
        AddSmallFragmentFlashMacros(flashMacros);

        bool causal = CausalFlash(plan);
        int keyRanges = causal ? CausalKeyRanges(plan) : 1;
        // f32 caches under strict precision split f16 as in the flash variant (fa too: with FA_TM its split form fits at head size 64).
        flashMacros["FA_SPLIT"] = SplitFlash(plan) ? "1" : "0";
        if (causal)
        {
            // The same kernel as the flash variant (with its adaptive key ranges, merged by the flash combine), so a prompt's rows sum
            // alike in mixed and prompt-only steps.
            flashMacros["FA_KSPLIT"] = keyRanges.ToString(CultureInfo.InvariantCulture);
            flashMacros["FE_CAUSAL"] = "1";
            if (keyRanges > 1)
            {
                AddCausalKeyRangeMacros(plan, flashMacros);
            }

            if (RegisterSoftmax(plan))
            {
                flashMacros["FE_REG"] = "1";
                flashMacros["FE_BR"] = FeBlockRows(plan).ToString(CultureInfo.InvariantCulture);
                flashMacros["FE_BC"] = FeRegisterKeys(plan).ToString(CultureInfo.InvariantCulture);
                flashMacros["FE_DS"] = FeDimensionSplit(plan).ToString(CultureInfo.InvariantCulture);
                flashMacros["FE_QPASS"] = FeQueryPasses(plan).ToString(CultureInfo.InvariantCulture);
                flashMacros["FE_KVSHARE"] = FeSharedTiles(plan) ? "1" : "0";
            }
        }

        var decodeKernel = DecodeKernel(plan, decode, decodeMacros, false);
        if (decode.PerRun)
        {
            _stepSymbols.Add(WellKnown.ShortRunsStepSymbol);
        }

        // Batch-invariant steps without short runs (prompt chunks only) leave the decode kernel no rows: no blocks.
        var decodeVariant = new KernelVariant(when, decodeKernel, b => decode.PerRun && b[WellKnown.ShortRunsStepSymbol] == 0 ? new Grid(0, 0, 0)
            : new Grid((uint)decode.Groups, (uint)Rows(b, q), decode.PerRun ? (uint)decode.MaxSplits(Rows(b, q))
                : runSplit ? (uint)decode.MixedSplits(Rows(b, q), Rows(b, runs), mixedParts, mixOneRange) : 1));
        KernelVariant? combine = runSplit
            ? new KernelVariant(b => when(b) && decode.MixedSplits(Rows(b, q), Rows(b, runs), mixedParts, mixOneRange) > 1, Lib("attention.slang", "decode_combine", decodeMacros),
                b => Grid.Rows(plan.HQ, Rows(b, q)))
            : null;
        if (NativeFlashAttention(plan))
        {
            // The kernel of the flash variant (see LowerAttention), so a prompt's rows sum alike in mixed and prompt-only steps.
            return (decodeVariant, SkipWithoutLongRuns(NativeFlashVariant(plan, when, MixedFlashMinRunRows, DiagnosticSwitches.NativeAttentionHeadGroups ?? plan.Runs is not null), q, runs), combine);
        }

        if (Frag8Flash(plan))
        {
            // The kernel of the flash variant, as above.
            var mix = new Dictionary<string, string>(plan.Macros) { ["MIX_RUN"] = flashMacros["MIX_RUN"] };
            return (decodeVariant, SkipWithoutLongRuns(Frag8FlashVariant(plan, when, mix), q, runs), combine);
        }

        if (causal && WorkgroupMatrixFlash(plan))
        {
            // The kernel of the flash variant, as above.
            var (cm2, rows) = WorkgroupMatrixFlashMacros(new Dictionary<string, string>(plan.Macros) { ["MIX_RUN"] = flashMacros["MIX_RUN"] });
            return (decodeVariant, SkipWithoutLongRuns(
                new KernelVariant(when, Lib("attention.slang", "fc2", cm2), b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), rows), (uint)Rows(b, runs))), q, runs), combine);
        }

        return (decodeVariant, SkipWithoutLongRuns(
            new KernelVariant(when, Lib("attention.slang", causal ? "fe" : "fa", flashMacros),
                b => new Grid((uint)plan.HQ, Grid.Div(Rows(b, q), causal ? FeBlockRows(plan) : 32), (uint)(Rows(b, runs) * keyRanges))),
            q, runs), combine);
    }

    /// <summary>
    /// Scratch budget of the decode rows' split partials in mixed steps (<see cref="MixedSplitParts"/>, #1762): 16 MiB, ~670 partial rows of
    /// Qwen3.8-27B (24 heads x 256 values), so steps of up to ~330 rows still split their decode rows' keys in two.
    /// </summary>
    private const long MixedSplitScratchBytes = 16L << 20;

    /// <summary>
    /// Blocks per key range (the step's runs x blocks per row) from which the hand-written CUDA decode kernel keeps one key range per decode
    /// row in a mixed step (<c>DEC_MIX_ONE_RANGE_WG</c>, #1909): the SMs / <see cref="NativeMixedSplitSmDivisor"/>, or 0 for no limit (unknown
    /// SM count, <c>SHARPLIGHT_ATTN_MIXED_NATIVE_SM_DIV=0</c>).
    /// </summary>
    private long NativeMixedSplitWorkgroups()
    {
        long divisor = DiagnosticSwitches.AttentionMixedNativeSmDivisor ?? NativeMixedSplitSmDivisor;
        return divisor > 0 && _opt.ComputeUnits > 0 ? Math.Max(1, _opt.ComputeUnits / divisor) : 0;
    }

    /// <summary>
    /// Share of the SMs (1 / n) below which the decode rows of a mixed step on the hand-written CUDA decode kernel split their keys by the
    /// step's runs (<see cref="NativeMixedSplitWorkgroups"/>). That kernel reads the cache near the device's bandwidth from few blocks
    /// already, so the split's combine launch (2.5-3.6 µs per layer) pays only where one range per row leaves most SMs idle. RTX 4090
    /// (128 SMs), BatchBench depth 1,000, GPU ms per step one range → split (docs/benchmarks/1909.md): Qwen2.5-7B (4 blocks per row) 4 + 80
    /// rows (20 blocks) 12.31 → 12.07, at depth 4,000 13.93 → 12.81, 8 + 80 (36 blocks) 12.36 → 12.41, 16 + 80 12.90 → 13.00;
    /// Qwen3.8-27B 4 + 80 47.20 → 47.11; Qwen3-8B / Llama-3.1-8B / Llama-3.2-1B (8 blocks per row) 4 + 80 and 8 + 80 (40 / 72 blocks)
    /// 0.03-0.17 ms slower, Qwen3-0.6B (16 blocks per row) 16 + 80 0.15 ms slower.
    /// </summary>
    private const long NativeMixedSplitSmDivisor = 4;

    /// <summary>
    /// Partial rows (split count x step rows) the decode half of a mixed step may fill when it splits its rows' keys by the step's runs
    /// (<c>DEC_MIX_PARTS</c>, #1762; the hand-written CUDA decode kernel too since #1909), or 0 where it keeps one key range per row:
    /// batch-invariant plans (their own split rule), plans without runs or key splits, <c>SHARPLIGHT_ATTN_MIXED_SPLIT=0</c>. Without it a
    /// step of 16 decode rows and an 80-row prompt chunk ran the decode rows' ~1,000 keys in one workgroup per row and KV head: Qwen3.8-27B
    /// on the RTX PRO 6000 (188 SMs), fa_mqa 106 µs per layer against 34 µs in the decode-only step.
    /// </summary>
    private long MixedSplitParts(AttentionPlan plan, DecodeAttentionPlan decode, long maxRows)
    {
        if (decode.PerRun || plan.Runs is null || !DiagnosticSwitches.AttentionMixed || !DiagnosticSwitches.AttentionMixedSplit || decode.MaxSplitCount < 2
            || decode.SingleRange || maxRows <= decode.MaxRows)
        {
            return 0;
        }

        long parts = Math.Min(maxRows * decode.MaxSplitCount, MixedSplitScratchBytes / (plan.HQ * (plan.DV + 4) * 4));
        return parts >= 2 * (decode.MaxRows + 1) ? parts : 0;
    }

    /// <summary>Merges the partials of the decode rows of a mixed step that split their keys by the step's runs (<see cref="MixedSplitParts"/>).</summary>
    private void EmitMixedDecodeCombine(AttentionPlan plan, TensorRef part, KernelVariant combine)
    {
        var q = plan.Q;
        var o = plan.Output;
        var sinks = plan.Sinks;
        var seq = plan.Seq;
        var rowRuns = plan.Macros.ContainsKey("ROW_WINDOW") ? plan.Runs : null;   // decode_combine reads the runs table only for per-row windows
        Emit($"attention {plan.Node.Output.Name} combine", [plan.Node], [combine],
            [Pointer(part), Pointer(o), Pointer(sinks ?? o), new PointerArg(_runtime, 0), .. SeqArgs(seq, rowRuns), TokenArg(q), TokenArg(plan.Runs!)],
            [part, .. sinks is null ? [] : (TensorRef[])[sinks], .. PresentTables(seq, rowRuns)], [o]);
    }

    /// <summary>
    /// The flash half of a mixed step with no blocks when none of the step's runs can have <see cref="MixedFlashMinRunRows"/> rows (the
    /// longest run has at most rows - runs + 1): decode-only steps beyond the decode kernel's rows, and speculative verification rows. The
    /// variant still claims the launch (the later variants would run the whole step), but its blocks would only look for a run and exit:
    /// RTX PRO 4500, Qwen3-8B-FP8, 128 decode rows: 40 µs per layer, 6 % of the step (benchmarks.md §105).
    /// The bound needs every run to have rows: steps padded to a shape bucket fill the runs table up to the slot count with empty runs
    /// (<see cref="WellKnown.EmptyRunsStepSymbol"/> 1), where it fails. A mixed step of 64 or 128 rows at 128 slots then skipped the
    /// flash half while its prompt runs were long, and their rows got no attention output (#1057: garbage from the first token when
    /// many short prompts arrive at once), so the skip applies only to steps binding that symbol to 0.
    /// </summary>
    private KernelVariant SkipWithoutLongRuns(KernelVariant flash, TensorRef q, TensorRef runs)
    {
        if (!DiagnosticSwitches.AttentionMixedSkip)
        {
            return flash;
        }

        _stepSymbols.Add(WellKnown.EmptyRunsStepSymbol);
        return flash with
        {
            Grid = b => b[WellKnown.EmptyRunsStepSymbol] == 0 && Rows(b, q) - Rows(b, runs) + 1 < MixedFlashMinRunRows ? new Grid(0, 0, 0) : flash.Grid(b),
        };
    }

    /// <summary>
    /// The launch variant of the decode form <paramref name="decode"/> (the full form or its few-row form), merging its partials itself where
    /// <paramref name="fused"/>.
    /// </summary>
    private KernelVariant DecodeVariant(AttentionPlan plan, DecodeAttentionPlan decode, bool fused)
    {
        var q = plan.Q;
        var macros = fused ? new Dictionary<string, string>(decode.Macros) { ["DEC_FUSED_COMBINE"] = "1" } : decode.Macros;
        if (fused)
        {
            AddCrossWorkgroupMacros(macros);
        }

        return new KernelVariant(decode.When, DecodeKernel(plan, decode, macros, fused),
            b => new Grid((uint)decode.Groups, (uint)Rows(b, q), (uint)decode.MaxSplits(Rows(b, q))));
    }

    /// <summary>
    /// The combine launches of the decode forms that leave partials (<paramref name="decodeFused"/> / <paramref name="fewFused"/> false): the
    /// few-row form's for its rows, the full form's for the others.
    /// </summary>
    private void EmitDecodeCombines(AttentionPlan plan, TensorRef part, DecodeAttentionPlan decode, bool decodeFused, bool fewFused, DecodeHalfStore? half = null)
    {
        var few = decode.FewRows;
        if (few is not null && !fewFused)
        {
            EmitDecodeCombine(plan, part, few, few.When, half);
        }

        if (!decodeFused)
        {
            EmitDecodeCombine(plan, part, decode, few is null ? decode.When : b => decode.When(b) && !few.When(b), half);
        }
    }

    /// <summary>
    /// Merges the partials of the rows that the decode form <paramref name="decode"/> ran in more than one key range, in launches where <paramref name="when"/> holds;
    /// at the steps the decode forms write the o projection's plain f16 rows (<paramref name="half"/>, #2370) in a launch of its own that writes them too (<c>DC_H16</c>).
    /// </summary>
    private void EmitDecodeCombine(AttentionPlan plan, TensorRef part, DecodeAttentionPlan decode, Func<Bindings, bool> when, DecodeHalfStore? half = null)
    {
        var q = plan.Q;
        var o = plan.Output;
        var sinks = plan.Sinks;
        var seq = plan.Seq;
        var rowRuns = plan.Macros.ContainsKey("ROW_WINDOW") ? plan.Runs : null;   // decode_combine reads the runs table only for per-row windows
        Func<Bindings, bool> combines = b => when(b) && decode.Combines(Rows(b, q)) && !(decode.PerRun && b[WellKnown.ShortRunsStepSymbol] == 0);
        var stores = half?.Stores;
        Emit($"attention {plan.Node.Output.Name} combine", [plan.Node],
            [new KernelVariant(stores is null ? combines : b => combines(b) && !stores(b),
                Lib("attention.slang", "decode_combine", decode.Macros),
                b => Grid.Rows(plan.HQ, Rows(b, q)))],
            [Pointer(part), Pointer(o), Pointer(sinks ?? o), new PointerArg(_runtime, 0), .. SeqArgs(seq, rowRuns), TokenArg(q)],
            [part, .. sinks is null ? [] : (TensorRef[])[sinks], .. PresentTables(seq, rowRuns)], [o]);
        if (half is null || stores is null)
        {
            return;
        }

        Emit($"attention {plan.Node.Output.Name} combine →f16", [plan.Node],
            [new KernelVariant(b => combines(b) && stores(b),
                Lib("attention.slang", "decode_combine", new Dictionary<string, string>(decode.Macros) { ["DC_H16"] = "1" }),
                b => Grid.Rows(plan.HQ, Rows(b, q)))],
            [Pointer(part), Pointer(o), Pointer(sinks ?? o), new PointerArg(_runtime, 0), .. SeqArgs(seq, rowRuns), Pointer(half.Copy), TokenArg(q)],
            [part, .. sinks is null ? [] : (TensorRef[])[sinks], .. PresentTables(seq, rowRuns)], [o, half.Copy]);
    }
}
