using System.Globalization;
using System.Runtime.CompilerServices;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The K-split decode form of the hand-written f16 GEMM (<c>gemm_f16_native.cu</c>'s <c>H_DKS</c>, #1960) for decode batches of f16 products
/// whose weight tiles fill few SMs.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Weight rows per tile of the K-split decode form (<see cref="NativeF16DecodeSlicesFor"/>).</summary>
    private const int NativeF16SliceColumns = 32;

    /// <summary>
    /// Fewest 64-value K steps per slice of the K-split decode form. RTX 5090, Gemma 4 E4B at 64 rows, µs per launch (slices of 2 / 4 / 5 / 10 /
    /// 20 / 40 steps): [2560 → 256] 7.1 (20 slices) / 5.4 (10) / 5.7 (8) / 6.3 (4) / 8.8 (2) / 10.3 (1); [256 → 2560] 3.9 at 2 slices of 2 steps, 3.7 unsplit
    /// (docs/benchmarks/1960.md). Fewer steps per slice leave more partials for the last block to add than they save.
    /// </summary>
    private const long NativeF16SliceMinSteps = 4;

    /// <summary>
    /// K slices of the K-split decode form for f16 product <paramref name="p"/> (reading the f16 copy of x when <paramref name="halfMacros"/>
    /// are its macros; before that copy is planned, false), or 0 where the form does not apply. It serves the decode batches (at most 64 rows) of
    /// products the decode form leaves to gemm_cm2 because their tiles fill less than half the SMs (<see cref="UseNativeF16Decode"/>): Gemma 4's
    /// per-layer-input gate [2560 → 256] (8 tiles of 32 rows) and projection [256 → 2560] (80 tiles; K too short for gemm_cm2 to split, so 20
    /// of its 64 x 128 tiles ran unsplit and the row-scale undo of the ranged f16 copy was a launch of its own). gemm_cm2's split-K takes only
    /// a few of its 128-column tiles per K slice and leaves partials for a reduction launch; this form takes 32-column tiles in as many slices
    /// of at least <see cref="NativeF16SliceMinSteps"/> K steps as fit one wave of blocks, and the last block of each tile adds the slices and
    /// runs the store (row scales, epilogue, f16 copy). Single matrices outside multi-output groups and batch-invariant plans;
    /// <c>SHARPLIGHT_NATIVE_F16_DECODE_SLICES=n</c> forces n slices (0: off).
    /// </summary>
    private int NativeF16DecodeSlicesFor(MatMulPlan p, bool halfMacros = true)
    {
        string k = p.K.ToString(CultureInfo.InvariantCulture);
        if (DiagnosticSwitches.NativeF16DecodeSlices is 0 || !NativeGemmF16 || p.BatchInvariant || !MultiGemmCandidate(p) || p.RowsPerLead != 1
            || p.WeightParts is not null || p.W.Type != DataType.F16 || p.K % 64 != 0 || p.N % 2 != 0 || _multiGemmOf.ContainsKey(p.Node)
            || (halfMacros && (p.Macros.GetValueOrDefault("X_F16") != "1" || p.Macros.GetValueOrDefault("X_STRIDE") != k))
            || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(CultureInfo.InvariantCulture) || NativeF16DecodeColumns(p.N) is not (32 or 64))
        {
            return 0;
        }

        if (NativeF16DecodeFills(p.N))
        {
            // #2101: tiles that fill half the SMs take no K split; the form then serves what the decode form leaves (unsplit batches, store
            // epilogues other than a bias row) on the decode form's tiles: the RTX 4090's 128 SMs put Gemma 4's per-layer-input projection
            // [256 → 2560] (80 tiles of 32 rows) here, which ran on gemm_cm2 and its row-scale undo launch (7.2 + 3.2 µs at 64 rows).
            return DiagnosticSwitches.NativeF16DecodeSlices is null ? 1 : 0;
        }

        long steps = p.K / 64;
        if (DiagnosticSwitches.NativeF16DecodeSlices is { } forced)
        {
            return (int)Math.Clamp(forced, 1, steps);
        }

        long tiles = Grid.Div(p.N, NativeF16SliceColumns);
        return (int)Math.Clamp(Math.Min(steps / NativeF16SliceMinSteps, Math.Max(1, _opt.ComputeUnits) / tiles), 1, steps);
    }

    /// <summary>True where the decode form's tiles of <paramref name="n"/> weight rows fill at least half the SMs (<see cref="UseNativeF16Decode"/>).</summary>
    private bool NativeF16DecodeFills(long n) => Grid.Div(n, NativeF16DecodeColumns(n)) * 2 >= Math.Max(1, _opt.ComputeUnits);

    /// <summary>
    /// Weight rows per tile of the K-split decode form of <paramref name="p"/> at <paramref name="slices"/> K slices: <see cref="NativeF16SliceColumns"/>,
    /// or the decode form's where its tiles fill half the SMs (no K split, <see cref="NativeF16DecodeFills"/>).
    /// </summary>
    private int NativeF16SliceColumnsFor(MatMulPlan p, int slices) => slices == 1 && NativeF16DecodeFills(p.N) ? NativeF16DecodeColumns(p.N) : NativeF16SliceColumns;

    /// <summary>
    /// K steps per accumulator chunk (<c>H_KCHUNK</c>) of the K-split decode form of <paramref name="p"/> at <paramref name="slices"/> K slices:
    /// <see cref="NativeF16NarrowKChunk"/> where K is split, none for the unsplit tiles of products whose decode tiles fill half the SMs (#2101).
    /// Those take the decode form's place, so they chain the whole K in the tensor cores' accumulator as the decode and prompt forms of
    /// gemm_f16_native and gemm_cm2's 128-value K blocks do (#2423): a plain compile's 17-64-row batches then match its 65-row and larger
    /// batches bit for bit (BatchInvariantHeadTests; with 4-step chunks 1.1 M of 1.1 M outputs of a [4096 → 65536] bf16 head differed).
    /// </summary>
    private long NativeF16SliceKChunk(MatMulPlan p, int slices) => slices == 1 && NativeF16DecodeFills(p.N) ? 0 : NativeF16NarrowKChunk;

    /// <summary>
    /// True for the row counts of <paramref name="p"/> the K-split decode form may serve (<see cref="NativeF16DecodeSlicesFor"/>): from the GEMMs'
    /// first row to the decode tile's 64.
    /// </summary>
    private static bool NativeF16SliceRows(MatMulPlan p, long rows) => rows >= p.GemmMinRows && rows <= NativeF16DecodeTileRows;

    /// <summary>
    /// Emits the K-split decode form of <paramref name="p"/> (reading the f16 copy <paramref name="activations"/>) for the batches
    /// <paramref name="serves"/> holds for, with <paramref name="epilogue"/> in its store (a lone bias row as <c>H_BIAS</c>, any other group of
    /// CUDA-expressible ops as <c>H_EPI1</c>) and, with <paramref name="reduceHalf"/>, the f16 copy of the group's output the split-K reduction
    /// would write (and its range fix-up launch). Returns the batches it serves, or null where it does not apply (then the caller's launches serve them).
    /// </summary>
    private Func<Bindings, bool>? EmitNativeF16SlicedDecode(MatMulPlan p, TensorRef activations, MatMulEpilogueCode? epilogue, ReduceHalfStore? reduceHalf,
        Func<Bindings, bool> serves)
    {
        int slices = NativeF16DecodeSlicesFor(p);
        var y = epilogue?.Output ?? p.Y;
        if (slices == 0 || !DenseRowsOf(y, p.N) || y.ByteOffset % 8 != 0 || (reduceHalf is not null && epilogue is null))
        {
            return null;
        }

        var bias = reduceHalf is null ? EpilogueBias(epilogue) : null;
        // #2101: arguments that are row-strided f32 views (Gemma 4's per-layer-input slice of the [T, layers · 256] tensor) are read in place
        // at their row stride instead of from the dense copy MatMulEpilogueSource made, which then runs only for the batches this form leaves.
        var strided = epilogue is null || bias is not null ? null : StridedEpilogueArgs(epilogue, p.N);
        string? source = epilogue is null || bias is not null ? null : NativeEpilogueSource(p.Node, epilogue, p.N, strided?.Strides);
        if (epilogue is not null && bias is null && source is null)
        {
            return null;
        }

        var inv = CultureInfo.InvariantCulture;
        long? rangeScales = _rangeScales.TryGetValue(activations, out long xrs) ? xrs : null;
        var extra = new Dictionary<string, string>();

        KernelArg[] epilogueArgs = [];
        TensorRef[] epilogueReads = [];
        if (bias is not null)
        {
            epilogueArgs = [Pointer(bias)];
            epilogueReads = [bias];
        }
        else if (source is not null)
        {
            extra["H_EPI_ARGS"] = epilogue!.Args.Length.ToString(inv);
            epilogueReads = strided?.Refs ?? epilogue.Args;
            epilogueArgs = [.. epilogueReads.Select(a => Pointer(a))];
        }

        // #2362: the K split's last tile completes the ranged copy's flagged rows itself (no f16_range_fixup launch after it).
        long sliceTiles = Grid.Div(p.N, NativeF16SliceColumns);
        bool fixInLaunch = slices > 1 && reduceHalf?.Flags is not null && DiagnosticSwitches.NativeF16SlicesRangeFix
                           && reduceHalf.Output.Buffer == y.Buffer && reduceHalf.Output.ByteOffset == y.ByteOffset && reduceHalf.Copy.ByteOffset % 4 == 0;
        if (fixInLaunch)
        {
            extra["H_EPI_F16_FIX"] = sliceTiles.ToString(inv);
            extra["H_EPI_F16_FIX_RS"] = _rangeScales[reduceHalf!.Copy].ToString(inv) + "ull";
        }

        Func<Bindings, bool> when = b => serves(b) && NativeF16SliceRows(p, p.RowCount(b));
        KernelVariant Variant(Func<Bindings, bool> served, IReadOnlyDictionary<string, string> macros)
            => NativeF16DecodeVariant(p.N, p.K, served, p.RowCount, bias is not null, rangeScales, macros, columns: NativeF16SliceColumnsFor(p, slices),
                kChunk: NativeF16SliceKChunk(p, slices), source: source ?? "", slices: slices);
        var variants = new List<KernelVariant>();
        if (reduceHalf is null)
        {
            variants.Add(Variant(when, extra));
        }
        else
        {
            // The f16 copy as the reduction writes it (#1748): from the row count on which every reader takes it, the f32 rows only where the
            // f16 values reach 2^15 (H_EPI_F16 2).
            foreach (int mode in (int[])[1, 2])
            {
                var macros = new Dictionary<string, string>(extra) { ["H_EPI_F16"] = mode.ToString(inv) };
                if (reduceHalf.Flags is not null)
                {
                    macros["H_EPI_F16_RANGE"] = "1";
                }

                variants.Add(Variant(mode == 2 ? b => when(b) && p.RowCount(b) >= reduceHalf.SkipFrom() : b => when(b) && p.RowCount(b) < reduceHalf.SkipFrom(),
                    macros));
            }
        }

        KernelArg[] splitArgs = [];
        TensorRef[] splitWrites = [];
        if (slices > 1)
        {
            long bytes = sliceTiles * slices * NativeF16DecodeTileRows * NativeF16SliceColumns * 4;
            var scratch = SplitScratch(bytes);
            var partial = new TensorRef(scratch, 0, DataType.F32, [bytes / 4], [1], null);
            // One count per tile, and with the fix-up in the launch one for the tiles' stores after them.
            var arrivals = SplitArrivals(fixInLaunch ? sliceTiles + 1 : sliceTiles);
            splitArgs = [new PointerArg(scratch, 0), Pointer(arrivals)];
            splitWrites = [partial, arrivals];
        }

        KernelArg[] copyArgs = reduceHalf is null ? [] : [.. reduceHalf.Writes.Select(w => Pointer(w))];
        TensorRef[] copyWrites = reduceHalf?.Writes ?? [];
        string label = $"{MatMulLabel(p)} native {slices} slices{epilogue?.Label}{(reduceHalf is null ? "" : " f16 copy")}";
        Node[] nodes = [p.Node, .. epilogue?.Group ?? []];
        Emit(label, nodes, [.. variants],
            [Pointer(activations), Pointer(p.W), Pointer(y), .. epilogueArgs, .. copyArgs, .. splitArgs, TokenArg(p.X, p.RowsPerLead)],
            [activations, p.W, .. epilogueReads], [y, .. copyWrites, .. splitWrites]);
        var condition = _launchCondition;
        Func<Bindings, bool> served = b => (condition?.Invoke(b) ?? true) && when(b);
        foreach (var skip in strided?.Skips ?? [])
        {
            SkipAlso(skip, served);
        }

        if (reduceHalf is { Flags: { } flags } && !fixInLaunch)
        {
            // The copy's flagged rows (values reaching 2^15) after the store.
            EmitRangeFixup(label, nodes, reduceHalf.Output, reduceHalf.Copy, flags, p.N, b => p.RowCount(b), TokenArg(p.X, p.RowsPerLead), served, fromHalf: true);
        }

        return when;
    }

    /// <summary>Adds the batches of <paramref name="served"/> to the skip condition <paramref name="skip"/>.</summary>
    private static void SkipAlso(StrongBox<Func<Bindings, bool>?> skip, Func<Bindings, bool> served)
    {
        var before = skip.Value;
        skip.Value = before is null ? served : b => before(b) || served(b);
    }

    /// <summary>
    /// The arguments of <paramref name="code"/> to read in place (#2101): those copied to dense f32 rows from a view of f32 rows of
    /// <paramref name="n"/> values at a row stride (its other leading axes of size 1). Refs: the arguments (the views for those), Strides: the row
    /// stride per argument (0: dense), Skips: the copies' skip conditions; null when no argument qualifies.
    /// </summary>
    private static (TensorRef[] Refs, long[] Strides, StrongBox<Func<Bindings, bool>?>[] Skips)? StridedEpilogueArgs(MatMulEpilogueCode code, long n)
    {
        if (code.Sources is not { } sources || code.CopySkips is not { } copySkips)
        {
            return null;
        }

        var refs = (TensorRef[])code.Args.Clone();
        var strides = new long[refs.Length];
        var skips = new List<StrongBox<Func<Bindings, bool>?>>();
        for (int i = 0; i < refs.Length; i++)
        {
            if (sources[i] is { } view && copySkips[i] is { } skip && code.Kinds[i] == 2 && view.Type == DataType.F32 && view.Rank >= 2
                && view.Shape[^1] == n && view.Strides[^1] == 1 && view.ByteOffset % 4 == 0 && view.Strides[0] >= n
                && view.Shape.Skip(1).SkipLast(1).All(d => d == 1))
            {
                refs[i] = view;
                strides[i] = view.Strides[0];
                skips.Add(skip);
            }
        }

        return skips.Count == 0 ? null : (refs, strides, [.. skips]);
    }

}
