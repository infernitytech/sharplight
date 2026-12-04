using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Convolutions as implicit GEMMs on cooperative matrices (conv_cm.slang). Strict precision: f32 weights that are graph
/// constants run in the split-f16 form (scaled f16 hi + lo parts, three products, f32 accuracy;
/// <see cref="DeviceFeatures.MatrixF16"/>, <see cref="CompileOptions.SplitHalfMatMul"/>, <c>SHARPLIGHT_CONV_SPLIT_F16=0</c>
/// disables it); otherwise every operand is split into three bf16 parts, six products (about 24 mantissa bits, f32
/// equivalent; <see cref="DeviceFeatures.MatrixBF16"/>). Reduced precision: one f16 product, else two bf16 parts and three
/// products (about 16 bits). Without those features the SIMT conv_gemm runs.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Output channels per subgroup row of conv_cm (the tile has 1 or 2 such rows: WARPS_M).</summary>
    private const long ConvMatrixWarpRows = 64;
    private const long ConvMatrixTileK = 32;

    /// <summary>
    /// Operand parts (1: f16, 2: bf16 hi + lo, 3: bf16 hi + mid + lo, 4: split f16 hi + lo with scales) and pixel columns of
    /// the tile; <paramref name="TensorOps"/>: the 8x8 forms' products on Metal 4 tensor operations (<c>CONV_TM</c>, no epilogue staging).
    /// </summary>
    private readonly record struct ConvMatrixForm(int Parts, long TileColumns, long TileK = ConvMatrixTileK, bool TensorOps = false)
    {
        /// <summary>Shared operand tiles per operand (the split f16 form stages two).</summary>
        public int Tiles => Parts == 4 ? 2 : Parts;

        /// <summary>Pixel fragments of 16 per subgroup (FRAG_N): three-part operands use a 64-column tile to fit shared memory.</summary>
        public int FragN => (int)(TileColumns / 64);
    }

    /// <summary>
    /// Smallest reduction length / output channels per group worth a tensor-core tile. Narrow convs (expansions from 16-24
    /// channels over large maps, 16-channel detector stems) are memory bound: the padded tile still beats the SIMT conv_gemm
    /// (mobilenetv2 b8 fast 0.87 -> 0.58 ms, strict 0.93 -> 0.71 ms; yolov10n 0.88 -> 0.81 ms).
    /// </summary>
    private const long ConvMatrixMinK = 16;
    private const long ConvMatrixMinChannels = 16;

    /// <summary>
    /// Smallest output pixel count (all images) worth a tensor-core tile: below one 64-pixel tile the padding is cheaper than
    /// the SIMT conv (7x7 maps of deep layers, 49 pixels, still run 3-4x faster on the matrix units).
    /// </summary>
    private const long ConvMatrixMinColumns = 32;

    /// <summary>
    /// True when conv_cm's 8x8 forms (<c>CONV_FRAG8</c>: PARTS 1 and the split f16 PARTS 4) run each K step's products as Metal 4
    /// <c>matmul2d</c> over the staged tiles (<c>CONV_TM</c>, <see cref="DeviceFeatures.MatrixTensorOps"/>, #1139); <c>SHARPLIGHT_CONV_TM=0</c>
    /// keeps the simdgroup matrices. Convolutions that also store the scaled channels-last output (<c>YS</c>) keep them too.
    /// </summary>
    private bool TensorOpsConv => DiagnosticSwitches.TensorOpsConv && SmallFragments && _opt.Target == ShaderTarget.Metal && _opt.Has(DeviceFeatures.MatrixTensorOps);

    /// <summary>
    /// Shared memory of conv_cm in bytes: one packed operand tile pair per part, the epilogue staging of
    /// 4 * <paramref name="warpsM"/> subgroups (none on tensor operations) and the split form's block scales.
    /// </summary>
    private static long ConvMatrixSharedBytes(int warpsM, ConvMatrixForm form)
        => form.Tiles * (warpsM * ConvMatrixWarpRows + form.TileColumns) * (form.TileK + 8) * 2 + (form.TensorOps ? 0 : warpsM * 4 * 256 * 4)
           + (form.Parts == 4 ? form.TileColumns / 16 * 4 * (form.TensorOps ? 2 : 1) : 0);

    /// <summary>
    /// Subgroup rows of the conv_cm tile: 2 (128 channels) when OG fills it and shared memory allows, else 1. The split f16 form
    /// needs at least two k groups of a pixel per thread (B_ITEMS = 2 * FRAG_N / WARPS_M, its 16-pixel blocks within one
    /// subgroup): 2 only with tiles of at least 128 pixels.
    /// </summary>
    private int ConvMatrixWarpsM(long OG, ConvMatrixForm form)
        => OG >= 2 * ConvMatrixWarpRows && ConvMatrixSharedBytes(2, form) <= _opt.MaxSharedMemory && (form.Parts != 4 || form.TileColumns >= 128) ? 2 : 1;

    /// <summary>
    /// Which conv_cm form applies (null: none), see the class remarks. <paramref name="columns"/> is the output map size,
    /// <paramref name="batchBound"/> the largest batch and <paramref name="groups"/> the conv groups.
    /// </summary>
    private ConvMatrixForm? ChooseConvMatrixForm(long K, long OG, long columns, int weightFormat, long batchBound = 1, long groups = 1,
        bool splitWeights = false)
    {
        if (_opt.SubgroupSize != 32 || weightFormat is not (0 or 1 or 2) || K < ConvMatrixMinK || OG < ConvMatrixMinChannels
            || DiagnosticSwitches.ConvNoMatrix)
        {
            return null;
        }

        bool bf16 = _opt.Has(DeviceFeatures.MatrixBF16) && _opt.Has(DeviceFeatures.BFloat16);
        // 8x8 fragments (Metal, CONV_FRAG8) serve the single-product form (PARTS 1, reduced precision) and the split f16 form (PARTS 4,
        // SIMT accumulators; on 64-pixel tiles, as its two staged tile pairs and the epilogue staging of 128-pixel tiles exceed
        // Metal's 32 KiB of threadgroup memory). On tensor operations (TensorOpsConv, no epilogue staging) 128-pixel tiles would fit,
        // but ran the split form 2-3x slower on the M6 than 64-pixel tiles (#1139).
        bool f16 = (_opt.Has(DeviceFeatures.MatrixF16) || SmallFragments) && _opt.Has(DeviceFeatures.Float16);
        // Reduced precision: 128-pixel tiles, or 64 when the 128-pixel grid would not fill the device (small maps at batch 1).
        // Those convs are bound by staging the im2col tile, not by the products, so fewer, wider tiles are slower even with a
        // sixth of the products of the strict form.
        long reducedColumns = (columns * Math.Max(1, batchBound) + 127) / 128 * ((OG + 127) / 128) * groups < TargetWorkgroups ? 64 : 128;
        bool splitHalf = splitWeights && f16 && weightFormat == 0 && _opt.Compile.SplitHalfMatMul && DiagnosticSwitches.ConvSplitHalf;
        // Reduced precision with bf16 activations (ActivationPrecision.BFloat16) takes the two-part bf16 form, else the strict ones.
        bool halfProducts = f16 && HalfActivations;
        ConvMatrixForm? form = _opt.Compile.AllowReducedPrecision && (halfProducts || bf16)
            ? halfProducts ? new ConvMatrixForm(1, reducedColumns) : new ConvMatrixForm(2, reducedColumns)
            : splitHalf ? new ConvMatrixForm(4, SmallFragments ? 64 : reducedColumns) : bf16 ? new ConvMatrixForm(3, 64) : null;
        if (form is { Parts: 1 or 4 } tensorForm && TensorOpsConv)
        {
            form = tensorForm with { TensorOps = true };
        }

        return form is { } f && columns * Math.Max(1, batchBound) >= ConvMatrixMinColumns && ConvMatrixSharedBytes(1, f) <= _opt.MaxSharedMemory ? f : null;
    }

    /// <summary>
    /// K split for conv_cm (and conv_cl): aims for <see cref="ConvTargetWorkgroups"/>, at least 4 K steps per split, or 2 for outputs of
    /// at most <paramref name="smallOutputs"/> values (whose split-K reduction is cheap).
    /// </summary>
    private static (int Split, long Kps) ChooseConvMatrixSplit(long N, long OG, long G, long HW, long K, long tileRows, long tileColumns, long tileK, long smallOutputs = 0)
    {
        long tiles = (N * HW + tileColumns - 1) / tileColumns * ((OG + tileRows - 1) / tileRows) * G;
        if (tiles == 0)
        {
            // Empty batch (a data-dependent count of 0, e.g. no detections): nothing to split.
            return (1, K);
        }

        long kTiles = (K + tileK - 1) / tileK;
        long split = Math.Min(Math.Min((ConvTargetWorkgroups + tiles - 1) / tiles, kTiles / (N * HW * OG * G <= smallOutputs ? 2 : 4)), 16);
        if (split < 2)
        {
            return (1, K);
        }

        long kps = (kTiles + split - 1) / split * tileK;
        return ((int)((K + kps - 1) / kps), kps);
    }

    /// <summary>Lowers a (non-depthwise) conv through conv_cm when <see cref="ChooseConvMatrixForm"/> allows; false otherwise.</summary>
    /// <remarks>
    /// When scaled conv_cl convolutions read <paramref name="output"/> (y's value), the store (or the split-K reduce) also writes their
    /// scaled channels-last input (<see cref="ScaledOutputFor"/>, #587: RGB stems such as yolov10n's /model.0 feeding conv_cl).
    /// </remarks>
    private bool TryLowerConvMatrix(Node n, Value output, Node[] nodes, ConvEpilogueCode? epilogue, TensorRef x, TensorRef w, TensorRef? bias, TensorRef y,
        (string, object)[] common, string name, ConvConcatParts? parts = null)
    {
        long G = n.Attributes.Get("groups", 1L);
        long OG = w.Shape[0] / G;
        long HW = y.Shape[2] * y.Shape[3];
        long K = w.Shape[1] * w.Shape[2] * w.Shape[3];
        int format = WeightFormat(w.Type) ?? -1;
        long bound = x.Symbol is null ? x.Shape[0] : Bound(Dim.Sym(x.Symbol));
        // Strict precision with f16 matrices: constant f32 weights split on the host (null otherwise: the bf16 form). The split
        // forms reduce tap-major (k = tap * CG + channel, the weights of kernels with several taps reordered on the host): with
        // channel groups of whole 8-value items each staged item of 8 k is one input pixel's 8 channels, one address and bounds
        // check per item instead of a k / (KH * KW) decomposition and check per value; other channel counts (stems) decompose
        // once per item and step.
        long taps = w.Shape[2] * w.Shape[3];
        bool tapMajor = !DiagnosticSwitches.ConvNoTapMajor;
        var splitWeights = !HalfActivations && w.Type == DataType.F32 && (_opt.Has(DeviceFeatures.MatrixF16) || SmallFragments)
            ? SplitWeights(n.Inputs[1], w, tapMajor ? taps : 1) : null;
        if (ChooseConvMatrixForm(K, OG, HW, format, bound, G, splitWeights is not null) is not { } form)
        {
            return false;
        }

        var weightArgs = form.Parts == 4 ? splitWeights!.Value.Parts : w;
        KernelArg[] scaleArgs = form.Parts == 4 ? [Pointer(splitWeights!.Value.Scales)] : [];
        TensorRef[] scaleReads = form.Parts == 4 ? [splitWeights!.Value.Scales] : [];
        // A concatenation input read from its parts (GraphLowerer.ConvConcatInputs.cs): x is the first, p.x2 the second.
        var second = parts is null ? null : AsF32(Ref(parts.Second), "conv-x2");
        if (second is not null)
        {
            scaleArgs = [.. scaleArgs, Pointer(second)];
            scaleReads = [.. scaleReads, second];
        }

        var scaledOut = ScaledOutputFor(output, y, w.Shape[0], OG);
        if (form.TensorOps && scaledOut is not null)
        {
            // The scaled channels-last store stages the outputs (conv_cm YS): the simdgroup form.
            form = form with { TensorOps = false };
        }

        int warpsM = ConvMatrixWarpsM(OG, form);
        long tileRows = warpsM * ConvMatrixWarpRows;
        var macros = common.Where(c => c.Item1 != "HAS_BIAS").ToList();
        macros.Add(("PARTS", form.Parts));
        macros.Add(("CONV_FRAG8", SmallFragments));
        // Fast matrix precision: the split form with the hi parts only (the weights were split that way, see SplitWeights).
        bool hiOnly = form.Parts == 4 && FastMatrixProducts;
        macros.Add(("HI_ONLY", hiOnly));
        macros.Add(("FRAG_N", form.FragN));
        macros.Add(("TBK", form.TileK));
        macros.Add(("WARPS_M", warpsM));
        macros.Add(("A_VEC", K % 8 == 0));
        macros.Add(("TAP_MAJOR", form.Parts == 4 && tapMajor));
        if (second is not null)
        {
            macros.AddRange([("X2_C0", parts!.FirstChannels), ("X2S_N", second.Strides[0]), ("X2S_C", second.Strides[1]), ("X2S_H", second.Strides[2]),
                ("X2S_W", second.Strides[3])]);
        }
        macros.Add(("CONV_TM", form.TensorOps));
        string label = $"{name} {form.Parts switch { 4 => hiOnly ? "scaled-f16" : "split-f16", 3 => "bf16x6", 2 => "bf16x3", _ => "f16" }} cm{(second is null ? "" : " parts")}{(form.TensorOps ? " tm" : "")}"
                       + ChannelsLastOutputLabel(scaledOut);
        EmitConvMatrix(label, nodes, "conv_cm.slang", "conv_cm", macros, epilogue, x, weightArgs, scaleArgs, scaleReads, bias, y, G, OG, HW, K, bound,
            tileRows, form.TileColumns, form.TileK, scaledOut: scaledOut is { } so ? (so.X, so.Exponents) : null, scaledOnly: scaledOut is { Only: true });
        return true;
    }

    /// <summary>
    /// Emits an implicit-GEMM convolution kernel (<paramref name="entry"/> of <paramref name="file"/>: conv_cm, conv_cl) over tiles of
    /// <paramref name="tileRows"/> output channels x <paramref name="tileColumns"/> pixels, split along K where the grid would not
    /// fill the device (<see cref="ChooseConvMatrixSplit"/>; partials through a workspace and conv_splitk_reduce, which then adds the
    /// bias and applies the epilogue). The kernel takes (x, w, bias, y, <paramref name="extraArgs"/>, [residual], N). With
    /// <paramref name="linearTiles"/> the grid's x runs over the pixel tiles times the channel tiles (the kernel splits it, channel tile
    /// fastest), else x over the pixel tiles and y over the channel tiles. Outputs of at most <paramref name="smallSplitOutputs"/> values
    /// split down to 2 K steps per part. With <paramref name="scaledOut"/> the store (or the reduce) also writes y's scaled
    /// channels-last form there (<c>YS</c>, conv_epilogue.slang); with <paramref name="scaledOnly"/> only that form, not y (<c>YS_ONLY</c>).
    /// </summary>
    private void EmitConvMatrix(string label, Node[] nodes, string file, string entry, List<(string, object)> macros, ConvEpilogueCode? epilogue,
        TensorRef x, TensorRef w, KernelArg[] extraArgs, TensorRef[] extraReads, TensorRef? bias, TensorRef y, long G, long OG, long HW, long K, long bound,
        long tileRows, long tileColumns, long tileK = ConvMatrixTileK, bool linearTiles = false, long smallSplitOutputs = 0,
        (TensorRef X, TensorRef? Exponents)? scaledOut = null, bool scaledOnly = false)
    {
        long O = G * OG;
        Func<long, (int Split, long Kps)> choose = batch => ChooseConvMatrixSplit(batch, OG, G, HW, K, tileRows, tileColumns, tileK, smallSplitOutputs);
        long workspace = SplitKWorkspaceElements(x.Symbol, bound, v => choose(v).Split, O * HW);
        bool useWorkspace = workspace > 0;
        TensorRef? ws = useWorkspace ? Temp(DataType.F32, [workspace], null) : null;
        var biasPointer = bias ?? x;
        // A batch-strided concatenation slice (PlanConcatSlices): only the kernel that stores y adds the gap (the workspace is dense).
        (string, object)[] gap = ConvOutputGap(y) is var yGap and > 0 ? [("Y_GAP", yGap)] : [];
        var kernelMacros = macros.Append(("HAS_BIAS", bias is not null && !useWorkspace)).Concat(useWorkspace ? [] : gap).ToList();
        (string, object)[] scaledMacro = scaledOut is { } layout ? ChannelsLastOutputMacros((layout.X, layout.Exponents, scaledOnly), O) : [];
        TensorRef[] scaledWrites = scaledOut is { } sw ? ChannelsLastOutputTensors(sw.X, sw.Exponents) : [];
        KernelArg[] scaledArgs = [.. scaledWrites.Select(t => (KernelArg)Pointer(t))];
        if (!useWorkspace)
        {
            kernelMacros.AddRange(scaledMacro);
        }

        var variants = ChooseVariants(x.Symbol, bound, choose, cfg =>
        {
            var kernel = ConvKernel(file, entry, Macros([.. kernelMacros, ("SPLITK", cfg.Split), ("KPS", cfg.Kps)]), useWorkspace ? null : epilogue);
            return (kernel, batch => linearTiles
                ? new Grid(Grid.Div(batch * HW, tileColumns) * Grid.Div(OG, tileRows), 1, (uint)(G * cfg.Split))
                : new Grid(Grid.Div(batch * HW, tileColumns), Grid.Div(OG, tileRows), (uint)(G * cfg.Split)));
        });
        var dst = ws ?? y;
        var resArgs = epilogue?.KernelArgs ?? [];
        var resReads = epilogue?.Reads ?? [];
        Emit(useWorkspace ? label + " gemm" : label, nodes, variants,
            [Pointer(x), Pointer(w), Pointer(biasPointer), Pointer(dst), .. extraArgs, .. useWorkspace ? [] : resArgs, .. useWorkspace ? [] : scaledArgs, TokenArg(x)],
            [.. bias is null || useWorkspace ? [x, w] : new[] { x, w, bias }, .. extraReads, .. useWorkspace ? [] : resReads],
            [dst, .. useWorkspace ? [] : scaledWrites]);
        if (!useWorkspace)
        {
            return;
        }

        var reduceVariants = ChooseVariants(x.Symbol, bound, choose, cfg =>
        {
            var kernel = ConvKernel("conv.slang", "conv_splitk_reduce", Macros([("SPLITK", cfg.Split), ("O", O), ("HW", HW), ("HAS_BIAS", bias is not null), .. gap,
                .. scaledMacro]), epilogue);
            // The scaled form takes workgroups of 16 pixels x 16 channels (32 x 8 where O is no multiple of 16).
            long pixelsPerGroup = O % 16 == 0 ? 16 : 32;
            return (kernel, batch => new Grid(scaledOut is null ? Grid.Div(batch * O * HW, 256)
                : (uint)(batch * (O * pixelsPerGroup / 256) * ((HW + pixelsPerGroup - 1) / pixelsPerGroup))));
        });
        Emit(label + " reduce", nodes, reduceVariants,
            [Pointer(dst), Pointer(biasPointer), Pointer(y), .. resArgs, .. scaledArgs, CountArg(x, O * HW)],
            [.. bias is null ? [dst] : new[] { dst, bias }, .. resReads], [y, .. scaledWrites]);
    }
}
