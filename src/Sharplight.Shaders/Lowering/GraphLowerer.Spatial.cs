using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>Lowerings for general-network ops: Conv, Pool, Reduce, BatchMatMul, Pad, Resize and row ops
/// (Softmax, LayerNorm, ReduceSum/Max, ArgMax).</summary>
internal sealed partial class GraphLowerer
{
    // A property (not a field) so it can be used from field initializers in other parts regardless of static init order.
    private static string[] SpatialOpNames => ["Conv", "Pool", "Reduce", "BatchMatMul", "Pad", "Resize", "Softmax", "LayerNorm", "ReduceSum", "ReduceMax", "ArgMax"];
    private static readonly HashSet<string> s_spatialOps = [.. SpatialOpNames];

    /// <summary>Support check for the ops handled in this file.</summary>
    private static OpSupport SupportsSpatial(Node node)
    {
        var a = node.Attributes;
        switch (node.Op.Name)
        {
            case "Conv":
                if (node.Inputs[0].Type.IsQuantized)
                {
                    return OpSupport.No("Conv input must not be quantized");
                }

                if (node.Inputs[1].Type.IsQuantized && WeightFormat(node.Inputs[1].Type) is null)
                {
                    return OpSupport.No($"weight format {node.Inputs[1].Type} not supported");
                }

                if (UsesGrid(node.Inputs[1].Type))
                {
                    return OpSupport.No($"Conv weight format {node.Inputs[1].Type} (lookup-grid formats are not supported by the convolution kernels)");
                }

                if (node.Inputs[1].Type != DataType.F32 && node.Inputs[1].Type != DataType.F16 && node.Inputs[1].Type != DataType.BF16 && !node.Inputs[1].Type.IsQuantized)
                {
                    return OpSupport.No($"Conv weight type {node.Inputs[1].Type}");
                }

                if (node.Inputs.Length > 2 && node.Inputs[2].Type.IsQuantized)
                {
                    return OpSupport.No("quantized bias");
                }

                return OpSupport.Yes;
            case "Resize":
                if (!(a.Get("mode", "nearest") is "nearest" or "linear"))
                {
                    return OpSupport.No($"Resize mode {a.Get("mode", "nearest")}");
                }

                if (!(a.Get("coord", "half_pixel") is "half_pixel" or "align_corners" or "asymmetric" or "pytorch_half_pixel"))
                {
                    return OpSupport.No($"Resize coord {a.Get("coord", "half_pixel")}");
                }

                if (!(a.Get("nearest_mode", "round_prefer_floor") is "round_prefer_floor" or "round_prefer_ceil" or "floor" or "ceil"))
                {
                    return OpSupport.No($"Resize nearest_mode {a.Get("nearest_mode", "round_prefer_floor")}");
                }

                break;
            case "Pad":
                if (!(a.Get("mode", "constant") is "constant" or "reflect" or "edge"))
                {
                    return OpSupport.No($"Pad mode {a.Get("mode", "constant")}");
                }

                break;
            case "Pool":
                if (!(a.Get("mode", "max") is "max" or "avg"))
                {
                    return OpSupport.No($"Pool mode {a.Get("mode", "max")}");
                }

                break;
            case "Reduce":
                if (!(a.Get("mode", "sum") is "sum" or "mean" or "max" or "min" or "prod" or "l1" or "l2" or "sumsquare" or "logsumexp"))
                {
                    return OpSupport.No($"Reduce mode {a.Get("mode", "sum")}");
                }

                break;
        }
        foreach (var v in node.Inputs)
        {
            if (v.Type.IsQuantized)
            {
                return OpSupport.No($"{node.Op.Name} cannot read quantized {v.Type}");
            }
            else if (v.Type != DataType.F32 && v.Type != DataType.F16 && v.Type != DataType.BF16)
            {
                return OpSupport.No($"{node.Op.Name} input type {v.Type}");
            }
        }

        return OpSupport.Yes;
    }

    private bool LowerSpatial(Node n)
    {
        switch (n.Op.Name)
        {
            case "Conv": LowerConv2d(n); return true;
            case "Pool": LowerPool(n); return true;
            case "Reduce": LowerReduce(n); return true;
            case "BatchMatMul": LowerBatchMatMul(n); return true;
            case "Pad": LowerPad(n); return true;
            case "Resize": LowerResize(n); return true;
            case "Softmax": LowerSoftmax(n); return true;
            case "LayerNorm": LowerLayerNorm(n); return true;
            case "ReduceSum": LowerRowReduce(n, 0); return true;
            case "ReduceMax": LowerRowReduce(n, 1); return true;
            case "ArgMax": LowerRowReduce(n, 2); return true;
        }
        return false;
    }

    // ---- helpers -----------------------------------------------------------------------------
    private static string IntList(IEnumerable<long> v)
    {
        var s = string.Join(",", v);
        return s.Length == 0 ? "0" : s;
    }

    /// <summary>Total tokens of the (possibly symbolic) outermost dim times <paramref name="inner"/> as a launch argument.</summary>
    private static KernelArg CountArg(TensorRef r, long inner) => r.Symbol is null ? new UIntArg((uint)(r.Shape[0] * inner)) : new SymbolArg(r.Symbol, inner);

    /// <summary>One variant per distinct choice over all bindings of the symbolic dim (1..bound).</summary>
    private List<KernelVariant> ChooseVariants<TCfg>(string? symbol, long bound, Func<long, TCfg> choose, Func<TCfg, (CompiledKernel Kernel, Func<long, Grid> Grid)> make)
        where TCfg : notnull
    {
        var list = new List<KernelVariant>();
        if (symbol is null)
        {
            var (k, g) = make(choose(bound));
            list.Add(Always(k, _ => g(bound)));
            return list;
        }
        var seen = new Dictionary<TCfg, bool>();
        for (long v = 1; v <= Math.Max(1, bound); v++)
        {
            var cfg = choose(v);
            if (!seen.TryAdd(cfg, true))
            {
                continue;
            }

            var (k, g) = make(cfg);
            var c = cfg;
            list.Add(new KernelVariant(b => choose(b[symbol]).Equals(c), k, b => g(b[symbol])));
        }
        return list;
    }

    /// <summary>
    /// Elements of the split-K workspace ([splits][batch][<paramref name="perImage"/>]) of a kernel whose split count
    /// (<paramref name="split"/>) depends on the batch (1..<paramref name="bound"/> for a symbolic batch): 0 when no batch splits.
    /// Otherwise every batch goes through the workspace, the unsplit ones too (one partial per image), so it holds the largest
    /// <c>splits · batch · perImage</c> over all batches, not only over the split ones: a batch past the largest split one would
    /// write beyond it (the SD UNets' convs at three rows split for one and two rows only, and the third image overwrote the
    /// arena's neighbouring values).
    /// </summary>
    private static long SplitKWorkspaceElements(string? symbol, long bound, Func<long, int> split, long perImage)
    {
        bool anySplit = false;
        long elements = 0;
        for (long v = symbol is null ? bound : 1; v <= bound; v++)
        {
            int s = split(v);
            anySplit |= s > 1;
            elements = Math.Max(elements, s * v * perImage);
        }

        return anySplit ? elements : 0;
    }

    // ---- Conv --------------------------------------------------------------------------------
    private sealed record ConvTile(int BM, int BN, int TM, int TN)
    {
        public int NT => (BM / TM) * (BN / TN);
    }

    private static readonly ConvTile[] s_convTiles =
        [new(128, 128, 8, 8), new(128, 64, 8, 4), new(64, 64, 4, 4), new(64, 32, 4, 4), new(32, 64, 4, 4), new(32, 32, 4, 4)];
    private const int ConvBK = 32;
    private const long ConvTargetWorkgroups = 480;

    /// <summary>
    /// Workgroups the convolution and batched-matmul tilings aim for: 480 on a large GPU, fewer on devices that run few at once
    /// (<see cref="LoweringOptions.ConcurrentWorkgroups"/>), where K splits only add partial-sum traffic.
    /// </summary>
    private long TargetWorkgroups => _opt.ConcurrentWorkgroups > 0 ? Math.Min(ConvTargetWorkgroups, _opt.ConcurrentWorkgroups) : ConvTargetWorkgroups;

    /// <summary>
    /// Multiply-adds per target workgroup from which a convolution on a large device sizes its tile in 256-thread units: one K step
    /// (<see cref="ConvBK"/>) of a 64 x 64 tile. Convolutions of up to about 25 M multiply-adds lose on the larger tiles, those of 100 M gain (RTX 4090, #427).
    /// </summary>
    private const double ConvWorkPerWorkgroup = 64.0 * 64 * ConvBK;

    /// <summary>
    /// Smallest K (weights per output) and output channels per group of the 128 x 128 tile on devices that run few workgroups at once
    /// (<see cref="SimtSmallDeviceWorkgroups"/>). Expanding 1x1 convolutions write as much as they read and run up to twice as fast on
    /// the 128 x 64 tile (RDNA2 iGPU, 64 -> 256 at 56x56: 1284 -> 675 us), fewer outputs leave half the tile empty; larger ones gain
    /// from the fewer input loads of the 128 x 128 tile (resnet50 b8: 357 ms without it, 342 ms with it; #514).
    /// </summary>
    private const long ConvWideMinK = 257;
    private const long ConvWideMinOutputs = 128;

    private sealed record ConvCfg(ConvTile Tile, int Split, long Kps);

    /// <summary>Shared memory of a conv_gemm tile: <c>As[BK][BM + 1]</c> and <c>Bs[BK][BN + 1]</c> floats.</summary>
    private static long ConvSharedBytes(ConvTile t) => 4L * ConvBK * (t.BM + 1 + t.BN + 1);

    /// <summary>Most output channels of a single-group convolution served by conv_narrow.</summary>
    private const long ConvNarrowMaxOutputs = 8;

    private ConvCfg ChooseConv(long N, long OG, long G, long HW, long K)
    {
        long NC = N * HW;
        ConvTile? best = null;
        long bestWgs = 0;
        // Devices with a known capacity count workgroups in 256-thread units (the small tiles have 64 threads). On a large device a
        // small convolution picks its tile by the plain count: it cannot fill the device, and the units would trade its 64-thread
        // tiles for larger, half-empty ones (RTX 4090, 160 -> 960 1x1 at 7x7: 8.2 -> 13.3 us). Its K split still counts units.
        bool known = _opt.ConcurrentWorkgroups > 0;
        bool weighted = known && (_opt.ConcurrentWorkgroups <= SimtSmallDeviceWorkgroups
                                  || (double)NC * OG * G * K >= TargetWorkgroups * ConvWorkPerWorkgroup);
        static long InUnits(long wgs, ConvTile t) => Math.Max(1, wgs * t.NT / 256);
        foreach (var t in s_convTiles)
        {
            // The 128x128 tile needs 33 KB of shared memory: more than the 32 KiB of Apple GPUs (MoltenVK fails to create the
            // pipeline, #323).
            if (ConvSharedBytes(t) > _opt.MaxSharedMemory)
            {
                continue;
            }

            if (t is { BM: 128, BN: 128 } && known && _opt.ConcurrentWorkgroups <= SimtSmallDeviceWorkgroups
                && (K < ConvWideMinK || OG < ConvWideMinOutputs))
            {
                continue;
            }

            // Avoid grossly oversized tiles for small problems.
            if (t.BM > 2 * Math.Max(OG, 16) && t.BM > 32)
            {
                continue;
            }

            if (t.BN > 2 * Math.Max(NC, 16) && t.BN > 32)
            {
                continue;
            }

            long wgs = ((NC + t.BN - 1) / t.BN) * ((OG + t.BM - 1) / t.BM) * G;
            if (weighted)
            {
                wgs = InUnits(wgs, t);
            }

            if (wgs > bestWgs)
            {
                best = t;
                bestWgs = wgs;
            }

            if (wgs >= TargetWorkgroups)
            {
                break;
            }
        }
        best ??= s_convTiles[^1];
        bestWgs = Math.Max(1, known && !weighted ? InUnits(bestWgs, best) : bestWgs);
        if (bestWgs >= TargetWorkgroups)
        {
            return new ConvCfg(best, 1, K);
        }

        long kTiles = (K + ConvBK - 1) / ConvBK;
        long split = Math.Min(Math.Min((TargetWorkgroups + bestWgs - 1) / bestWgs, kTiles / 4), 16);
        if (split < 2)
        {
            return new ConvCfg(best, 1, K);
        }

        long kps = (kTiles + split - 1) / split * ConvBK;
        split = (K + kps - 1) / kps;
        return new ConvCfg(best, (int)split, kps);
    }

    /// <summary>
    /// The kernel <paramref name="entry"/> of a convolution file, with <paramref name="epilogue"/>'s group applied in its
    /// final store when given (<c>conv_epilogue.slang</c>).
    /// </summary>
    private CompiledKernel ConvKernel(string file, string entry, Dictionary<string, string> macros, ConvEpilogueCode? epilogue)
    {
        if (epilogue is null)
        {
            return Lib(file, entry, macros);
        }

        var m = new Dictionary<string, string>(macros)
        {
            ["KERNEL_" + entry.ToUpperInvariant()] = "1",
            ["EPI"] = "1",
            ["EPI_RES"] = epilogue.Residual is null ? "0" : "1",
            ["EPI_ARGS"] = epilogue.Args.Length.ToString(CultureInfo.InvariantCulture),
        };
        for (int i = 0; i < epilogue.Kinds.Length; i++)
        {
            m["EPI_K" + i] = epilogue.Kinds[i].ToString(CultureInfo.InvariantCulture);
        }

        return _compiler.Compile(file.Replace(".slang", "_epi.slang", StringComparison.Ordinal), epilogue.Source + $"#include \"{file}\"\n", entry, _opt.Target, m, _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
    }

    /// <summary>
    /// Generated <c>conv_epi</c> source of a fused group, its residual input (dense f32 of y's shape), if any, and its extra
    /// operands (<see cref="Args"/>, read per <see cref="ConvEpilogueArgKind"/> as <see cref="Kinds"/>).
    /// </summary>
    private sealed record ConvEpilogueCode(string Source, TensorRef? Residual, TensorRef[] Args, int[] Kinds)
    {
        /// <summary>The kernel arguments after y, in the order of the params: res, e0, e1.</summary>
        public KernelArg[] KernelArgs => [.. Residual is { } r ? [Pointer(r)] : Array.Empty<KernelArg>(), .. Args.Select(a => (KernelArg)Pointer(a))];

        /// <summary>The tensors the epilogue reads.</summary>
        public TensorRef[] Reads => [.. Residual is { } r ? [r] : Array.Empty<TensorRef>(), .. Args];
    }

    /// <summary>
    /// The <c>conv_epi(m0, r0, a0, a1)</c> function computing <paramref name="epilogue"/>'s group from the conv value m0, the
    /// residual element r0 and the extra operands a0 / a1 (scalars and per-channel vectors).
    /// </summary>
    private ConvEpilogueCode EpilogueCode(Node conv, ConvEpilogue epilogue)
    {
        var name = new Dictionary<Value, string> { [conv.Output] = "m0" };
        var inGroup = epilogue.Group.Select(n => n.Output).ToHashSet();
        Value? residual = null;
        var args = new List<TensorRef>();
        var kinds = new List<int>();
        foreach (var v in epilogue.Group.SelectMany(n => n.Inputs).Where(v => v != conv.Output && !inGroup.Contains(v)).Distinct())
        {
            int kind = ConvEpilogueArgKind(v, conv.Output.Shape);
            if (kind == 2)
            {
                residual = v;
                name[v] = "r0";
            }
            else
            {
                name[v] = "a" + args.Count;
                kinds.Add(kind);
                args.Add(AsDenseF32(Ref(v), "conv-epilogue"));
            }
        }

        var src = new StringBuilder();
        src.AppendLine("#include \"math_ext.slang\"");
        src.AppendLine("float conv_epi(float m0, float r0, float a0, float a1) {");
        foreach (var node in epilogue.Group)
        {
            var local = "v" + name.Count;
            src.AppendLine($"  float {local} = {OpExpr(node, [.. node.Inputs.Select(i => name[i])])};");
            name[node.Output] = local;
        }

        src.AppendLine($"  return {name[epilogue.Output]};");
        src.AppendLine("}");
        return new ConvEpilogueCode(src.ToString(), residual is null ? null : AsDenseF32(Ref(residual), "conv-res"), [.. args], [.. kinds]);
    }

    /// <summary>
    /// Lowers a 2-D convolution: depthwise, cooperative-matrix implicit GEMM, or the SIMT implicit GEMM (split-K through a
    /// workspace and a reduce). With <paramref name="fused"/>, the final store applies that elementwise group and writes its output;
    /// with <paramref name="pool"/> (an int8 convolution, PlanConvPools) the store also runs that max pool and its group.
    /// </summary>
    private void LowerConv2d(Node n, ConvEpilogue? fused = null, ConvInt8Pool? pool = null)
    {
        // Static int8 QDQ convolutions (#1709): the CUDA int8 implicit-GEMM convolution; with a folded max pool (#1904) only that.
        if (pool is not null)
        {
            if (!LowerConvInt8Launch(n, fused, pool))
            {
                throw new InvalidOperationException($"conv {n.Output.Name}: the planned max pool in its store has no CUDA form.");
            }

            return;
        }

        if (UseConvInt8(n) && LowerConvInt8(n, fused))
        {
            return;
        }

        var epilogue = fused is null ? null : EpilogueCode(n, fused);
        Node[] nodes = fused is null ? [n] : [n, .. fused.Group];
        string fusedLabel = fused is null ? "" : $" fused[{string.Join(",", fused.Group.Select(g => g.Op.Name))}]";
        var resArgs = epilogue?.KernelArgs ?? [];
        var resReads = epilogue?.Reads ?? [];
        // A concatenation read from its parts (PlanConvConcatInputs): conv_cl stages them, conv_cm reads them, any other path a copy
        // made here.
        ConvConcatParts? parts = null;
        if (_convConcats.TryGetValue(n.Inputs[0], out var planned) && !_refs.ContainsKey(n.Inputs[0]))
        {
            if (ChooseConvChannelsLast(n) is { } partsForm)
            {
                if (!LowerConvChannelsLast(n, nodes, fused, epilogue, partsForm, fusedLabel, planned))
                {
                    LowerConvOnMaterializedConcat(n, fused, planned);
                }

                return;
            }

            if (!ConvMatrixReadsParts(n))
            {
                LowerConvOnMaterializedConcat(n, fused, planned);
                return;
            }

            parts = planned;
        }

        if (parts is null && ChooseConvChannelsLast(n) is { } channelsLast && LowerConvChannelsLast(n, nodes, fused, epilogue, channelsLast, fusedLabel))
        {
            return;
        }

        var x = AsF32(Ref(parts?.First ?? n.Inputs[0]), "conv-x");
        var w = Ref(n.Inputs[1]);
        if (!w.IsDense)
        {
            if (w.Type.IsQuantized)
            {
                throw new NotSupportedException("Conv weight must be dense.");
            }

            w = DenseTemp(w, "conv-w");
        }
        TensorRef? bias = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "conv-bias") : null;
        var a = n.Attributes;
        var st = a.Get("strides", new long[] { 1, 1 });
        var pd = a.Get("pads", new long[] { 0, 0, 0, 0 });
        var dl = a.Get("dilations", new long[] { 1, 1 });
        long G = a.Get("groups", 1L);
        long C = parts is null ? x.Shape[1] : n.Inputs[0].Shape[1].Fixed;
        long H = x.Shape[2];
        long W = x.Shape[3];
        long O = w.Shape[0];
        long CG = w.Shape[1];
        long KH = w.Shape[2];
        long KW = w.Shape[3];
        long OG = O / G;
        var y = Produce(fused?.Output ?? n.Output);
        long HO = y.Shape[2];
        long WO = y.Shape[3];
        long HW = HO * WO;
        long K = CG * KH * KW;
        int fmt = WeightFormat(w.Type) ?? throw new NotSupportedException($"Conv weight type {w.Type}");
        bool nopad = pd.All(p => p == 0);
        var common = new (string, object)[]
        {
            ("C", C), ("H", H), ("W", W), ("O", O), ("HO", HO), ("WO", WO), ("CG", CG), ("OG", OG), ("G", G), ("KH", KH), ("KW", KW),
            ("SH", st[0]), ("SW", st[1]), ("PH", pd[0]), ("PW", pd[1]), ("DH", dl[0]), ("DW", dl[1]),
            ("XS_N", x.Strides[0]), ("XS_C", x.Strides[1]), ("XS_H", x.Strides[2]), ("XS_W", x.Strides[3]),
            ("WFMT", fmt), ("ROW_BYTES", w.Type.ByteSize(K) + "ull"), ("HAS_BIAS", bias is not null), ("NOPAD", nopad),
        };
        var xr = x;
        var biasPtr = bias ?? x;
        string name = $"conv {n.Output.Name} [{C}→{O} {KH}x{KW} s{st[0]} g{G}] {w.Type}{fusedLabel}";
        // A batch-strided concatenation slice (PlanConcatSlices): the kernels that store y add the gap between its batch items.
        (string, object)[] gap = ConvOutputGap(y) is var yGap and > 0 ? [("Y_GAP", yGap)] : [];

        // Depthwise (channel multiplier OG) on float weights.
        if (G == C && CG == 1 && !w.Type.IsQuantized)
        {
            // Read by scaled conv_cl convolutions (#566): one output per thread in tiles of 16 (8) channels, which also store the
            // readers' scaled channels-last form (YS, conv_ys.slang), so they skip their stage. Each workgroup holds whole
            // 8-channel items, so groups of one channel are no obstacle (OG = O for ScaledOutputFor).
            if (ScaledOutputFor(fused?.Output ?? n.Output, y, O, O) is { } scaledOut)
            {
                long channelsPerGroup = ScaledOutputTileChannels(O);
                long pixelsPerGroup = 256 / channelsPerGroup;
                var ks = ConvKernel("conv.slang", "conv_dw", Macros([.. common, .. gap, ("DW_V", 1), ("YS_C", channelsPerGroup), .. ChannelsLastOutputMacros(scaledOut, O)]),
                    epilogue);
                var outs = ChannelsLastOutputTensors(scaledOut.X, scaledOut.Exponents);
                Emit(name + ChannelsLastOutputLabel(scaledOut), nodes,
                    [Always(ks, b => new Grid((uint)(Rows(b, xr) * (O * pixelsPerGroup / 256) * ((HW + pixelsPerGroup - 1) / pixelsPerGroup))))],
                    [Pointer(x), Pointer(w), Pointer(biasPtr), Pointer(y), .. resArgs, .. outs.Select(t => (KernelArg)Pointer(t)), CountArg(x, O * HW)],
                    [.. bias is null ? [x, w] : new[] { x, w, bias }, .. resReads], [y, .. outs]);
                return;
            }

            // Wide kernels: several outputs of a row per thread share the input row segments and weights (3x fewer loads for
            // 7x7; convnext-tiny b8's 7x7 depthwise convs 2x faster). 3x3 kernels gain nothing and lose threads at batch 1.
            long dwV = DiagnosticSwitches.ConvDwSingle || KW < 5 ? 1 : WO % 4 == 0 ? 4 : WO % 2 == 0 ? 2 : 1;
            var k = ConvKernel("conv.slang", "conv_dw", Macros([.. common, .. gap, ("DW_V", dwV)]), epilogue);
            Emit(name, nodes, [Always(k, b => new Grid(Grid.Div(Rows(b, xr) * O * HW / dwV, 256)))],
                [Pointer(x), Pointer(w), Pointer(biasPtr), Pointer(y), .. resArgs, CountArg(x, O * HW / dwV)],
                [.. bias is null ? [x, w] : new[] { x, w, bias }, .. resReads], [y]);
            return;
        }

        // Few output channels (flow, depth and mask heads): the GEMM tiles would mostly compute padding.
        if (G == 1 && O <= ConvNarrowMaxOutputs && !w.Type.IsQuantized && !DiagnosticSwitches.NoNarrowConv)
        {
            var k = ConvKernel("conv.slang", "conv_narrow", Macros([.. common, .. gap]), epilogue);
            Emit(name + " narrow", nodes, [Always(k, b => new Grid(Grid.Div(Rows(b, xr) * HW, 32)))],
                [Pointer(x), Pointer(w), Pointer(biasPtr), Pointer(y), .. resArgs, CountArg(x, HW)],
                [.. bias is null ? [x, w] : new[] { x, w, bias }, .. resReads], [y]);
            return;
        }

        if (TryLowerConvMatrix(n, fused?.Output ?? n.Output, nodes, epilogue, x, w, bias, y, common, name, parts))
        {
            return;
        }

        if (parts is not null)
        {
            LowerConvOnMaterializedConcat(n, fused, parts);
            return;
        }

        bool aVec = w.Type.IsQuantized || K % 8 == 0;
        long bound = x.Symbol is null ? x.Shape[0] : Bound(Dim.Sym(x.Symbol));
        Func<long, ConvCfg> choose = N => ChooseConv(N, OG, G, HW, K);
        long maxWs = SplitKWorkspaceElements(x.Symbol, bound, v => choose(v).Split, O * HW);
        TensorRef? ws = maxWs > 0 ? Temp(DataType.F32, [maxWs], null) : null;

        bool useWs = maxWs > 0;
        // With split-K present for some bindings every variant goes through the workspace and the reduce
        // kernel (which adds the bias); split-1 variants run both kernels with SPLITK=1.
        var gemmVariants = ChooseVariants(x.Symbol, bound, choose, cfg =>
        {
            var t = cfg.Tile;
            var k = ConvKernel("conv.slang", "conv_gemm", Macros([.. common.Where(c => c.Item1 != "HAS_BIAS"), ("HAS_BIAS", bias is not null && !useWs),
                ("BM", t.BM), ("BN", t.BN), ("BK", ConvBK), ("TM", t.TM), ("TN", t.TN), ("NT", t.NT), ("A_VEC", aVec), ("SPLITK", cfg.Split), ("KPS", cfg.Kps), .. useWs ? [] : gap]),
                useWs ? null : epilogue);
            return (k, Nv => new Grid(Grid.Div(Nv * HW, t.BN), Grid.Div(OG, t.BM), (uint)(G * cfg.Split)));
        });
        var dst = ws ?? y;
        Emit(useWs ? name + " gemm" : name, nodes, gemmVariants,
            [Pointer(x), Pointer(w), Pointer(biasPtr), Pointer(dst), .. useWs ? [] : resArgs, TokenArg(x)],
            [.. bias is null || useWs ? [x, w] : new[] { x, w, bias }, .. useWs ? [] : resReads], [dst]);
        if (!useWs)
        {
            return;
        }

        var redVariants = ChooseVariants(x.Symbol, bound, choose, cfg =>
        {
            var k = ConvKernel("conv.slang", "conv_splitk_reduce", Macros([("SPLITK", cfg.Split), ("O", O), ("HW", HW), ("HAS_BIAS", bias is not null), .. gap]), epilogue);
            return (k, Nv => new Grid(Grid.Div(Nv * O * HW, 256)));
        });
        Emit(name + " reduce", nodes, redVariants,
            [Pointer(dst), Pointer(biasPtr), Pointer(y), .. resArgs, CountArg(x, O * HW)],
            [.. bias is null ? [dst] : new[] { dst, bias }, .. resReads], [y]);
    }

    /// <summary>
    /// Channels per workgroup tile of conv_dw's and pool's scaled output form (conv_ys.slang <c>YS_C</c>, #566): 16 where they divide
    /// <paramref name="channels"/>, else 8; <c>SHARPLIGHT_CONV_YS_TILE_C=8</c> forces 8 (32-pixel rows).
    /// </summary>
    private static long ScaledOutputTileChannels(long channels)
        => channels % 16 == 0 && DiagnosticSwitches.ConvScaledOutputTileChannels != 8 ? 16 : 8;

    // ---- Pool --------------------------------------------------------------------------------
    private void LowerPool(Node n)
    {
        if (_int8CodePools.ContainsKey(n))
        {
            // Pooled codes only int8 convolutions read (#1931): only their int8 channels-last form.
            LowerPoolCodes(n);
            return;
        }

        LowerPoolLaunch(n);
    }

    /// <summary>Lowers max / average pool <paramref name="n"/> as spatial.slang's pool kernel (f32 output).</summary>
    private void LowerPoolLaunch(Node n)
    {
        var x = AsF32(Ref(n.Inputs[0]), "pool");
        var a = n.Attributes;
        var kernel = a.Get<long[]>("kernel");
        var st = a.Get("strides", new long[] { 1, 1 });
        var pd = a.Get("pads", new long[] { 0, 0, 0, 0 });
        var dl = a.Get("dilations", new long[] { 1, 1 });
        bool avg = a.Get("mode", "max") == "avg";
        var y = Produce(n.Output);
        long C = x.Shape[1];
        long HO = y.Shape[2];
        long WO = y.Shape[3];
        (string, object)[] macros =
        [
            ("C", C), ("H", x.Shape[2]), ("W", x.Shape[3]), ("HO", HO), ("WO", WO), ("KH", kernel[0]), ("KW", kernel[1]),
            ("SH", st[0]), ("SW", st[1]), ("PH", pd[0]), ("PW", pd[1]), ("PB", pd[2]), ("PR", pd[3]), ("DH", dl[0]), ("DW", dl[1]),
            ("XS_N", x.Strides[0]), ("XS_C", x.Strides[1]), ("XS_H", x.Strides[2]), ("XS_W", x.Strides[3]),
            ("MODE", avg ? 1 : 0), ("COUNT_PAD", a.Get("count_include_pad", false)),
        ];
        var tx = x;
        long HW = HO * WO;
        // Read by scaled conv_cl convolutions (#566, resnet's max-pool): tiles of 16 (8) channels also store their scaled
        // channels-last form (YS, conv_ys.slang), so the readers skip their stage. The pool kernel stores y dense (no Y_GAP).
        if (ConvOutputGap(y) == 0 && ScaledOutputFor(n.Output, y, C, C) is { } scaledOut)
        {
            long channelsPerGroup = ScaledOutputTileChannels(C);
            long pixelsPerGroup = 256 / channelsPerGroup;
            var ks = Lib("spatial.slang", "pool", Macros([.. macros, ("YS_C", channelsPerGroup), .. ChannelsLastOutputMacros(scaledOut, C)]));
            var outs = ChannelsLastOutputTensors(scaledOut.X, scaledOut.Exponents);
            Emit($"pool {n.Output.Name}" + ChannelsLastOutputLabel(scaledOut), [n],
                [Always(ks, b => new Grid((uint)(Rows(b, tx) * (C * pixelsPerGroup / 256) * ((HW + pixelsPerGroup - 1) / pixelsPerGroup))))],
                [Pointer(x), Pointer(y), .. outs.Select(t => (KernelArg)Pointer(t)), CountArg(x, C * HW)], [x], [y, .. outs]);
            return;
        }

        var k = Lib("spatial.slang", "pool", Macros(macros));
        Emit($"pool {n.Output.Name}", [n], [Always(k, b => new Grid(Grid.Div(Rows(b, tx) * C * HW, 256)))],
            [Pointer(x), Pointer(y), CountArg(x, C * HW)], [x], [y]);
    }

    // ---- Reduce ------------------------------------------------------------------------------
    private void LowerReduce(Node n)
    {
        if (_softmaxWeightedSums.TryGetValue(n, out var weighted))
        {
            LowerSoftmaxWeightedSum(n, weighted);
            return;
        }

        if (_minMaxPairs.TryGetValue(n, out var sibling))
        {
            LowerMinMaxPair(n, sibling);
            return;
        }

        LowerReduceOne(n);
    }

    /// <summary>One reduction in its own launch(es).</summary>
    private void LowerReduceOne(Node n)
    {
        var x = AsF32(Ref(n.Inputs[0]), "reduce");
        string mode = n.Attributes.Get("mode", "sum");
        var y = Produce(n.Output);
        var (kept, red, rTotal, symReduced, symKept) = ReduceDims(x, n);
        int tpo = rTotal >= 2048 ? 256 : _opt.SubgroupSize;
        if (ReduceSplit(mode, rTotal, symKept, y.MaxElements) is { } split)
        {
            LowerSplitReduce(n, x, y, kept, red, rTotal, symReduced, mode, split);
            return;
        }

        var k = Lib("spatial.slang", "reduce", Macros(
        [
            .. ReduceDimMacros(kept, red, symReduced ? "p.nRed" : rTotal),
            ("MODE", mode switch { "sum" => 0, "mean" => 1, "max" => 2, "min" => 3, "prod" => 4, "l1" => 5, "l2" => 6, "sumsquare" => 7, _ => 8 }), ("TPO", tpo),
        ]));
        long inner = y.Shape.Skip(1).Aggregate(1L, (acc, v) => acc * v);
        var tx = x;
        long perWg = tpo == 256 ? 1 : 256 / tpo;
        KernelArg count = symKept ? new SymbolArg(x.Symbol!, inner) : new UIntArg((uint)y.MaxElements);
        KernelArg reduced = symReduced ? new SymbolArg(x.Symbol!, rTotal / Math.Max(1, x.Shape[0])) : new UIntArg((uint)rTotal);
        Emit($"reduce-{mode} {n.Output.Name}", [n],
            [Always(k, b => new Grid(Grid.Div(symKept ? b[tx.Symbol!] * inner : y.MaxElements, perWg)))],
            [Pointer(x), Pointer(y), count, reduced], [x], [y]);
    }

    /// <summary>
    /// The kept and reduced dims of reduction <paramref name="n"/> over <paramref name="x"/> (adjacent dims of one class with contiguous
    /// addresses merged, dims of extent 1 dropped), the reduced element count and whether a symbolic outermost dim is reduced / kept.
    /// </summary>
    private static (List<(long Shape, long Stride)> Kept, List<(long Shape, long Stride)> Red, long RTotal, bool SymReduced, bool SymKept) ReduceDims(TensorRef x, Node n)
    {
        var axes = n.Attributes.Get<long[]>("axes").Select(ax => (int)(ax < 0 ? ax + x.Rank : ax)).ToHashSet();
        // Split dims into kept / reduced groups, merging adjacent dims of the same class with compatible strides.
        var kept = new List<(long Shape, long Stride)>();
        var red = new List<(long Shape, long Stride)>();
        for (int d = 0; d < x.Rank; d++)
        {
            bool isRed = axes.Contains(d);
            var list = isRed ? red : kept;
            if (x.Shape[d] == 1 && !(d == 0 && x.Symbol is not null))
            {
                continue;
            }
            // adjacent dims of one class merge when their addresses are contiguous
            if (list.Count > 0 && list[^1].Stride == x.Strides[d] * x.Shape[d])
            {
                list[^1] = (list[^1].Shape * x.Shape[d], x.Strides[d]);
            }
            else
            {
                list.Add((x.Shape[d], x.Strides[d]));
            }
        }
        long rTotal = red.Aggregate(1L, (acc, r) => acc * r.Shape);
        // The outermost kept (or reduced) dim is the quotient; with a symbolic dim its (bound) shape is never used in a modulo.
        bool sym = x.Symbol is not null;
        bool symReduced = sym && axes.Contains(0);
        bool symKept = sym && !symReduced;
        return (kept, red, rTotal, symReduced, symKept);
    }

    /// <summary>The dim macros of spatial.slang <c>reduce</c> / <c>reduce_minmax</c> (KN KSH KST RN RSH RST R_TOTAL).</summary>
    private static (string, object)[] ReduceDimMacros(List<(long Shape, long Stride)> kept, List<(long Shape, long Stride)> red, object total)
        =>
        [
            ("KN", Math.Max(1, kept.Count)), ("KSH", kept.Count == 0 ? "1" : IntList(kept.Select(t => t.Shape))), ("KST", kept.Count == 0 ? "0" : IntList(kept.Select(t => t.Stride))),
            ("RN", Math.Max(1, red.Count)), ("RSH", red.Count == 0 ? "1" : IntList(red.Select(t => t.Shape))), ("RST", red.Count == 0 ? "0" : IntList(red.Select(t => t.Stride))),
            ("R_TOTAL", total),
        ];

    /// <summary>Fewest reduced elements per output (bound) for <see cref="ReduceSplit"/>.</summary>
    private const long SplitReduceMinElements = 1 << 16;

    /// <summary>Most outputs of a reduction that <see cref="ReduceSplit"/> spreads over several workgroups each.</summary>
    private const long SplitReduceMaxOutputs = 16;

    /// <summary>
    /// The number of workgroups per output for a max / min reduction of few outputs over many elements (#1716: the whole-tensor
    /// Reduce max / min in front of every DynamicQuantizeLinear, 1.2 M values each at ViT-B/16 batch 8, took ~270 µs on one workgroup),
    /// or null to keep one workgroup per output. Max and min are exact in any order, so the split gives the same values.
    /// </summary>
    private static int? ReduceSplit(string mode, long reduced, bool symbolicOutputs, long outputs)
    {
        if (mode is not ("max" or "min") || symbolicOutputs || outputs > SplitReduceMaxOutputs || reduced < SplitReduceMinElements
            || DiagnosticSwitches.NoSplitReduce)
        {
            return null;
        }

        // ~16 elements per thread at the bound, between 4 and 256 workgroups per output (a power of two).
        long target = Math.Clamp(reduced / (256 * 16), 4, 256);
        return (int)System.Numerics.BitOperations.RoundUpToPowerOf2((ulong)target);
    }

    /// <summary>
    /// A reduction as <paramref name="split"/> partial reductions per output into a scratch row (spatial.slang <c>reduce</c> with SPLIT)
    /// and one reduction over each output's partials (<see cref="ReduceSplit"/>).
    /// </summary>
    private void LowerSplitReduce(Node n, TensorRef x, TensorRef y, List<(long Shape, long Stride)> kept, List<(long Shape, long Stride)> red,
        long rTotal, bool symReduced, string mode, int split)
    {
        int modeCode = mode == "max" ? 2 : 3;
        long outputs = Math.Max(1, y.MaxElements);
        var partials = Temp(DataType.F32, [outputs * split], null);
        var k1 = Lib("spatial.slang", "reduce", Macros(
            [.. ReduceDimMacros(kept, red, symReduced ? "p.nRed" : rTotal), ("MODE", modeCode), ("TPO", 256), ("SPLIT", split)]));
        KernelArg reduced = symReduced ? new SymbolArg(x.Symbol!, rTotal / Math.Max(1, x.Shape[0])) : new UIntArg((uint)rTotal);
        Emit($"reduce-{mode}-split{split} {n.Output.Name}", [n], [Always(k1, _ => new Grid((uint)(outputs * split)))],
            [Pointer(x), Pointer(partials), new UIntArg((uint)outputs), reduced], [x], [partials]);
        var k2 = Lib("spatial.slang", "reduce", Macros(
            ("KN", 1), ("KSH", outputs), ("KST", split), ("RN", 1), ("RSH", split), ("RST", 1),
            ("R_TOTAL", split), ("MODE", modeCode), ("TPO", _opt.SubgroupSize)));
        long perWg = 256 / _opt.SubgroupSize;
        Emit($"reduce-{mode} {n.Output.Name}", [n], [Always(k2, _ => new Grid(Grid.Div(outputs, perWg)))],
            [Pointer(partials), Pointer(y), new UIntArg((uint)outputs), new UIntArg((uint)split)], [partials], [y]);
    }

    // ---- BatchMatMul -------------------------------------------------------------------------
    private sealed record BmmTile(int BM, int BN, int TM, int TN, int BK, int Split = 1, long Kps = 0)
    {
        public int NT => (BM / TM) * (BN / TN);
    }

    /// <summary>Smallest K worth splitting across workgroups in bmm (each split keeps at least <see cref="BmmMinKPerSplit"/>).</summary>
    private const long BmmSplitMinK = 512;

    /// <summary>Shared memory of a bmm tile (bmm.slang: As[BK][BM + 1], Bs[BK][BN + 1] floats).</summary>
    private static long BmmSharedBytes(int bm, int bn, int bk) => 4L * bk * (bm + 1 + bn + 1);

    /// <summary>K values per bmm split at least.</summary>
    private const long BmmMinKPerSplit = 256;

    private void LowerBatchMatMul(Node n)
    {
        var at = n.Attributes;
        LowerBmm(n, Ref(n.Inputs[0]), Ref(n.Inputs[1]), at.Get("trans_a", false), at.Get("trans_b", false), at.Get("alpha", 1f));
    }

    /// <summary>General strided (batched) matmul y = alpha · op(a) · op(b); also used for MatMul shapes the weight kernels can't take.</summary>
    private void LowerBmm(Node n, TensorRef aRef, TensorRef bRef, bool ta, bool tb, float alpha)
    {
        var a = AsF32(aRef, "bmm-a");
        var b = AsF32(bRef, "bmm-b");
        var y = Produce(n.Output);
        int nb = y.Rank - 2;
        long M = y.Shape[^2];
        long N = y.Shape[^1];
        long K = ta ? a.Shape[^2] : a.Shape[^1];
        long sam = ta ? a.Strides[^1] : a.Strides[^2];
        long sak = ta ? a.Strides[^2] : a.Strides[^1];
        long sbk = tb ? b.Strides[^1] : b.Strides[^2];
        long sbn = tb ? b.Strides[^2] : b.Strides[^1];
        // Batch dims, right-aligned broadcast against the output.
        var bsh = new long[nb];
        var bsa = new long[nb];
        var bsb = new long[nb];
        for (int d = 0; d < nb; d++)
        {
            bsh[d] = y.Shape[d];
            int ia = a.Rank - 2 - (nb - d);
            int ib = b.Rank - 2 - (nb - d);
            bsa[d] = ia >= 0 && a.Shape[ia] != 1 ? a.Strides[ia] : 0;
            bsb[d] = ib >= 0 && b.Shape[ib] != 1 ? b.Strides[ib] : 0;
        }
        if (TryLowerSplitHalfBmm(n, a, b, y, bsh, M, N, K, sam, sak, sbk, sbn, alpha))
        {
            return;
        }

        bool mdyn = y.Symbol is not null && nb == 0;
        long batchesInner = 1;
        for (int d = 1; d < nb; d++)
        {
            batchesInner *= bsh[d];
        }

        long Mb = M;
        Func<long, BmmTile> choose = dyn =>
        {
            long batches = nb == 0 ? 1 : (y.Symbol is not null ? dyn * batchesInner : y.Shape.Take(nb).Aggregate(1L, (p, q) => p * q));
            long mm = mdyn ? dyn : Mb;
            long wgs64 = batches * ((mm + 63) / 64) * ((N + 63) / 64);
            long wgs32 = batches * ((mm + 31) / 32) * ((N + 31) / 32);
            // Small grids (attention P·V at batch 1: 12 heads x 7 x 2 tiles) are latency-bound with 64-thread groups;
            // 2x2 outputs per thread give each group 256 threads for the same tile.
            long wgs128 = batches * ((mm + 127) / 128) * ((N + 127) / 128);
            // Small grids (attention P·V at batch 1: 12 heads x 7 x 2 tiles) are latency-bound with 64-thread groups;
            // 2x2 outputs per thread give each group 256 threads for the same tile. Grids of at least two waves of 128 x 128 tiles
            // (RAFT's 7800 x 256 x 7800 correlation volume) take 8 x 8 outputs per thread: half the shared-memory traffic per
            // product, 1.87 -> 1.33 ms there on the RTX PRO 4500 (BK 32 where the shared memory holds it: 1.28 ms; #425).
            var tile = wgs128 >= 2 * TargetWorkgroups && !DiagnosticSwitches.NoBmmLargeTiles && _opt.MaxSharedMemory >= BmmSharedBytes(128, 128, 16)
                ? new BmmTile(128, 128, 8, 8, _opt.MaxSharedMemory >= BmmSharedBytes(128, 128, 32) ? 32 : 16)
                : wgs64 >= 120 ? new BmmTile(64, 64, 4, 4, 16) : wgs32 >= 512 ? new BmmTile(32, 32, 4, 4, 16) : new BmmTile(32, 32, 2, 2, 16);
            // Few tiles over a long K (P·V of long sequences: whisper's 1500 keys, 6 heads x 24 tiles) leave most of the
            // device idle: split K towards TargetWorkgroups, the partials summed by bmm_reduce.
            long tiles = batches * ((mm + tile.BM - 1) / tile.BM) * ((N + tile.BN - 1) / tile.BN);
            long split = K < BmmSplitMinK || tiles >= TargetWorkgroups / 2 ? 1 : Math.Min(Math.Min((TargetWorkgroups + tiles - 1) / tiles, K / BmmMinKPerSplit), 8);
            if (split <= 1)
            {
                return tile;
            }

            long kSteps = (K + tile.BK - 1) / tile.BK;
            long kps = (kSteps + split - 1) / split * tile.BK;
            return tile with { Split = (int)((K + kps - 1) / kps), Kps = kps };
        };
        long bound = y.Symbol is null ? 1 : Bound(Dim.Sym(y.Symbol));
        int maxSplit = 1;
        for (long v = y.Symbol is null ? bound : 1; v <= bound; v++)
        {
            maxSplit = Math.Max(maxSplit, choose(v).Split);
        }

        bool useWs = maxSplit > 1;
        long wsStride = y.MaxElements;
        var dst = useWs ? Temp(DataType.F32, [maxSplit * wsStride], null) : y;
        var variants = ChooseVariants(y.Symbol, bound, choose, t =>
        {
            var k = Lib("bmm.slang", "bmm", Macros(("M", M), ("N", N), ("K", K), ("NB", nb), ("BSH", IntList(bsh)), ("BSA", IntList(bsa)), ("BSB", IntList(bsb)),
                ("SAM", sam), ("SAK", sak), ("SBK", sbk), ("SBN", sbn), ("ALPHA", alpha), ("M_DYN", mdyn),
                ("BM", t.BM), ("BN", t.BN), ("BK", t.BK), ("TM", t.TM), ("TN", t.TN), ("NT", t.NT),
                ("SPLITK", t.Split), ("KPS", t.Split > 1 ? t.Kps : K), ("WS_STRIDE", useWs ? wsStride + "ull" : "0"), ("PARTIAL", useWs)));
            return (k, dyn =>
            {
                long mm = mdyn ? dyn : Mb;
                long batches = nb == 0 ? 1 : (y.Symbol is not null ? dyn * batchesInner : y.Shape.Take(nb).Aggregate(1L, (p, q) => p * q));
                return new Grid(Grid.Div(N, t.BN), Grid.Div(mm, t.BM), (uint)(batches * t.Split));
            }
            );
        });
        KernelArg dynArg = mdyn ? new SymbolArg(y.Symbol!) : new UIntArg(0);
        string name = $"bmm {n.Output.Name} [{M}x{K}x{N}]";
        Emit(useWs ? name + " split-k" : name, [n], variants,
            [Pointer(a), Pointer(b), Pointer(dst), dynArg], [a, b], [dst]);
        if (!useWs)
        {
            return;
        }

        long inner = y.MaxElements / Math.Max(1, y.Shape[0]);
        var reduceVariants = ChooseVariants(y.Symbol, bound, choose, t =>
        {
            var k = Lib("bmm.slang", "bmm_reduce", Macros(("SPLITK", t.Split), ("KPS", K), ("WS_STRIDE", wsStride + "ull"), ("PARTIAL", 1), ("ALPHA", alpha)));
            return (k, dyn => new Grid(Grid.Div((y.Symbol is null ? y.Shape[0] : dyn) * inner, 256)));
        });
        Emit(name + " reduce", [n], reduceVariants, [Pointer(dst), Pointer(y), CountArg(y, inner)], [dst], [y]);
    }

    // ---- Pad ---------------------------------------------------------------------------------
    private void LowerPad(Node n)
    {
        var x = AsF32(Ref(n.Inputs[0]), "pad");
        var a = n.Attributes;
        var pads = a.Get<long[]>("pads");
        string mode = a.Get("mode", "constant");
        var y = Produce(n.Output);
        int r = x.Rank;
        var ish = x.Shape.Select((s, d) => d == 0 && x.Symbol is not null ? int.MaxValue : s).Select(v => (long)v);
        var k = Lib("spatial.slang", "pad", Macros(("RANK", Math.Max(1, r)), ("OSH", IntList(y.Shape)), ("ISH", IntList(ish)), ("IST", IntList(x.Strides)),
            ("PBG", IntList(pads.Take(r))), ("MODE", mode switch { "constant" => 0, "reflect" => 1, _ => 2 }), ("VALUE", a.Get("value", 0f))));
        long inner = y.Shape.Skip(1).Aggregate(1L, (p, q) => p * q);
        var tx = x;
        Emit($"pad {n.Output.Name}", [n], [Always(k, b => new Grid(Grid.Div(Rows(b, tx) * inner, 256)))],
            [Pointer(x), Pointer(y), CountArg(y, inner)], [x], [y]);
    }

    // ---- Resize ------------------------------------------------------------------------------
    private void LowerResize(Node n)
    {
        var x = AsF32(Ref(n.Inputs[0]), "resize");
        var a = n.Attributes;
        var y = Produce(n.Output);
        long C = x.Shape[1];
        long OH = y.Shape[2];
        long OW = y.Shape[3];
        int coord = a.Get("coord", "half_pixel") switch { "half_pixel" => 0, "align_corners" => 1, "asymmetric" => 2, _ => 3 };
        bool linear = a.Get("mode", "nearest") == "linear";
        int near = a.Get("nearest_mode", "round_prefer_floor") switch { "round_prefer_floor" => 0, "round_prefer_ceil" => 1, "floor" => 2, _ => 3 };
        var macros = new List<(string, object)>
        {
            ("C", C), ("H", x.Shape[2]), ("W", x.Shape[3]), ("OH", OH), ("OW", OW),
            ("XS_N", x.Strides[0]), ("XS_C", x.Strides[1]), ("XS_H", x.Strides[2]), ("XS_W", x.Strides[3]),
            ("LINEAR", linear), ("COORD", coord), ("NEAREST", near),
        };
        if (!linear)
        {
            // Nearest: the source indices come from host tables computed like the CPU (exact ties, #67).
            string coordName = a.Get("coord", "half_pixel"), nearName = a.Get("nearest_mode", "round_prefer_floor");
            macros.Add(("RIY", IntList(ResizeNearestTable.Indices((int)x.Shape[2], (int)OH, coordName, nearName))));
            macros.Add(("RIX", IntList(ResizeNearestTable.Indices((int)x.Shape[3], (int)OW, coordName, nearName))));
        }
        if (y.Strides[0] != C * OH * OW && y.Shape[0] > 1)
        {
            // A channel slice of a concatenation (PlanConcatSlices): dense per batch index, batches further apart.
            macros.Add(("YS_N", y.Strides[0]));
        }

        var tx = x;
        // A part of a concatenation read by scaled conv_cl convolutions (#573, yolov10n's upsampled FPN maps): tiles of 16 (8) channels
        // also store their range of its scaled channels-last form (YS, conv_ys.slang, as pool), so the readers skip its stage.
        if (ConvOutputGap(y) == 0 && ScaledOutputFor(n.Output, y, C, C) is { } scaledOut)
        {
            long channelsPerGroup = ScaledOutputTileChannels(C);
            long pixelsPerGroup = 256 / channelsPerGroup;
            long pixels = OH * OW;
            var ks = Lib("spatial.slang", "resize", Macros([.. macros, ("YS_C", channelsPerGroup), .. ChannelsLastOutputMacros(scaledOut, C)]));
            var outs = ChannelsLastOutputTensors(scaledOut.X, scaledOut.Exponents);
            Emit($"resize {n.Output.Name}" + ChannelsLastOutputLabel(scaledOut), [n],
                [Always(ks, b => new Grid((uint)(Rows(b, tx) * (C * pixelsPerGroup / 256) * ((pixels + pixelsPerGroup - 1) / pixelsPerGroup))))],
                [Pointer(x), Pointer(y), .. outs.Select(t => (KernelArg)Pointer(t)), CountArg(x, C * pixels)], [x], [y, .. outs]);
            return;
        }

        var k = Lib("spatial.slang", "resize", Macros([.. macros]));
        Emit($"resize {n.Output.Name}", [n], [Always(k, b => new Grid(Grid.Div(Rows(b, tx) * C * OH * OW, 256)))],
            [Pointer(x), Pointer(y), CountArg(x, C * OH * OW)], [x], [y]);
    }

    // ---- row ops -----------------------------------------------------------------------------
    private TensorRef RowsInput(Value v, string why, out long r1, out long s0, out long s1)
    {
        var x = AsF32(Ref(v), why);
        if (!TryRows3(x, out r1, out s0, out s1))
        {
            x = DenseTemp(x, why);
            TryRows3(x, out r1, out s0, out s1);
        }
        return x;
    }

    private void LowerSoftmax(Node n)
    {
        var x = RowsInput(n.Inputs[0], "softmax", out long r1, out long s0, out long s1);
        var y = Produce(n.Output);
        if (TryLowerSoftmaxSplit(n, x, y, r1, s0, s1))
        {
            return;
        }

        var k = Lib("rows.slang", "softmax", Macros(("D", x.Shape[^1]), ("R1", r1), ("S0", s0), ("S1", s1), ("SCALE", n.Attributes.Get("scale", 1f)), ("LOG_SOFTMAX", n.Attributes.Get("log", false))));
        var tx = x;
        Emit($"softmax {n.Output.Name}", [n], [Always(k, b => new Grid(Grid.Div(Rows(b, tx) * r1, 4)))],
            [Pointer(x), Pointer(y), TokenArg(x)], [x], [y]);
    }

    // LayerNorm rows of 512 to 16384 values are served by one workgroup each.
    private const long LayerNormWorkgroupMinWidth = 512;
    private const long LayerNormWorkgroupMaxWidth = 16384;

    private void LowerLayerNorm(Node n)
    {
        if (TryLowerChannelStridedLayerNorm(n))
        {
            return;
        }

        var x = RowsInput(n.Inputs[0], "layernorm", out long r1, out long s0, out long s1);
        var w = n.Inputs.Length > 1 ? AsDenseF32(Ref(n.Inputs[1]), "ln-w") : null;
        var bi = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "ln-b") : null;
        var y = Produce(n.Output);
        var macros = Macros(("D", x.Shape[^1]), ("R1", r1), ("S0", s0), ("S1", s1), ("EPS", n.Attributes.Get<float>("eps")),
            ("HAS_W", w is not null), ("HAS_B", bi is not null));
        var tx = x;
        var wp = w ?? x;
        var bp = bi ?? x;
        List<KernelVariant> variants = [];
        // Wide rows: a workgroup per row with the row in registers instead of a subgroup walking it three times, which is
        // latency bound (vit-base's 768-wide rows: 12 us -> 4 us at 197 rows, 12 -> 6 us at 1576), up to the portable
        // workgroup count limit.
        bool workgroups = x.Shape[^1] >= LayerNormWorkgroupMinWidth && x.Shape[^1] <= LayerNormWorkgroupMaxWidth;
        // The workgroup form also writes the split-f16 GEMMs' activation rows (#69) for the steps their GEMM runs.
        Func<Bindings, bool> splitRows = b => Rows(b, tx) * r1 > MatvecMaxRows && Rows(b, tx) * r1 <= ushort.MaxValue;
        var split = workgroups ? ProducerSplitCopy(n.Output, y, rows => rows > MatvecMaxRows && rows <= ushort.MaxValue) : null;
        // Or the f16 copy of the f16 tensor-core GEMMs reading it (#1708), complete with its range scales.
        var half = workgroups && split is null ? LayerNormHalfCopy(n.Output, y, ushort.MaxValue) : null;
        if (half is { } h)
        {
            var halfMacros = new Dictionary<string, string>(macros) { ["LN_F16"] = "1" };
            if (_rangeScales.TryGetValue(h.Copy, out long scales))
            {
                halfMacros["LN_F16_RS"] = scales.ToString(System.Globalization.CultureInfo.InvariantCulture) + "ull";
            }

            variants.AddRange(LayerNormCopyVariants(n.Output, halfMacros, m => Lib("rows.slang", "layernorm_wg", m),
                b => Rows(b, tx) * r1 <= ushort.MaxValue, b => new Grid((uint)Math.Max(1, Rows(b, tx) * r1)), b => h.Written(Rows(b, tx) * r1),
                b => Rows(b, tx) * r1, NormCopyPrefillMinRows, h.MaxRows));
        }
        else if (workgroups)
        {
            variants.AddRange(LayerNormSplitVariants(n.Output, split, macros, m => Lib("rows.slang", "layernorm_wg", m),
                b => Rows(b, tx) * r1 <= ushort.MaxValue, b => new Grid((uint)Math.Max(1, Rows(b, tx) * r1)), splitRows, b => Rows(b, tx) * r1,
                MatvecMaxRows + 1, ushort.MaxValue));
        }

        TensorRef? copy = split?.Copy ?? half?.Copy;
        var plainMacros = copy is null ? macros : new Dictionary<string, string>(macros) { ["LN_YS"] = "1" };
        variants.Add(Always(Lib("rows.slang", "layernorm", plainMacros), b => new Grid(Grid.Div(Rows(b, tx) * r1, 4))));
        KernelArg[] copyArg = copy is not null ? [Pointer(copy)] : [];
        Emit($"layernorm {n.Output.Name}", [n], variants,
            [Pointer(x), Pointer(wp), Pointer(bp), Pointer(y), .. copyArg, TokenArg(x)],
            [.. new[] { x, w, bi }.Where(t => t is not null).Select(t => t!)], [y, .. copy is not null ? new[] { copy } : []]);
    }

    /// <summary>
    /// LayerNorm <paramref name="n"/> over a channel-strided view (rows adjacent in memory, their values a constant stride apart,
    /// such as the channels-last Transpose of an NCHW tensor in ConvNeXt blocks) read in place by layernorm_cs, instead of a
    /// dense copy of the view followed by the row kernel. False when the input is not such a view.
    /// </summary>
    private bool TryLowerChannelStridedLayerNorm(Node n)
    {
        if (DiagnosticSwitches.NoStridedLayerNorm)
        {
            return false;
        }

        var x = AsF32(Ref(n.Inputs[0]), "layernorm");
        long valueStride = x.Strides[^1];
        if (x.Rank < 2 || valueStride <= 1 || x.Shape[^1] < 2)
        {
            return false;
        }

        var unit = x with { Strides = [.. x.Strides[..^1], 1] };
        if (!TryRows3(unit, out long r1, out long s0, out long s1) || (s1 != 1 && r1 > 1) || (r1 == 1 && s0 != 1))
        {
            return false;
        }

        var w = n.Inputs.Length > 1 ? AsDenseF32(Ref(n.Inputs[1]), "ln-w") : null;
        var bi = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "ln-b") : null;
        var y = Produce(n.Output);
        var macros = Macros(("D", x.Shape[^1]), ("R1", r1), ("S0", s0), ("S1", r1 == 1 ? 1 : s1),
            ("SI", valueStride), ("EPS", n.Attributes.Get<float>("eps")), ("HAS_W", w is not null), ("HAS_B", bi is not null));
        var tx = x;
        // The split-f16 GEMMs' activation rows (#69), written for the steps their GEMM runs (ConvNeXt's pointwise convs).
        var split = ProducerSplitCopy(n.Output, y, rows => rows > MatvecMaxRows);
        var variants = LayerNormSplitVariants(n.Output, split, macros, m => Lib("rows.slang", "layernorm_cs", m), _ => true,
            b => new Grid(Grid.Div(Rows(b, tx) * r1, 32)), b => Rows(b, tx) * r1 > MatvecMaxRows, b => Rows(b, tx) * r1, MatvecMaxRows + 1, long.MaxValue);
        KernelArg[] splitArg = split is { } sc ? [Pointer(sc.Copy)] : [];
        Emit($"layernorm {n.Output.Name} channel-strided", [n], variants,
            [Pointer(x), Pointer(w ?? x), Pointer(bi ?? x), Pointer(y), .. splitArg, TokenArg(x)],
            [.. new[] { x, w, bi }.Where(t => t is not null).Select(t => t!)], [y, .. split is { } sw ? new[] { sw.Copy } : []]);
        return true;
    }

    /// <summary>Widest row reduced by one thread per row (rowreduce_narrow).</summary>
    private const long NarrowReduceMaxWidth = 32;

    private void LowerRowReduce(Node n, int mode)
    {
        var src = AsF32(Ref(n.Inputs[0]), "rowreduce");
        if (src.Rank is 2 or 3 && src.Shape[^1] <= NarrowReduceMaxWidth)
        {
            // Short rows: thread per row on the (possibly permuted) view itself.
            long rows1 = src.Rank == 3 ? src.Shape[1] : 1;
            var ny = Produce(n.Output);
            var nk = Lib("rows.slang", "rowreduce_narrow", Macros(("D", src.Shape[^1]), ("R1", rows1), ("S0", src.Strides[0]),
                ("S1", src.Rank == 3 ? src.Strides[1] : 0), ("SI", src.Strides[^1]), ("MODE", mode)));
            var ns = src;
            Emit($"{n.Op.Name} {n.Output.Name}", [n], [Always(nk, b => new Grid(Grid.Div(Rows(b, ns) * rows1, 256)))],
                [Pointer(src), Pointer(ny), TokenArg(src)], [src], [ny]);
            return;
        }

        var x = src;
        if (!TryRows3(x, out long r1, out long s0, out long s1))
        {
            x = DenseTemp(x, "rowreduce");
            TryRows3(x, out r1, out s0, out s1);
        }

        var y = Produce(n.Output);
        var k = Lib("rows.slang", "rowreduce", Macros(("D", x.Shape[^1]), ("R1", r1), ("S0", s0), ("S1", s1), ("MODE", mode)));
        var tx = x;
        // A rank-1 input is one row (its only axis is the reduced one, not a row count).
        Emit($"{n.Op.Name} {n.Output.Name}", [n], [Always(k, b => new Grid(Grid.Div((tx.Rank == 1 ? 1 : Rows(b, tx)) * r1, 4)))],
            [Pointer(x), Pointer(y), TokenArg(x)], [x], [y]);
    }
}
