using System.Globalization;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Activation rows from which the FP4 GEMM (<c>gemm_fp4_native.cu</c>) serves matmuls of NVFP4 weights: every row count (#1110). The
    /// GEMM computes each row bit for bit alike at every row count and tile (its activation rows are quantized per row, K is summed in the
    /// same order by every tile), so a request's rows come out the same alone and in a batch, as W4A4 servers (vLLM's CUTLASS FP4 GEMM)
    /// compute them. Until #1110 the integer-dot matvec took 1-8 rows with 8-bit activations (W4A8) and the GEMM 9 rows on with FP4 ones:
    /// greedy texts of batched requests parted from single-request ones on every prompt (Qwen3-8B-FP4 0-6 of 16 identical).
    /// <c>SHARPLIGHT_NATIVE_FP4_MIN_ROWS=9</c> restores the matvec below 9 rows (<see cref="NativeFp4TakesAllRows"/>).
    /// </summary>
    private static long NativeFp4MinRows => Math.Max(1, DiagnosticSwitches.NativeFp4MinRows ?? 1);

    /// <summary>
    /// True when the FP4 GEMM serves every row count of the dense matmul <paramref name="n"/> of <paramref name="type"/> weights with
    /// reduction length <paramref name="k"/> (<see cref="NativeFp4MinRows"/> 1): the integer-dot matvec and the other few-row paths then
    /// leave its rows alone (<see cref="UseIntDotMatvec"/>). Expert-indexed products (MatMulId) keep their own few-row paths.
    /// </summary>
    private bool NativeFp4TakesAllRows(Node n, DataType type, long k)
        => NativeFp4MinRows <= 1 && n.Op.Name == "MatMul" && n.Inputs.Length > 1 && UsesNativeFp4(n.Inputs[1].Weight, type)
           && _opt.MaxSharedMemory >= NativeFp4SharedBytes && k % 256 == 0 && k <= 65536 && QuantizedActivationsAllowed(n);

    /// <summary>Dynamic shared memory the FP4 GEMM's largest tile needs (64 x 128 rows of 160 bytes, three stages; with tensor copies 64 bytes of barriers more).</summary>
    private const int NativeFp4SharedBytes = 3 * (64 + 128) * 160;

    /// <summary>
    /// Bytes per activation row of the FP4 GEMM (<see cref="ActivationCode.Fp4"/>): K / 2 code bytes, K / 16 scale bytes in the group's
    /// scale plane and 4 for the row's scale.
    /// </summary>
    private static long Fp4ActivationRowBytes(long k) => k / 2 + k / 16 + 4;

    /// <summary>Rows per group of the FP4 activation rows (<see cref="ActivationCode.Fp4"/>): buffers hold whole groups.</summary>
    private const long Fp4ActivationGroupRows = 128;

    /// <summary>Rows of an FP4 activation buffer for <paramref name="rows"/> rows: whole groups of <see cref="Fp4ActivationGroupRows"/>.</summary>
    private static long Fp4ActivationRows(long rows) => (rows + Fp4ActivationGroupRows - 1) / Fp4ActivationGroupRows * Fp4ActivationGroupRows;

    /// <summary>
    /// True when matmuls of <paramref name="type"/> weights [<paramref name="n"/>, <paramref name="k"/>] reading activation rows
    /// <paramref name="xStride"/> floats apart and writing rows <paramref name="yStride"/> apart run on the FP4 GEMM from
    /// <see cref="NativeFp4MinRows"/> rows: the device has the block-scaled E2M1 MMA (<see cref="DeviceFeatures.BlockScaledFp4"/>) and
    /// takes CUDA C++, the weights are NVFP4 blocks (with or without the second-level scale) of a format that quantizes activations
    /// (<see cref="LowPrecisionActivationsAllowed"/>), K is a multiple of 256, and the node may quantize its activations.
    /// <c>SHARPLIGHT_NATIVE_FP4=0</c> keeps such matmuls on the other paths.
    /// </summary>
    private bool UseNativeFp4Gemm(Node node, DataType type, long n, long k, long xStride, long yStride)
        => UsesNativeFp4(node.Inputs[1].Weight, type)
           && _opt.MaxSharedMemory >= NativeFp4SharedBytes
           && k % 256 == 0 && k <= 65536 && xStride % 4 == 0 && yStride % 2 == 0 && n >= 8 && QuantizedActivationsAllowed(node);

    /// <summary>True when <see cref="UseNativeFp4Gemm(Node, DataType, long, long, long, long)"/> holds for the planned matmul <paramref name="p"/>.</summary>
    private bool UseNativeFp4Gemm(MatMulPlan p)
        => p.Macros.TryGetValue("Y_STRIDE", out var ys) && UseNativeFp4Gemm(p.Node, p.W.Type, p.N, p.K, p.XStride, long.Parse(ys, CultureInfo.InvariantCulture));

    /// <summary>
    /// True when matmuls of <paramref name="weight"/>, stored as <paramref name="type"/>, leave the rows from <see cref="NativeFp4MinRows"/>
    /// to the FP4 GEMM where it applies: NVFP4 weights of a format that quantizes activations, on a device with the block-scaled E2M1 MMA.
    /// </summary>
    private bool UsesNativeFp4(WeightInfo? weight, DataType type)
        => DiagnosticSwitches.NativeFp4 && _opt.Has(DeviceFeatures.BlockScaledFp4) && _compiler.CompilesCuda(_opt.Target)
           && (type == DataType.NVFP4 || type == DataType.NVFP4_GS || IsPlanarFp4(type)) && LowPrecisionActivationsAllowed(weight);

    /// <summary>True for NVFP4 / NVFP4_GS weights in the planar 128-row groups (<see cref="WeightRepack.Nvfp4Planar"/>).</summary>
    private static bool IsPlanarFp4(DataType type) => type == ShaderTypes.NVFP4P || type == ShaderTypes.NVFP4P_GS;

    /// <summary>True for NVFP4_GS weights (blocks or planar): a second-level scale per row.</summary>
    private static bool HasFp4RowScale(DataType type) => type == DataType.NVFP4_GS || type == ShaderTypes.NVFP4P_GS;

    /// <summary>
    /// True when an NVFP4 / NVFP4_GS matrix is stored in the planar 128-row groups of <see cref="WeightRepack.Nvfp4Planar"/> (#1188): a
    /// [N, K] matrix (N % 128 == 0, K % 256 == 0) that only matmuls read as their weight, each of which may quantize its activations, on a
    /// device where the FP4 GEMM serves those matmuls (<see cref="UsesNativeFp4"/>). Its readers are then the FP4 GEMM (<c>F4_WP</c>: weight
    /// tiles copied and read like the activation tiles) and the integer-dot matvec; the decoding kernels (<c>load8</c>, <c>load16h</c>) read
    /// the layout too. Isolated on the RTX PRO 6000 Max-Q, 2,048 rows, sustained µs: dual [4096 → 12288] x 2 550 → 508, down 226 → 210,
    /// q / k / v 133 → 124, o 84 → 77; Qwen3-8B-FP4 prefill +4-6 %, decode +4 % (benchmarks.md section 361). The same results bit for
    /// bit; the same byte size for NVFP4, ~9 % less for NVFP4_GS (one g per row, #1269). <c>SHARPLIGHT_FP4_PLANAR=0</c> keeps the stored blocks.
    /// Expert stacks [E, N, K] (N % 128 == 0) read only by expert products (MatMulId) are repacked per expert (#1267): the repacker's
    /// 128-row groups never span two experts, so each expert's matrix is planar at its own offset (EXPERT_BYTES = DeviceRowsBytes apart), which
    /// every expert reader addresses from the expert's base with the expert's row: the grouped FP4 GEMM (<c>F4_MOE</c> with <c>F4_WP</c>),
    /// the integer-dot expert matvec (<c>moe_mmvq</c>, <c>load_chunk</c>) and the decoding kernels (<c>moe_matvec</c>, <c>moe_gemm*</c>,
    /// grouped <c>gemm_cm2</c>, skinny GEMM; <c>load8</c> / <c>load16h</c>).
    /// </summary>
    private bool NativeFp4PlanarWeight(Value weight)
        => UsesNativeFp4(weight.Weight, weight.Weight!.Type) && _opt.MaxSharedMemory >= NativeFp4SharedBytes
           && PlanarFp4Readers(weight.Weight!, _seg.Nodes, v => v == weight, _opt.Compile);

    /// <summary>
    /// The device-independent part of <see cref="NativeFp4PlanarWeight"/>: the switches, the stored type (not already planar), the shape
    /// ([N, K] or [E, N, K], N % 128 == 0, K % 256 == 0, K &lt;= 65536), and the readers among <paramref name="nodes"/> (inputs matching
    /// <paramref name="isWeight"/>): at least one, each the weight input of a MatMul (rank 2) / MatMulId (rank 3) that may quantize its activations.
    /// </summary>
    private static bool PlanarFp4Readers(WeightInfo w, IEnumerable<Node> nodes, Func<Value, bool> isWeight, CompileOptions compile)
    {
        int rank = w.Shape.Rank;
        if (!DiagnosticSwitches.Fp4Planar || DiagnosticSwitches.NoWeightRepack || IsPlanarFp4(w.Type)
            || rank is not (2 or 3) || w.Shape.Dims.Any(d => d.IsSymbolic) || w.Shape[-2].Fixed % WeightRepacker.Fp4GroupRows != 0
            || w.Shape[-1].Fixed % 256 != 0 || w.Shape[-1].Fixed > 65536)
        {
            return false;
        }

        string reader = rank == 2 ? "MatMul" : "MatMulId";

        bool any = false;
        foreach (var node in nodes)
        {
            for (int i = 0; i < node.Inputs.Length; i++)
            {
                if (!isWeight(node.Inputs[i]))
                {
                    continue;
                }

                if (node.Op.Name != reader || i != 1 || !QuantizedActivationsAllowedUnder(node, compile))
                {
                    return false;
                }

                any = true;
            }
        }

        return any;
    }

    /// <summary>
    /// Device memory a CUDA compilation allocates for weight <paramref name="w"/> read by <paramref name="readers"/> (every node of the graph
    /// that reads it), as the lowering decides it (<see cref="IComputeDevice.ResidentWeightBytes"/>, #1576): an NVFP4_GS weight that takes
    /// <see cref="WeightRepack.Nvfp4GsPlanar"/> (<see cref="NativeFp4PlanarWeight"/>) holds <see cref="WeightRepacker.RepackedBytes"/>, ~9 %
    /// less than its stored bytes (#1269), a Q4Z_G32 weight that takes <see cref="WeightRepack.Q4zG32Compact"/> (<see cref="CompactQ4zWeight"/>)
    /// 7.5 % less (#2344); every other weight, and every weight of a compilation that streams its weights (stored layout), its
    /// <see cref="WeightInfo.ByteSize"/>. Readers from the whole graph make the answer conservative: a segment repacks a weight only when its
    /// own readers qualify, and those are among them.
    /// </summary>
    /// <param name="w">The weight.</param>
    /// <param name="readers">The nodes reading it.</param>
    /// <param name="features">The compilation's features (<see cref="CompileOptions.FeaturesFor"/>).</param>
    /// <param name="maxSharedMemory">The device's dynamic shared memory per block (<see cref="LoweringOptions.MaxSharedMemory"/>).</param>
    /// <param name="compilesCuda">Whether the device's compiler takes CUDA C++ (<see cref="SlangCompiler.CompilesCuda"/>).</param>
    /// <param name="compile">The compile options.</param>
    internal static long ResidentWeightBytes(WeightInfo w, IEnumerable<Node> readers, IReadOnlySet<string> features, long maxSharedMemory, bool compilesCuda,
        CompileOptions compile)
    {
        if (compilesCuda && CompactQ4zReaders(w, readers, v => v.Weight == w, compile))
        {
            return WeightRepacker.RepackedBytes(WeightRepack.Q4zG32Compact, w.Shape[-1].Fixed, w.ByteSize);
        }

        if (w.Type != DataType.NVFP4_GS || compile.StreamWeights || !DiagnosticSwitches.NativeFp4 || !features.Contains(DeviceFeatures.BlockScaledFp4)
            || !compilesCuda || maxSharedMemory < NativeFp4SharedBytes || !LowPrecisionActivationsAllowedUnder(w, compile)
            || !PlanarFp4Readers(w, readers, v => v.Weight == w, compile))
        {
            return w.ByteSize;
        }

        return WeightRepacker.RepackedBytes(WeightRepack.Nvfp4GsPlanar, w.Shape[-1].Fixed, w.ByteSize);
    }

    /// <summary>The <c>quantize_fp4</c> kernel (<c>quantize_fp4.cu</c>) for rows of <paramref name="k"/> values <paramref name="xStride"/> floats apart.</summary>
    /// <remarks>
    /// A file of its own: the CUDA translator gives every kernel of a source that issues <c>griddepcontrol.wait</c> itself (the GEMM,
    /// after its weight copies) no wait at its entry, and this kernel reads the previous launch's rows from its first instruction.
    /// </remarks>
    /// <remarks>
    /// With <paramref name="bf16"/> the rows are bf16, <paramref name="xStride"/> 16-bit words apart (<c>Q4N_BF16</c>, #1572). With
    /// <paramref name="exact"/> the codes of the dual FP4 GEMM's FP4 row store (<c>Q4N_EXACT</c>, #1476; see <see cref="_fp4ExactRoots"/>).
    /// </remarks>
    private CompiledKernel QuantizeFp4Kernel(long k, long xStride, bool bf16 = false, bool exact = false)
    {
        int threads = QuantizeFp4Threads(k);
        var macros = Macros(("K", k), ("X_STRIDE", xStride), ("Q4N_THREADS", threads));
        if (bf16)
        {
            macros["Q4N_BF16"] = "1";
        }

        if (exact)
        {
            macros["Q4N_EXACT"] = "1";
        }

        return _compiler.CompileCuda("quantize_fp4.cu", "", "quantize_fp4", threads, 0, _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
    }

    /// <summary>
    /// Threads per row of <c>quantize_fp4</c> for rows of <paramref name="k"/> values: the fewest of 128, 256 and 512 that leave each thread at
    /// most four 16-value groups, which it then keeps in registers between the kernel's maximum and coding passes (<c>Q4N_CACHE</c>, #1554);
    /// 128 (two reads of each row) for wider rows.
    /// </summary>
    internal static int QuantizeFp4Threads(long k)
    {
        foreach (int threads in (ReadOnlySpan<int>)[128, 256, 512])
        {
            if (k / 16 <= 4L * threads)
            {
                return threads;
            }
        }

        return 128;
    }

    /// <summary>
    /// Emits the FP4 activation quantization and the FP4 GEMM launches of planned matmul <paramref name="p"/> for batches from
    /// <see cref="NativeFp4MinRows"/> rows. A member of a q / k / v group without an epilogue (<paramref name="hasEpilogue"/> false)
    /// leaves the batches the group's multi-output launch serves to it (<see cref="EmitNativeFp4MultiGemm"/>).
    /// </summary>
    /// <remarks>
    /// With <paramref name="residual"/> (#1554, <see cref="UseResidualFp4Gemm"/>; the residual Add of a fused row norm) the launches from
    /// <see cref="Fp4ResidualMinRows"/> rows add the residual rows in their store (<c>F4_RES</c>, the Add's output instead of the product);
    /// returns the row counts they serve (the norm reads the stored sum there), or null without <paramref name="residual"/>.
    /// </remarks>
    private Func<Bindings, bool>? EmitNativeFp4Gemm(MatMulPlan p, bool hasEpilogue, MatMulEpilogue? residual = null)
    {
        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        long minRows = NativeFp4MinRows;
        if (rowsMax < minRows)
        {
            return residual is null ? null : _ => false;
        }

        string label = MatMulLabel(p);
        var quantized = QuantizedActivations(label, [p.Node], p.Node.Inputs[0], p.X, p.XStride, p.RowsPerLead, p.K, minRows, rowsMax, ActivationCode.Fp4);
        long yStride = long.Parse(p.Macros["Y_STRIDE"], CultureInfo.InvariantCulture);
        // #1963: an attention layer's q / k / v (read only by rope_qkv and plain elementwise groups) as bf16 planes from minRows on.
        long y16Min = !hasEpilogue && residual is null ? GemmOutputBf16MinRows(p, minRows, fp4: true) : 0;
        var variants = NativeFp4Bf16Variants(p.W.Type, p.N, p.K, yStride, minRows, rowsMax, p.RowCount, [p.N], null, y16Min);
        if (!hasEpilogue && p.RowsPerLead == 1 && DiagnosticSwitches.MultiGemmTall && _multiGemmOf.TryGetValue(p.Node, out var group)
            && group.Fp4Parts.TryAdd(p.Node, new MultiGemmTallPart(quantized, p.W, p.Y, null, null, p.RowCount, minRows, rowsMax,
                TallCondition(minRows, p.RowCount), TokenArg(p.X, p.RowsPerLead), Y16Min: y16Min)))
        {
            variants = Unless(variants, b => !(group.Fp4Serves?.Invoke(b) ?? false));
        }

        long residualMin = residual is null ? long.MaxValue : Math.Max(minRows, Fp4ResidualMinRows);
        if (residualMin <= rowsMax)
        {
            variants = Unless(variants, b => p.RowCount(b) < residualMin);
        }

        var (skArgs, skWrites) = UseFp4StreamK(false, false, rowsMax) ? Fp4StreamKArgs() : ([], []);
        Emit($"{label} fp4", [p.Node], variants,
            [Pointer(quantized), Pointer(p.W), Pointer(p.Y), .. skArgs, TokenArg(p.X, p.RowsPerLead)],
            [quantized, p.W], [p.Y, .. skWrites]);
        if (residual is null)
        {
            return null;
        }

        if (residualMin > rowsMax)
        {
            return _ => false;
        }

        // The residual rows are the argument after y (pointer 3; the tensor maps cover pointers 0 and 1).
        var add = residual.Group[0];
        var res = Ref(ResidualInput(add, p.Node));
        var y = Produce(residual.Output);
        var store = new Dictionary<string, string> { ["F4_RES"] = "1" };
        // #1483 / #1944: the bf16 residual stream — the residual read and the sum stored as bf16 planes from their rows on.
        long readRows = ResidualBf16ReadRows(add, p.Node, res);
        new ResidualBf16Rows(readRows, ResidualBf16MinRows(p, residual, y, res, readRows, residualMin, quantizedWeights: true)).AddMacros(store);
        Emit($"{label} fp4 +residual", [p.Node, add], NativeFp4Variants(p.W.Type, p.N, p.K, yStride, null, residualMin, rowsMax, p.RowCount, [p.N], store),
            [Pointer(quantized), Pointer(p.W), Pointer(y), Pointer(res), .. skArgs, TokenArg(p.X, p.RowsPerLead)],
            [quantized, p.W, res], [y, .. skWrites]);
        return b => p.RowCount(b) >= residualMin;
    }

    /// <summary>
    /// The FP4 GEMM variants (<see cref="NativeFp4Variants"/>, no dual epilogue) of rows [<paramref name="minRows"/>, <paramref name="maxRows"/>]
    /// of a launch whose output is a bf16 plane from <paramref name="y16Min"/> rows on (#1963, <see cref="GemmOutputBf16MinRows"/>; 0: never):
    /// the f32 store below those rows, <c>Y_BF16</c> from there, its kernels noted in <see cref="_bf16StoreKernels"/>. Both sets are planned for
    /// the whole row range (the same tensor maps and stream-K arguments in every variant of the launch).
    /// </summary>
    private KernelVariant[] NativeFp4Bf16Variants(DataType type, long n, long k, long yStride, long minRows, long maxRows, Func<Bindings, long> rows,
        long[] weightRows, IReadOnlyDictionary<string, string>? extra, long y16Min)
    {
        if (y16Min <= 0)
        {
            return NativeFp4Variants(type, n, k, yStride, null, minRows, maxRows, rows, weightRows, extra);
        }

        KernelVariant[] below = y16Min > minRows
            ? [.. NativeFp4Variants(type, n, k, yStride, null, minRows, maxRows, rows, weightRows, extra).Select(v => v with { When = b => v.When(b) && rows(b) < y16Min })]
            : [];
        var store = new Dictionary<string, string>(extra ?? new Dictionary<string, string>()) { ["Y_BF16"] = "1" };
        var bf16 = NativeFp4Variants(type, n, k, yStride, null, Math.Max(minRows, y16Min), maxRows, rows, weightRows, store);
        foreach (var v in bf16)
        {
            _bf16StoreKernels.Add(v.Kernel);
        }

        return [.. below, .. bf16];
    }

    /// <summary>
    /// Rows from which the FP4 GEMM adds the residual rows of a fused <c>[Add]+RmsNorm</c> in its store (#1554, <c>F4_RES</c>). The GEMM then
    /// reads one f32 plane more and the norm two fewer (it reads the stored sum instead of the residual and the product and skips its own
    /// store), which pays once the planes no longer stay in L2 between the launches. RTX 5090, Qwen3-8B-FP4 (hidden 4096), the norm and the o /
    /// down projections per layer with against without it (docs/benchmarks/1554.md): 96 rows +1.1 µs, 256 +3.6, 512 +0.4, 768 -0.6, 1,024 -18,
    /// 2,048 -6, 8,192 -163 (the norm 263 → 136 µs per launch, o 240 → 292, down 680 → 718).
    /// </summary>
    private const long Fp4ResidualMinRows = 768;

    /// <summary>
    /// The multi-output form of the FP4 GEMM (<c>MULTI</c>) over the concatenated weight rows of a q / k / v group whose members all run
    /// on the FP4 GEMM from the same FP4 activation rows (<see cref="MultiGemmGroup.Fp4Parts"/>): one launch instead of one per member,
    /// each block's weight tile in one member's matrix. The short k / v matrices alone fill a fraction of the SMs at decode batches
    /// (Qwen3-8B, 64 rows: k and v 12.6 µs each for 2.6 MB, q 19.7 µs). Members whose outputs are bf16 planes (#1963,
    /// <see cref="MultiGemmTallPart.Y16Min"/>) store them as bf16 (<c>Y_BF16</c>, each member in rows of its own width) when all members do.
    /// </summary>
    private void EmitNativeFp4MultiGemm(MultiGemmGroup group)
    {
        if (group.Members.Count > 3 || !group.Members.All(group.Fp4Parts.ContainsKey))
        {
            return;
        }

        var parts = group.Members.Select(m => group.Fp4Parts[m]).ToList();
        var first = parts[0];
        if (parts.Any(pt => pt.Activations.Buffer != first.Activations.Buffer || pt.Activations.ByteOffset != first.Activations.ByteOffset
                            || pt.MinRows != first.MinRows || pt.MaxRows != first.MaxRows || pt.Weight.Type != first.Weight.Type
                            || pt.Weight.Shape[1] != first.Weight.Shape[1] || !DenseRowsOf(pt.Output, pt.Weight.Shape[0]) || pt.Weight.Shape[0] % 128 != 0))
        {
            return;
        }

        long[] widths = [.. parts.Select(pt => pt.Weight.Shape[0])];
        long n = widths.Sum();
        long k = first.Weight.Shape[1];
        var rowsOf = first.Rows;
        Func<Bindings, bool> serves = b => parts.All(pt => pt.Serves(b));
        var multi = new Dictionary<string, string>
        {
            ["MULTI"] = widths.Length.ToString(CultureInfo.InvariantCulture),
            ["MULTI_O1"] = widths[0].ToString(CultureInfo.InvariantCulture),
            ["MULTI_O2"] = (widths.Length > 2 ? widths[0] + widths[1] : n).ToString(CultureInfo.InvariantCulture),
        };
        // Members whose output is a bf16 plane (#1963: the q / k / v rope_qkv loads so) store it from their plane's rows on: all members alike
        // (Y_BF16 covers the launch), else the members' own launches serve (each stores its own form).
        long y16 = first.Y16Min;
        if (parts.Any(pt => pt.Y16Min != y16))
        {
            return;
        }

        var variants = NativeFp4Bf16Variants(first.Weight.Type, n, k, n, first.MinRows, first.MaxRows, rowsOf, widths, multi, y16);
        KernelArg[] weights = [.. parts.Skip(1).Select(pt => Pointer(pt.Weight))];
        KernelArg[] outputs = [.. parts.Skip(1).Select(pt => Pointer(pt.Output))];
        var outer = _launchCondition;
        _launchCondition = null;
        var (skArgs, skWrites) = UseFp4StreamK(false, false, first.MaxRows) ? Fp4StreamKArgs() : ([], []);
        Emit($"matmul multi [{k}→{string.Join("+", widths)}] {first.Weight.Type} fp4", group.Members, Unless(variants, serves),
            [Pointer(first.Activations), Pointer(first.Weight), Pointer(first.Output), .. weights, .. outputs, .. skArgs, first.Tokens],
            [first.Activations, .. parts.Select(pt => pt.Weight)], [.. parts.Select(pt => pt.Output), .. skWrites]);
        _launchCondition = outer;
        group.Fp4Serves = serves;
    }

    /// <summary>
    /// Emits the dual FP4 GEMM of a matmul pair sharing x (gate / up) with the elementwise group as its store (<paramref name="cudaEpilogue"/>,
    /// <see cref="DualEpilogueCudaSource"/>) for batches from <see cref="NativeFp4MinRows"/> rows, and returns the row counts it serves
    /// (none when it does not apply). From <see cref="Fp4StoreMinRows"/> rows (when every reader of <paramref name="output"/> takes the FP4 rows, checked
    /// after lowering; otherwise the f32 launch and <c>quantize_fp4</c> into the same rows) the launch stores the readers' FP4 activation rows instead of f32 rows (<c>F4_QOUT</c>) and <c>fp4_rescale</c> completes their scales
    /// (#1126): the f32 round trip and the readers' <c>quantize_fp4</c> launches go.
    /// </summary>
    private Func<long, bool> EmitDualFp4Gemm(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead, TensorRef weightA,
        TensorRef weightB, TensorRef y, long n, long k, string? cudaEpilogue, Value? output = null)
    {
        long rowsMax = x.Shape[0] * rowsPerLead;
        long minRows = NativeFp4MinRows;
        if (cudaEpilogue is null || weightB.Type != weightA.Type || !UseNativeFp4Gemm(nodes[0], weightA.Type, n, k, xStride, n) || rowsMax < minRows)
        {
            return _ => false;
        }

        var quantized = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, minRows, rowsMax, ActivationCode.Fp4);
        Func<Bindings, long> rows = b => Rows(b, x) * rowsPerLead;
        long storeFrom = Fp4StoreMinRows(output, y, n);
        long storeMin = Math.Max(minRows, storeFrom);
        if (storeFrom != long.MaxValue)
        {
            // Every step codes the readers' FP4 rows as the store does, also where this compile's steps never reach it (#1476).
            _fp4ExactRoots.Add(output!);
        }

        if (storeMin > rowsMax)
        {
            storeMin = long.MaxValue;
        }

        if (storeFrom == long.MaxValue && UseDualFp4Bf16(output, y, n, minRows))
        {
            EmitDualFp4GemmBf16(label, nodes, x, rowsPerLead, quantized, weightA, weightB, y, n, k, cudaEpilogue, output!, rows, minRows, rowsMax);
            return r => r >= minRows;
        }

        // From storeMin rows the store replaces the f32 rows only once every reader is known to take the FP4 rows (decided after
        // lowering: ReadersUseCopy, false with input statistics or a reader quantizing y itself). Otherwise the plain launch writes y
        // there too and quantize_fp4 fills the copy rows for the readers that took them (ProducerFp4Copy skips those steps).
        bool qOnly = false;
        if (storeMin != long.MaxValue)
        {
            _deferredCopyChecks.Add(() => qOnly = ReadersUseCopy(output!, storeMin, rowsMax));
        }

        Emit($"{label} fp4", nodes,
            [.. NativeFp4Variants(weightA.Type, n, k, n, cudaEpilogue, minRows, rowsMax, rows, [n])
                .Select(v => v with { When = b => v.When(b) && (rows(b) < storeMin || !qOnly) })],
            [Pointer(quantized), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(x, rowsPerLead)],
            [quantized, weightA, weightB], [y]);

        if (storeMin != long.MaxValue)
        {
            // The readers' FP4 rows (as AddFp4CopyOutput allocates them for a norm) and the groups' f32 scales, written by this launch from
            // storeMin rows; fp4_rescale turns the scales into the rows' E4M3 scale plane and global scales. The readers quantize smaller steps
            // into the same rows (ProducerFp4Copy).
            long outRows = y.Shape.Aggregate(1L, (a, d) => a * d) / n;
            var copy = AllocateFp4Copy(output!, outRows, n, y.Symbol);
            var scales = Temp(DataType.U8, [outRows, n / 4], y.Symbol);
            var store = new Dictionary<string, string> { ["F4_QOUT"] = "1" };
            var (skArgs, skWrites) = UseFp4StreamK(true, true, rowsMax) ? Fp4StreamKArgs() : ([], []);
            Emit($"{label} fp4 out", nodes,
                [.. NativeFp4Variants(weightA.Type, n, k, n, cudaEpilogue, storeMin, rowsMax, rows, [n], store).Select(v => v with { When = b => qOnly && v.When(b) })],
                [Pointer(quantized), Pointer(weightA), Pointer(weightB), Pointer(copy), Pointer(scales), .. skArgs, TokenArg(x, rowsPerLead)],
                [quantized, weightA, weightB], [copy, scales, .. skWrites]);
            Emit($"{label} fp4 rescale", nodes, [new KernelVariant(b => qOnly && rows(b) >= storeMin, Fp4RescaleKernel(n), b => new Grid(Grid.Div(rows(b), Fp4RescaleRows)))],
                [Pointer(scales), Pointer(copy), TokenArg(x, rowsPerLead)], [scales], [copy]);
            Emit($"{label} y→fp4", nodes, [new KernelVariant(b => !qOnly && rows(b) >= storeMin, QuantizeFp4Kernel(n, n, exact: true), b => new Grid((uint)rows(b)))],
                [Pointer(y), Pointer(copy), TokenArg(x, rowsPerLead)], [y], [copy]);
            _fp4Copies[output!] = (copy, n, storeMin);
        }

        return r => r >= minRows;
    }

    /// <summary>
    /// True when the dual FP4 GEMM writing <paramref name="output"/> (f32 rows <paramref name="y"/> of <paramref name="n"/> values) may store
    /// the product as bf16 for the down projection's <c>quantize_fp4</c> (#1572, <see cref="EmitDualFp4GemmBf16"/>): under every precision
    /// (#1944; <see cref="PerformanceOptions.Bf16GatedActivations"/> and <c>SHARPLIGHT_FP4_DUAL_BF16</c> override), the GEMM serving every row count
    /// (<paramref name="minRows"/> 1, so each row is coded alike alone and in a batch), every reader an FP4 GEMM (checked once more after
    /// lowering), the value a dense f32 root of the arena and no segment output. Only where the FP4 row store does not apply
    /// (<see cref="Fp4StoreMinRows"/>; since #1476 it does wherever this would, unless <c>SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0</c>).
    /// </summary>
    private bool UseDualFp4Bf16(Value? output, TensorRef y, long n, long minRows)
        => (DiagnosticSwitches.Fp4DualBf16 ?? _opt.Compile.Performance.Bf16GatedActivations ?? true) && minRows <= 1 && output is not null && n % 256 == 0
           && y.Type == DataType.F32 && y.IsDense && y.Buffer == _arena && RootOf(output) == output && !_fp4Copies.ContainsKey(output)
           && !_seg.Outputs.Any(o => RootOf(o) == output) && PrefillCopyCode(output, n)?.Code == ActivationCode.Fp4;

    /// <summary>
    /// The dual FP4 GEMM of <see cref="EmitDualFp4Gemm"/> with a bf16 store (#1572): once every reader of <paramref name="output"/> is known to
    /// take its FP4 rows for every step (<see cref="ReadersUseCopy"/>, after lowering), the launch stores the SiLU·mul product as bf16
    /// (<c>Y_BF16</c>, round to nearest even) into the first half of y's own memory and <c>quantize_fp4</c> codes the readers' FP4 rows from those
    /// bf16 rows (<c>Q4N_BF16</c>): at 8,192 Qwen3-8B rows 201 MB instead of 403 MB written and read per layer. Otherwise the f32 store and
    /// <c>quantize_fp4</c> of the f32 rows, as without it. Both forms serve every row count, so a row's codes do not depend on the step.
    /// </summary>
    private void EmitDualFp4GemmBf16(string label, Node[] nodes, TensorRef x, long rowsPerLead, TensorRef quantized, TensorRef weightA,
        TensorRef weightB, TensorRef y, long n, long k, string cudaEpilogue, Value output, Func<Bindings, long> rows, long minRows, long rowsMax)
    {
        bool bf16 = false;
        _deferredCopyChecks.Add(() => bf16 = ReadersUseCopy(output, minRows, rowsMax));
        long outRows = y.Shape.Aggregate(1L, (a, d) => a * d) / n;
        var copy = AllocateFp4Copy(output, outRows, n, y.Symbol);
        Emit($"{label} fp4", nodes,
            [.. NativeFp4Variants(weightA.Type, n, k, n, cudaEpilogue, minRows, rowsMax, rows, [n]).Select(v => v with { When = b => !bf16 && v.When(b) })],
            [Pointer(quantized), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(x, rowsPerLead)],
            [quantized, weightA, weightB], [y]);
        var store = new Dictionary<string, string> { ["Y_BF16"] = "1" };
        if (!DiagnosticSwitches.NativeFp4Bf16Vector)
        {
            store["F4_YV"] = "0";
        }

        Emit($"{label} fp4 bf16", nodes,
            [.. NativeFp4Variants(weightA.Type, n, k, n, cudaEpilogue, minRows, rowsMax, rows, [n], store).Select(v => v with { When = b => bf16 && v.When(b) })],
            [Pointer(quantized), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(x, rowsPerLead)],
            [quantized, weightA, weightB], [y]);
        Emit($"{label} y→fp4", nodes,
            [
                new KernelVariant(b => !bf16 && rows(b) >= minRows, QuantizeFp4Kernel(n, n), b => new Grid((uint)rows(b))),
                new KernelVariant(b => bf16 && rows(b) >= minRows, QuantizeFp4Kernel(n, n, bf16: true), b => new Grid((uint)rows(b))),
            ],
            [Pointer(y), Pointer(copy), TokenArg(x, rowsPerLead)], [y], [copy]);
        _fp4Copies[output] = (copy, n, minRows);
    }

    /// <summary>
    /// The tile shapes of the FP4 GEMM by batch: (token rows, weight rows, warps along tokens, warps along weight rows, stages, blocks
    /// per SM). Up to 64 rows (decode batches) one token tile and narrow weight tiles, so the weights stream from many blocks; above, 64-
    /// and 128-row token tiles over 128 weight rows. RTX PRO 4500, [4096 → 12288] NVFP4_GS after an L2 flush: 16 rows 43 µs (733 GB/s),
    /// 64 rows 49 µs, 256 rows 100 µs, 2,048 rows 497 µs (415 TFLOPS). The prompt tiles run with tensor copies where the device has them
    /// (<paramref name="tma"/>, <see cref="NativeFp4TensorCopies"/>): four stages of 128 values of K, 128-row token tiles from 193 rows
    /// (RTX PRO 6000 Max-Q, dual [4096 → 12288] x 2: 256 rows 88 → 76 µs, 2,048 rows 563 → 545 µs; benchmarks.md section 348).
    /// Above 256 rows <see cref="NativeFp4Variants"/> adds the 256-row tile of <see cref="NativeFp4WideTile"/> where it takes fewer rounds
    /// (<see cref="NativeFp4WideRows"/>, #1340).
    /// The dense dual form up to 16 rows takes 32-row weight tiles of two warps (16 outputs per block, three blocks per SM): RTX PRO 6000
    /// Max-Q, dual [4096 → 12288] x 2 at 16 rows 48.1 → 42.2 µs (the 64-row tiles of four warps run two blocks per SM since #1106's
    /// 144-byte activation rows and lost 2 µs against one per SM; benchmarks.md section 360). The expert-grouped form
    /// (<paramref name="moe"/>) keeps the 64-row tiles; with tensor copies its dual form takes 128 weight rows (64 outputs, four warps of 16 x 32,
    /// two blocks per SM; #2769, docs/benchmarks/2769.md): the products are the same, the block walks half as many (routing tile, weight tile)
    /// pairs. RTX PRO 6000 Max-Q, Qwen4-35B-A3B's gate / up [256 x 2048 → 512] x 2 at 64 tokens (cold weights): 75 experts 66.8 → 62.7 µs,
    /// 256 experts uniform 170.8 → 167.4, 146-150 experts (the model's BatchBench routing) 118.1 → 118.2 (`SHARPLIGHT_NATIVE_FP4_MOE_DUAL16_WIDE=0`
    /// for the 64-row tile). The dense forms' 17-64 row tiles without tensor copies come from
    /// <see cref="NativeFp4DecodeTile"/> (stages by the grid's waves on the device); the entries here serve the grouped form.
    /// </summary>
    private static (int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) NativeFp4Tile(long rows, bool dual, bool tma = false, bool moe = false) => rows switch
    {
        <= 16 when dual && !moe => (16, 32, 1, 2, 4, 3),
        <= 16 when dual && tma && DiagnosticSwitches.NativeFp4MoeDual16Wide => (16, 128, 1, 4, 4, 2),
        <= 16 => (16, dual ? 64 : 32, 1, 4, 4, dual ? 2 : 3),
        <= 32 => (32, 64, 1, 4, 4, 2),
        <= 64 => (64, 64, 2, 4, 4, 1),
        <= 192 when tma => (64, 128, 2, 4, 4, 1),
        _ when tma => (128, 128, 2, 4, 4, 1),
        <= 256 => (64, 128, 2, 4, 3, 1),
        _ => (128, 128, 2, 4, 2, 1),
    };

    /// <summary>
    /// Launch variants of the FP4 GEMM for batches of <paramref name="minRows"/> to <paramref name="maxRows"/> rows, one per tile shape, with
    /// the <paramref name="extra"/> macros (the multi-output form's). <paramref name="weightRows"/> are the rows of each weight matrix (one
    /// entry per member of the multi-output form; the dual form's two matrices have the same): the tensor copies' maps
    /// (<see cref="NativeFp4TensorCopies"/>) cover them.
    /// </summary>
    private KernelVariant[] NativeFp4Variants(DataType type, long n, long k, long yStride, string? dualEpilogue, long minRows, long maxRows,
        Func<Bindings, long> rows, long[] weightRows, IReadOnlyDictionary<string, string>? extra = null)
    {
        bool dual = dualEpilogue is not null;
        // #1961: the stream-K arguments in every variant of the launch, the stream-K tail in its persistent prompt tiles.
        bool streamK = UseFp4StreamK(dual, extra?.ContainsKey("F4_QOUT") == true, maxRows);
        long[] bounds = [16, 32, 64, 192, 256, long.MaxValue];
        var variants = new List<KernelVariant>();
        long low = minRows;
        foreach (long high in bounds)
        {
            if (low > maxRows)
            {
                break;
            }

            if (high < low)
            {
                continue;
            }

            bool tma = NativeFp4TensorCopies(low);
            var tile = !tma && low > 16 && low <= 64
                ? NativeFp4DecodeTile(Math.Min(high, maxRows), n, dual, IsPlanarFp4(type))
                : NativeFp4Tile(low, dual, tma);
            long from = low, to = high;
            // Above 256 rows the 256-row tile where it covers the batch in fewer SM-rounds of work (NativeFp4WideRows), else the 128-row one.
            if (tma && to > 256 && NativeFp4WideTile(type, extra?.ContainsKey("F4_QOUT") == true) is { } wide)
            {
                int wideOutputs = dual ? wide.Bn / 2 : wide.Bn;
                bool wideSplits = streamK && Fp4StreamKTile(wide.Bm, dual);
                // The dual form's choice counts whole rounds (#1986): its split gains ~1 % (RTX PRO 6000 Max-Q, [4096 -> 12288] x 2 at 2,048 rows
                // 517 -> 511 µs), and where counting it moved the form onto the wide tile, the 128-row tile was faster (1,152 rows 294 vs 327,
                // 1,920 rows 482 vs 520 µs per layer).
                Tile(wide, true, wideSplits, b => rows(b) >= from && rows(b) <= to && NativeFp4WideRows(rows(b), n, wideOutputs, wideSplits && !dual));
            }

            Tile(tile, tma, streamK && tma && Fp4StreamKTile(tile.Bm, dual), b => rows(b) >= from && rows(b) <= to);
            low = high + 1;
        }

        return [.. variants];

        // #1986: a tile with the stream-K tail runs it only at the row counts where the schedule splits (Fp4StreamKSplits); at the others the
        // same tile without the tail (F4_SK compiled in cost 2-6 % there: RTX PRO 6000 Max-Q, dual [4096 -> 12288] x 2 at 3,584 rows 881 ->
        // 903 µs, the 128-row [12288 -> 4096] at 2,048 rows 235 -> 250 µs; docs/benchmarks/1986.md).
        void Tile((int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) tile, bool tma, bool tail, Func<Bindings, bool> when)
        {
            if (!tail)
            {
                variants.Add(Variant(tile, tma, false, when));
                return;
            }

            long weightTiles = Grid.Div(n, dual ? tile.Bn / 2 : tile.Bn), blocks = Math.Max(1L, _opt.ComputeUnits) * tile.MinBlocks;
            variants.Add(Variant(tile, tma, true, b => when(b) && Fp4StreamKSplits(Grid.Div(rows(b), tile.Bm) * weightTiles, blocks)));
            variants.Add(Variant(tile, tma, false, when));
        }

        KernelVariant Variant((int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) tile, bool tma, bool tail, Func<Bindings, bool> when)
        {
            int outputs = dual ? tile.Bn / 2 : tile.Bn;
            // A producer warpgroup instead of one copy warp (F4_WG) on every dense tensor-copy tile (#1340).
            bool warpgroup = tma && DiagnosticSwitches.NativeFp4Warpgroup;
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", yStride), ("F4_BM", tile.Bm), ("F4_BN", tile.Bn), ("F4_WM", tile.Wm), ("F4_WN", tile.Wn),
                ("F4_STAGES", tile.Stages), ("F4_MINB", tile.MinBlocks), ("F4_GS", HasFp4RowScale(type) ? 1 : 0), ("DUAL", dual ? 1 : 0),
                ("F4_WP", IsPlanarFp4(type) ? 1 : 0));
            if (DiagnosticSwitches.NativeFp4MmaAdd)
            {
                macros["F4_KADD"] = "1";
            }

            foreach (var (name, value) in extra ?? new Dictionary<string, string>())
            {
                macros[name] = value;
            }

            if (streamK)
            {
                macros["F4_SKARGS"] = "1";
                if (tail)
                {
                    macros["F4_SK"] = "1";
                }
            }

            string? maps = null;
            if (tma)
            {
                macros["F4_TMA"] = "1";
                macros["F4_WG"] = warpgroup ? "1" : "0";
                maps = NativeFp4TensorMaps(type, k, maxRows, tile.Bm, outputs, dual, weightRows);
            }

            int threads = (tile.Wm * tile.Wn + (warpgroup ? 4 : tma ? 1 : 0)) * 32;
            var kernel = _compiler.CompileCuda("gemm_fp4_native.cu", dualEpilogue?.Replace("F8N_EPI2", "F4N_EPI2", StringComparison.Ordinal) ?? "",
                "gemm_fp4_native", threads, NativeFp4Shared(tile, tma, IsPlanarFp4(type)), _opt.Target, macros, _opt.Cache, maps,
                _opt.Compile.CancellationToken);
            // Tensor copies: persistent blocks (a 1-D grid, at most one per SM) walk the tiles.
            return new KernelVariant(when, kernel,
                b => tma ? new Grid((uint)Math.Min(Math.Max(1L, _opt.ComputeUnits) * tile.MinBlocks, (long)Grid.Div(rows(b), tile.Bm) * Grid.Div(n, outputs)))
                    : new Grid(Grid.Div(rows(b), tile.Bm), Grid.Div(n, outputs)));
        }
    }

    /// <summary>
    /// The 256-row tensor-copy tile of the dense FP4 GEMM (#1340, docs/benchmarks/1340.md): 256 token rows (two activation groups, one
    /// tensor copy) over 128 weight rows of 4 x 2 warps (64 x 64 outputs per warp: 12 instead of 14 fragment loads per 32 products; the
    /// FP4 row store (<paramref name="quantizedStore"/>, <c>F4_QOUT</c>: 32 outputs per warp) keeps 2 x 4 warps of 128 x 32; RTX 5090,
    /// Qwen3-8B shapes, sustained µs at 8,192 / 2,048 rows: dual [4096 → 12288] x 2 1,341 → 1,307 / 357 → 347, [12288 → 4096] 681 → 668 /
    /// 169 → 165, [4096 → 4096] 239 → 224 / 62.2 → 60.7, [4096 → 6144] 344 → 335 / 94.5 → 93.7; #1553, docs/benchmarks/1553.md), three
    /// stages of 128 values of K, with a producer
    /// warpgroup (<c>F4_WG</c>: its 128 accumulators per thread need the copy warps' registers); null where <c>SHARPLIGHT_NATIVE_FP4_WIDE=0</c>,
    /// without the producer warpgroup, or where its stages do not fit in shared memory. Per output it copies 3/4 of the 128-row tile's
    /// bytes from L2, and those copies are the GEMM's largest energy cost: RTX PRO 6000 Max-Q (300 W cap), [17408 → 5120] at 2,048 rows,
    /// 130 mJ per launch of which ~55 mJ go to the tensor copies and ~22 mJ to the MMAs (ablations). Sustained there: down 397 → 372 µs,
    /// dual gate / up [5120 → 17408] x 2 with its FP4 rows 855 → 828 µs. The same products in the same order: the same results bit for bit.
    /// </summary>
    private (int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks)? NativeFp4WideTile(DataType type, bool quantizedStore)
    {
        (int, int, int, int, int, int) tile = quantizedStore ? (256, 128, 2, 4, 3, 1) : (256, 128, 4, 2, 3, 1);
        return DiagnosticSwitches.NativeFp4Wide && DiagnosticSwitches.NativeFp4Warpgroup
               && NativeFp4Shared(tile, true, IsPlanarFp4(type)) <= _opt.MaxSharedMemory
            ? tile
            : null;
    }

    /// <summary>
    /// True when a batch of <paramref name="rows"/> rows over <paramref name="n"/> weight rows (<paramref name="outputs"/> per tile) runs
    /// faster on <see cref="NativeFp4WideTile"/> than on the 128-row tile: the persistent blocks (one per SM) take whole rounds of tiles,
    /// and a 256-row tile costs about 1.8 128-row tiles (RTX PRO 6000 Max-Q: 0.93-0.97 of two). [17408 → 5120] (40 weight tiles, 188 SMs):
    /// 1,024 rows 1 round against 2 (200 → 186 µs), 1,536 rows 2 against 3 (128-row tile 299, wide 328 µs), 2,048 rows 2 against 4
    /// (397 → 372 µs), 4,096 rows 4 against 7 (780 / 774 µs, the 128-row tile kept); the dual [5120 → 17408] x 2 (272 weight tiles) from 512
    /// rows on (3-4 % faster). With the stream-K tail (<paramref name="streamK"/>, #1961) the wide tile's rounds where it splits are fractional
    /// (<see cref="Fp4Rounds"/>); the 128-row tile's count whole (its split gained less: [4096 → 4096] at 768 rows 33.5 → 33.7 µs against the
    /// wide tile's 30.9, RTX 5090). Qwen3-8B q / k / v [4096 → 6144] then takes the wide tile from 1,024 rows (2,048 rows: 90.2 → 83.6 µs).
    /// </summary>
    private bool NativeFp4WideRows(long rows, long n, int outputs, bool streamK)
    {
        long sms = Math.Max(1L, _opt.ComputeUnits);
        long weightTiles = Grid.Div(n, outputs);
        double narrowRounds = Fp4Rounds(Grid.Div(rows, 128) * weightTiles, sms, false);
        double wideRounds = Fp4Rounds(Grid.Div(rows, 256) * weightTiles, sms, streamK);
        return wideRounds * 1.8 < narrowRounds;
    }

    /// <summary>
    /// The <c>cp.async</c> tile of the dense FP4 GEMM for decode batches of 17 to 64 rows (#1237, benchmarks.md section 369), up to
    /// <paramref name="rows"/> rows over <paramref name="n"/> weight rows (the dual form: of each matrix): 32 token rows over 64 weight rows of
    /// 2 x 4 warps (the dual form's gate / up pairs, and the single and q / k / v forms from 33 rows), 16 token rows over 32 weight rows of
    /// four warps (the single forms up to 32 rows). These kernels are bound by bytes in flight, and the grid's waves decide the stage count:
    /// a tile runs best with the deepest ring (at most four stages) that still lets the fewest waves of blocks cover the grid, given the
    /// SMs (<see cref="LoweringOptions.ComputeUnits"/>; unknown: 170) and how many blocks of that ring fit on one (shared memory, threads,
    /// 80 registers per thread). One more stage that costs a block per SM and adds a wave loses more than the deeper ring gains: RTX 5090,
    /// isolated, NVFP4_GS: dual [4096 → 12288] x 2 (384 blocks up to 32 rows) 2 stages, three blocks per SM, 37.0 µs; 3 stages (two per SM,
    /// two waves) 37.7-38.6, 4 stages (one per SM) 40.0-41.2. q / k / v [4096 → 6144] from 33 rows (192 blocks of 32 x 64): 4 stages one
    /// per SM 14.7-15.2 µs, 3 stages 11.2-11.5. The tile then also gets the blocks per SM as its minimum (<c>F4_MINB</c>).
    /// </summary>
    private (int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) NativeFp4DecodeTile(long rows, long n, bool dual, bool planar)
    {
        (int bm, int bn, int wm, int wn) = dual || rows > 32 ? (32, 64, 2, 4) : (16, 32, 1, 4);
        long blocks = (long)Grid.Div(rows, bm) * Grid.Div(n, dual ? bn / 2 : bn);
        long sms = _opt.ComputeUnits > 0 ? _opt.ComputeUnits : 170;
        int threads = wm * wn * 32;
        // Shared memory per SM: the per-block limit plus the 1 KB NVIDIA reserves per block (sm_89 / sm_120: 99 + 1 of 100 KB).
        long perSm = _opt.MaxSharedMemory + NativeFp4ReservedShared;
        int best = 0;
        long bestWaves = long.MaxValue;
        int bestBlocks = 1;
        for (int stages = 2; stages <= 4; stages++)
        {
            int shared = NativeFp4Shared((bm, bn, wm, wn, stages, 1), false, planar);
            if (shared > _opt.MaxSharedMemory)
            {
                break;
            }

            long perSmBlocks = Math.Min(perSm / (shared + NativeFp4ReservedShared), Math.Min(1536 / threads, 65536 / (threads * 80)));
            long waves = Grid.Div(blocks, Math.Max(1L, sms * perSmBlocks));
            if (waves <= bestWaves)
            {
                (best, bestWaves, bestBlocks) = (stages, waves, (int)Math.Max(1L, perSmBlocks));
            }
        }

        return best == 0 ? NativeFp4Tile(rows, dual) : (bm, bn, wm, wn, best, bestBlocks);
    }

    /// <summary>Shared memory NVIDIA GPUs reserve per resident block (1 KB from sm_80).</summary>
    private const int NativeFp4ReservedShared = 1024;

    /// <summary>
    /// True when the FP4 GEMM's tiles for batches from <paramref name="rows"/> rows run with tensor copies and persistent blocks
    /// (<c>F4_TMA</c> of <c>gemm_fp4_native.cu</c>, <see cref="DeviceFeatures.TensorCopies"/>): the prompt tiles (above 64 rows), where a copy
    /// warp's tensor copies fill four stages of 128 values of K and leave the computing warps' shared-memory pipe to their fragment loads.
    /// The same results bit for bit. Disabling <c>tensor_copies</c> or <c>SHARPLIGHT_NATIVE_FP4_TMA=0</c> keeps the per-thread asynchronous copies.
    /// </summary>
    private bool NativeFp4TensorCopies(long rows)
        => rows > 64 && DiagnosticSwitches.NativeFp4Tma && _opt.Has(DeviceFeatures.TensorCopies)
           && _opt.MaxSharedMemory >= NativeFp4Shared(NativeFp4Tile(Math.Max(rows, 193), false, true), true, false);

    /// <summary>
    /// Dynamic shared memory of the FP4 GEMM's <paramref name="tile"/>: per stage, with tensor copies, the activation codes and scales of
    /// 128 values of K (72 bytes per row) and 96 bytes per weight row (the step's 72 or 80 from the 32-byte boundary at or before them),
    /// then the stages' full and empty barriers; otherwise 256 values of K: 144 bytes per activation row and 160 per weight row. Planar
    /// weights (<paramref name="planar"/>, <see cref="WeightRepack.Nvfp4Planar"/>) take the activation rows' bytes: 72 or 144 per row.
    /// The grouped form (<paramref name="moe"/>) with tensor copies and planar weights rounds the activation part and the stage up to
    /// 512 bytes (the B box's 64-byte swizzle; <c>F4_XBYTES</c> in gemm_fp4_native.cu).
    /// </summary>
    private static int NativeFp4Shared((int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) tile, bool tma, bool planar, bool moe = false)
        => tma && planar && moe ? tile.Stages * Round512(Round512(tile.Bm * 72) + tile.Bn * 72) + NativeFp4BarrierBytes
            : tma ? tile.Stages * (tile.Bm * 72 + tile.Bn * (planar ? 72 : 96)) + NativeFp4BarrierBytes
            : tile.Stages * (tile.Bm * 144 + tile.Bn * (planar ? 144 : 160));

    /// <summary><paramref name="bytes"/> rounded up to a multiple of 512.</summary>
    private static int Round512(int bytes) => (bytes + 511) / 512 * 512;

    /// <summary>Full and empty barriers of the FP4 GEMM's tensor-copy form (two per stage, at most four stages) after its stages.</summary>
    private const int NativeFp4BarrierBytes = 64;

    /// <summary>
    /// The tensor maps of <c>F4_TMA</c>: the FP4 activation codes (pointer 0; <paramref name="maxRows"/> rows in groups of
    /// <see cref="Fp4ActivationGroupRows"/>, K / 2 bytes per row, groups 128 · <see cref="Fp4ActivationRowBytes"/> apart) in boxes of
    /// 64 bytes (128 values) by the tile's token rows, swizzled over 64 bytes, and each weight matrix (<paramref name="weightRows"/>: its
    /// rows, one entry per member of the multi-output form; the dual form's second matrix has the first's) in unswizzled boxes of 96 bytes
    /// by <paramref name="outputs"/> rows. Pointers: x, w (, w2), y, then the multi-output members' further weights.
    /// </summary>
    private static string NativeFp4TensorMaps(DataType type, long k, long maxRows, int tileRows, long outputs, bool dual, long[] weightRows)
        => string.Join(';', [NativeFp4ActivationMap(k, maxRows, tileRows), NativeFp4TensorMaps(type, k, outputs, dual, weightRows)]);

    /// <summary>The activation map of <see cref="NativeFp4TensorMaps(DataType, long, long, int, long, bool, long[])"/> (pointer 0).</summary>
    private static string NativeFp4ActivationMap(long k, long maxRows, int tileRows)
    {
        long groups = Fp4ActivationRows(maxRows) / Fp4ActivationGroupRows;
        return string.Create(CultureInfo.InvariantCulture,
            $"0 3 {k / 2},{Fp4ActivationGroupRows},{groups} {k / 2},{Fp4ActivationGroupRows * Fp4ActivationRowBytes(k)} 64,{Math.Min(tileRows, Fp4ActivationGroupRows)},{Math.Max(1, tileRows / Fp4ActivationGroupRows)} 64");
    }

    /// <summary>
    /// The weight maps of <see cref="NativeFp4TensorMaps(DataType, long, long, int, long, bool, long[])"/>: each weight matrix
    /// (<paramref name="weightRows"/>; pointer 1, then 2 for the dual form's second matrix with the first's rows, then the multi-output
    /// members') in unswizzled boxes of 96 bytes by <paramref name="outputs"/> rows. The grouped form (<c>F4_MOE</c>) maps its expert
    /// stacks as matrices of E x N rows and gathers its activation rows without a map.
    /// </summary>
    private static string NativeFp4TensorMaps(DataType type, long k, long outputs, bool dual, params long[] weightRows)
    {
        var inv = CultureInfo.InvariantCulture;
        long wRow = type.ByteSize(k);
        // Planar weights (WeightRepack.Nvfp4Planar): the codes of their 128-row groups (DeviceRowsBytes of 128 rows apart: 128 · wRow, for
        // NVFP4P_GS 128 · (K/2 + K/16 + 4)) like the activations'.
        long groupBytes = IsPlanarFp4(type) ? WeightRepacker.DeviceRowsBytes(type, k, WeightRepacker.Fp4GroupRows) : 0;
        string Map(int pointer, long bytes, long rows, long box) => IsPlanarFp4(type)
            ? string.Create(inv, $"{pointer} 3 {k / 2},{WeightRepacker.Fp4GroupRows},{rows / WeightRepacker.Fp4GroupRows} {k / 2},{groupBytes} 64,{box},1 64")
            : string.Create(inv, $"{pointer} 2 {bytes},{rows} {bytes} 96,{box} 0");
        var maps = new List<string> { Map(1, wRow, weightRows[0], outputs) };
        if (dual)
        {
            maps.Add(Map(2, wRow, weightRows[0], outputs));
        }

        for (int m = 1; m < weightRows.Length; m++)
        {
            maps.Add(Map(2 + m, wRow, weightRows[m], outputs));
        }

        return string.Join(';', maps);
    }

    /// <summary>
    /// True when the expert product <paramref name="node"/> (a MatMulId over [E, <paramref name="n"/>, <paramref name="k"/>] expert stacks
    /// of <paramref name="type"/>, activation rows <paramref name="xStride"/> floats apart) runs on the grouped form of the FP4 GEMM for
    /// every batch above the per-item matvecs: the conditions of <see cref="UseNativeFp4Gemm(Node, DataType, long, long, long, long)"/>.
    /// </summary>
    private bool UseNativeFp4Moe(Node node, DataType type, long n, long k, long xStride)
        => UseNativeFp4Gemm(node, type, n, k, xStride, n) && DiagnosticSwitches.NativeFp4Moe;

    /// <summary>
    /// True when the grouped FP4 GEMM's <paramref name="tileRows"/>-row routing tiles run with tensor copies and persistent blocks
    /// (<c>F4_TMA</c> with <c>F4_MOE</c>; <see cref="DeviceFeatures.TensorCopies"/>): a copy warp fills four stages of 128 values of K, the
    /// expert's weight rows by tensor copies, the routed (gathered) activation rows by its lanes' asynchronous copies, and each block walks
    /// (routing tile, weight tile) pairs, so the wait for the routing words and the pipeline's start are paid once per block instead of
    /// once per tile. The same results bit for bit. <c>SHARPLIGHT_NATIVE_FP4_MOE_TMA=0</c> (or <c>SHARPLIGHT_NATIVE_FP4_TMA=0</c>) keeps the
    /// per-thread asynchronous copies and a block per pair.
    /// </summary>
    private bool NativeFp4MoeTensorCopies(int tileRows, bool dual)
        => tileRows <= ((dual ? null : DiagnosticSwitches.NativeFp4MoeTmaSingle) ?? DiagnosticSwitches.NativeFp4MoeTma ?? (dual ? NativeFp4MoeTmaMaxTile : NativeFp4MoeTmaSingleMaxTile))
           && DiagnosticSwitches.NativeFp4Tma && _opt.Has(DeviceFeatures.TensorCopies)
           && _opt.MaxSharedMemory >= NativeFp4Shared(NativeFp4MoeTile(tileRows, dual, true), true, false);

    /// <summary>
    /// The tile shape of the grouped FP4 GEMM for routing tiles of <paramref name="tileRows"/> rows (one of <see cref="NativeFp4MoeTiles"/>): the
    /// dense GEMM's shape whose token rows are the routing tile's (16, 32, or its largest prompt tile for 128). Not <see cref="NativeFp4Tile"/> of
    /// the routing rows themselves: for 128 that gives the 64-row tile of 65-256-row batches, and the blocks then computed and stored only the
    /// first 64 rows of each 128-row routing tile (#1107's grouped GEMM above 64 items per expert, found in #1160). Without tensor copies the
    /// 128-row tile has 4 x 2 warps of 32 x 64 outputs instead of the dense 2 x 4 of 64 x 32, which is 0.5-1 % faster on Qwen3-30B-A3B-NVFP4's
    /// 512- to 2,048-row prompt steps (RTX 5090, docs/benchmarks.md section 383: 2,048 rows 33.38-33.44 vs 33.75-33.93 ms). The 2 x 4 shape
    /// gave wrong NVFP4_GS products on partial routing tiles until #1274: ptxas moved the last mma.sync of the down projection's fragments
    /// (K = 256, one K step) into the store's branch on each lane's row, so half-warps ran the MMA (gemm_fp4_native.cu f4n_st2; the store now
    /// has no such branch and both shapes give the same results bit for bit). The 4 x 2 shape has no F4_QOUT form (32 outputs per warp).
    /// </summary>
    private static (int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) NativeFp4MoeTile(int tileRows, bool dual, bool tma)
    {
        (int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) shape = tileRows == 128 && !tma ? (128, 128, 4, 2, 2, 1) : NativeFp4Tile(tileRows == 128 ? long.MaxValue : tileRows, dual, tma, moe: true);
        if (shape.Bm != tileRows)
        {
            throw new InvalidOperationException($"The grouped FP4 GEMM has no {tileRows}-row tile (got {shape.Bm} rows).");
        }

        return shape;
    }

    /// <summary>
    /// The form of the grouped single FP4 GEMM's (the down projection's) 128-row tensor-copy tile over planar weights (#1426,
    /// docs/benchmarks/1426.md): resident rows (<c>F4_ARES</c>): a block walks a range of consecutive (routing tile, weight
    /// tile) pairs, weight tiles fastest, and keeps its routing tile's K / 128 activation steps in shared memory, so the gathered rows are copied
    /// once per routing tile instead of once per weight tile and the stages hold only weight steps; with two groups
    /// (<c>F4_PP</c>) two groups of 2 x 2 warps take turns over 128 x 64 tiles, each on its own ring of four stages, so one group's store overlaps
    /// the other's products. <c>SHARPLIGHT_NATIVE_FP4_MOE_SINGLE_FORM=0|1|2</c> chooses the plain tile (<paramref name="shape"/>), resident rows,
    /// or resident rows with two groups (resident rows alone below two 64-column weight tiles, <paramref name="n"/> &lt; 128); a form whose
    /// shared memory does not fit falls back to the plain tile. The same products in the same
    /// order: the same results bit for bit. <paramref name="weightScales"/>: the stages also hold the weight rows' global scales
    /// (<see cref="NativeFp4ResidentShared"/>).
    /// </summary>
    private ((int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) Tile, bool Resident, int Groups) NativeFp4MoeSingleForm(
        (int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) shape, long k, long n, bool weightScales)
    {
        int form = DiagnosticSwitches.NativeFp4MoeSingleForm ?? NativeFp4MoeSingleFormDefault;
        // Two groups need at least two weight tiles per routing tile (the rows' release of one change must complete before a group
        // reaches the next change).
        form = form == 2 && n < 128 ? 1 : form;
        if (form is 1 or 2)
        {
            var tile = form == 2 ? (Bm: 128, Bn: 64, Wm: 2, Wn: 2, Stages: 8, MinBlocks: 1) : shape;
            if (NativeFp4ResidentShared(tile, k, weightScales) <= _opt.MaxSharedMemory)
            {
                return (tile, true, form);
            }
        }

        return (shape, false, 1);
    }

    /// <summary>The default form of <see cref="NativeFp4MoeSingleForm"/>.</summary>
    private const int NativeFp4MoeSingleFormDefault = 2;

    /// <summary>
    /// Dynamic shared memory of the resident-row form of the grouped FP4 GEMM (<c>F4_ARES</c>, planar weights): the routing tile's K / 128
    /// activation steps (72 bytes per row each, rounded up to 512), the weight stages (72 bytes per row, with <paramref name="weightScales"/>
    /// 76: the rows' f32 global scales of <c>F4_EWS</c>, #1953; rounded up to 512), the stages' full and empty barriers and the resident rows'
    /// barrier.
    /// </summary>
    private static int NativeFp4ResidentShared((int Bm, int Bn, int Wm, int Wn, int Stages, int MinBlocks) tile, long k, bool weightScales)
        => (int)(k / 128) * Round512(tile.Bm * 72) + tile.Stages * (Round512(tile.Bn * (weightScales ? 76 : 72)) + 16) + 8;

    /// <summary>
    /// Routing tile rows up to which the grouped dual FP4 GEMM (gate / up) runs with tensor copies by default (<see cref="NativeFp4MoeTensorCopies"/>).
    /// Its 128-row tile stays on per-thread asynchronous copies: with tensor copies it is slower (RTX 5090, docs/benchmarks.md section 359; RTX PRO 6000
    /// Max-Q, Qwen3-30B-A3B-NVFP4 2,048-row step: 223.7 → 253.2 µs per layer, docs/benchmarks/1354.md).
    /// </summary>
    private const int NativeFp4MoeTmaMaxTile = 32;

    /// <summary>
    /// Routing tile rows up to which the grouped single FP4 GEMM (the down projection) runs with tensor copies by default: every tile (#1354). Its
    /// short K (Qwen3-30B-A3B: 768, three steps of the <c>cp.async</c> tile) leaves a block per (routing tile, weight tile) mostly filling and draining
    /// its pipeline; the persistent tensor-copy blocks load a tile's first stages under the previous tile's products and store. RTX PRO 6000 Max-Q,
    /// Qwen3-30B-A3B-NVFP4 2,048-row prompt step (GPU ms, three interleaved rounds): 40.18 / 40.45 / 40.32 → 39.83 / 40.04 / 40.15
    /// (docs/benchmarks/1354.md). A persistent <c>cp.async</c> form gained nothing (40.28 / 40.33 / 40.26).
    /// </summary>
    private const int NativeFp4MoeTmaSingleMaxTile = 128;

    /// <summary>The routing tile heights of the grouped FP4 GEMM.</summary>
    private static readonly int[] NativeFp4MoeTiles = [16, 32, 128];

    /// <summary>
    /// Routing tile rows of the grouped FP4 GEMM for <paramref name="items"/> routed items over <paramref name="experts"/> experts: 16-row
    /// tiles while experts see a few items on average (batched decode: each tile streams its expert's weights once), 32 below 32 items per
    /// expert, 128 (the dense prompt GEMM's 128-row tile, <see cref="NativeFp4MoeTile"/>) from there. Step GPU ms of Qwen3-30B-A3B-NVFP4 on the
    /// RTX 5090 (docs/benchmarks.md section 358) by tile 32 / 128: 256-row prompt (16 items per expert) 10.89 / 11.62-11.64; 384 (24)
    /// 12.59-12.77 / 12.95-12.98; 512 (32) 14.68-14.89 / 14.34-14.35; 1,024 (64) 23.75-24.26 / 20.78-20.85; 2,048 (128) 43.78-43.81 /
    /// 35.29-35.32. (Section 346's 128-row numbers were measured while that tile computed only 64 of its rows.)
    /// </summary>
    private static int NativeFp4MoeTileRows(long items, long experts)
    {
        if (DiagnosticSwitches.NativeFp4MoeTile is { } fixedTile && NativeFp4MoeTiles.Contains(fixedTile))
        {
            return fixedTile;
        }

        long perExpert = items / Math.Max(1, experts);
        return perExpert <= 12 ? 16 : perExpert < 32 ? 32 : 128;
    }

    /// <summary>
    /// Emits the FP4 quantization of an expert product's activations (per token, or per (token, slot) item when x is per slot) and the
    /// grouped FP4 GEMM over the routing tiles of <paramref name="scratch"/> (moe_route) for batches above <paramref name="matvecMaxItems"/>
    /// items, storing the product per item into <paramref name="y"/>.
    /// </summary>
    /// <remarks>
    /// With <paramref name="dual"/> (the second expert stack of a gate / up pair and the CUDA form of the group, <see cref="DualEpilogueCudaSource"/>)
    /// one launch multiplies both stacks and stores the group into <paramref name="y"/>. With <paramref name="single"/> (the tables after y and
    /// the CUDA form of a single-product epilogue, <c>NM_EPI1</c>: expert bias rows, router weights) the launch stores the epilogue of the
    /// product into <paramref name="y"/>. With <paramref name="output"/> (the dual form's value) the 128-row routing tiles with tensor copies
    /// store the FP4 activation rows of the expert products reading it (one row per item, <c>F4_QOUT</c>; <c>fp4_rescale</c> completes their
    /// scales) once every reader is known to take them, as <see cref="EmitDualFp4Gemm"/> does for dense pairs: the f32 rows and the down
    /// projection's <c>quantize_fp4</c> go (#1160). With <paramref name="bf16Y"/> (a single product) every launch stores <paramref name="y"/> as bf16
    /// (<c>Y_BF16</c>: element e as the 16-bit word e of its bytes) for a reader that loads it so (#1354). Under
    /// <see cref="MatrixPrecision.Reduced"/> a dual pair whose row store is off stores its product as bf16 for the down projection's
    /// <c>quantize_fp4</c> instead (#1840, <see cref="UseMoeFp4Bf16"/>, <see cref="EmitNativeFp4MoeBf16"/>).
    /// </remarks>
    private void EmitNativeFp4Moe(string label, Node[] nodes, Node node, TensorRef x, long xStride, long rowsPerLead, bool perSlot, TensorRef w, TensorRef ids, TensorRef y,
        long maxTiles, long matvecMaxItems, Func<Bindings, long> items, Func<Bindings, int> tile, Func<Bindings, uint> tiles, TensorRef scratch, KernelArg scratchArg,
        (TensorRef W2, string Epilogue)? dual = null, (TensorRef[] Tables, string Epilogue)? single = null, Value? output = null, bool bf16Y = false)
    {
        long n = w.Shape[1];
        long k = w.Shape[2];
        long slots = ids.Shape[1];
        long rowsMax = x.Shape[0] * rowsPerLead;
        long minRows = Math.Min(rowsMax, perSlot ? matvecMaxItems + 1 : matvecMaxItems / slots + 1);
        var quantized = QuantizedActivations(label, nodes, node.Inputs[0], x, xStride, rowsPerLead, k, minRows, rowsMax, ActivationCode.Fp4);
        var variants = new List<KernelVariant>();
        var storeVariants = new List<KernelVariant>();
        bool isDual = dual is not null;
        long experts = w.Shape[0];
        long maxItems = ids.Shape[0] * slots;
        // From storeMin items the 128-row tiles store the readers' FP4 rows instead of f32 rows, once every reader is known to take them
        // (decided after lowering: ReadersUseCopy). Otherwise the plain launch writes y there too and quantize_fp4 fills the copy rows.
        long storeMin = isDual && output is not null ? Fp4MoeStoreMinItems(output, y, n, experts, matvecMaxItems) : long.MaxValue;
        if (storeMin != long.MaxValue)
        {
            // Every batch codes the readers' FP4 rows as the store does (#1476).
            _fp4ExactRoots.Add(output!);
        }

        if (storeMin > maxItems)
        {
            storeMin = long.MaxValue;
        }

        bool qOnly = false;
        if (storeMin != long.MaxValue)
        {
            _deferredCopyChecks.Add(() => qOnly = ReadersUseCopy(output!, storeMin, maxItems));
        }

        // Under every precision (#1840, #1944) the bf16 store of the per-item SiLU·mul rows (Y_BF16) at every batch the grouped launches
        // serve, once every reader is known to take the FP4 rows this coded from them (decided after lowering: ReadersUseCopy).
        long firstItems = matvecMaxItems + 1;
        bool bf16Dual = isDual && storeMin == long.MaxValue && !bf16Y && firstItems <= maxItems && UseMoeFp4Bf16(output, y, n);
        bool bf16On = false;
        if (bf16Dual)
        {
            _deferredCopyChecks.Add(() => bf16On = ReadersUseCopy(output!, firstItems, maxItems));
        }

        var bf16Variants = new List<KernelVariant>();
        bool planar = IsPlanarFp4(w.Type);
        // The resident-row forms' bf16 store loads its rows once per routing tile and computes every row before the first store
        // (F4_EROWS, #1953); with NVFP4_GS weights their stages also bring the weight rows' global scales (F4_EWS).
        bool epilogueRows = bf16Y && DiagnosticSwitches.NativeFp4MoeEpilogueRows;
        bool weightScales = epilogueRows && HasFp4RowScale(w.Type);
        foreach (int bm in NativeFp4MoeTiles)
        {
            bool tma = NativeFp4MoeTensorCopies(bm, isDual);
            var shape = NativeFp4MoeTile(bm, isDual, tma);
            bool rowsResident = false;
            int groups = 1;
            if (tma && !isDual && bm == 128 && planar)
            {
                (shape, rowsResident, groups) = NativeFp4MoeSingleForm(shape, k, n, weightScales);
            }

            int threads = (shape.Wm * shape.Wn * groups + (tma ? 1 : 0)) * 32;
            int shared = rowsResident ? NativeFp4ResidentShared(shape, k, weightScales) : NativeFp4Shared(shape, tma, planar, moe: true);
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("F4_BM", shape.Bm), ("F4_BN", shape.Bn), ("F4_WM", shape.Wm), ("F4_WN", shape.Wn),
                ("F4_STAGES", shape.Stages), ("F4_MINB", shape.MinBlocks), ("F4_GS", HasFp4RowScale(w.Type) ? 1 : 0), ("F4_WP", planar ? 1 : 0), ("DUAL", isDual ? 1 : 0), ("F4_MOE", 1),
                ("EXPERT_BYTES", WeightRepacker.DeviceRowsBytes(w.Type, k, n) + "ull"), ("S", slots), ("MAXTILES", maxTiles), ("X_TOKEN", perSlot ? 0 : 1));
            if (bf16Y)
            {
                macros["Y_BF16"] = "1";
                if (!DiagnosticSwitches.NativeFp4Bf16Vector)
                {
                    macros["F4_YV"] = "0";
                }
            }

            if (rowsResident)
            {
                macros["F4_ARES"] = "1";
                macros["F4_PP"] = groups.ToString(CultureInfo.InvariantCulture);
                if (epilogueRows)
                {
                    macros["F4_EROWS"] = "1";
                }

                if (!DiagnosticSwitches.NativeFp4MoeRowOperands)
                {
                    macros["F4_EPIROW"] = "0";
                }

                // The weight stages are released after their last fragment loads (F4_RLOADS, the kernel's default for these forms, #1965).
                if (!DiagnosticSwitches.NativeFp4MoeEarlyRelease)
                {
                    macros["F4_RLOADS"] = "0";
                }

                // A lane's accumulators as consecutive columns of the bf16 rows, stored without the quad's transpose (F4_YT, #1954).
                if (bf16Y && DiagnosticSwitches.NativeFp4Bf16Vector && DiagnosticSwitches.NativeFp4MoeLaneColumns > 0)
                {
                    macros["F4_YT"] = DiagnosticSwitches.NativeFp4MoeLaneColumns.ToString(CultureInfo.InvariantCulture);
                }
            }

            if (!isDual && DiagnosticSwitches.NativeFp4MoeFragmentSkip)
            {
                macros["F4_FSKIP"] = "1";
            }

            if (DiagnosticSwitches.NativeFp4MmaAdd)
            {
                macros["F4_KADD"] = "1";
            }

            int columns = isDual ? shape.Bn / 2 : shape.Bn;
            string? maps = null;
            if (tma)
            {
                // The expert stacks as one matrix of E x N weight rows (pointer 1, and 2 for the dual form's second stack).
                macros["F4_TMA"] = "1";
                if (!isDual && DiagnosticSwitches.NativeFp4MoeWeightHint)
                {
                    macros["F4_WHINT"] = "1";
                }

                maps = NativeFp4TensorMaps(w.Type, k, columns, isDual, experts * n);
            }

            var kernel = _compiler.CompileCuda("gemm_fp4_native.cu", dual?.Epilogue.Replace("F8N_EPI2", "F4N_EPI2", StringComparison.Ordinal) ?? single?.Epilogue ?? "", "gemm_fp4_native",
                threads, shared, _opt.Target, macros, _opt.Cache, maps, _opt.Compile.CancellationToken);
            long weightTiles = Grid.Div(n, columns);
            long resident = Math.Max(1L, _opt.ComputeUnits) * shape.MinBlocks;
            // Tensor copies: persistent blocks (at most MinBlocks per SM) walk the (routing tile, weight tile) pairs the routing words list.
            Func<Bindings, Grid> grid = b => tma ? new Grid((uint)Math.Min(resident, tiles(b) * weightTiles)) : new Grid((uint)weightTiles, tiles(b));
            bool stores = storeMin != long.MaxValue && bm == 128 && columns == shape.Wn * 16;
            variants.Add(new KernelVariant(b => items(b) > matvecMaxItems && tile(b) == bm && !(stores && qOnly && items(b) >= storeMin) && !bf16On, kernel, grid));
            if (bf16Dual)
            {
                var bf16Macros = new Dictionary<string, string>(macros) { ["Y_BF16"] = "1" };
                var bf16Kernel = _compiler.CompileCuda("gemm_fp4_native.cu", dual!.Value.Epilogue.Replace("F8N_EPI2", "F4N_EPI2", StringComparison.Ordinal), "gemm_fp4_native",
                    threads, shared, _opt.Target, bf16Macros, _opt.Cache, maps, _opt.Compile.CancellationToken);
                bf16Variants.Add(new KernelVariant(b => bf16On && items(b) > matvecMaxItems && tile(b) == bm, bf16Kernel, grid));
            }

            if (stores)
            {
                var storeMacros = new Dictionary<string, string>(macros) { ["F4_QOUT"] = "1" };
                var storeKernel = _compiler.CompileCuda("gemm_fp4_native.cu", dual!.Value.Epilogue.Replace("F8N_EPI2", "F4N_EPI2", StringComparison.Ordinal), "gemm_fp4_native",
                    threads, shared, _opt.Target, storeMacros, _opt.Cache, maps, _opt.Compile.CancellationToken);
                storeVariants.Add(new KernelVariant(b => qOnly && items(b) > matvecMaxItems && tile(b) == bm && items(b) >= storeMin, storeKernel, grid));
            }
        }

        TensorRef[] tables = single?.Tables ?? [];
        KernelArg[] args = dual is { } d
            ? [Pointer(quantized), Pointer(w), Pointer(d.W2), scratchArg, Pointer(y), TokenArg(ids)]
            : [Pointer(quantized), Pointer(w), scratchArg, Pointer(y), .. tables.Select(Pointer), TokenArg(ids)];
        TensorRef[] reads = dual is { } r ? [quantized, w, r.W2, scratch] : [quantized, w, scratch, .. tables];
        Emit($"{label} fp4", nodes, [.. variants], args, reads, [y]);
        if (bf16Dual)
        {
            EmitNativeFp4MoeBf16(label, nodes, ids, y, n, slots, maxItems, firstItems, items, args, reads, bf16Variants, output!, () => bf16On);
            return;
        }

        if (storeVariants.Count == 0)
        {
            return;
        }

        // The readers' FP4 rows (one per item, as quantize_fp4 writes them for the down projection's x) and the groups' f32 scales, from
        // storeMin items; fp4_rescale turns the scales into the rows' E4M3 scale plane and global scales. Smaller batches quantize into the
        // same rows (ProducerFp4Copy).
        var copy = AllocateFp4Copy(output!, maxItems, n, ids.Symbol);
        var scales = Temp(DataType.U8, [maxItems, n / 4], ids.Symbol);
        var dw = dual!.Value.W2;
        Func<Bindings, bool> stored = b => items(b) > matvecMaxItems && items(b) >= storeMin;
        Emit($"{label} fp4 out", nodes, [.. storeVariants],
            [Pointer(quantized), Pointer(w), Pointer(dw), scratchArg, Pointer(copy), Pointer(scales), TokenArg(ids)],
            [quantized, w, dw, scratch], [copy, scales]);
        Emit($"{label} fp4 rescale", nodes, [new KernelVariant(b => qOnly && stored(b), Fp4RescaleKernel(n), b => new Grid(Grid.Div(items(b), Fp4RescaleRows)))],
            [Pointer(scales), Pointer(copy), TokenArg(ids, slots)], [scales], [copy]);
        Emit($"{label} y→fp4", nodes, [new KernelVariant(b => !qOnly && stored(b), QuantizeFp4Kernel(n, n, exact: true), b => new Grid((uint)items(b)))],
            [Pointer(y), Pointer(copy), TokenArg(ids, slots)], [y], [copy]);
        _fp4Copies[output!] = (copy, n, storeMin);
        _fp4ItemCopies.Add(output!);
    }

    /// <summary>
    /// True when the grouped dual FP4 GEMM writing <paramref name="output"/> (f32 rows <paramref name="y"/> of <paramref name="n"/> values per item)
    /// may store its SiLU·mul product as bf16 for the down projection's <c>quantize_fp4</c> (#1840, <see cref="EmitNativeFp4MoeBf16"/>; the
    /// expert-grouped form of <see cref="UseDualFp4Bf16"/>): under every precision (#1944; <see cref="PerformanceOptions.Bf16GatedActivations"/>
    /// and <c>SHARPLIGHT_FP4_DUAL_BF16</c> override), every reader an expert product on the grouped FP4 GEMM (<see cref="ExpertFp4Readers"/>; checked once more after lowering),
    /// the value a dense f32 root of the arena and no segment output. Only where the FP4 row store is off (<see cref="Fp4MoeStoreMinItems"/>).
    /// </summary>
    private bool UseMoeFp4Bf16(Value? output, TensorRef y, long n)
        => (DiagnosticSwitches.Fp4DualBf16 ?? _opt.Compile.Performance.Bf16GatedActivations ?? true) && output is not null && n % 256 == 0 && y.Type == DataType.F32
           && y.IsDense && y.Buffer == _arena && RootOf(output) == output && !_fp4Copies.ContainsKey(output) && !_seg.Outputs.Any(o => RootOf(o) == output)
           && ExpertFp4Readers(output, n);

    /// <summary>
    /// The bf16 store of the grouped dual FP4 GEMM (#1840; <see cref="EmitDualFp4GemmBf16"/> for expert-grouped pairs): once every reader of
    /// <paramref name="output"/> takes its FP4 rows for every batch the grouped launches serve (<paramref name="bf16On"/>, decided after
    /// lowering), <paramref name="bf16Variants"/> (<c>Y_BF16</c> with <c>DUAL</c> and <c>F4_MOE</c>) replace the f32 launches: element e of item row
    /// t goes to the 16-bit word t · n + e of y's own memory, and <c>quantize_fp4</c> (<c>Q4N_BF16</c>) codes the readers' per-item FP4 rows
    /// from those bf16 rows. Otherwise the f32 store and <c>quantize_fp4</c> of the f32 rows. Both forms serve every batch from
    /// <paramref name="firstItems"/> items (the grouped GEMM's first), so an item's codes do not depend on the batch.
    /// </summary>
    private void EmitNativeFp4MoeBf16(string label, Node[] nodes, TensorRef ids, TensorRef y, long n, long slots, long maxItems, long firstItems,
        Func<Bindings, long> items, KernelArg[] args, TensorRef[] reads, List<KernelVariant> bf16Variants, Value output, Func<bool> bf16On)
    {
        Emit($"{label} fp4 bf16", nodes, [.. bf16Variants], args, reads, [y]);
        var copy = AllocateFp4Copy(output, maxItems, n, ids.Symbol);
        Emit($"{label} y→fp4", nodes,
            [
                new KernelVariant(b => !bf16On() && items(b) >= firstItems, QuantizeFp4Kernel(n, n), b => new Grid((uint)items(b))),
                new KernelVariant(b => bf16On() && items(b) >= firstItems, QuantizeFp4Kernel(n, n, bf16: true), b => new Grid((uint)items(b))),
            ],
            [Pointer(y), Pointer(copy), TokenArg(ids, slots)], [y], [copy]);
        _fp4Copies[output] = (copy, n, firstItems);
        _fp4ItemCopies.Add(output);
    }

    /// <summary>
    /// Items per expert from which the grouped dual FP4 GEMM stores its readers' FP4 rows by default (<see cref="Fp4MoeStoreMinItems"/>); 0: only
    /// with <c>SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=n</c>. The store loses on the RTX 5090 (docs/benchmarks.md section 358): Qwen3-30B-A3B-NVFP4
    /// prompt step GPU ms without / with it, 512 rows (32 items per expert) 14.34-14.35 / 14.68-14.72, 1,024 (64) 20.78-20.85 / 21.34-21.36,
    /// 2,048 (128) 35.29-35.32 / 36.00-36.27 (its <c>F4_QOUT</c> epilogue and <c>fp4_rescale</c> cost more than the f32 rows and quantize_fp4
    /// they replace), and wikitext-2 PPL at 2,048-row steps goes 9.349 → 9.442.
    /// </summary>
    private const long NativeFp4MoeStorePerExpert = 0;

    /// <summary>
    /// The smallest batch (in items) from which the grouped dual FP4 GEMM writing <paramref name="output"/> (f32 rows <paramref name="y"/> of
    /// <paramref name="n"/> values per item) stores its readers' FP4 activation rows (<c>F4_QOUT</c>): batches of <see cref="NativeFp4MoeStorePerExpert"/>
    /// items per expert and more (off by default), on its 128-row routing tiles (<see cref="NativeFp4MoeTileRows"/>), where one warp holds a whole 16-value scale
    /// group of each of its rows. long.MaxValue when that does not apply: a reader is not an expert product on the grouped FP4 GEMM, the value
    /// is a segment output, n is no multiple of 256, the routing tile is fixed to another height, or <c>SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0</c> /
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=0</c> (a positive value replaces <see cref="NativeFp4MoeStorePerExpert"/>).
    /// </summary>
    private long Fp4MoeStoreMinItems(Value output, TensorRef y, long n, long experts, long matvecMaxItems)
    {
        long perExpert = DiagnosticSwitches.NativeFp4MoeStorePerExpert ?? NativeFp4MoeStorePerExpert;
        if (perExpert <= 0 || DiagnosticSwitches.Fp4StoreMinRows is <= 0 || n % 256 != 0 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena
            || RootOf(output) != output || _fp4Copies.ContainsKey(output) || _seg.Outputs.Any(o => RootOf(o) == output)
            || NativeFp4MoeTile(128, true, NativeFp4MoeTensorCopies(128, true)) is var tile && tile.Bn != tile.Wn * 32 || !ExpertFp4Readers(output, n))
        {
            return long.MaxValue;
        }

        long first = DiagnosticSwitches.NativeFp4MoeTile is { } fixedTile && NativeFp4MoeTiles.Contains(fixedTile) && fixedTile != 128
            ? long.MaxValue
            : perExpert * experts;
        return first == long.MaxValue ? first : Math.Max(first, matvecMaxItems + 1);
    }

    /// <summary>
    /// True when every reader of <paramref name="value"/> in the segment (other than reshapes viewing it) is an expert product (MatMulId) taking it
    /// as x with NVFP4 expert stacks of inner size <paramref name="k"/> on the grouped FP4 GEMM.
    /// </summary>
    private bool ExpertFp4Readers(Value value, long k)
    {
        bool any = false;
        foreach (var node in _seg.Nodes)
        {
            for (int i = 0; i < node.Inputs.Length; i++)
            {
                if (RootOf(node.Inputs[i]) != value || (node.Op.Name == "Reshape" && i == 0 && RootOf(node.Output) == value))
                {
                    continue;
                }

                var w = node.Inputs.Length > 1 ? node.Inputs[1] : null;
                var type = w is not null && _refs.TryGetValue(w, out var stored) ? stored.Type : w?.Type;
                if (node.Op.Name != "MatMulId" || i != 0 || w is null || type is null || w.Shape.Rank != 3 || w.Shape.Dims[2].Fixed != k
                    || !UseNativeFp4Moe(node, type, w.Shape.Dims[1].Fixed, k, k))
                {
                    return false;
                }

                any = true;
            }
        }

        return any;
    }
}
