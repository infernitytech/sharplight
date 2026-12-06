using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Values read as x by int8 convolutions (<see cref="UseConvInt8"/>) and those readers (<see cref="PlanInt8ConvInputs"/>).</summary>
    private readonly Dictionary<Value, List<Node>> _int8ConvInputs = [];

    /// <summary>Values of <see cref="_int8ConvInputs"/> that nothing else reads (their producer may skip the f32 store).</summary>
    private readonly HashSet<Value> _int8ConvInputsOnly = [];

    /// <summary>All reads of each value of <see cref="_int8ConvInputs"/> (<see cref="PlanInt8ConvInputs"/>).</summary>
    private readonly Dictionary<Value, int> _int8ConvInputReads = [];

    /// <summary>The int8 channels-last form [N][H][W][CP] of a value read by int8 convolutions, written by its producer or a reader's stage.</summary>
    private readonly Dictionary<Value, TensorRef> _int8Staged = [];

    /// <summary>The int8 tap-major weights [O][KP] and the row scales [O] of each int8 convolution weight.</summary>
    private readonly Dictionary<Value, (TensorRef Codes, TensorRef Scales)> _convInt8Weights = [];

    /// <summary>
    /// Reduction values per K step of <c>conv_int8.slang</c> and the unit KP is rounded to; <c>conv_int8.cu</c> takes two of them per step
    /// where KP and the shared memory allow (<see cref="ConvInt8Config.StepK"/>, #1724).
    /// </summary>
    private const int ConvInt8StepK = 64;

    /// <summary>
    /// The fewest 64-value K steps for which <c>conv_int8.cu</c> takes 128-value steps (<see cref="ChooseConvInt8"/>, #1790): with fewer
    /// (ResNet's 7x7 stem: 4, its 1x1 s2 shortcuts: 1-4) the 128-value tiles' shared memory (83 KB) allows one block per SM instead of two,
    /// which costs more than the barriers saved (RTX 4090, ResNet-18 QDQ stem at batch 32 85 → 77 µs with the weights through L1).
    /// </summary>
    private const int ConvInt8WideMinSteps = 8;

    /// <summary>Shared memory of <c>conv_int8.cu</c>'s largest tiles with 64-value K steps (<see cref="ConvInt8Config.SharedBytes"/>: 192 rows).</summary>
    private const int ConvInt8SharedBytes = ConvInt8Config.Stages * (128 + 64) * (ConvInt8StepK + 16);

    /// <summary>
    /// True when convolution <paramref name="n"/> runs on an int8 implicit-GEMM convolution (#1709): a <c>Conv</c> with
    /// <see cref="StandardOps.Int8CodesAttribute"/> (x integer codes, weight rows int8 codes times one scale; written by
    /// <see cref="QuantizedProducts"/> for static int8 QDQ files), one group, a static f32 weight [O, C, kh, kw] with an even O, an f32
    /// input whose C / H / W are fixed, unless <c>SHARPLIGHT_CONV_INT8=0</c>; on CUDA with <see cref="DeviceFeatures.NativeGemmInt8"/>
    /// (int8 <c>mma.sync</c>, <c>conv_int8.cu</c>), on Vulkan with <see cref="DeviceFeatures.MatrixInt8"/> (int8 cooperative matrices,
    /// <c>conv_int8.slang</c>, #1723: 32-lane subgroups, O a multiple of 4; <see cref="ConvInt8Vulkan"/>). The products are exact integer
    /// sums, so every matrix precision takes it. Decided on the graph alone (the fusion, the planning and the lowering agree).
    /// </summary>
    private bool UseConvInt8(Node n)
    {
        if (n.Op.Name != "Conv" || !n.Attributes.Get(StandardOps.Int8CodesAttribute, false) || !DiagnosticSwitches.ConvInt8 || n.Writes.Length > 0
            || n.Outputs.Length != 1 || n.Inputs.Length is not (2 or 3) || n.Attributes.Get("groups", 1L) != 1)
        {
            return false;
        }

        bool cuda = _compiler.CompilesCuda(_opt.Target) && _opt.Has(DeviceFeatures.NativeGemmInt8) && ConvInt8SharedBytes <= _opt.MaxSharedMemory;
        if (!cuda && !ConvInt8Vulkan)
        {
            return false;
        }

        var x = n.Inputs[0];
        var w = n.Inputs[1];
        var y = n.Output;
        return x.Rank == 4 && x.Type == DataType.F32 && !x.Shape.Dims.Skip(1).Any(d => d.IsSymbolic) && QuantizedProducts.IsInt8(x)
               && w.Rank == 4 && w.Type == DataType.F32 && w.Kind is ValueKind.Weight or ValueKind.Constant && GraphFacts.IsFullyStatic(w.Shape)
               && w.Shape[0].Fixed % (cuda ? 2 : 4) == 0 && w.Shape[1].Fixed == x.Shape[1].Fixed
               && y.Rank == 4 && y.Type == DataType.F32 && !y.Shape.Dims.Skip(1).Any(d => d.IsSymbolic)
               && (n.Inputs.Length == 2 || n.Inputs[2] is { Rank: 1, Type.IsQuantized: false });
    }

    /// <summary>
    /// True when int8 convolutions run on <c>conv_int8.slang</c> (#1723): SPIR-V compiles (not the CUDA provider's) for a device with
    /// <see cref="DeviceFeatures.MatrixInt8"/> (16x16x32 int8 cooperative matrices) and 32-lane subgroups with
    /// <see cref="DeviceFeatures.SubgroupOps"/> (the elementwise producers of the int8 input join 4 lanes' codes by shuffles,
    /// <see cref="TryLowerElementwiseInt8"/>), and the kernel's largest shared tile fits.
    /// </summary>
    private bool ConvInt8Vulkan
        => _opt.Target == ShaderTarget.SpirV && !_compiler.CompilesCuda(_opt.Target) && _opt.Has(DeviceFeatures.MatrixInt8) && _opt.Has(DeviceFeatures.SubgroupOps)
           && _opt.SubgroupSize == 32 && ConvInt8SlangSharedBytes <= _opt.MaxSharedMemory;

    /// <summary>
    /// Shared memory of <c>conv_int8.slang</c>'s largest tiles (192 rows of pixels and channels): the int32 sums of a 128 x 64 tile and its
    /// codes, which reuse the two staging buffers.
    /// </summary>
    private const int ConvInt8SlangSharedBytes = 128 * 64 * 4 + 128 * 64;

    /// <summary>
    /// The channels of the int8 channels-last form of an input with <paramref name="c"/> channels: 4 or 8 for few channels (an image),
    /// else a multiple of 16; and the bytes the convolution copies at a time (<c>CHUNK</c>).
    /// </summary>
    private static (long Channels, int Chunk) ConvInt8Channels(long c)
        => c <= 4 ? (4, 4) : c <= 8 ? (8, 8) : ((c + 15) / 16 * 16, 16);

    /// <summary>
    /// True when the int8 channels-last form of <paramref name="x"/> is stored space-to-depth (#1790, #1904): [N][H/2][W/2][4·CP], each item the
    /// 2 x 2 pixels (dy, dx) of a block in the order (dy, dx, channel), so that its int8 convolutions run as stride-1 convolutions over 4·CP
    /// channels (16 or 32) and gather 16 bytes per copy instead of CP (<see cref="ConvInt8GeometryOf"/>). On CUDA, for an input of at most 8
    /// channels (an image) and an even H and W whose int8 readers are all stride-2, undilated convolutions with a max pool in their store
    /// (<see cref="_pooledConvs"/>: ResNet's 7x7 s2 stem), unless <c>SHARPLIGHT_CONV_INT8_S2D=0</c>. Without the pool it is slower in the graph
    /// (ResNet-18 QDQ stem on the RTX 4090 b32 77.5 → 87.7 µs; with the pool 121.5 → 97.0, docs/benchmarks/1904.md).
    /// </summary>
    private bool Int8SpaceToDepth(Value x)
        => DiagnosticSwitches.ConvInt8SpaceToDepth && _compiler.CompilesCuda(_opt.Target) && x.Rank == 4 && !x.Shape.Dims.Skip(1).Any(d => d.IsSymbolic)
           && ConvInt8Channels(x.Shape[1].Fixed).Channels <= 8 && x.Shape[2].Fixed % 2 == 0 && x.Shape[3].Fixed % 2 == 0
           && _int8ConvInputs.TryGetValue(x, out var readers) && readers.Count > 0
           && readers.All(r => r.Op.Name == "Conv" && r.Inputs[0] == x && _pooledConvs.Contains(r) && r.Attributes.Get("strides", new long[] { 1, 1 }) is [2, 2]
                               && r.Attributes.Get("dilations", new long[] { 1, 1 }) is [1, 1]);

    /// <summary>
    /// The shape <c>conv_int8</c> runs int8 convolution <paramref name="n"/> as (<see cref="ConvInt8Geometry"/>): the ONNX convolution itself
    /// over the channels-last input, or for a space-to-depth input (<see cref="Int8SpaceToDepth"/>, #1790) a stride-1 convolution over the
    /// 2 x 2 blocks: kernel row kh of the original is block row (kh + f) / 2, its parity (kh + f) % 2 the block's dy, with f = pad % 2 front zero
    /// rows so that every window starts at a block boundary (7x7 s2 pad 3 → 4x4 s1 pad 2 over 16 channels, the same 256-value K: 12 real values
    /// per tap instead of 3 of 4).
    /// </summary>
    private ConvInt8Geometry ConvInt8GeometryOf(Node n)
    {
        var w = n.Inputs[1];
        var a = n.Attributes;
        long[] st = a.Get("strides", new long[] { 1, 1 });
        long[] pd = a.Get("pads", new long[] { 0, 0, 0, 0 });
        long[] dl = a.Get("dilations", new long[] { 1, 1 });
        long c = w.Shape[1].Fixed, kh = w.Shape[2].Fixed, kw = w.Shape[3].Fixed;
        var (cp, chunk) = ConvInt8Channels(c);
        ConvInt8Geometry g;
        if (Int8SpaceToDepth(n.Inputs[0]))
        {
            long fh = pd[0] % 2, fw = pd[1] % 2;
            g = new ConvInt8Geometry(c, 4 * cp, 4 * cp, 16, (kh + fh + 1) / 2, (kw + fw + 1) / 2, 1, 1, (pd[0] + fh) / 2, (pd[1] + fw) / 2, 1, 1, 0, (int)fh, (int)fw, true);
        }
        else
        {
            g = new ConvInt8Geometry(c, c, cp, chunk, kh, kw, st[0], st[1], pd[0], pd[1], dl[0], dl[1], 0, 0, 0, false);
        }

        return g with { Kp = (g.Kh * g.Kw * g.Cp + ConvInt8StepK - 1) / ConvInt8StepK * ConvInt8StepK };
    }

    /// <summary>
    /// How <c>conv_int8</c> runs an int8 convolution (<see cref="ConvInt8GeometryOf"/>): the channels of the channels-last input it reads
    /// (<c>C</c>, <c>CP</c>; <see cref="InputChannels"/> those of the ONNX input), the bytes per copy, the kernel, strides, begin pads and
    /// dilations, the padded reduction length KP, and for a space-to-depth input the front zero rows / columns of the kernel (#1790).
    /// </summary>
    private readonly record struct ConvInt8Geometry(long InputChannels, long C, long Cp, int Chunk, long Kh, long Kw, long Sh, long Sw, long Ph, long Pw,
        long Dh, long Dw, long Kp, int FrontRows, int FrontColumns, bool SpaceToDepth);

    /// <summary>
    /// Counts the int8 convolution readers of each value (<see cref="_int8ConvInputs"/>), so that the value's int8 channels-last form is
    /// written once: by its producer where that is an int8 convolution with whole 16-channel items (<see cref="Int8OutputFor"/>) or a
    /// fused elementwise group (<see cref="TryLowerElementwiseInt8"/>, #1722), else staged by its first reader for the others.
    /// </summary>
    private void PlanInt8ConvInputs(List<LoweringUnit> units)
    {
        var reads = new Dictionary<Value, int>();
        foreach (var node in units.SelectMany(u => u.Nodes))
        {
            foreach (var input in node.Inputs)
            {
                reads[input] = reads.GetValueOrDefault(input) + 1;
            }

            if (UseConvInt8(node))
            {
                if (!_int8ConvInputs.TryGetValue(node.Inputs[0], out var readers))
                {
                    _int8ConvInputs[node.Inputs[0]] = readers = [];
                }

                readers.Add(node);
            }
        }

        foreach (var (value, readers) in _int8ConvInputs)
        {
            _int8ConvInputReads[value] = reads[value];
            if (reads[value] == readers.Count && !_segmentOutputs.Contains(value))
            {
                _int8ConvInputsOnly.Add(value);
            }
        }
    }

    /// <summary>
    /// The int8 channels-last tensor an int8 convolution storing <paramref name="output"/> ([N, O, HO, WO], f32 <paramref name="y"/>) also
    /// writes for the value's int8 convolution readers (<c>CI8_Y8</c>), registered in <see cref="_int8Staged"/>; null when no int8
    /// convolution reads the value, it is already staged, or O is no multiple of 16 (the readers' channels-last form pads to that). <c>Only</c>:
    /// nothing else reads the value, so y itself is not stored.
    /// </summary>
    private (TensorRef X, bool Only)? Int8OutputFor(Value output, TensorRef y, long o)
    {
        if (!DiagnosticSwitches.ConvInt8Producers || o % 16 != 0 || !_int8ConvInputs.ContainsKey(output) || _int8Staged.ContainsKey(output)
            || output.Shape.Dims.Skip(1).Any(d => d.IsSymbolic) || ConvInt8Channels(o).Channels != o)
        {
            return null;
        }

        var x = RootScratch(DataType.I8, [y.Shape[0], y.Shape[2], y.Shape[3], o], y.Symbol, output);
        _int8Staged[output] = x;
        return (x, _int8ConvInputsOnly.Contains(output) && RootOf(output) == output);
    }

    /// <summary>
    /// The int8 channels-last form [N][H][W][CP] of convolution <paramref name="n"/>'s input: written by its producer or an earlier reader,
    /// else staged here from the f32 codes (<c>conv_int8_stage</c>; kept for the value's other int8 readers). Space-to-depth
    /// (<see cref="Int8SpaceToDepth"/>, #1790): [N][H/2][W/2][4·CP].
    /// </summary>
    private TensorRef ConvInt8Input(Node n, long cp)
    {
        var value = n.Inputs[0];
        if (_int8Staged.TryGetValue(value, out var staged))
        {
            return staged;
        }

        var x = Ref(value);
        bool s2d = Int8SpaceToDepth(value);
        long[] shape = s2d ? [x.Shape[0], x.Shape[2] / 2, x.Shape[3] / 2, 4 * cp] : [x.Shape[0], x.Shape[2], x.Shape[3], cp];
        TensorRef y;
        if (_int8ConvInputs.GetValueOrDefault(value)?.Count > 1)
        {
            y = RootScratch(DataType.I8, shape, x.Symbol, value);
            _int8Staged[value] = y;
        }
        else
        {
            y = Temp(DataType.I8, shape, x.Symbol);
        }

        long c = x.Shape[1];
        long pixels = x.Shape[2] * x.Shape[3];
        long items = pixels * (cp / 4);
        bool cuda = _compiler.CompilesCuda(_opt.Target);
        string suffix = cuda ? "ull" : "";
        var macros = Macros(("KERNEL_CONV_INT8_STAGE", 1), ("C", c), ("CP", cp), ("H", x.Shape[2]), ("W", x.Shape[3]),
            ("XS_N", x.Strides[0] + suffix), ("XS_C", x.Strides[1] + suffix), ("XS_H", x.Strides[2] + suffix), ("XS_W", x.Strides[3] + suffix), ("S2D", s2d));
        var kernel = cuda
            ? _compiler.CompileCuda("conv_int8.cu", "", "conv_int8_stage", 256, 0, _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken)
            : Lib("conv_int8.slang", "conv_int8_stage", macros);
        var source = x;
        Emit($"conv {n.Output.Name} stage int8 channels-last", [n], [Always(kernel, b => new Grid(Grid.Div(Rows(b, source) * items, 256)))],
            [Pointer(x), Pointer(y), CountArg(x, pixels), CountArg(x, items)], [x], [y]);
        return y;
    }

    /// <summary>
    /// The int8 weights of int8 convolution weight <paramref name="weight"/> ([O, C, KH, KW], rows int8 codes times one scale): [O][KP]
    /// codes tap-major (k = tap · CP + channel; zero codes for the padding channels and past the taps, KP a multiple of
    /// <see cref="ConvInt8StepK"/>) and the f32 row scales [O], both derived on the host when uploaded. Space-to-depth (#1790,
    /// <see cref="ConvInt8GeometryOf"/>): k = (block tap · 4 + dy · 2 + dx) · CP + channel of the original tap (kh, kw) = (2 · a + dy − f,
    /// 2 · b + dx − f), zero where that lies outside the kernel.
    /// </summary>
    private (TensorRef Codes, TensorRef Scales) ConvInt8Weights(Value weight, ConvInt8Geometry g)
    {
        if (_convInt8Weights.TryGetValue(weight, out var cached))
        {
            return cached;
        }

        long rows = weight.Shape[0].Fixed;
        long channels = weight.Shape[1].Fixed;
        long kw = weight.Shape[3].Fixed;
        long taps = weight.Shape[2].Fixed * kw;
        long kp = g.Kp;
        long cp = g.SpaceToDepth ? g.Cp / 4 : g.Cp;
        var codes = new Lazy<(sbyte[] Codes, float[] Scales)>(() => QuantizedProducts.ConvCodes(weight)
            ?? throw new InvalidOperationException($"Conv weight {weight.Name} carries {StandardOps.Int8CodesAttribute} but its rows are not int8 codes times one scale."));
        byte[] TapMajor()
        {
            var (values, _) = codes.Value;
            var bytes = new byte[rows * kp];
            for (long o = 0; o < rows; o++)
            {
                for (long c = 0; c < channels; c++)
                {
                    for (long t = 0; t < taps; t++)
                    {
                        long k = t * cp + c;
                        if (g.SpaceToDepth)
                        {
                            long rh = t / kw + g.FrontRows, rw = t % kw + g.FrontColumns;
                            k = (((rh / 2) * g.Kw + rw / 2) * 4 + (rh % 2) * 2 + rw % 2) * cp + c;
                        }

                        bytes[o * kp + k] = (byte)values[(o * channels + c) * taps + t];
                    }
                }
            }

            return bytes;
        }

        byte[] Scales() => MemoryMarshal.AsBytes(codes.Value.Scales.AsSpan()).ToArray();
        WeightInfo Create(string suffix, DataType type, Shape shape, Func<byte[]> produce)
            => new() { Name = $"{weight.Name}:{suffix}", Type = type, Shape = shape, Source = new TransientWeightSource(type.ByteSize(shape.Elements()), produce) };

        WeightInfo Cached(string suffix, DataType type, Shape shape, Func<byte[]> produce)
            => weight.Kind == ValueKind.Weight ? DerivedWeightCache.Get(weight.Weight!, (suffix, rows, cp, kp), () => Create(suffix, type, shape, produce)) : Create(suffix, type, shape, produce);

        var codeInfo = Cached(g.SpaceToDepth ? $"int8:s2d{g.FrontRows}{g.FrontColumns}" : "int8:tap-major", DataType.I8, new Shape(rows, kp), TapMajor);
        var scaleInfo = Cached("int8:scales", DataType.F32, new Shape(rows), Scales);
        var codeRef = new TensorRef(NewBuffer(BufferKind.Weight, codeInfo.Name, codeInfo.ByteSize, w: codeInfo), 0, DataType.I8, [rows, kp], [kp, 1], null);
        var scaleRef = new TensorRef(NewBuffer(BufferKind.Weight, scaleInfo.Name, scaleInfo.ByteSize, w: scaleInfo), 0, DataType.F32, [rows], [1], null);
        _convInt8Weights[weight] = (codeRef, scaleRef);
        return (codeRef, scaleRef);
    }

    /// <summary>
    /// A launch configuration of <c>conv_int8.cu</c>: the warp grid (WARPS_M x WARPS_N warps of 32 pixels x 32 channels: 4 x 2 = 128 x 64,
    /// 2 x 4 = 64 x 128, 2 x 2 = 64 x 64), the K split, the steps per split and the reduction values per step (<c>CI8_BK</c>: 64, or 128 on
    /// CUDA, #1724; <c>conv_int8.slang</c> always takes 64).
    /// </summary>
    private readonly record struct ConvInt8Config(int WarpsM, int WarpsN, int Split, int StepsPerSplit, int StepK = ConvInt8StepK)
    {
        /// <summary>
        /// <c>cp.async</c> stages of <c>conv_int8.cu</c> (<c>CI8_STAGES</c>): three, so the 8-warp tiles fit twice per SM with 64-value
        /// steps (RTX 4090, ResNet-18 b8 3x3 64→64: 12.8 µs with four stages, 10.2 with three; 2 to 8 stages are otherwise alike, #1724).
        /// </summary>
        public const int Stages = 3;

        /// <summary>Output pixels per tile.</summary>
        public int TileRows => WarpsM * 32;

        /// <summary>Output channels per tile.</summary>
        public int TileColumns => WarpsN * 32;

        /// <summary>Threads per block.</summary>
        public int Threads => WarpsM * WarpsN * 32;

        /// <summary>Dynamic shared memory: <see cref="Stages"/> stages of (pixels + channels) rows of StepK + 16 bytes.</summary>
        public int SharedBytes => Stages * (TileRows + TileColumns) * (StepK + 16);
    }

    /// <summary>
    /// The configuration of an int8 convolution with <paramref name="pixels"/> output pixels, <paramref name="o"/> channels and
    /// <paramref name="steps"/> K steps (RTX 5090, ResNet-18 QDQ shapes at batch 1 / 8 / 32 in a stand-alone harness, #1709): 8-warp tiles
    /// (128 pixels x 64 channels; 64 x 128 from 256 channels) where they make at least half as many blocks as the GPU has SMs, else 4-warp
    /// tiles of 64 x 64 with a K split towards two blocks per three SMs (at most 8 ways, at least 6 steps each; the splits' int32 partial
    /// sums cost about as much as an idle third of the SMs, so smaller splits measured best). <c>conv_int8.slang</c> (#1723) takes the same tiles
    /// (2 x 2 fragments of 16 x 16 per subgroup) with at least 12 steps per split (its cross-workgroup hand-off costs more: ResNet-18 QDQ
    /// batch 1 on an RTX 4090 0.217 → 0.203 ms against 6, unchanged at batch 8 / 32) and no split without cross-workgroup fences.
    /// </summary>
    private ConvInt8Config ChooseConvInt8(long pixels, long o, long steps)
    {
        var cfg = ChooseConvInt8Tiles(pixels, o, steps);
        if (!_compiler.CompilesCuda(_opt.Target) || steps % 2 != 0 || steps < (DiagnosticSwitches.ConvInt8WideMinSteps ?? ConvInt8WideMinSteps))
        {
            return cfg;
        }

        // conv_int8.cu takes 128 values per K step where KP is a multiple of 128 (#1724, RTX 4090, ResNet-18 QDQ in the harness: half the
        // barriers and waits per value; 3x3 128→128 at batch 8 10.3 → 8.6 µs, 256→256 12.2 → 9.3, 512→512 split in two 13.5 → 11.3). The
        // split keeps its number of ways. Not for short reductions (ConvInt8WideMinSteps, #1790).
        long wide = steps / 2;
        long perSplit = (wide + cfg.Split - 1) / cfg.Split;
        var deep = new ConvInt8Config(cfg.WarpsM, cfg.WarpsN, (int)((wide + perSplit - 1) / perSplit), (int)perSplit, 2 * ConvInt8StepK);
        return deep.SharedBytes <= _opt.MaxSharedMemory ? deep : cfg;
    }

    /// <summary>The tiles and the K split of <see cref="ChooseConvInt8"/> in 64-value steps.</summary>
    private ConvInt8Config ChooseConvInt8Tiles(long pixels, long o, long steps)
    {
        long units = Math.Max(1, _opt.ComputeUnits > 0 ? _opt.ComputeUnits : 64);
        var wide = o >= 256 ? new ConvInt8Config(2, 4, 1, (int)steps) : new ConvInt8Config(4, 2, 1, (int)steps);
        if (Grid.Div(pixels, wide.TileRows) * Grid.Div(o, wide.TileColumns) * 2 >= units)
        {
            return wide;
        }

        // conv_int8.slang's split hands its partial tiles across workgroups (#1723): only where the target has those fences.
        if (!_compiler.CompilesCuda(_opt.Target) && !_opt.CrossWorkgroupFences)
        {
            return new ConvInt8Config(2, 2, 1, (int)steps);
        }

        long blocks = Grid.Div(pixels, 64) * Grid.Div(o, 64);
        long split = Math.Clamp(Math.Min((2 * units / 3 + blocks / 2) / blocks, steps / (_compiler.CompilesCuda(_opt.Target) ? 6 : 12)), 1, 8);
        long perSplit = (steps + split - 1) / split;
        return new ConvInt8Config(2, 2, (int)((steps + perSplit - 1) / perSplit), (int)perSplit);
    }

    /// <summary>
    /// The store epilogue of <paramref name="fused"/> over int8 convolution <paramref name="conv"/>'s output (<c>CI8_EPI</c> over
    /// <c>CI8_EPI_FIELDS</c>): the source before the kernel file, the tensors it reads and its float scalars; other operands per output
    /// channel or residuals of the output's shape (dense [N, O, HO, WO]); null for an operation without a CUDA form. CUDA C++ for
    /// <c>conv_int8.cu</c> (the dense int8 MMA GEMM's expressions, <see cref="NativeMmqEpilogueExpression"/>; one-element constants are
    /// float kernel arguments after the batch count, <see cref="EpilogueScalars"/>, <c>CI8_EPI_SCALARS</c>, #1740: convolutions differing
    /// only in their scales share one kernel), else Slang for <c>conv_int8.slang</c> (the elementwise launch's expressions, <see cref="OpExpr"/>,
    /// one-element constants as literals). With <paramref name="pool"/> (CUDA) also its group over the pool's output as <c>CI8_POOL_EPI</c>
    /// (always with the codes argument), whose operands and scalars follow the convolution's.
    /// </summary>
    private (string Source, TensorRef[] Args, KernelArg[] Scalars)? ConvInt8EpilogueSource(Node conv, ConvEpilogue? fused, ConvInt8Pool? pool = null)
    {
        bool cuda = _compiler.CompilesCuda(_opt.Target);
        var args = new List<TensorRef>();
        var scalars = new EpilogueScalars();
        var functions = new StringBuilder();
        var macros = new StringBuilder();

        // One epilogue function over input value `input` (the local m0) of shape `shape`; its tensor operands join args (fields e0, e1, ...).
        bool Function(string function, string macro, Value input, ConvEpilogue e, Shape shape, bool codesParameter)
        {
            if (e.Group.Any(node => !s_nativeMmqEpilogueOps.Contains(node.Op.Name)))
            {
                return false;
            }

            var name = new Dictionary<Value, string> { [input] = "m0" };
            var inGroup = e.Group.Select(n => n.Output).ToHashSet();
            var reads = new List<string>();
            var parameters = new List<string>();
            foreach (var v in e.Group.SelectMany(n => n.Inputs).Where(v => v != input && !inGroup.Contains(v)).Distinct())
            {
                if (EpilogueLiteral(v) is { } literal)
                {
                    name[v] = cuda ? scalars.Of(v) : literal;
                    continue;
                }

                int kind = ConvEpilogueArgKind(v, shape);
                if (kind < 0)
                {
                    return false;
                }

                name[v] = "a" + args.Count;
                parameters.Add($", float a{args.Count}");
                // A residual that dequantizes int8 codes with a channels-last form (#1924): the code times the scale, rounded once as the
                // producer's Mul was (__fmul_rn: never contracted into the Add after it); rcl is the store's channels-last index.
                if (cuda && macro == "CI8_EPI" && kind == 2 && _int8Residuals.TryGetValue(v, out var residual))
                {
                    if (_int8Staged.TryGetValue(residual.Codes, out var codes8))
                    {
                        reads.Add(residual.Scale is { } scale ? $"__fmul_rn((float)p.e{args.Count}[rcl], p.{scalars.Of(scale)})" : $"(float)p.e{args.Count}[rcl]");
                        args.Add(codes8);
                        continue;
                    }

                    if (_int8ResidualF32.ContainsKey(v))
                    {
                        throw new InvalidOperationException($"conv {conv.Output.Name}: the residual {v.Name} is not stored and its codes {residual.Codes.Name} have no int8 channels-last form.");
                    }
                }

                reads.Add(kind switch
                {
                    0 => $"p.e{args.Count}[0]",
                    1 => $"p.e{args.Count}[o]",
                    _ => $"p.e{args.Count}[r]",
                });
                args.Add(AsDenseF32(Ref(v), "conv-epilogue"));
            }

            var body = new StringBuilder();
            foreach (var node in e.Group)
            {
                var local = "v" + name.Count;
                string expression = cuda ? NativeMmqEpilogueExpression(node, name, scalars) : OpExpr(node, [.. node.Inputs.Select(i => name[i])]);
                body.AppendLine(CultureInfo.InvariantCulture, $"    float {local} = {expression};");
                name[node.Output] = local;
            }

            // The scalar parameters are all of the source's scalars (known once every function is written): {SCALARS} below.
            string codesParam = !codesParameter ? "" : cuda ? ", float& codes" : ", out float codes";
            string qualifiers = cuda ? "static __device__ __forceinline__ " : "";
            functions.AppendLine(CultureInfo.InvariantCulture, $"{qualifiers}float {function}(float m0{string.Concat(parameters)}{{SCALARS}}{codesParam})");
            functions.AppendLine("{");
            functions.Append(body);
            if (codesParameter)
            {
                functions.AppendLine(CultureInfo.InvariantCulture, $"    codes = {name[e.Codes ?? e.Output]};");
            }

            functions.AppendLine(CultureInfo.InvariantCulture, $"    return {name[e.Output]};");
            functions.AppendLine("}");
            string readList = string.Concat(reads.Select(r => ", " + r));
            string define = codesParameter
                ? $"#define {macro}(v, o, r, c) {function}(v{readList}{{READS}}, c)"
                : $"#define {macro}(v, o, r) {function}(v{readList}{{READS}})";
            macros.AppendLine(define);
            return true;
        }

        if (fused is not null && !Function("sl_ci8_epi", "CI8_EPI", conv.Output, fused, conv.Output.Shape, fused.Codes is not null))
        {
            return null;
        }

        if (pool is not null && !Function("sl_ci8_pool_epi", "CI8_POOL_EPI", pool.Pool.Output, pool.Group, pool.Pool.Output.Shape, true))
        {
            return null;
        }

        var src = new StringBuilder();
        src.Append(cuda ? NativeMmqEpilogueHelpers : "#include \"math_ext.slang\"\n");
        src.AppendLine(CultureInfo.InvariantCulture, $"#define CI8_EPI_FIELDS {string.Concat(args.Select((a, i) => !cuda ? $"float* e{i}; " : a.Type == DataType.I8 ? $"const signed char* e{i}; " : $"const float* e{i}; "))}");
        if (cuda)
        {
            src.AppendLine(CultureInfo.InvariantCulture, $"#define CI8_EPI_SCALARS {scalars.Fields}");
        }

        src.Append(functions.Replace("{SCALARS}", scalars.Parameters));
        if (fused?.Codes is not null)
        {
            src.AppendLine("#define CI8_EPI_CODES 1");
        }

        src.Append(macros.Replace("{READS}", scalars.Reads));
        return (src.ToString(), [.. args], scalars.Args);
    }

    /// <summary>
    /// Lowers int8 convolution <paramref name="n"/> (<see cref="UseConvInt8"/>) through <c>conv_int8.cu</c> (Vulkan: <c>conv_int8.slang</c>),
    /// with <paramref name="fused"/>'s group in its store; false (nothing emitted) when the group has no CUDA form (the caller then takes
    /// the float kernels without it... which the fusion prevents: <see cref="ConvInt8EpilogueFits"/>).
    /// </summary>
    private bool LowerConvInt8(Node n, ConvEpilogue? fused)
        => fused?.Codes is not null ? LowerConvInt8WithCodes(n, fused) : LowerConvInt8Launch(n, fused);

    /// <summary>
    /// Lowers int8 convolution <paramref name="n"/> with a group that also materializes codes for int8 convolutions (<see cref="ConvEpilogue.Codes"/>,
    /// #1722): for the batches whose configuration does not split K (<see cref="ChooseConvInt8"/>) one launch with the group in its store,
    /// for the others the convolution alone and the group as its own launch (<see cref="LowerElementwise"/> with the codes), which writes the
    /// same int8 tensor. A split's last block runs the store for its whole tile after the other slices arrive, so the group's residual reads
    /// and f32 store lengthen the convolution's tail by more than the separate launch costs (ResNet-18 QDQ batch 1, RTX 4090: 128→128 3x3
    /// 9.2 → 14.1 µs with the group, 3.1 µs on its own; Vulkan's <c>conv_int8.slang</c> the same: ResNet-18 QDQ batch 1 0.203 → 0.198 ms, #1723).
    /// </summary>
    private bool LowerConvInt8WithCodes(Node n, ConvEpilogue fused)
    {
        var output = n.Output;
        string? symbol = output.Shape[0].IsSymbolic ? output.Shape[0].Symbol : null;
        long first = symbol is null ? output.Shape[0].Fixed : 1;
        long last = symbol is null ? first : Bound(Dim.Sym(symbol));
        bool Folds(long batch) => ConvInt8FoldsCodes(n, batch);
        bool any = false, all = true;
        for (long b = first; b <= last; b++)
        {
            bool folds = Folds(b);
            any |= folds;
            all &= folds;
        }

        if (all)
        {
            return LowerConvInt8Launch(n, fused);
        }

        var outer = _launchCondition;
        long fixedBatch = first;
        Func<Bindings, bool> folded = b => Folds(symbol is null ? fixedBatch : b[symbol]);
        try
        {
            if (any)
            {
                _launchCondition = b => (outer?.Invoke(b) ?? true) && folded(b);
                if (!LowerConvInt8Launch(n, fused))
                {
                    return false;
                }

                _launchCondition = b => (outer?.Invoke(b) ?? true) && !folded(b);
            }

            LowerConvInt8Launch(n, null);
            LowerElementwise(fused.Group, [fused.Output], int8Codes: fused.Codes);
            return true;
        }
        finally
        {
            _launchCondition = outer;
        }
    }

    /// <summary>
    /// One launch of <see cref="LowerConvInt8"/>: the convolution with <paramref name="fused"/> in its store, or alone; with
    /// <paramref name="pool"/> also that max pool and its group (<see cref="LowerConvInt8Pooled"/>, #1904).
    /// </summary>
    private bool LowerConvInt8Launch(Node n, ConvEpilogue? fused, ConvInt8Pool? pool = null)
    {
        if (pool is not null)
        {
            return pool.Group.Codes is null
                ? LowerConvInt8Pooled(n, fused, pool, true, false)
                : LowerInt8ResidualProducer(pool.Group.Output, (storeY, again) => LowerConvInt8Pooled(n, fused, pool, storeY, again));
        }

        // A group whose f32 output only residual epilogues read as codes (#1924) is stored only for the batches that need it.
        return fused?.Codes is null
            ? LowerConvInt8Store(n, fused, true, false)
            : LowerInt8ResidualProducer(fused.Output, (storeY, again) => LowerConvInt8Store(n, fused, storeY, again));
    }

    /// <summary>
    /// The launch of <see cref="LowerConvInt8Launch"/> without a pool; with <paramref name="storeY"/> false a group with codes stores only
    /// them (<see cref="_int8ResidualF32"/>, #1924), <paramref name="again"/>: the codes' int8 form was registered by this node's other launch.
    /// </summary>
    private bool LowerConvInt8Store(Node n, ConvEpilogue? fused, bool storeY, bool again)
    {
        var epilogue = fused is null ? null : ConvInt8EpilogueSource(n, fused);
        if (fused is not null && epilogue is null)
        {
            return false;
        }

        var w = n.Inputs[1];
        long[] st = n.Attributes.Get("strides", new long[] { 1, 1 });
        long o = w.Shape[0].Fixed, c = w.Shape[1].Fixed, kh = w.Shape[2].Fixed, kw = w.Shape[3].Fixed;
        var g = ConvInt8GeometryOf(n);
        long kp = g.Kp;
        long steps = kp / ConvInt8StepK;
        var (codes, scales) = ConvInt8Weights(w, g);
        var x = ConvInt8Input(n, ConvInt8Channels(c).Channels);
        TensorRef? bias = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "conv-bias") : null;
        var outputValue = fused?.Output ?? n.Output;
        var y = Produce(outputValue);
        long ho = y.Shape[2], wo = y.Shape[3], hwo = ho * wo;
        // A group's codes (#1722): only their int8 channels-last form, beside y.
        var int8Out = fused?.Codes is { } codesValue
            ? again && _int8Staged.TryGetValue(codesValue, out var registered) ? (registered, !storeY)
                : Int8OutputFor(codesValue, y, o) is { } co ? co with { Only = !storeY }
                : throw new InvalidOperationException($"conv {n.Output.Name}: the int8 form of {codesValue.Name} cannot be stored by the convolution.")
            : Int8OutputFor(outputValue, y, o);
        long bound = y.Symbol is null ? y.Shape[0] : Bound(Dim.Sym(y.Symbol));
        Func<long, ConvInt8Config> choose = batch => ChooseConvInt8(batch * hwo, o, steps);

        // Split-K partial slices and arrival counters, sized for the largest batch that splits: [split][M][O] int32 on CUDA, whole tiles
        // [split][tiles][BN * BM] on Vulkan.
        bool cuda = _compiler.CompilesCuda(_opt.Target);
        long partBytes = 16, tiles = 1;
        for (long b = y.Symbol is null ? bound : 1; b <= bound; b++)
        {
            var cfg = choose(b);
            if (cfg.Split > 1)
            {
                long tileCount = Grid.Div(b * hwo, cfg.TileRows) * Grid.Div(o, cfg.TileColumns);
                partBytes = Math.Max(partBytes, cuda ? cfg.Split * b * hwo * o * 4 : cfg.Split * tileCount * cfg.TileRows * cfg.TileColumns * 4);
                tiles = Math.Max(tiles, tileCount);
            }
        }

        bool anySplit = partBytes > 16;
        TensorRef? part = null, arrivals = null;
        if (anySplit)
        {
            var buffer = SplitScratch(partBytes);
            part = new TensorRef(buffer, 0, DataType.I32, [partBytes / 4], [1], null);
            arrivals = SplitArrivals(tiles);
        }

        var common = new List<(string, object)>
        {
            ("C", g.C), ("CP", g.Cp), ("CHUNK", g.Chunk), ("H", x.Shape[1]), ("W", x.Shape[2]), ("O", o), ("HO", ho), ("WO", wo), ("KH", g.Kh), ("KW", g.Kw),
            ("SH", g.Sh), ("SW", g.Sw), ("PH", g.Ph), ("PW", g.Pw), ("DH", g.Dh), ("DW", g.Dw), ("KP", kp), ("FM", 2), ("FN", 4),
            ("HAS_BIAS", bias is not null), ("CI8_Y", int8Out is not { Only: true }), ("CI8_Y8", int8Out is not null),
        };
        if (ConvOutputGap(y) is var gap and > 0)
        {
            common.Add(("Y_GAP", gap));
        }

        string prefix = epilogue?.Source ?? "";
        var variants = ChooseVariants(y.Symbol, bound, choose, cfg =>
        {
            var macros = Macros([.. common, ("WARPS_M", cfg.WarpsM), ("WARPS_N", cfg.WarpsN), ("SPLIT", cfg.Split), ("KPS", cfg.StepsPerSplit)]);
            CompiledKernel kernel;
            if (cuda)
            {
                macros["CI8_BK"] = cfg.StepK.ToString(CultureInfo.InvariantCulture);
                macros["CI8_STAGES"] = ConvInt8Config.Stages.ToString(CultureInfo.InvariantCulture);
                if (DiagnosticSwitches.ConvInt8WeightsL1)
                {
                    macros["CI8_B_CA"] = "1";
                }

                kernel = _compiler.CompileCuda("conv_int8.cu", prefix, "conv_int8", cfg.Threads, cfg.SharedBytes, _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
            }
            else
            {
                if (cfg.Split > 1)
                {
                    AddCrossWorkgroupMacros(macros);
                }

                kernel = _compiler.Compile("conv_int8_epi.slang", prefix + "#include \"conv_int8.slang\"\n", "conv_int8", _opt.Target, macros, _opt.Cache,
                    cancellationToken: _opt.Compile.CancellationToken);
            }

            return (kernel, batch => new Grid(Grid.Div(batch * hwo, cfg.TileRows), Grid.Div(o, cfg.TileColumns), (uint)cfg.Split));
        });

        var epilogueArgs = epilogue?.Args ?? [];
        Node[] nodes = fused is null ? [n] : [n, .. fused.Group];
        string label = $"conv {n.Output.Name} [{c}→{o} {kh}x{kw} s{st[0]} g1]{(fused is null ? "" : $" fused[{string.Join(",", fused.Group.Select(u => u.Op.Name))}]")} int8{(g.SpaceToDepth ? " s2d" : "")}"
                       + (fused?.Codes is not null ? int8Out is { Only: true } ? " int8 codes out only" : " +int8 codes out"
                           : int8Out is { Only: true } ? " int8 out only" : int8Out is not null ? " +int8 out" : "")
                       + ResidualCodesLabel(epilogue?.Args);
        var writes = new List<TensorRef>();
        if (int8Out is not { Only: true })
        {
            writes.Add(y);
        }

        if (int8Out is { } io)
        {
            writes.Add(io.X);
        }

        if (part is { } pw)
        {
            writes.AddRange([pw, arrivals!]);
        }

        Emit(label, nodes, variants,
            [Pointer(x), Pointer(codes), Pointer(scales), Pointer(bias ?? scales), Pointer(y), Pointer(part ?? scales), Pointer(arrivals ?? scales),
                Pointer(int8Out?.X ?? x), .. epilogueArgs.Select(t => (KernelArg)Pointer(t)), TokenArg(y), .. epilogue?.Scalars ?? []],
            [x, codes, scales, .. bias is { } br ? [br] : Array.Empty<TensorRef>(), .. epilogueArgs], [.. writes]);
        return true;
    }

    /// <summary>
    /// Lowers int8 convolution <paramref name="n"/> with <paramref name="fused"/> (its codes) and the max pool <paramref name="pool"/> over
    /// those codes with the pool's group in its store (<c>conv_int8.cu</c>'s <c>CI8_POOL</c>, #1904; PlanConvPools): each block computes the
    /// conv pixels under a block of pooled pixels (<see cref="ConvInt8Pool.BlockRows"/> x <see cref="ConvInt8Pool.BlockColumns"/>, the
    /// windows' overlap twice), stores only the pool group's f32 output (if any) and the int8 channels-last codes its int8 readers take.
    /// Every batch takes this launch (64-value steps, no K split). The codes are the same as the separate launches': the conv's epilogue,
    /// the largest code of each window (#1735) and the group's expressions as every int8 conv store writes them.
    /// </summary>
    private bool LowerConvInt8Pooled(Node n, ConvEpilogue? fused, ConvInt8Pool pool, bool storeY, bool again)
    {
        var epilogue = ConvInt8EpilogueSource(n, fused, pool);
        if (epilogue is null)
        {
            return false;
        }

        var w = n.Inputs[1];
        long[] st = n.Attributes.Get("strides", new long[] { 1, 1 });
        long o = w.Shape[0].Fixed, c = w.Shape[1].Fixed, kh = w.Shape[2].Fixed, kw = w.Shape[3].Fixed;
        var g = ConvInt8GeometryOf(n);
        long kp = g.Kp;
        long steps = kp / ConvInt8StepK;
        var (codes, scales) = ConvInt8Weights(w, g);
        var x = ConvInt8Input(n, ConvInt8Channels(c).Channels);
        TensorRef? bias = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "conv-bias") : null;
        long ho = n.Output.Shape[2].Fixed, wo = n.Output.Shape[3].Fixed;

        var pa = pool.Pool.Attributes;
        long[] kernel = pa.Get<long[]>("kernel");
        long[] pst = pa.Get("strides", new long[] { 1, 1 });
        long[] ppd = pa.Get("pads", new long[] { 0, 0, 0, 0 });
        var pooledShape = pool.Pool.Output.Shape;
        long pho = pooledShape[2].Fixed, pwo = pooledShape[3].Fixed;
        long tilesY = Grid.Div(pho, pool.BlockRows), tilesX = Grid.Div(pwo, pool.BlockColumns);

        // The pooled codes for their int8 readers, and the group's f32 output (none where the codes are the group's only output).
        // Without storeY (#1924: residual epilogues read the codes instead) only the codes.
        var codesValue = pool.Group.Codes ?? pool.Group.Output;
        if (_int8Staged.ContainsKey(codesValue) && !again)
        {
            throw new InvalidOperationException($"conv {n.Output.Name}: the int8 form of {codesValue.Name} is already written.");
        }

        TensorRef? y = pool.Group.Codes is null || !storeY ? null : Produce(pool.Group.Output);
        if (y is not null && ConvOutputGap(y) != 0)
        {
            throw new InvalidOperationException($"conv {n.Output.Name}: the pooled output {pool.Group.Output.Name} is not dense.");
        }

        string? symbol = codesValue.Shape[0].IsSymbolic ? codesValue.Shape[0].Symbol : null;
        if (!_int8Staged.TryGetValue(codesValue, out var y8))
        {
            var bounds = BoundShape(codesValue.Shape);
            y8 = RootScratch(DataType.I8, [bounds[0], pho, pwo, o], symbol, codesValue);
            _int8Staged[codesValue] = y8;
        }

        var cfg = new ConvInt8Config(pool.WarpsM, 2, 1, (int)steps);
        var macros = Macros(("C", g.C), ("CP", g.Cp), ("CHUNK", g.Chunk), ("H", x.Shape[1]), ("W", x.Shape[2]), ("O", o), ("HO", ho), ("WO", wo),
            ("KH", g.Kh), ("KW", g.Kw), ("SH", g.Sh), ("SW", g.Sw), ("PH", g.Ph), ("PW", g.Pw), ("DH", g.Dh), ("DW", g.Dw), ("KP", kp), ("FM", 2), ("FN", 4),
            ("HAS_BIAS", bias is not null), ("CI8_Y", 0), ("CI8_Y8", 1), ("WARPS_M", cfg.WarpsM), ("WARPS_N", cfg.WarpsN), ("SPLIT", 1), ("KPS", steps),
            ("CI8_BK", cfg.StepK), ("CI8_STAGES", ConvInt8PoolStages), ("CI8_POOL", 1), ("CI8_POOL_Y", y is not null),
            ("PKH", kernel[0]), ("PKW", kernel[1]), ("PSH", pst[0]), ("PSW", pst[1]), ("PPH", ppd[0]), ("PPW", ppd[1]), ("PHO", pho), ("PWO", pwo),
            ("PBH", pool.BlockRows), ("PBW", pool.BlockColumns), ("PTY", tilesY), ("PTX", tilesX));
        if (DiagnosticSwitches.ConvInt8WeightsL1)
        {
            macros["CI8_B_CA"] = "1";
        }

        var kernelCode = _compiler.CompileCuda("conv_int8.cu", epilogue.Value.Source, "conv_int8", cfg.Threads, ConvInt8PoolSharedBytes(cfg.WarpsM), _opt.Target, macros, _opt.Cache, null,
            _opt.Compile.CancellationToken);
        var sizeRef = y ?? y8;
        long columns = Grid.Div(o, cfg.TileColumns);
        Node[] nodes = [n, .. fused?.Group ?? [], pool.Pool, .. pool.Group.Group];
        string label = $"conv {n.Output.Name} [{c}→{o} {kh}x{kw} s{st[0]} g1]{(fused is null ? "" : $" fused[{string.Join(",", fused.Group.Select(u => u.Op.Name))}]")} int8{(g.SpaceToDepth ? " s2d" : "")}"
                       + $" +pool {kernel[0]}x{kernel[1]} s{pst[0]} fused[{string.Join(",", pool.Group.Group.Select(g => g.Op.Name))}] {pool.BlockRows}x{pool.BlockColumns}"
                       + (y is null ? " int8 out only" : " +int8 codes out") + ResidualCodesLabel(epilogue.Value.Args);
        TensorRef[] writes = y is null ? [y8] : [y, y8];
        var epilogueArgs = epilogue.Value.Args;
        Emit(label, nodes, [Always(kernelCode, b => new Grid((uint)(Rows(b, sizeRef) * tilesY * tilesX), (uint)columns, 1))],
            [Pointer(x), Pointer(codes), Pointer(scales), Pointer(bias ?? scales), Pointer(y ?? y8), Pointer(scales), Pointer(scales), Pointer(y8),
                .. epilogueArgs.Select(t => (KernelArg)Pointer(t)), TokenArg(sizeRef), .. epilogue.Value.Scalars],
            [x, codes, scales, .. bias is { } br ? [br] : Array.Empty<TensorRef>(), .. epilogueArgs], writes);
        return true;
    }

    /// <summary>
    /// True when <paramref name="codes"/>, a value of the elementwise group <paramref name="group"/> that int8 convolution <paramref name="conv"/>
    /// would take as its store epilogue, can be stored by that convolution in its int8 channels-last form only (<see cref="LoweringUnit.ConvCodes"/>,
    /// #1722): int8 codes (<see cref="QuantizedProducts.IsInt8"/>) of the output's shape, not a segment output, read outside the group only as
    /// x by int8 convolutions, and O a multiple of 16 (<see cref="Int8OutputFor"/>).
    /// </summary>
    private bool IsConvInt8StoredCodes(Node conv, Value codes, HashSet<Node> group, Dictionary<Value, List<Node>> consumers)
    {
        var shape = conv.Output.Shape;
        return DiagnosticSwitches.ConvInt8Producers && DiagnosticSwitches.ConvInt8Codes && !_segmentOutputs.Contains(codes) && codes.Shape.Equals(shape) && QuantizedProducts.IsInt8(codes)
               && shape[1] is { IsSymbolic: false } o && o.Fixed % 16 == 0 && !shape.Dims.Skip(1).Any(d => d.IsSymbolic)
               && consumers.TryGetValue(codes, out var readers)
               && readers.Where(r => !group.Contains(r)).All(r => UseConvInt8(r) && r.Inputs[0] == codes && r.Inputs.Skip(1).All(i => i != codes));
    }

    /// <summary>
    /// True when the elementwise group <paramref name="group"/> (its external operands <paramref name="external"/>, conv output
    /// <paramref name="shape"/>) can be int8 convolution <paramref name="conv"/>'s store epilogue: CUDA forms for every operation, every
    /// operand a one-element constant, a per-channel vector or a residual of the output's shape. Unlike the float kernels' epilogues
    /// (<see cref="MaxConvEpilogueArgs"/>) there is no limit on their number.
    /// </summary>
    private bool ConvInt8EpilogueFits(Node conv, List<Node> group, List<Value> external, Shape shape)
        => UseConvInt8(conv) && group.All(node => s_nativeMmqEpilogueOps.Contains(node.Op.Name))
           && external.Where(v => v != conv.Output).All(v => EpilogueLiteral(v) is not null || ConvEpilogueArgKind(v, shape) >= 0);
}
