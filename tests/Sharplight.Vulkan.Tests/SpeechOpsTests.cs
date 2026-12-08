using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>The time-major speech ops on the device against the CPU provider, over a symbolic time axis.</summary>
public sealed class SpeechOpsTests
{
    [Theory]
    [InlineData(6, 6, 4, 2, 1, 0, 1, true)]
    [InlineData(8, 8, 3, 2, 1, 1, 8, true)]
    [InlineData(4, 6, 20, 10, 5, 0, 1, false)]
    [InlineData(4, 4, 12, 6, 3, 0, 1, true)]
    // The GEMM + overlap-add form (#1869): matvec (2 rows), Metal's two-tile matvec_mma (9) and GEMM (33) row counts; Mimi's causal crop (0) and a centred one.
    [InlineData(128, 64, 8, 4, 0, 0, 1, true)]
    [InlineData(64, 32, 10, 5, 2, 0, 1, false)]
    [InlineData(256, 96, 12, 6, 3, 1, 1, true, true)]
    public void ConvTranspose1d_MatchesTheCpu(int channels, int outputs, int taps, int stride, int cropLeft, int outputPadding, int groups, bool bias, bool halfWeight = false)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels);
        var inputs = new List<Value> { x, tg.RandW("w", halfWeight ? DataType.F16 : DataType.F32, 0.4f, channels, outputs / groups, taps) };
        if (bias)
        {
            inputs.Add(tg.RandW("b", DataType.F32, 1f, outputs));
        }

        var attributes = Attributes.From(("stride", (long)stride), ("crop_left", (long)cropLeft), ("crop_right", (long)cropLeft), ("output_padding", (long)outputPadding), ("groups", (long)groups));
        tg.B.Output("y", tg.B.Emit1("ConvTranspose1d", inputs, attributes));
        var steps = new[] { 2, 9, 33 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * channels, 30 + i)))).ToList();
        // f16 kernels run on the f16-weight matmuls, whose few-row kernels round the activations to f16 (~1e-3 relative).
        double tolerance = halfWeight ? 3e-3 : 2e-4;
        Diff.Check("ConvTranspose1d", tg.B.Build(), steps, tolerance, halfWeight ? tolerance : 1e-4, maxTokens: 64, what: $"{channels}->{outputs} k{taps} s{stride}");
    }

    [Theory]
    [InlineData("nearest", 2, 1)]
    [InlineData("linear", 300, 1)]
    [InlineData("linear", 1, 300)]
    [InlineData("linear", 3, 2)]
    public void Interpolate1d_MatchesTheCpu(string mode, int up, int down)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, 3);
        tg.B.Output("y", tg.B.Emit1("Interpolate1d", [x], Attributes.From(("mode", mode), ("up", (long)up), ("down", (long)down))));
        var steps = new[] { 4, 7, 600 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * 3, 30 + i)))).ToList();
        Diff.Check("Interpolate1d", tg.B.Build(), steps, 1e-5, 1e-5, maxTokens: 600, what: $"{mode} {up}/{down}");
    }

    [Theory]
    [InlineData(8, false)]
    [InlineData(64, true)]
    [InlineData(300, false)]
    public void Lstm_MatchesTheCpu(int hidden, bool reverse)
    {
        Gpu.Require();
        var tg = new TG();
        var gates = tg.InF("g", TG.T, 4 * hidden);
        var w = tg.RandW("w", DataType.F32, 0.3f, 4 * hidden, hidden);
        tg.B.Output("y", tg.B.Emit1("Lstm", [gates, w], Attributes.From(("reverse", reverse))));
        var steps = new[] { 1, 11, 40 }.Select((t, i) => new Step(t, 0, (gates, Rnd.F((long)t * 4 * hidden, 30 + i)))).ToList();
        Diff.Check("Lstm", tg.B.Build(), steps, 5e-4, 1e-4, maxTokens: 64, what: $"h{hidden} reverse={reverse}");
    }

    /// <summary>Lstm with spans (#1015): one workgroup per packed sequence, each from a zero state.</summary>
    [Theory]
    [InlineData(16, false)]
    [InlineData(300, true)]
    public void Lstm_WithSpans_MatchesTheCpu(int hidden, bool reverse)
    {
        Gpu.Require();
        var tg = new TG();
        var gates = tg.InF("g", TG.T, 4 * hidden);
        var spans = tg.B.Input("spans", Models.InputRole.Other, DataType.I32, new Shape(Dim.Sym(Models.WellKnown.RunSymbol), 2));
        var w = tg.RandW("w", DataType.F32, 0.3f, 4 * hidden, hidden);
        tg.B.Output("y", tg.B.Emit1("Lstm", [gates, w, spans], Attributes.From(("reverse", reverse))));
        int[][] lengths = [[11], [5, 1, 12, 7, 15]];
        var steps = lengths.Select((l, i) =>
        {
            var spanData = l.SelectMany((n, s) => new[] { l.Take(s).Sum(), n }).ToArray();
            return new Step(l.Sum(), 0, (gates, Rnd.F((long)l.Sum() * 4 * hidden, 30 + i)), (spans, spanData))
            {
                Symbols = new Dictionary<string, long> { [Models.WellKnown.RunSymbol] = l.Length },
            };
        }).ToList();
        Diff.Check("Lstm", tg.B.Build(), steps, 5e-4, 1e-4, maxTokens: 64, what: $"spans h{hidden} reverse={reverse}");
    }

    /// <summary>
    /// Lstm with spans over more sequences than a GPU has SMs (#1894): on CUDA (and on NVIDIA Vulkan with f16 weights, #1921) the lowering
    /// picks the K split per launch, 2 up to one sequence per SM and 1 above, so one compiled model runs a few sequences and 300 (more than
    /// the 128-188 SMs of the RTX 4090 / 5090 / PRO 6000) with different kernels.
    /// </summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    public void Lstm_WithSpans_AcrossTheComputeUnits_MatchesTheCpu(string weights)
    {
        Gpu.Require();
        const int hidden = 96;
        var tg = new TG();
        var gates = tg.InF("g", TG.T, 4 * hidden);
        var spans = tg.B.Input("spans", Models.InputRole.Other, DataType.I32, new Shape(Dim.Sym(Models.WellKnown.RunSymbol), 2));
        var w = tg.RandW("w", weights == "f16" ? DataType.F16 : DataType.F32, 0.3f, 4 * hidden, hidden);
        tg.B.Output("y", tg.B.Emit1("Lstm", [gates, w, spans], Attributes.From(("reverse", true))));
        int[][] lengths = [[4, 9, 2], [.. Enumerable.Range(0, 300).Select(i => 1 + i % 3)], [6]];
        var steps = lengths.Select((l, i) =>
        {
            var spanData = l.SelectMany((n, s) => new[] { l.Take(s).Sum(), n }).ToArray();
            return new Step(l.Sum(), 0, (gates, Rnd.F((long)l.Sum() * 4 * hidden, 60 + i)), (spans, spanData))
            {
                Symbols = new Dictionary<string, long> { [Models.WellKnown.RunSymbol] = l.Length },
            };
        }).ToList();
        Diff.Check("Lstm", tg.B.Build(), steps, 5e-4, 1e-4, maxTokens: 640,
            what: $"spans h{hidden} {weights} {string.Join('/', lengths.Select(l => l.Length))} sequences");
    }

    /// <summary>
    /// The recurrent weight forms of the Lstm lowering (#1858; the kernel reads them transposed): a constant and a computed value (transposed by
    /// a copy kernel) against the CPU, and f16 / bf16 weights (transposed on the host; f16 is read as f16) against the CPU running the same
    /// values in f32; under <see cref="MatrixPrecision.Reduced"/> f32 weights become f16 (f16 tolerance).
    /// </summary>
    [Theory]
    [InlineData("reduced", 256)]
    [InlineData("constant", 37)]
    [InlineData("computed", 300)]
    [InlineData("f16", 64)]
    [InlineData("bf16", 300)]
    public void Lstm_RecurrentWeightForms_MatchTheCpu(string form, int hidden)
    {
        Gpu.Require();
        long n = 4L * hidden * hidden;
        var type = form switch { "f16" => DataType.F16, "bf16" => DataType.BF16, _ => DataType.F32 };
        byte[] bytes = Rnd.WeightBytes(type, n, 77, 0.3f);
        float[] values = type == DataType.F16
            ? [.. MemoryMarshal.Cast<byte, Half>(bytes).ToArray().Select(v => (float)v)]
            : type == DataType.BF16
                ? [.. MemoryMarshal.Cast<byte, ushort>(bytes).ToArray().Select(v => BitConverter.UInt32BitsToSingle((uint)v << 16))]
                : MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        (ComputeGraph Graph, Value Gates) Build(bool device)
        {
            var tg = new TG();
            var gates = tg.InF("g", TG.T, 4 * hidden);
            var w = form switch
            {
                "constant" => tg.Const("w", values, 4 * hidden, hidden),
                "computed" => tg.B.Emit1("Mul", [tg.WF("w", [.. values.Select(v => v * 0.5f)], 4 * hidden, hidden), tg.Const("two", [2f], 1)], null),
                _ => device ? tg.W("w", type, new Shape(4 * hidden, hidden), bytes) : tg.WF("w", values, 4 * hidden, hidden),
            };
            tg.B.Output("y", tg.B.Emit1("Lstm", [gates, w], Attributes.From(("reverse", form == "computed"))));
            return (tg.B.Build(), gates);
        }

        var (graph, gates) = Build(true);
        var steps = new[] { 1, 13 }.Select((t, i) => new Step(t, 0, (gates, Rnd.F((long)t * 4 * hidden, 50 + i)))).ToList();
        if (form == "reduced")
        {
            Diff.Check("Lstm", graph, steps, 3e-3, 3e-3, maxTokens: 64, what: $"{form} h{hidden}", precision: MatrixPrecision.Reduced);
            return;
        }

        if (type == DataType.F32)
        {
            Diff.Check("Lstm", graph, steps, 5e-4, 1e-4, maxTokens: 64, what: $"{form} h{hidden}");
            return;
        }

        var (cpuGraph, cpuGates) = Build(false);
        var device = Diff.RunVulkan(graph, steps);
        var cpu = Diff.RunCpu(cpuGraph, [.. steps.Select(s => s with { Inputs = [(cpuGates, s.Inputs[0].Data)] })]);
        for (int i = 0; i < steps.Count; i++)
        {
            Assert.Equal(cpu[i].Length, device[i].Length);
            for (int k = 0; k < cpu[i].Length; k++)
            {
                Assert.True(Math.Abs(cpu[i][k] - device[i][k]) <= 5e-4 + 1e-4 * Math.Abs(cpu[i][k]), $"{form} h{hidden} step {i} [{k}]: {device[i][k]} vs {cpu[i][k]}");
            }
        }
    }

    /// <summary>
    /// RelativeAttention (#1123): the tiled kernel (64-row blocks, 32-key steps, 16-dimension chunks) against the CPU over row counts below,
    /// at and across block edges, head sizes that do not fill a chunk and value heads that do not fill the 16 columns; with
    /// <paramref name="spans"/> each row sees a key range of its own (chunk-limited streaming attention), some empty.
    /// </summary>
    [Theory]
    [InlineData(2, 64, 64, false)]
    [InlineData(3, 20, 24, false)]
    [InlineData(1, 128, 128, false)]
    [InlineData(2, 40, 72, true)]
    public void RelativeAttention_MatchesTheCpu(int heads, int dim, int valueDim, bool spans)
    {
        Gpu.Require();
        var (graph, steps) = RelativeAttentionCase(heads, dim, valueDim, spans);
        Diff.Check("RelativeAttention", graph, steps, 2e-4, 2e-4, maxTokens: 160, what: $"h{heads} d{dim} dv{valueDim} spans={spans}");
    }

    /// <summary>
    /// RelativeAttention under fast matrix precision (#1481): on devices with Metal 4 tensor operations the single-f16-product kernel
    /// (<c>relattn-tm</c>, after its f16 copy launch), whose launch the test asserts there; f16 operands, so an f16 tolerance (the M6
    /// lands between 1e-4 and 5e-4). Row counts below, at and across the 64-row blocks, head sizes of one and several 16-wide steps,
    /// key ranges per row.
    /// </summary>
    [Theory]
    [InlineData(2, 64, 64, false)]
    [InlineData(1, 128, 128, false)]
    [InlineData(3, 48, 16, false)]
    [InlineData(2, 32, 48, true)]
    public void RelativeAttention_FastPrecisionMatchesTheCpu(int heads, int dim, int valueDim, bool spans)
    {
        Gpu.Require();
        var (graph, steps) = RelativeAttentionCase(heads, dim, valueDim, spans);
        IProfiledSegment? segment = null;
        Diff.Check("RelativeAttention", graph, steps, 1e-3, 1e-3, maxTokens: 160, what: $"fast h{heads} d{dim} dv{valueDim} spans={spans}",
            precision: MatrixPrecision.Fast, inspect: m =>
            {
                segment = m.Segments[0] as IProfiledSegment;
                if (segment is not null)
                {
                    segment.Profile = true;
                }
            });
        if (segment is not null && Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixTensorOps) && Sharplight.Shaders.DiagnosticSwitches.RelativeAttentionTensorOps)
        {
            var names = segment.ProfileData.Keys;
            Assert.True(names.Any(k => k.StartsWith("relattn-tm f16", StringComparison.Ordinal)) && names.Any(k => k.StartsWith("relattn-tm ", StringComparison.Ordinal) && !k.StartsWith("relattn-tm f16", StringComparison.Ordinal)),
                string.Join("; ", names));
        }
    }

    /// <summary>
    /// A conformer's relative-position self-attention block under fast precision (#1837): the q / k / v projections with their biases, qc / qp
    /// as q plus bias_u / bias_v and the position projection feed the tensor-operation RelativeAttention, whose producers then write its f16
    /// operands (the elementwise qc / qp, the split-K reductions or separate bias launches of k, v and the positions) instead of its conversion
    /// launches; matvec row counts (1) convert them. Rows 150 take the split GEMMs of 512-wide projections.
    /// </summary>
    /// <remarks>
    /// A single row of Q8_0 weights runs on the integer-dot matvec over q8_1-quantized activations on SPIR-V compiles
    /// (<see cref="CompileOptions.ExactSingleRowActivations"/>, under every matrix precision), so that step is bound by the 8-bit activations and
    /// not by f16: with one key the output is the v projection's row, whose 512 terms of |x| &lt;= 1 (a step of 1/127) times weights of up to
    /// 0.05 err by 1.3e-3 rms, 5.1e-3 at most over its 512 values (#2322: the same values on the M6 and on CI's M1 through MoltenVK, under
    /// Strict too; Metal, which keeps single rows on the f32 matvec, stays within 3.2e-4). A missing bias (up to 0.1) is still far off.
    /// </remarks>
    [Theory]
    [InlineData("q8_0")]
    [InlineData("f16")]
    public void RelativeAttentionBlock_FastPrecisionMatchesTheCpu(string weightType)
    {
        Gpu.Require();
        const int Heads = 4;
        const int Dim = 128;
        const int Hidden = Heads * Dim;
        var type = DataType.Get(weightType);
        var tg = new TG();
        var x = tg.InF("x", TG.T, Hidden);
        var positions = tg.InF("pe", (TG.T * 2) - 1, Hidden);
        var b = tg.B;
        Value Projection(string name, bool bias)
        {
            var product = b.Emit1("MatMul", [x, tg.RandW(name + ".w", type, 0.05f, Hidden, Hidden)]);
            return b.Reshape(bias ? b.Add(product, tg.RandW(name + ".b", DataType.F32, 0.1f, Hidden)) : product, 0, Heads, Dim);
        }

        var q = Projection("q", bias: true);
        var k = Projection("k", bias: true);
        var v = Projection("v", bias: true);
        var relative = b.Reshape(b.Emit1("MatMul", [positions, tg.RandW("pos.w", DataType.F16, 0.05f, Hidden, Hidden)]), 0, Heads, Dim);
        var qc = b.Add(q, tg.RandW("bias_u", DataType.F32, 0.1f, Heads, Dim));
        var qp = b.Add(q, tg.RandW("bias_v", DataType.F32, 0.1f, Heads, Dim));
        b.Output("y", b.Emit1("RelativeAttention", [qc, qp, k, v, relative], Attributes.From(("scale", 1f / MathF.Sqrt(Dim)))));
        var steps = new[] { 1, 37, 150 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * Hidden, 80 + i)), (positions, Rnd.F(((2L * t) - 1) * Hidden, 90 + i)))).ToList();
        IProfiledSegment? segment = null;
        bool intDotRow = type == DataType.Q8_0 && TestSwitches.Provider == VulkanProvider.ProviderName;
        double err = Diff.Check("RelativeAttention", b.Build(), steps, 2e-3, 2e-3, maxTokens: 160, what: $"conformer block {weightType}", precision: MatrixPrecision.Fast,
            stepAtol: step => intDotRow && steps[step].T == 1 ? 1.5e-2 : 0,
            inspect: m =>
            {
                segment = m.Segments[0] as IProfiledSegment;
                if (segment is not null)
                {
                    segment.Profile = true;
                }
            });
        if (segment is not null && Gpu.Device!.Info.Features.Contains(DeviceFeatures.MatrixTensorOps) && Sharplight.Shaders.DiagnosticSwitches.RelativeAttentionTensorOps
            && Sharplight.Shaders.DiagnosticSwitches.RelativeAttentionOperandStores)
        {
            // qc / qp come from their elementwise launch as f16 rows (no conversion); at 150 rows the k / v / position rows from their producers.
            var names = segment.ProfileData.Keys.ToList();
            Assert.DoesNotContain(names, n => n.StartsWith("relattn-tm f16", StringComparison.Ordinal) && (n.EndsWith(" in0", StringComparison.Ordinal) || n.EndsWith(" in1", StringComparison.Ordinal)));
            Assert.Contains(names, n => n.StartsWith("relattn-tm ", StringComparison.Ordinal) && !n.StartsWith("relattn-tm f16", StringComparison.Ordinal));
            Console.WriteLine($"conformer block {weightType} (max error {err:G3}): " + string.Join("; ", names.Where(n => n.Contains("relattn", StringComparison.Ordinal))));
        }
    }

    private static (ComputeGraph Graph, List<Step> Steps) RelativeAttentionCase(int heads, int dim, int valueDim, bool spans)
    {
        var tg = new TG();
        var qc = tg.InF("qc", TG.T, heads, dim);
        var qp = tg.InF("qp", TG.T, heads, dim);
        var k = tg.InF("k", TG.T, heads, dim);
        var v = tg.InF("v", TG.T, heads, valueDim);
        var pos = tg.InF("p", (TG.T * 2) - 1, heads, dim);
        var inputs = new List<Value> { qc, qp, k, v, pos };
        var spanInput = spans ? tg.B.Input("spans", Models.InputRole.Other, DataType.I32, new Shape(TG.T, 2)) : null;
        if (spanInput is not null)
        {
            inputs.Add(spanInput);
        }

        float scale = 1f / MathF.Sqrt(dim);
        tg.B.Output("y", tg.B.Emit1("RelativeAttention", inputs, Attributes.From(("scale", scale))));
        var steps = new[] { 1, 37, 64, 65, 150 }.Select((t, i) =>
        {
            var step = new Step(t, 0, (qc, Rnd.F((long)t * heads * dim, 30 + i)), (qp, Rnd.F((long)t * heads * dim, 40 + i)),
                (k, Rnd.F((long)t * heads * dim, 50 + i)), (v, Rnd.F((long)t * heads * valueDim, 60 + i)), (pos, Rnd.F(((2L * t) - 1) * heads * dim, 70 + i)));
            if (spanInput is null)
            {
                return step;
            }

            // Chunks of 24 rows that see their own chunk and the one before; every seventh row sees nothing.
            var ranges = Enumerable.Range(0, t).SelectMany(r =>
            {
                int first = Math.Max(0, ((r / 24) - 1) * 24);
                int count = r % 7 == 6 ? 0 : Math.Min(t, ((r / 24) + 1) * 24) - first;
                return new[] { first, count };
            }).ToArray();
            return step.With((spanInput, ranges));
        }).ToList();
        return (tg.B.Build(), steps);
    }

    /// <summary>
    /// SequenceConv2d (#1420): pointwise kernels (1×1, stride 1, one group) run as transposes around the matmul kernels — feature axes wider
    /// than the matvec rows (gemm only) and narrower (4 positions, 1-row steps on the matvecs), f16 kernels with f16 activations as matmuls on
    /// f16 weights (#1897: the f16 4-position case's 12-row step runs on Metal's two-tile matvec_mma, as a matmul's 9-16 rows); a 3×3
    /// stride-2 and a depthwise kernel check the direct kernel next to them.
    /// </summary>
    [Theory]
    [InlineData(256, 256, 32, 1, 1, 1, 1, "f32", true, 2e-4)]
    [InlineData(256, 256, 16, 1, 1, 1, 1, "f16", true, 3e-3)]
    [InlineData(64, 96, 4, 1, 1, 1, 1, "f32", false, 2e-4)]
    [InlineData(256, 288, 4, 1, 1, 1, 1, "f16", true, 3e-3)]
    [InlineData(96, 64, 9, 1, 1, 1, 1, "f32", true, 2e-4)]
    [InlineData(8, 16, 17, 3, 3, 2, 1, "f32", true, 2e-4)]
    [InlineData(16, 16, 9, 3, 3, 2, 16, "f32", true, 2e-4)]
    public void SequenceConv2d_MatchesTheCpu(int channels, int outputs, int width, int kt, int kw, int stride, int groups, string wtype, bool bias, double tolerance)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, channels, width);
        var inputs = new List<Value> { x, tg.RandW("w", DataType.Get(wtype), 0.2f, outputs, channels / groups, kt, kw) };
        if (bias)
        {
            inputs.Add(tg.RandW("b", DataType.F32, 1f, outputs));
        }

        long pt = (kt - 1) / 2;
        long pw = (kw - 1) / 2;
        var attributes = Attributes.From(("strides", new long[] { stride, stride }), ("pads", new long[] { pt, pw, pt, pw }), ("groups", (long)groups));
        tg.B.Output("y", tg.B.Emit1("SequenceConv2d", inputs, attributes));
        var steps = new[] { 1, 3, 40 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * channels * width, 80 + i)))).ToList();
        Diff.Check("SequenceConv2d", tg.B.Build(), steps, tolerance, tolerance, maxTokens: 64,
            what: $"{channels}->{outputs} w{width} k{kt}x{kw} s{stride} g{groups} {wtype}");
    }

    [Fact]
    public void Conv1d_ReflectPadding_MatchesTheCpu()
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, 4);
        var attributes = Attributes.From(("pad_left", 10L), ("pad_right", 10L), ("stride", 5L), ("pad_mode", "reflect"));
        tg.B.Output("y", tg.B.Emit1("Conv1d", [x, tg.RandW("w", DataType.F32, 0.4f, 6, 4, 20)], attributes));
        var steps = new[] { 30, 100 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * 4, 30 + i)))).ToList();
        Diff.Check("Conv1d", tg.B.Build(), steps, 2e-4, 1e-4, maxTokens: 100, what: "reflect");
    }

    [Fact]
    public void Atan2_MatchesTheCpu()
    {
        Gpu.Require();
        var tg = new TG();
        var y = tg.InF("y", TG.T, 5);
        var x = tg.InF("x", TG.T, 5);
        tg.B.Output("a", tg.B.Binary("Atan2", y, x));
        var steps = new[] { 3, 20 }.Select((t, i) => new Step(t, 0, (y, Rnd.F((long)t * 5, 30 + i)), (x, Rnd.F((long)t * 5, 50 + i)))).ToList();
        Diff.Check("Atan2", tg.B.Build(), steps, 1e-4, 1e-4, maxTokens: 20, what: "atan2");
    }

    [Fact]
    public void Atan2_OfSignedZeros_FollowsIeee()
    {
        Gpu.Require();
        var tg = new TG();
        var y = tg.InF("y", TG.T, 4);
        var x = tg.InF("x", TG.T, 4);
        tg.B.Output("a", tg.B.Binary("Atan2", y, x));
        float[] ys = [0f, -0f, 0f, -0f];
        float[] xs = [-1f, -1f, 1f, 1f];
        // Signs and quadrants exactly; the magnitude of +-pi within one ulp (Metal's atan2 rounds pi to nearest).
        Diff.Check("Atan2", tg.B.Build(), [new Step(1, 0, (y, ys), (x, xs))], 0, 1.5e-7, maxTokens: 4, what: "signed zeros");
    }

    [Fact]
    public void CumSum_DoesNotDriftOverLongScans()
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, 3);
        tg.B.Output("s", tg.B.Emit1("CumSum", [x], Attributes.From(("axis", 0L))));
        var steps = new[] { 3000, 6000 }.Select((t, i) => new Step(t, 0, (x, Rnd.F((long)t * 3, 70 + i).Select(v => (v * 0.5f) + 0.6f).ToArray()))).ToList();
        Diff.Check("CumSum", tg.B.Build(), steps, 1e-3, 2e-6, maxTokens: 6000, what: "long scan");
    }
}
