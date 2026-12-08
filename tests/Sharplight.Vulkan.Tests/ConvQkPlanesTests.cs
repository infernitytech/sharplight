using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The causal conv1d of a gated DeltaNet layer writing the chunked delta rule's L2-normalized q / k planes itself (#1117), as the
/// models build it: one conv over the q / k / v channels, q / k / v sliced and reshaped from its output, q / k L2-normalized (and
/// repeated per value head where grouped). Against the CPU oracle on batches of both forms (token-parallel conv with the chunked
/// rule, 16-63-row batches whose token-parallel conv feeds the token-by-token rule, single rows walked by both), single and
/// multi-sequence, so the planes, their zero rows and the f32 q / k rows the conv leaves out are all exercised; and the lowering:
/// no <c>delta_chunk_qk</c> launch where the conv writes the planes.
/// </summary>
public sealed class ConvQkPlanesTests
{
    private const int ConvKernel = 4;
    private const int Slots = 3;

    [Theory]
    [InlineData(2, 2, 128, 128, false, false)]
    [InlineData(1, 3, 128, 64, true, false)]
    [InlineData(2, 4, 64, 64, false, true)]
    [InlineData(2, 6, 32, 32, true, false)]
    [InlineData(2, 2, 128, 128, false, true)]
    public void ConvPlanesMatchCpu(int hk, int hv, int dk, int dv, bool grouped, bool reduced)
    {
        Gpu.Require();
        var (g, x, _) = Build(hk, hv, dk, dv, grouped);
        int channels = (2 * hk * dk) + (hv * dv);
        int[] chunks = [150, 1, 64, 20, 3, 63, 200, 1, 17];
        var steps = chunks.Select((c, i) => new Step(c, 0, Inputs(g, x, c, channels, hv, 100 * i))).ToList();
        Diff.Check("CausalConv1d+GatedDeltaRule.planes", g, steps, atol: reduced ? 2e-2 : 2e-4, rtol: reduced ? 5e-2 : 2e-3, maxTokens: 256,
            what: $"Hk={hk} Hv={hv} Dk={dk} Dv={dv} grouped={grouped} reduced={reduced}", allowReducedPrecision: reduced);
    }

    /// <summary>
    /// Also under <see cref="MatrixPrecision.Reduced"/> (#1248): the conv then stores v as bf16 from 17 step rows on, in the walk (short
    /// runs) and the token-parallel kernel alike, and the token-by-token and chunked rules load it so.
    /// </summary>
    [Theory]
    [InlineData(2, 2, 128, 128, false, false)]
    [InlineData(1, 3, 64, 64, true, false)]
    [InlineData(2, 2, 128, 128, false, true)]
    [InlineData(1, 3, 64, 64, true, true)]
    public void ConvPlanesMultiSequenceMatchCpu(int hk, int hv, int dk, int dv, bool grouped, bool reduced)
    {
        Gpu.Require();
        var (single, _, _) = Build(hk, hv, dk, dv, grouped);
        var g = MultiSequence.Transform(single, Slots).Graph;
        int channels = (2 * hk * dk) + (hv * dv);

        // Long runs (chunked form, f32 q / k left out) next to 16-63-row and single-row runs (token-by-token rule) in one step.
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 70), (1, 20) },
            new[] { (0, 1), (1, 1), (2, 130) },
            new[] { (0, 64), (1, 100), (2, 17) },
            new[] { (0, 30), (2, 66) },
            new[] { (0, 1), (1, 1), (2, 1) },
        };
        var steps = MultiSequenceSteps(single, g, Slots, script, channels, hv);
        Diff.Check("CausalConv1d+GatedDeltaRule.planes.multi", g, steps, atol: reduced ? 2e-2 : 2e-4, rtol: reduced ? 5e-2 : 2e-3, maxTokens: 256,
            what: $"Hk={hk} Hv={hv} Dk={dk} Dv={dv} grouped={grouped} reduced={reduced}", allowReducedPrecision: reduced);
    }

    /// <summary>
    /// Steps as a serving engine batches them (#1910): many one-row decode runs next to a prompt chunk, so the token-parallel conv's
    /// blocks hold up to eight runs each and look up their entries and carried states at once. 16-63 prompt rows take the conv form
    /// without the q / k planes (no run can reach the chunked rule), 80 the planes form; 40 one-row runs need two rounds of the
    /// subgroup search over the run table (more runs than a 32-lane subgroup) and entries past its window; 2- and 3-row runs read
    /// the carried state for more than one row, and fresh sequences start beside continued ones. #1927: the conv writes the new states
    /// in the same launch, runs whose first KS - 1 rows cross a block boundary (rows 22, 23 of 8-row blocks; one of 2 rows, whose new
    /// state keeps a carried value) through the boundary's arrival counter.
    /// </summary>
    [Theory]
    [InlineData(2, 2, 128, 128, false)]
    [InlineData(1, 3, 64, 64, true)]
    public void ManyShortRunsMatchCpu(int hk, int hv, int dk, int dv, bool grouped)
    {
        Gpu.Require();
        const int slots = 48;
        var (single, _, _) = Build(hk, hv, dk, dv, grouped);
        var g = MultiSequence.Transform(single, slots).Graph;
        int channels = (2 * hk * dk) + (hv * dv);
        (int Slot, int Tokens)[] Decode(int count, int first = 0) => [.. Enumerable.Range(first, count).Select(s => (s, 1))];
        List<(int Slot, int Tokens)[]> script =
        [
            [.. Decode(16), (16, 24)],
            [.. Decode(17), (17, 2), (18, 3), (19, 30)],
            [.. Decode(40), (40, 24)],
            [(0, 3), .. Decode(15, 1), (16, 80)],
            [.. Decode(20), (20, 2), (41, 1), (42, 3), .. Decode(4, 43)],
            [.. Decode(23), (23, 2), (24, 1), (25, 40)],
            [.. Decode(47)],
        ];
        var steps = MultiSequenceSteps(single, g, slots, script, channels, hv);
        Diff.Check("CausalConv1d+GatedDeltaRule.planes.manyruns", g, steps, atol: 2e-4, rtol: 2e-3, maxTokens: 256,
            what: $"Hk={hk} Hv={hv} Dk={dk} Dv={dv} grouped={grouped}");
    }

    /// <summary>
    /// The lowering (NVRTC only, no device): a chunked step selects the conv's token-parallel launch and no <c>delta_chunk_qk</c>,
    /// also where another reader of the conv output keeps its f32 q / k rows.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ChunkedStepsLaunchNoQkPass(bool convOutputRead)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.ConvQkPlanes && Sharplight.Shaders.DiagnosticSwitches.Conv1dParallel, "SHARPLIGHT_CONV_QK_PLANES / SHARPLIGHT_CONV1D_PARALLEL off");
        var translator = new NvrtcTranslator(89);
        var (graph, x, outputs) = Build(2, 2, 128, 128, grouped: false, convOutputRead);
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = outputs, DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(translator), new LoweringOptions
            {
                Target = ShaderTarget.Ptx,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
                MaxSharedMemory = 101376,
                ComputeUnits = 128,
                SubgroupSize = 32,
                Compile = new CompileOptions { MaxTokens = 256 },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        foreach (int rows in new[] { 64, 150, 256 })
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            var names = program.Launches.Where(l => l.Select(b) is not null).Select(l => $"{l.Name}:{l.Select(b)!.Kernel.EntryPoint}").ToList();
            Assert.DoesNotContain(names, n => n.EndsWith("delta_chunk_qk", StringComparison.Ordinal));
            // The planes form: recurrent.slang's conv1d_tokens or, for CUDA, conv_tokens_native.cu (#2312).
            Assert.Contains(names, n => n.EndsWith("conv1d_tokens", StringComparison.Ordinal) || n.EndsWith("conv_tokens_native", StringComparison.Ordinal));
            // Either chunked state form: #1543's key-split row form (delta_chunk_rows) takes this small graph (2 heads x 128 x 128) on 128 units.
            Assert.Contains(names, n => n.EndsWith("delta_chunk_state", StringComparison.Ordinal) || n.EndsWith("delta_chunk_rows", StringComparison.Ordinal));
        }

        // #1910: 16-63-row steps feed the token-by-token rule, so the token-parallel conv runs without the planes: over the batch's
        // rows only (5 blocks of 8 rows at 40 rows, not 64 zero rows more) and with no delta_chunk_qk either.
        var small = new Bindings(new Dictionary<string, long> { ["T"] = 40 });
        var selected = program.Launches.Select(l => (l.Name, Variant: l.Select(small))).Where(l => l.Variant is not null).ToList();
        Assert.DoesNotContain(selected, l => l.Variant!.Kernel.EntryPoint.StartsWith("delta_chunk", StringComparison.Ordinal));
        var tokens = Assert.Single(selected, l => l.Variant!.Kernel.EntryPoint == "conv1d_tokens");
        Assert.Equal(Grid.Div(40, Sharplight.Shaders.DiagnosticSwitches.Conv1dTokens), tokens.Variant!.Grid(small).Y);
    }

    /// <summary>
    /// The lowering (NVRTC only, no device) of the conv's v channels under <see cref="MatrixPrecision.Reduced"/> (#1248): the conv's walk
    /// stores 16-bit values and the token-by-token rule loads them (both have no other 16-bit memory accesses here); under
    /// <see cref="MatrixPrecision.Strict"/> neither does. With another reader of the conv output, v stays f32.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Reduced, false, true)]
    [InlineData(MatrixPrecision.Strict, false, false)]
    [InlineData(MatrixPrecision.Reduced, true, false)]
    public void ReducedPrecisionStoresValueAsBf16(MatrixPrecision precision, bool convOutputRead, bool bf16)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.ConvValueBf16, "SHARPLIGHT_CONV_V_BF16=0");
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var translator = new NvrtcTranslator(89);
        var (graph, _, outputs) = Build(2, 2, 128, 128, grouped: false, convOutputRead);
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = outputs, DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(translator), new LoweringOptions
            {
                Target = ShaderTarget.Ptx,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
                MaxSharedMemory = 101376,
                ComputeUnits = 128,
                SubgroupSize = 32,
                Compile = new CompileOptions { MaxTokens = 256, MatrixPrecision = precision },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        string Ptx(string entry) => System.Text.Encoding.UTF8.GetString(program.Launches.SelectMany(l => l.Variants).Select(v => v.Kernel)
            .First(k => k.EntryPoint == entry).Code);
        var store16 = new System.Text.RegularExpressions.Regex(@"st\.global\.(u16|b16)");
        var load16 = new System.Text.RegularExpressions.Regex(@"ld\.global(\.nc)?\.(u16|b16)");
        Assert.Equal(bf16, store16.IsMatch(Ptx("conv1d")));
        Assert.Equal(bf16, load16.IsMatch(Ptx("delta_rule")));
    }

    /// <summary>
    /// The mixer of a gated DeltaNet layer as GatedDeltaNetAttention builds it: conv over [q | k | v] channels (SiLU), q / k / v sliced
    /// and reshaped, q / k L2-normalized and, when <paramref name="grouped"/>, repeated in place per value head.
    /// </summary>
    private static (ComputeGraph Graph, Value X, Value[] Outputs) Build(int hk, int hv, int dk, int dv, bool grouped, bool convOutputRead = false)
    {
        var tg = new TG();
        var b = tg.B;
        int keyWidth = hk * dk;
        int channels = (2 * keyWidth) + (hv * dv);
        var x = tg.InF("x", TG.T, channels);
        var gi = tg.InF("g", TG.T, hv);
        var bi = tg.InF("b", TG.T, hv);
        var cw = tg.RandW("cw", DataType.F32, 1f, channels, ConvKernel);
        var cs = tg.State("cs", DataType.F32, StateKind.Recurrent, ConvKernel - 1, channels);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, hv, dv, dk);
        var mixed = b.Emit("CausalConv1d", [x, cw, cs], Attributes.From(("activation", "silu")), writes: [cs])[0];
        var q = b.L2Norm(b.Reshape(b.Slice(mixed, 1, 0, keyWidth), 0, hk, dk), 1e-6f);
        var k = b.L2Norm(b.Reshape(b.Slice(mixed, 1, keyWidth, keyWidth), 0, hk, dk), 1e-6f);
        var v = b.Reshape(b.Slice(mixed, 1, 2L * keyWidth, (long)hv * dv), 0, hv, dv);
        if (grouped)
        {
            q = Repeat(b, q, hk, hv, dk);
            k = Repeat(b, k, hk, hv, dk);
        }

        var o = b.Emit("GatedDeltaRule", [q, k, v, gi, bi, st], Attributes.From(("scale", 1f / MathF.Sqrt(dk))), writes: [st])[0];
        b.Output("o", o);
        Value[] outputs = [o];
        if (convOutputRead)
        {
            var sum = b.Add(mixed, mixed);
            b.Output("y2", sum);
            outputs = [o, sum];
        }

        return (b.Build(), x, outputs);
    }

    private static Value Repeat(GraphBuilder b, Value x, int hk, int hv, int dk)
    {
        var tiled = b.Emit1("Tile", [b.Reshape(x, 0, hk, 1, dk)], Attributes.From(("repeats", new long[] { 1, 1, hv / hk, 1 })));
        return b.Reshape(tiled, 0, hv, dk);
    }

    /// <summary>
    /// The steps of <paramref name="script"/> (per step its runs: slot, rows) on the multi-sequence graph <paramref name="g"/> of
    /// <paramref name="single"/>: random inputs, the per-row sequence table and the run table, each run continuing its slot.
    /// </summary>
    private static List<Step> MultiSequenceSteps(ComputeGraph single, ComputeGraph g, int slots, List<(int Slot, int Tokens)[]> script, int channels, int hv)
    {
        Value In(string name) => g.Inputs.Single(v => v.Name == name);
        var length = new int[slots];
        var steps = new List<Step>();
        foreach (var (step, si) in script.Select((s, i) => (s, i)))
        {
            int rows = step.Sum(s => s.Tokens);
            var seqRows = new int[rows * 4];
            var runs = new int[step.Length * 4];
            int r = 0;
            for (int u = 0; u < step.Length; u++)
            {
                var (slot, n) = step[u];
                for (int i = 0; i < n; i++, r++)
                {
                    seqRows[r * 4] = slot;
                    seqRows[r * 4 + 1] = length[slot] + i;
                    seqRows[r * 4 + 2] = n;
                    seqRows[r * 4 + 3] = u;
                }

                runs[u * 4] = slot;
                runs[u * 4 + 1] = r - n;
                runs[u * 4 + 2] = n;
                runs[u * 4 + 3] = length[slot];
                length[slot] += n;
            }

            var data = Inputs(single, single.Inputs.Single(v => v.Name == "x"), rows, channels, hv, 100 * si)
                .Select(d => (In(d.V.Name), d.Data))
                .Append((In(MultiSequence.RowsInput), seqRows))
                .Append((In("sequence_runs"), runs));
            steps.Add(new Step(rows, 0, [.. data]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        return steps;
    }

    /// <summary>Random conv inputs and gates for <paramref name="rows"/> rows: log decays in [-0.1, 0], betas in [0, 1).</summary>
    private static (Value V, Array Data)[] Inputs(ComputeGraph g, Value x, int rows, int channels, int hv, int seed)
    {
        Value In(string name) => g.Inputs.Single(v => v.Name == name);
        return
        [
            (x, Rnd.F((long)rows * channels, seed + 1)),
            (In("g"), Rnd.F((long)rows * hv, seed + 2).Select(e => -Math.Abs(e) * 0.1f).ToArray()),
            (In("b"), Rnd.F((long)rows * hv, seed + 3).Select(Math.Abs).ToArray()),
        ];
    }
}
