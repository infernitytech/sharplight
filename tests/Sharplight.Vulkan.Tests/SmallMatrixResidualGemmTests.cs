using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The residual add of a fused <c>[Add]+RmsNorm</c> in the store of Metal's <c>gemm_sg</c> on tensor operations (#2318, the #1149 fold for
/// any weight format that GEMM stages): two residual sublayers as in a transformer block, against the CPU at step sizes on every launch
/// form (matvec, the few-row kernels, split-K with its reduction, the unsplit GEMM), and bit for bit against
/// <c>SHARPLIGHT_SG_RESIDUAL=0</c> (the store's add is the norm's f32 add of the same product). Other devices run the same graphs on
/// their own launches.
/// </summary>
public sealed class SmallMatrixResidualGemmTests
{
    private const string OutVariable = "SL_TEST_SG_RESIDUAL_OUT";
    private const int Hidden = 512;
    private const int Cases = 4;

    /// <summary>Step sizes: unsplit GEMM tiles (150-600 on large devices, 2048 on every one), split-K (40, 17, 65), matvec and few-row kernels (1, 8, 12).</summary>
    private static readonly int[] s_steps = [150, 1, 40, 8, 200, 12, 65, 17, 300, 600, 2048];

    private static (TG Tg, Value[] Inputs) Build(string format, int k)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, k);
        var r = tg.InF("r", TG.T, Hidden);
        var type = DataType.Get(format);
        var s1 = b.Add(r, b.MatMul(x, tg.RandW("w1", type, 0.03f, Hidden, k)));
        var n1 = b.RmsNorm(s1, tg.RandW("nw1", DataType.F32, 1f, Hidden), 1e-6f);
        var s2 = b.Add(s1, b.MatMul(n1, tg.RandW("w2", type, 0.03f, Hidden, Hidden)));
        b.Output("n2", b.RmsNorm(s2, tg.RandW("nw2", DataType.F32, 1f, Hidden), 1e-6f));
        b.Output("s2", s2);
        return (tg, [x, r]);
    }

    /// <summary>The steps against the CPU, within the f16 activations' error; a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData("q4_k", 1024)]
    [InlineData("q8_0", 1024)]
    [InlineData("q4_0", 2048)]
    [InlineData("f16", 1024)]
    public void MatchesCpu(string format, int k)
    {
        Gpu.Require();
        var (tg, inputs) = Build(format, k);
        var steps = s_steps.Select((n, i) => new Step(n, 0,
        [
            (inputs[0], Rnd.F((long)n * k, 100 * i + 1)),
            (inputs[1], Rnd.F((long)n * Hidden, 100 * i + 2)),
        ])).ToList();
        var graph = tg.B.Build();
        int maxTokens = s_steps.Max();
        var got = Diff.RunVulkan(graph, steps, maxTokens: maxTokens);
        var want = Diff.RunCpu(graph, steps, maxTokens: maxTokens);
        for (int s = 0; s < want.Count; s++)
        {
            double scale = want[s].Max(v => Math.Abs((double)v));
            for (int i = 0; i < want[s].Length; i++)
            {
                Assert.True(Math.Abs(got[s][i] - want[s][i]) <= 0.02 * scale,
                    $"{format} K {k} step {s} ({s_steps[s]} rows): [{i}] {got[s][i]} vs {want[s][i]} (largest output {scale})");
            }
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{format}.{k}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>With the switch on and off every step's outputs (the norm's and the residual stream) are the same bit for bit.</summary>
    [Fact]
    public void SwitchChangesNoBit()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixTensorOps), "The device has no tensor-operation GEMM.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-sg-residual-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            // The parent holds the machine-wide GPU lock for its children (tests/Shared/GpuLock.cs).
            ChildTestRun.Run(typeof(SmallMatrixResidualGemmTests), nameof(MatchesCpu),
                new Dictionary<string, string> { [OutVariable] = Path.Combine(dir, "on"), ["SHARPLIGHT_SG_RESIDUAL"] = "1", [Sharplight.Testing.GpuLock.Variable] = "held" }, Cases);
            ChildTestRun.Run(typeof(SmallMatrixResidualGemmTests), nameof(MatchesCpu),
                new Dictionary<string, string> { [OutVariable] = Path.Combine(dir, "off"), ["SHARPLIGHT_SG_RESIDUAL"] = "0", [Sharplight.Testing.GpuLock.Variable] = "held" }, Cases);
            var on = Directory.GetFiles(dir, "on.*").Select(f => Path.GetFileName(f)).Order(StringComparer.Ordinal).ToList();
            Assert.Equal(Cases * s_steps.Length, on.Count);
            foreach (string name in on)
            {
                string off = "off" + name[2..];
                Assert.True(File.ReadAllBytes(Path.Combine(dir, name)).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(dir, off))), $"{name[3..]} differs");
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The lowering for Metal's tensor operations (no device): over weights with an int-dot matvec too (#2701: K-quants, Q8_0) the unsplit
    /// <c>gemm_sg</c> stores the residual sum at its steps and the norm reads it there; the int-dot matvec's rows keep the norm's add.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 1024)]
    [InlineData("q8_0", 1024)]
    [InlineData("q4_0", 2048)]
    [InlineData("f16", 1024)]
    public void UnsplitStepsStoreTheResidual(string format, int k)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.SmallMatrixResidual && Sharplight.Shaders.DiagnosticSwitches.SmallMatrixEpilogue
            && Sharplight.Shaders.DiagnosticSwitches.TensorOpsGemm && Sharplight.Shaders.DiagnosticSwitches.TensorOpsGemmForm == 2, "the toggles turn the store off");
        var (tg, inputs) = Build(format, k);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = inputs, Outputs = [.. graph.Outputs.Select(o => o.Value)], DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
            {
                Target = ShaderTarget.Metal,
                Features = new HashSet<string>
                {
                    DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot, DeviceFeatures.MatrixF16Small, DeviceFeatures.MatrixTensorOps,
                },
                MaxSharedMemory = 32768,
                ComputeUnits = 12,
                ConcurrentWorkgroups = 64,
                Compile = new CompileOptions { MaxTokens = 2048 },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        List<CompiledKernel>? addNorms = null;
        foreach (int rows in new[] { 1, 2, 600, 1536, 2048 })
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            var selected = program.Launches.Select(l => (l.Name, Kernel: l.Select(b)?.Kernel)).Where(l => l.Kernel is not null).ToList();
            // 600 rows of 512 columns split K (the reduction adds the residual), 1,536 and 2,048 fill the GPU unsplit.
            var stores = selected.Where(l => l.Name.StartsWith("matmul", StringComparison.Ordinal) && l.Name.Contains(" fused[Add]", StringComparison.Ordinal)).ToList();
            // The row norm's launch keeps its label; its stored form reads the sum (another kernel than at the rows with the norm's add).
            var norms = selected.Where(l => l.Name.Contains("RmsNorm", StringComparison.Ordinal)).Select(l => l.Kernel!).ToList();
            Assert.Equal(2, norms.Count);
            if (rows <= 2)
            {
                Assert.Empty(stores);
                addNorms = norms;
            }
            else
            {
                Assert.True(stores.Count == 2 && stores.All(l => l.Kernel!.EntryPoint == (rows > 600 ? "gemm_sg" : "splitk_reduce")),
                    $"{format} at {rows} rows: {string.Join(" | ", selected.Select(l => l.Name + " (" + l.Kernel!.EntryPoint + ")"))}");
                Assert.All(norms, kernel => Assert.DoesNotContain(kernel, addNorms!));
            }
        }
    }
}
