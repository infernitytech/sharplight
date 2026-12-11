using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Routed Q4Z_G32 expert stacks in the compact device layout (<see cref="WeightRepack.Q4zG32Compact"/>, <see cref="ShaderTypes.Q4Z_G32C"/>, #2903):
/// every expert kernel of the CUDA provider reads the compact blocks and decodes the same values, so an MoE layer over compact experts must
/// equal bit for bit the same layer over the stored 20-byte blocks at every row count: the int-dot expert matvec (a few items), the
/// expert-grouped int4 decode GEMM (<c>gemm_q4z_moe_decode.cu</c>, batched decode), the expert-grouped int8 MMA GEMM and gemm_cm2 (prompts),
/// and with the hand-written GEMMs off the skinny GEMM and gemm_cm2 through their decode.
/// </summary>
public sealed class Q4zCompactExpertTests
{
    private const int Hidden = 1024;
    private const int Inner = 1024;
    private const int Experts = 16;
    private const int Slots = 4;

    /// <summary>
    /// The expert stacks' resident size follows the lowering: compact where only MatMulIds read them, the stored size with another reader
    /// or rows shorter than <see cref="GraphLowerer.Q4zMoeCompactMinK"/>.
    /// </summary>
    [Fact]
    public void ResidentBytesOfExpertStacksFollowTheLoweringsRepack()
    {
        var graph = BuildGraph(out var weights, extraReader: true, inner: 512);
        var compile = new CompileOptions { MaxTokens = 4, ContextLength = 4 };
        long Resident(string name)
        {
            var weight = weights[name];
            var readers = graph.Nodes.Where(n => n.Inputs.Any(v => v.Weight == weight)).ToList();
            return GraphLowerer.ResidentWeightBytes(weight, readers, new HashSet<string>(), 100 * 1024, true, compile);
        }

        Assert.Equal(Experts * 512 * (Hidden / 256) * 148L, Resident("up"));
        Assert.Equal(weights["down"].ByteSize, Resident("down"));
        Assert.Equal(weights["gate"].ByteSize, Resident("gate"));
    }

    /// <summary>
    /// <paramref name="kernels"/>: "native" (the device's defaults) or "generated" (the hand-written GEMMs and the int-dot matvec off: the
    /// skinny GEMM, gemm_cm2 and the f32 expert matvec read the compact blocks through their decode).
    /// </summary>
    [Theory]
    [InlineData(1, "native")]
    [InlineData(3, "native")]
    [InlineData(8, "native")]
    [InlineData(16, "native")]
    [InlineData(40, "native")]
    [InlineData(200, "native")]
    [InlineData(1, "generated")]
    [InlineData(6, "generated")]
    [InlineData(40, "generated")]
    [InlineData(200, "generated")]
    public void CompactExpertsMatchTheStoredBlocks(int rows, string kernels)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        Assert.SkipUnless(Shaders.DiagnosticSwitches.Q4zCompact, "SHARPLIGHT_Q4Z_COMPACT=0.");
        var info = provider.GetDevices()[0];
        IComputeDevice Open()
        {
            var options = new DeviceOptions();
            if (kernels == "generated")
            {
                options.DisabledFeatures.Add(DeviceFeatures.NativeGemmKQuant);
                options.DisabledFeatures.Add(DeviceFeatures.NativeGemmInt8);
                options.DisabledFeatures.Add(DeviceFeatures.IntDot);
            }

            return provider.OpenDevice(info, options);
        }

        var compactLaunches = new List<string>();
        var storedLaunches = new List<string>();
        var compact = Run(Open(), rows, compact: true, compactLaunches);
        var stored = Run(Open(), rows, compact: false, storedLaunches);
        if (kernels == "native" && rows is 8 or 16)
        {
            // Batched decode: the expert-grouped int4 decode GEMM over the compact experts.
            Assert.Contains(compactLaunches, l => l.Contains("q4z decode", StringComparison.Ordinal) && l.Contains("q4z_g32c", StringComparison.Ordinal));
        }

        if (kernels == "native" && rows == 200 && compactLaunches.Any(l => l.Contains("native mmq", StringComparison.Ordinal)))
        {
            // Prompts on the expert-grouped int8 MMA GEMM (where the device has it): over the compact experts too.
            Assert.Contains(compactLaunches, l => l.Contains("native mmq", StringComparison.Ordinal) && l.Contains("q4z_g32c", StringComparison.Ordinal));
        }

        // The same kernels serve both layouts.
        Assert.Equal(storedLaunches.Count, compactLaunches.Count);
        for (int i = 0; i < compact.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(compact[i]) == BitConverter.SingleToInt32Bits(stored[i]),
                $"[{i}] at {rows} rows: {compact[i]} (compact) vs {stored[i]} (stored blocks); launches: {string.Join(", ", compactLaunches)}");
        }

        var cpuProvider = new Cpu.CpuProvider();
        var cpu = Run(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, compact: false);
        double scale = cpu.Max(MathF.Abs);
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(Math.Abs(cpu[i] - compact[i]) <= 3e-2 * scale, $"[{i}] at {rows} rows: {compact[i]} vs the CPU's {cpu[i]}");
        }
    }

    /// <summary>
    /// One MoE layer over Q4Z_G32 expert stacks with integer zero points: a router, gate / up (SiLU-gated), down and the weighted slot sum.
    /// With <paramref name="extraReader"/> the gate stack is also gathered from (another reader, which keeps its stored blocks);
    /// <paramref name="inner"/>: the experts' hidden size.
    /// </summary>
    private static ComputeGraph BuildGraph(out Dictionary<string, WeightInfo> weights, bool extraReader = false, int inner = Inner)
    {
        var tg = new TG("cuda-q4z-compact-experts");
        Value W(string name, long n, long k, int seed)
        {
            tg.Weights[name] = new WeightInfo
            {
                Name = name, Type = DataType.Q4Z_G32, Shape = new Shape(Experts, n, k),
                Source = new MemSource(Rnd.WeightBytes(DataType.Q4Z_G32, Experts * n * k, seed, 0.05f)), IntegerZero = true,
            };
            return tg.B.Weight(name);
        }

        var x = tg.InF("x", TG.T, Hidden);
        var logits = tg.B.MatMul(x, tg.WF("router", Rnd.F(Experts * Hidden, 7, 0.5f), Experts, Hidden));
        var top = tg.B.Emit("TopK", [logits], Attributes.From(("k", (long)Slots)));
        var slotWeights = tg.B.Reshape(tg.B.Emit1("Softmax", [top[0]]), 0, Slots, 1);
        var gateStack = W("gate", inner, Hidden, 81);
        var gate = tg.B.Emit1("MatMulId", [x, gateStack, top[1]]);
        var up = tg.B.Emit1("MatMulId", [x, W("up", inner, Hidden, 82), top[1]]);
        var act = tg.B.Mul(tg.B.Emit1("Silu", [gate]), up);
        var down = tg.B.Emit1("MatMulId", [act, W("down", Hidden, inner, 83), top[1]]);
        var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeights), 0, 2, 1)]);
        tg.B.Output("y", tg.B.Reshape(summed, 0, Hidden));
        if (extraReader)
        {
            tg.B.Output("rows", tg.B.Gather(gateStack, top[1]));
        }

        weights = tg.Weights;
        return tg.B.Build();
    }

    /// <summary>
    /// The layer's output at <paramref name="rows"/> rows, its expert stacks compact (<paramref name="compact"/>) or in their stored blocks
    /// (<see cref="GraphLowerer.Q4zMoeCompactOverride"/>), with the CUDA launches' names in <paramref name="launches"/>.
    /// </summary>
    private static float[] Run(IComputeDevice device, int rows, bool compact, List<string>? launches = null)
    {
        using (device)
        {
            var graph = BuildGraph(out _);
            GraphLowerer.Q4zMoeCompactOverride.Value = compact;
            try
            {
                using var model = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions { MaxTokens = 256, ContextLength = 256 },
                    DeviceReserveBytes = 0,
                });
                var input = new float[rows * Hidden];
                for (int i = 0; i < input.Length; i++)
                {
                    input[i] = MathF.Sin(i * 0.37f) + 0.3f * MathF.Cos(i * 0.011f);
                }

                model.SetInput(graph.Inputs.Single(v => v.Name == "x"), MemoryMarshal.AsBytes(input.AsSpan()));
                var parameters = new RunParameters();
                parameters.Symbols["T"] = rows;
                var cuda = model.Segments.OfType<CudaSegment>().ToArray();
                if (cuda.Length > 0)
                {
                    var layouts = cuda.SelectMany(s => s.Buffers).Where(b => b.Weight?.Type == DataType.Q4Z_G32).Select(b => b.Repack).ToList();
                    Assert.Equal(3, layouts.Count);
                    Assert.All(layouts, r => Assert.Equal(compact ? WeightRepack.Q4zG32Compact : WeightRepack.None, r));
                }

                foreach (var segment in cuda)
                {
                    segment.Profile = launches is not null;
                    segment.ResetProfile();
                }

                model.Run(parameters);
                foreach (var segment in cuda)
                {
                    launches?.AddRange(segment.ProfileData.Keys);
                    segment.Profile = false;
                }

                var y = new float[rows * Hidden];
                model.GetOutput<float>("y", y);
                return y;
            }
            finally
            {
                GraphLowerer.Q4zMoeCompactOverride.Value = null;
            }
        }
    }
}
