using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Every row count up to the compiled maximum has a GEMM launch: where a matmul splits K, a partial GEMM with the split's tile runs
/// before the reduction. The splits depend on the device's compute units, so this lowers for several without a device. In #479 the
/// split-f16 GEMM of [1024 → 4096] had none for 129-192 rows on 128 units (RTX 4090), and the reduction summed stale scratch.
/// </summary>
public sealed class SplitKVariantTests
{
    private const int MaxRows = 1200;

    /// <summary>Weight types (f32: split-f16; f16: the reduction fused into the GEMM), shapes and compute units.</summary>
    public static TheoryData<string, int, int, int> Cases()
    {
        var cases = new TheoryData<string, int, int, int>();
        foreach (string type in new[] { "f32", "f16" })
        {
            foreach (var (k, n) in new[] { (1024, 4096), (1024, 1024), (768, 2304), (4096, 1024) })
            {
                foreach (int units in new[] { 10, 36, 60, 82, 128, 188, 192 })
                {
                    cases.Add(type, k, n, units);
                }
            }
        }

        return cases;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void EveryRowCountHasItsGemm(string type, int k, int n, int units)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var w = tg.RandW("w", DataType.Get(type), 0.03f, n, k);
        var y = tg.B.MatMul(x, w);
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = units,
            Compile = new CompileOptions { MaxTokens = MaxRows },
        });

        for (int rows = 1; rows <= MaxRows; rows++)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            var launches = program.Launches.Where(l => l.Name.StartsWith("matmul", StringComparison.Ordinal) && !l.Name.Contains("x→", StringComparison.Ordinal)
                && !l.Name.EndsWith("f16 range", StringComparison.Ordinal) && l.Select(b) is not null).ToList();
            var partial = launches.Where(l => l.Name.EndsWith("split-k", StringComparison.Ordinal)).ToList();
            bool reduce = launches.Any(l => l.Name.EndsWith("split-k reduce", StringComparison.Ordinal));
            Assert.True(launches.Count == (reduce ? 2 : 1), $"{rows} rows: {string.Join(", ", launches.Select(l => l.Name))}");
            Assert.True(partial.Count == 1 || !reduce, $"{rows} rows: a reduction without its partial GEMM");
            foreach (var launch in partial)
            {
                long bytes = (long)launch.Select(b)!.Grid(b).Z * rows * n * 4;
                Assert.True(launch.Writes.Any(r => r.End - r.Start >= bytes), $"{rows} rows: the partial sums take {bytes} bytes");
            }
        }
    }
}
