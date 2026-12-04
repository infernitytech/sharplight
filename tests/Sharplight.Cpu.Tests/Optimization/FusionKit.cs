using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using static Sharplight.Cpu.Tests.Optimization.OptimizationKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>Helpers of the fusion pass tests: tolerance comparison of two graphs on the CPU (fusions are not bit exact) and scalar constants.</summary>
internal static class FusionKit
{
    /// <summary>The default pipeline's result for a graph.</summary>
    public static ComputeGraph Optimize(ComputeGraph g) => GraphOptimizer.Default.Optimize(g).Graph;

    /// <summary>A one-element constant of shape [1].</summary>
    public static Value Scalar(GraphBuilder b, float value) => ConstF(b, $"c{value:R}", [value], 1);

    /// <summary>Random data for every input of a graph with static shapes.</summary>
    public static Dictionary<Value, float[]> RandomInputs(ComputeGraph g, float scale = 1f)
        => g.Inputs.Select((v, i) => (v, data: Kit.Rand((int)v.Shape.Elements(), 100 + i, scale))).ToDictionary(e => e.v, e => e.data);

    /// <summary>
    /// Compiles both graphs on the CPU, runs them on the same inputs and asserts that every output of <paramref name="original"/> agrees
    /// in <paramref name="optimized"/> within <paramref name="tolerance"/> relative to the output's largest magnitude (at least 1).
    /// </summary>
    public static void AssertClose(ComputeGraph original, ComputeGraph optimized, IReadOnlyDictionary<Value, float[]> inputs, double tolerance = 1e-4)
    {
        Assert.Equal(original.Outputs.Keys.Order(), optimized.Outputs.Keys.Order());
        using var a = Kit.Compile(original);
        using var b = Kit.Compile(optimized);
        var p = Kit.P(1);
        foreach (var (v, data) in inputs)
        {
            Kit.Set(a, v, data);
            Kit.Set(b, v, data);
        }

        a.Run(p);
        b.Run(p);
        foreach (string name in original.Outputs.Keys)
        {
            var expected = Kit.Out(a, name, p);
            var actual = Kit.Out(b, name, p);
            Assert.Equal(expected.Length, actual.Length);
            double scale = Math.Max(1, expected.Max(Math.Abs));
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale,
                    $"output '{name}' differs at {i}: expected {expected[i]:G9}, actual {actual[i]:G9}");
            }
        }
    }
}
