using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// Packages of definitions whose sibling projections the graph optimizer merged (#1526): only the members are stored, and the reader
/// resolves the merged weight ('a+b') from them.
/// </summary>
public class MergedProjectionPackageTests
{
    private const int K = 8;

    private static WeightInfo Weight(string name, int rows, float seed)
        => WeightInfo.Derived(name, DataType.F32, new Shape(rows, K),
            () => MemoryMarshal.AsBytes(Enumerable.Range(0, rows * K).Select(i => seed + i * 0.25f).ToArray().AsSpan()).ToArray());

    private static ModelDefinition Definition()
    {
        var weights = new Dictionary<string, WeightInfo> { ["wa"] = Weight("wa", 8, 1), ["wb"] = Weight("wb", 16, -3) };
        var b = new GraphBuilder("main", n => weights.GetValueOrDefault(n));
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(Dim.Sym("T"), K));
        b.Output("a", b.Unary("Neg", b.MatMul(x, b.Weight("wa"))));
        b.Output("b", b.Unary("Neg", b.MatMul(x, b.Weight("wb"))));
        return new ModelDefinition
        {
            Architecture = "test_arch",
            Name = "projections",
            Weights = weights,
            Graphs = new Dictionary<string, ComputeGraph> { ["main"] = b.Build() },
            Properties = new Dictionary<string, object>(),
        };
    }

    [Fact]
    public void StoresTheMembersAndResolvesTheMergedWeight()
    {
        using var tmp = new TempDir();
        var p = tmp.File("projections.slm");
        var optimized = GraphOptimizer.Default.Optimize(Definition()).Definition;
        var merged = Assert.Single(optimized.Graphs["main"].Weights).Weight!;
        Assert.Equal("wa+wb", merged.Name);

        ModelPackage.Save(p, optimized, [], cancellationToken: TestContext.Current.CancellationToken);

        using var file = new PackageFile(p);
        Assert.Equal(["wa", "wb"], file.Definition.Weights.Keys.Order());
        var read = Assert.Single(file.Definition.Graphs["main"].Weights).Weight!;
        Assert.Equal("wa+wb", read.Name);
        Assert.Equal(merged.Shape, read.Shape);
        Assert.Equal(Bytes(merged), Bytes(read));
    }

    private static byte[] Bytes(WeightInfo w)
    {
        var data = new byte[w.ByteSize];
        w.Source.Read(0, data);
        return data;
    }
}
