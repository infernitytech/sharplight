using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Core.Tests.Models;

/// <summary>The importer plumbing shared through Core (#1533): weight_norm pairing, the dispose-on-failure scope, the model name of a path.</summary>
public sealed class ImporterHelpersTests
{
    [Fact]
    public void Pairs_FoldsBothSpellingsAndSkipsDirections()
    {
        var tensors = new Dictionary<string, WeightInfo>(StringComparer.Ordinal)
        {
            ["a.weight_g"] = Weight("a.weight_g", [10f, 1f], 2, 1),
            ["a.weight_v"] = Weight("a.weight_v", [3f, 4f, 0f, 2f], 2, 2),
            ["a.bias"] = Weight("a.bias", [7f, 8f], 2),
            ["b.parametrizations.weight.original1"] = Weight("v", [3f, 4f, 0f, 2f], 2, 2),
            ["b.parametrizations.weight.original0"] = Weight("g", [10f, 1f], 2, 1),
        };

        var pairs = WeightNormFolding.Pairs(tensors).ToList();
        Assert.Equal(["a.weight", "a.bias", "b.weight"], pairs.Select(p => p.Name));
        Assert.True(pairs[0].IsFolded);
        Assert.Same(tensors["a.weight_v"], pairs[0].Direction);
        Assert.False(pairs[1].IsFolded);
        Assert.Same(tensors["b.parametrizations.weight.original1"], pairs[2].Direction);

        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        WeightNormFolding.AddFolded(tensors, "x.", static w => w.Name == "a.bias" ? null : w, weights);
        Assert.Equal(["x.a.weight", "x.b.weight"], weights.Keys);
        Assert.Equal([6f, 8f, 0f, 1f], Floats(weights["x.a.weight"]));
        Assert.Equal("x.b.weight", weights["x.b.weight"].Name);
        Assert.Equal([6f, 8f, 0f, 1f], Floats(weights["x.b.weight"]));
    }

    [Fact]
    public void Pairs_RejectsAGainWithoutDirection()
    {
        var tensors = new Dictionary<string, WeightInfo> { ["a.weight_g"] = Weight("g", [1f], 1) };
        Assert.Throws<InvalidDataException>(() => WeightNormFolding.Pairs(tensors).ToList());
        Assert.False(WeightNormFolding.IsGain("a.weight", out _, out _));
        Assert.True(WeightNormFolding.IsGain("m.parametrizations.weight.original0", out string module, out string direction));
        Assert.Equal("m", module);
        Assert.Equal("m.parametrizations.weight.original1", direction);
    }

    [Fact]
    public void ImporterScope_DisposesOnlyWhenNotCompleted()
    {
        var failed = new Resource();
        var kept = new Resource();
        Assert.Throws<InvalidOperationException>(() => FailingImport(failed));
        Assert.Equal(1, failed.Disposals);

        IReadOnlyList<IDisposable> owned;
        using (var scope = new ImporterScope([kept]))
        {
            owned = scope.Complete();
        }

        Assert.Equal(0, kept.Disposals);
        Assert.Same(kept, Assert.Single(owned));
    }

    [Fact]
    public void NameFromPath_IgnoresATrailingSeparator()
    {
        string dir = Path.Combine("models", "kokoro");
        Assert.Equal("kokoro", ModelSource.NameFromPath(dir));
        Assert.Equal("kokoro", ModelSource.NameFromPath(dir + Path.DirectorySeparatorChar));
    }

    private static void FailingImport(IDisposable resource)
    {
        using var scope = new ImporterScope();
        scope.Own(resource);
        throw new InvalidOperationException();
    }

    private static WeightInfo Weight(string name, float[] values, params long[] shape)
        => new() { Name = name, Type = DataType.F32, Shape = new Shape(shape.Select(d => (Dim)d)), Source = new MemoryWeightSource(MemoryMarshal.AsBytes(values.AsSpan()).ToArray()) };

    private static float[] Floats(WeightInfo w) => MemoryMarshal.Cast<byte, float>(w.ReadArray()).ToArray();

    private sealed class Resource : IDisposable
    {
        public int Disposals { get; private set; }

        public void Dispose() => Disposals++;
    }
}
