using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// A weight derived on first read (<see cref="WeightInfo.Derived"/>: reordered or gathered rows) is copied into the segment's memory, and the
/// source's managed copy is released after that (#1886: Evo 2 40B held its 20 GB of reordered projections twice).
/// </summary>
public class DerivedWeightCopyTests
{
    [Fact]
    public void ACompiledSegmentReleasesTheDerivedDataItCopied()
    {
        int produced = 0;
        float[] values = [1, 2, 3, 4, 5, 6];
        var tg = new TestGraph();
        tg.Weights["w"] = WeightInfo.Derived("w", DataType.F32, new Shape(3, 2), () =>
        {
            produced++;
            return MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        });
        var x = tg.InF("x", TestGraph.T, 2);
        tg.B.Output("y", tg.B.MatMul(x, tg.B.Weight("w")));
        using var model = Kit.Compile(tg.B.Build(), maxTokens: 4);
        Assert.Equal(1, produced);

        Kit.Set(model, x, [1f, 10f]);
        var p = Kit.P(1);
        model.Run(p);
        Assert.Equal([21f, 43f, 65f], Kit.Out(model, "y", p));

        // [3, 2] rows times x = [1, 10]. Released: the next reader derives the data again.
        tg.Weights["w"].Source.Read(0, new byte[4]);
        Assert.Equal(2, produced);
    }
}
