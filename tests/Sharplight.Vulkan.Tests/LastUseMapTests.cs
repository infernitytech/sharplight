using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The lowerer's root → last-use map (#1952): <see cref="LastUseMap.EndingAt"/> lists the roots whose current last use is a unit, once each and in
/// the order their entries were first added (the enumeration order of the dictionary it replaced, which decides the order values are freed).
/// </summary>
public sealed class LastUseMapTests
{
    [Fact]
    public void EndingAtFollowsMovesInFirstAddedOrder()
    {
        var b = new GraphBuilder("last_use", _ => null);
        var values = Enumerable.Range(0, 4).Select(i => b.Input("v" + i, InputRole.Other, DataType.F32, new Shape(1))).ToArray();
        var map = new LastUseMap();
        map[values[2]] = 5;
        map[values[0]] = 3;
        Assert.True(map.TryAdd(values[1], 5));
        Assert.False(map.TryAdd(values[1], 7));
        map[values[3]] = 5;
        // Moved away from 5 and back again: listed once, at its first-added place.
        map[values[2]] = 6;
        map[values[2]] = 5;
        map[values[0]] = 5;

        Assert.Equal([values[2], values[0], values[1], values[3]], map.EndingAt(5));
        Assert.Empty(map.EndingAt(6));
        Assert.Empty(map.EndingAt(3));
        Assert.Equal(5, map[values[1]]);
        Assert.True(map.TryGetValue(values[3], out int last));
        Assert.Equal(5, last);
        Assert.Equal(-1, map.GetValueOrDefault(b.Input("other", InputRole.Other, DataType.F32, new Shape(1)), -1));
    }
}
