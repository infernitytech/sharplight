using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Arena placement alternatives (#608, benchmarks §281): with <see cref="LoweringOptions.PlacementAlternatives"/> a segment whose arena
/// rules place anything differently gets the other rules' launches too, over the first lowering's buffers and differing only in arena
/// offsets, so a backend can run any of them (CUDA measures them and keeps the fastest). No device: the lowering alone.
/// </summary>
public sealed class ArenaPlacementAlternativesTests
{
    /// <summary>
    /// Two matmul chains of different widths side by side: from the third level on, a writer finds the bytes of its own chain's dead
    /// values (accessed by its ancestors only) and of the other chain's (fresh), so the rules choose different blocks.
    /// </summary>
    private static GraphSegment Build()
    {
        var tg = new TG();
        var x = tg.InF("x", 64, 256);
        var a = x;
        var b = x;
        for (int i = 0; i < 5; i++)
        {
            a = tg.B.MatMul(a, tg.RandW($"wa{i}", DataType.F32, 0.03f, 256, 256));
            b = tg.B.MatMul(b, tg.RandW($"wb{i}", DataType.F32, 0.03f, 256, 256));
            b = tg.B.Unary("Tanh", tg.B.MatMul(b, tg.RandW($"wc{i}", DataType.F32, 0.03f, 256, 256)));
        }

        tg.B.Output("a", a);
        tg.B.Output("b", b);
        var graph = tg.B.Build();
        return new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
    }

    private static KernelProgram Lower(bool alternatives) => GraphLowerer.Lower(Build(), new SlangCompiler(), new LoweringOptions
    {
        Target = ShaderTarget.CudaSource,
        Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
        MaxSharedMemory = 49152,
        ComputeUnits = 82,
        Compile = new CompileOptions { MaxTokens = 64 },
        PlacementAlternatives = alternatives,
    });

    [Fact]
    public void AlternativesDifferOnlyInArenaOffsets()
    {
        var program = Lower(alternatives: true);
        Assert.NotEmpty(program.PlacementAlternatives);
        Assert.Empty(Lower(alternatives: false).PlacementAlternatives);
        var buffers = program.Buffers.ToHashSet();
        var arena = program.Buffers.Single(b => b.Kind == BufferKind.Activations && b.Name == "activations");
        foreach (var launches in program.PlacementAlternatives)
        {
            Assert.Equal(program.Launches.Count, launches.Count);
            bool moved = false;
            for (int i = 0; i < launches.Count; i++)
            {
                var (mine, theirs) = (program.Launches[i], launches[i]);
                Assert.Equal(mine.Name, theirs.Name);
                Assert.Equal(mine.Args.Count, theirs.Args.Count);
                for (int k = 0; k < mine.Args.Count; k++)
                {
                    if (theirs.Args[k] is PointerArg p)
                    {
                        var q = Assert.IsType<PointerArg>(mine.Args[k]);
                        Assert.Same(q.Buffer, p.Buffer);
                        Assert.Contains(p.Buffer, buffers);
                        Assert.True(p.Buffer == arena || p.ByteOffset == q.ByteOffset, $"{mine.Name}: a non-arena pointer moved");
                        moved |= p.ByteOffset != q.ByteOffset;
                    }
                    else
                    {
                        Assert.Equal(mine.Args[k], theirs.Args[k]);
                    }
                }

                foreach (var r in theirs.Reads.Concat(theirs.Writes))
                {
                    Assert.Contains(r.Buffer, buffers);
                    Assert.True(r.Buffer != arena || r.End <= arena.Bytes, $"{mine.Name}: beyond the arena");
                }
            }

            Assert.True(moved, "an alternative equal to the program's launches");
        }
    }

    [Fact]
    public void AlternativesHaveOtherHazards()
    {
        var program = Lower(alternatives: true);
        var mine = HazardTracker.Dependencies(program.Launches);
        Assert.Contains(program.PlacementAlternatives, launches =>
        {
            var theirs = HazardTracker.Dependencies(launches);
            return Enumerable.Range(0, mine.Length).Any(i => !mine[i].Order().SequenceEqual(theirs[i].Order()));
        });
    }
}
