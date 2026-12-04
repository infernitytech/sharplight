using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The activation arena of graphs with many independent branches and of reshape copies (#1273: OneFormer DiNAT-L asked Metal for a 57 GB
/// arena). No device: the lowering alone.
/// </summary>
public sealed class ScheduleMemoryTests
{
    private const int Channels = 64;
    private const int Chunks = 16;
    private const int Queries = 2048;                 // queries per chunk
    private const int Window = 64;                    // keys per query
    private const int Rows = Chunks * Queries;        // 32,768 rows of 64 channels
    private const int ChunkRows = Queries * Window;   // gathered rows per chunk: 131,072 x 64 f32 = 32 MiB

    private static KernelProgram Lower(GraphSegment segment) => GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
    {
        Target = ShaderTarget.CudaSource,
        Features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
        MaxSharedMemory = 49152,
        ComputeUnits = 82,
        Compile = new CompileOptions { MaxTokens = Rows },
    });

    private static long Arena(KernelProgram program) => program.Buffers.Single(b => b.Kind == BufferKind.Activations && b.Name == "activations").Bytes;

    private static GraphSegment Segment(TG tg, Value input)
    {
        var graph = tg.B.Build();
        return new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [input], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
    }

    // The keys of the queries of a chunk: Window rows around each query (wrapping).
    private static Value Keys(TG tg, string name, int chunk)
    {
        var data = new byte[ChunkRows * sizeof(int)];
        for (int i = 0; i < ChunkRows; i++)
        {
            BitConverter.TryWriteBytes(data.AsSpan(i * sizeof(int)), ((chunk * Queries) + (i / Window) + (i % Window)) % Rows);
        }

        return tg.B.Constant(name, DataType.I32, new Shape(ChunkRows), data);
    }

    /// <summary>
    /// A layer like DiNAT's chunked neighborhood attention: every chunk of 2,048 queries gathers their 64 keys and values each (32 MiB per
    /// gather) from the same projections and attends to them. The chunks are independent, so sorting by level would gather all of them
    /// before any chunk's products (16 x 2 x 32 MiB live); the lowering keeps graph order instead, where one chunk's gathers are live at a time.
    /// </summary>
    [Fact]
    public void IndependentChunksAreNotAllGatheredAtOnce()
    {
        var tg = new TG();
        var x = tg.InF("x", Rows, Channels);
        var h = x;
        for (int layer = 0; layer < 2; layer++)
        {
            var q = tg.B.MatMul(h, tg.RandW($"wq{layer}", DataType.F32, 0.05f, Channels, Channels));
            var k = tg.B.MatMul(h, tg.RandW($"wk{layer}", DataType.F32, 0.05f, Channels, Channels));
            var v = tg.B.MatMul(h, tg.RandW($"wv{layer}", DataType.F32, 0.05f, Channels, Channels));
            var parts = new Value[Chunks];
            for (int c = 0; c < Chunks; c++)
            {
                var keys = Keys(tg, $"keys{layer}_{c}", c);
                var qc = tg.B.Reshape(tg.B.Slice(q, 0, (long)c * Queries, Queries), Queries, 1, Channels);
                var kc = tg.B.Reshape(tg.B.Gather(k, keys), Queries, Window, Channels);
                var vc = tg.B.Reshape(tg.B.Gather(v, keys), Queries, Window, Channels);
                var scores = tg.B.Emit1("BatchMatMul", [qc, kc], Attributes.From(("trans_b", true), ("alpha", 0.125f)));
                var probs = tg.B.Emit1("Softmax", [scores]);
                parts[c] = tg.B.Reshape(tg.B.Emit1("BatchMatMul", [probs, vc]), Queries, Channels);
            }

            h = tg.B.Concat(0, parts);
        }

        tg.B.Output("y", h);
        long arena = Arena(Lower(Segment(tg, x)));
        long chunkBytes = (long)ChunkRows * Channels * sizeof(float);
        Assert.True(arena < 8 * chunkBytes, $"arena {arena} bytes: more than a few chunks' gathers ({chunkBytes} bytes each) live at once");
    }

    /// <summary>
    /// A reshape of permuted data is a copy; the copy is released with its input's root instead of staying in the arena for the rest of
    /// the segment (before #1273 every copy did: DiNAT's 41 layers kept all their gathered keys and values).
    /// </summary>
    [Fact]
    public void ReshapeCopiesAreReleased()
    {
        const int Steps = 12;
        var tg = new TG();
        var x = tg.InF("x", 256, 4 * Channels);
        var h = x;
        for (int i = 0; i < Steps; i++)
        {
            var copied = tg.B.Reshape(tg.B.Permute(tg.B.Reshape(h, 256, 4, Channels), 1, 0, 2), 256, 4 * Channels);
            h = tg.B.MatMul(copied, tg.RandW($"w{i}", DataType.F32, 0.05f, 4 * Channels, 4 * Channels));
        }

        tg.B.Output("y", h);
        long arena = Arena(Lower(Segment(tg, x)));
        long copy = 256L * 4 * Channels * sizeof(float);
        Assert.True(arena < 6 * copy, $"arena {arena} bytes: the reshape copies ({copy} bytes each) of {Steps} steps are not released");
    }
}
