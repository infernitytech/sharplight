using System.IO.MemoryMappedFiles;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>Weights in a memory-mapped file: the read-ahead of gathered rows (<see cref="TableReadAhead"/>) and the background warm-up (<see cref="MappedWeightWarmup"/>).</summary>
public sealed unsafe class MappedWeightTests : IDisposable
{
    private const int Width = 64;
    private const int Heads = 3;
    private const long TableOffset = 4096 + 96;
    private static readonly long s_rows = TableReadAhead.MinTableBytes / (Width * sizeof(float)) + 10;
    private static readonly long s_dense = TableOffset + (s_rows * Width * sizeof(float));
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"sharplight-mapped-{Guid.NewGuid():N}.bin");
    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private readonly byte* _base;
    private readonly long _length = s_dense + (Width * Width * sizeof(float));

    public MappedWeightTests()
    {
        using (var stream = new FileStream(_path, FileMode.CreateNew))
        {
            // Sparse: only the last row of the table and the dense weight hold data.
            stream.SetLength(_length);
        }

        _file = MemoryMappedFile.CreateFromFile(_path, FileMode.Open);
        _view = _file.CreateViewAccessor();
        byte* pointer = null;
        _view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
        _base = pointer;
        for (int i = 0; i < Width; i++)
        {
            ((float*)(_base + s_dense))[i * Width + i] = 1;
            ((float*)(_base + TableOffset))[(s_rows - 1) * Width + i] = i + 1;
            ((float*)(_base + TableOffset))[i] = -i;
        }
    }

    public void Dispose()
    {
        _view.SafeMemoryMappedViewHandle.ReleasePointer();
        _view.Dispose();
        _file.Dispose();
        File.Delete(_path);
    }

    private WeightInfo Mapped(string name, long offset, params long[] dims)
        => new() { Name = name, Type = DataType.F32, Shape = new Shape([.. dims.Select(d => (Dim)d)]), Source = new MappedSource((nint)_base, _length, offset, dims.Aggregate(4L, (a, d) => a * d)) };

    private ComputeGraph BuildGraph(out Value ids)
    {
        var tg = new TestGraph();
        tg.Weights["table"] = Mapped("table", TableOffset, s_rows, Width);
        tg.Weights["dense"] = Mapped("dense", s_dense, Width, Width);
        ids = tg.In("ids", DataType.I32, TestGraph.T, Heads);
        var table = tg.B.Weight("table");
        var all = ids;
        var rows = Enumerable.Range(0, Heads).Select(h => tg.B.Gather(table, tg.B.Reshape(tg.B.Slice(all, 1, h, 1), 0))).ToArray();
        tg.B.Output("y", tg.B.MatMul(tg.B.Add(tg.B.Add(rows[0], rows[1]), rows[2]), tg.B.Weight("dense")));
        return tg.B.Build();
    }

    [Fact]
    public void GatheredRowsOfALargeMappedTableAreReadAheadAndCorrect()
    {
        using var model = Kit.Compile(BuildGraph(out var ids), maxTokens: 256);
        // Many rows (several work items) and one; the first and the last row of the table, at the mapping's end.
        foreach (int tokens in new[] { 200, 1 })
        {
            var input = new int[tokens * Heads];
            for (int t = 0; t < tokens; t++)
            {
                input[t * Heads] = (int)(s_rows - 1);
                input[t * Heads + 1] = 0;
                input[t * Heads + 2] = (int)(1 + t * 37 % (s_rows - 2));
            }

            Kit.Set(model, ids, input);
            var p = Kit.P(tokens);
            model.Run(p);
            float[] y = Kit.Out(model, "y", p);
            Assert.All(y, v => Assert.Equal(1f, v));
        }
    }

    [Fact]
    public void AnIndexOutsideTheTableStillThrows()
    {
        using var model = Kit.Compile(BuildGraph(out var ids));
        Kit.Set(model, ids, [0, (int)s_rows, -1]);
        Assert.ThrowsAny<Exception>(() => model.Run(Kit.P(1)));
    }

    [Fact]
    public void OnlyWeightsOtherThanTablesAreWarmedUp()
    {
        using var model = Kit.Compile(BuildGraph(out _));
        var ranges = MappedWeightWarmup.Ranges(model.Graph, model.Plan, new CompileOptions { MaxTokens = 1, ContextLength = 1 }, out long copied, out long available);
        Assert.Equal([((nint)(_base + s_dense), (long)Width * Width * sizeof(float))], ranges);
        Assert.Equal(0, copied);
        Assert.True(available > 0);
    }

    [Fact]
    public void WarmUpReadsARangeAndStopsOnDispose()
    {
        using (var all = new MappedWeightWarmup([((nint)_base + 96, _length - 96)]))
        {
            all.Wait();
            Assert.True(all.IsComplete);
        }

        // Stopping in the middle joins the threads (the mapping goes away afterwards).
        new MappedWeightWarmup([((nint)_base, _length)]).Dispose();
    }

    private sealed class MappedSource(nint start, long length, long offset, long bytes) : IWeightSource
    {
        public long ByteLength => bytes;

        public void Read(long off, Span<byte> destination) => new ReadOnlySpan<byte>((byte*)start + offset + off, destination.Length).CopyTo(destination);

        public nint TryGetPointer() => start + (nint)offset;

        public bool TryGetMapping(out nint mappingBase, out long mappingLength)
        {
            (mappingBase, mappingLength) = (start, length);
            return true;
        }
    }
}
