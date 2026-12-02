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
        => new() { Name = name, Type = DataType.F32, Shape = new Shape([.. dims.Select(d => (Dim)d)]), Source = new MappedSource((nint)_base, _length, offset, dims.Aggregate(4L, (a, d) => a * d), _path) };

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
        var ranges = MappedWeightWarmup.Ranges(model.Graph, model.Plan, new CompileOptions { MaxTokens = 1, ContextLength = 1 }, out long copied, out long available, out long total);
        Assert.Equal([new MappedWeightWarmup.WarmupRange((nint)(_base + s_dense), (long)Width * Width * sizeof(float), _path, s_dense)], ranges);
        Assert.Equal(0, copied);
        Assert.True(available > 0);
        Assert.True(total > 0);
    }

    [Fact]
    public void ReserveIsAnEighthOfTheMacUpTo4GiB()
    {
        // #945: 4 GiB on Linux whatever the machine; on macOS total / 8, at most 4 GiB.
        Assert.Equal(4L << 30, MappedWeightWarmup.ReserveBytes(16L << 30, macOS: false));
        Assert.Equal(2L << 30, MappedWeightWarmup.ReserveBytes(16L << 30, macOS: true));
        Assert.Equal(1L << 30, MappedWeightWarmup.ReserveBytes(8L << 30, macOS: true));
        Assert.Equal(4L << 30, MappedWeightWarmup.ReserveBytes(64L << 30, macOS: true));
        Assert.Equal(4L << 30, MappedWeightWarmup.ReserveBytes(0, macOS: true));
    }

    [Fact]
    public void FitKeepsTheRangesInOrderThatFitAndCutsTheNextToWholePieces()
    {
        const long M = 1L << 20;
        nint b = 0x10000000;
        MappedWeightWarmup.WarmupRange[] ranges = [new(b, 100 * M, "f", 0), new(b + (nint)(100 * M), 100 * M, "f", 100 * M), new(b + (nint)(200 * M), 100 * M, "f", 200 * M)];

        // Everything fits.
        Assert.Equal(ranges, MappedWeightWarmup.Fit(ranges, 300 * M, r => r.Bytes, out long needed));
        Assert.Equal(300 * M, needed);

        // 150 MB: the first range and 48 MB (whole 8 MiB pieces) of the second; the third is left out.
        var fit = MappedWeightWarmup.Fit(ranges, 150 * M, r => r.Bytes, out needed);
        Assert.Equal([ranges[0], ranges[1] with { Bytes = 48 * M }], fit);
        Assert.Equal(300 * M, needed);

        // Ranges already in memory need nothing: the first is cached, so the next two fit 200 MB.
        Assert.Equal(ranges, MappedWeightWarmup.Fit(ranges, 200 * M, r => r.Start == b ? 0 : r.Bytes, out needed));
        Assert.Equal(200 * M, needed);

        // Half of the second range cached: it needs 50 MB for 100 MB of range; 30 MB left gives 60 MB → 56 MB.
        fit = MappedWeightWarmup.Fit(ranges, 130 * M, r => r == ranges[1] ? 50 * M : r.Bytes, out _);
        Assert.Equal([ranges[0], ranges[1] with { Bytes = 56 * M }], fit);

        // No room at all.
        Assert.Empty(MappedWeightWarmup.Fit(ranges, -5 * M, r => r.Bytes, out _));
    }

    [Fact]
    public void ResidentBytesCountsTheTouchedPages()
    {
        long page = Environment.SystemPageSize;
        MappedFileReads.Touch(_base, _length, page);
        Assert.Equal(_length - 96, MappedFileReads.ResidentBytes(_base + 96, _length - 96, page));
        Assert.Equal(0, MappedFileReads.ResidentBytes(_base, 0, page));
    }

    [Fact]
    public void WarmUpReadsARangeAndStopsOnDispose()
    {
        using (var all = new MappedWeightWarmup([new((nint)_base + 96, _length - 96)]))
        {
            all.Wait();
            Assert.True(all.IsComplete);
        }

        // Stopping in the middle joins the threads (the mapping goes away afterwards).
        new MappedWeightWarmup([new((nint)_base, _length)]).Dispose();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WarmUpThroughFileReadsReadsEveryPiece(bool withFile)
    {
        // The macOS form (#937), which also runs elsewhere: file reads of the pieces, then a touch; without a file only the touch.
        // Unaligned starts and a missing file leave nothing behind.
        long mid = 4096 + 100;
        using (var all = new MappedWeightWarmup(
            [new((nint)_base + 96, mid - 96, withFile ? _path : null, 96), new((nint)_base + (nint)mid, _length - mid, withFile ? _path : null, mid)],
            readFiles: true))
        {
            all.Wait();
            Assert.True(all.IsComplete);
        }

        using (var missing = new MappedWeightWarmup([new((nint)_base, _length, _path + ".missing", 0)], readFiles: true))
        {
            missing.Wait();
            Assert.True(missing.IsComplete);
        }

        Assert.Equal(1f, ((float*)(_base + s_dense))[0]);
    }

    [Fact]
    public void AdjacentRangesOfTheSameFileAreMerged()
    {
        nint b = (nint)_base;
        var merged = MappedWeightWarmup.Merge(
        [
            new(b, 100, "f", 0), new(b + 100, 50, "f", 100), // continue each other
            new(b + 150, 10, "f", 500),                      // adjacent in memory, not in the file
            new(b + 160, 10, "g", 510),                      // another file
            new(b + 170, 0),                                 // empty
            new(b + 300, 8), new(b + 308, 8),                // no file, adjacent
        ]);
        Assert.Equal(
        [
            new MappedWeightWarmup.WarmupRange(b, 150, "f", 0), new(b + 150, 10, "f", 500), new(b + 160, 10, "g", 510), new(b + 300, 16),
        ], merged);
    }

    private sealed class MappedSource(nint start, long length, long offset, long bytes, string path) : IWeightSource
    {
        public bool TryGetFileRange(out string filePath, out long fileOffset)
        {
            (filePath, fileOffset) = (path, offset);
            return true;
        }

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
