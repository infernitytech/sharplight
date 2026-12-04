using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Core.Tests.Models;

/// <summary>
/// Whole-tensor reads of a <see cref="WeightInfo"/> (#1519, docs/api/buffers.md): <see cref="WeightInfo.Read(Span{byte})"/> into the caller's
/// buffer and <see cref="WeightInfo.ReadPooled"/> as an owner, which replaced the array-returning <c>ReadAll()</c> of importers and converters.
/// </summary>
public sealed class WeightReadTests
{
    private static WeightInfo Weight(byte[] bytes, Shape shape) => new() { Name = "w", Type = DataType.F32, Shape = shape, Source = new MemoryWeightSource(bytes) };

    [Fact]
    public void Read_fills_a_buffer_of_the_tensors_length_and_refuses_another_length()
    {
        byte[] bytes = [.. Enumerable.Range(0, 24).Select(i => (byte)i)];
        var weight = Weight(bytes, new Shape(2, 3));
        var destination = new byte[24];
        weight.Read(destination);
        Assert.Equal(bytes, destination);
        Assert.Throws<ArgumentException>(() => weight.Read(new byte[23]));
        Assert.Throws<ArgumentException>(() => weight.Read(new byte[25]));
    }

    [Fact]
    public void A_pooled_read_goes_back_to_the_pool_on_dispose()
    {
        byte[] bytes = [.. Enumerable.Range(0, 64).Select(i => (byte)(i * 3))];
        var weight = Weight(bytes, new Shape(4, 4));
        var pool = new CountingBufferPool();
        using (var read = weight.ReadPooled(pool))
        {
            Assert.Equal(bytes, read.ToArray());
            Assert.Equal(1, pool.Outstanding);
        }

        Assert.Equal(0, pool.Outstanding);
        Assert.Equal(1, pool.Returned);
    }

    [Fact]
    public void A_failed_pooled_read_returns_its_buffer()
    {
        var weight = new WeightInfo { Name = "w", Type = DataType.F32, Shape = new Shape(4), Source = new FailingSource() };
        var pool = new CountingBufferPool();
        Assert.Throws<IOException>(() => weight.ReadPooled(pool));
        Assert.Equal(1, pool.Rented);
        Assert.Equal(0, pool.Outstanding);
    }

    /// <summary>
    /// Allocation check of a converted path: a derived weight that re-lays out its source (<see cref="WeightInfo.TransposeRowBlocks"/>, as
    /// importers do for convolution kernels and transposed projections while a package is converted) reads the source into a pooled buffer, so
    /// producing it allocates the result only. With the array read it allocated the source's bytes as well (2x).
    /// </summary>
    [Fact]
    public void A_derived_re_layout_allocates_only_its_result()
    {
        const int Rows = 64;
        const int A = 64;
        const int B = 64;
        int bytes = Rows * A * B * sizeof(float);
        var source = Weight(new byte[bytes], new Shape(Rows, A * B));
        var transposed = source.TransposeRowBlocks("t", A, B);
        var check = new byte[bytes];
        for (int i = 0; i < 3; i++)
        {
            transposed.Source.Read(0, check);
            transposed.Source.Release();
        }

        const int Runs = 10;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Runs; i++)
        {
            transposed.Source.Materialize();
            transposed.Source.Release();
        }

        long derived = (GC.GetAllocatedBytesForCurrentThread() - before) / Runs;
        before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Runs; i++)
        {
            _ = source.ReadArray();
        }

        long arrayRead = (GC.GetAllocatedBytesForCurrentThread() - before) / Runs;
        TestContext.Current.SendDiagnosticMessage(
            $"TransposeRowBlocks of a {bytes} B tensor: {derived} B / production (result {bytes} B); an array read of the source alone {arrayRead} B");
        Assert.True(derived < bytes + 4096, $"producing the derived weight allocated {derived} B for a {bytes} B result");
        Assert.True(arrayRead >= bytes, $"array read allocated {arrayRead} B");
    }

    private sealed class FailingSource : IWeightSource
    {
        public long ByteLength => 16;

        public void Read(long offset, Span<byte> destination) => throw new IOException("read failed");
    }
}
