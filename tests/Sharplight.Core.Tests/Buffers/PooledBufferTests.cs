using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Core.Tests.Buffers;

/// <summary>The owner types of docs/api/buffers.md (#1505): <see cref="PooledBuffer{T}"/>, <see cref="PooledBufferWriter{T}"/> and the pools.</summary>
public sealed class PooledBufferTests
{
    [Fact]
    public void A_rented_buffer_has_the_exact_length_and_goes_back_to_the_pool_once()
    {
        var pool = new CountingBufferPool();
        var buffer = pool.Rent<float>(37);
        Assert.Equal(37, buffer.Length);
        Assert.Equal(37, buffer.Span.Length);
        Assert.Equal(37, buffer.Memory.Length);
        buffer.Span.Fill(2f);
        Assert.Equal(Enumerable.Repeat(2f, 37), buffer.ToArray());
        Assert.Equal(1, pool.Outstanding);

        buffer.Dispose();
        buffer.Dispose();
        Assert.True(buffer.IsDisposed);
        Assert.Equal(0, pool.Outstanding);
        Assert.Equal(1, pool.Returned);
        Assert.Throws<ObjectDisposedException>(() => buffer.Span.Length);
        Assert.Throws<ObjectDisposedException>(() => buffer.Memory);
    }

    [Fact]
    public void Empty_and_wrapped_buffers_touch_no_pool()
    {
        var pool = new CountingBufferPool();
        using (var empty = pool.Rent<byte>(0))
        {
            Assert.Equal(0, empty.Length);
        }

        using (var copy = pool.RentCopy<int>([1, 2, 3]))
        {
            Assert.Equal([1, 2, 3], copy.ToArray());
        }

        var wrapped = PooledBuffer<int>.FromArray([4, 5]);
        Assert.Equal([4, 5], wrapped.ToArray());
        wrapped.Dispose();
        Assert.Equal(1, pool.Rented);
        Assert.Equal(0, pool.Outstanding);
        Assert.Throws<ArgumentOutOfRangeException>(() => pool.Rent<int>(-1));
    }

    [Fact]
    public void The_shared_pool_hands_out_exact_lengths_of_larger_arrays()
    {
        using var buffer = BufferPool.Shared.Rent<byte>(1000);
        Assert.Equal(1000, buffer.Length);
        Assert.Equal(1000, buffer.Span.Length);
        using var cleared = new ArrayBufferPool { ClearOnReturn = true }.Rent<byte>(10);
        Assert.Equal(10, cleared.Length);
    }

    [Fact]
    public void The_writer_grows_through_the_pool_and_detaches_without_copying()
    {
        var pool = new CountingBufferPool();
        using var writer = new PooledBufferWriter<int>(pool);
        for (int i = 0; i < 1000; i++)
        {
            writer.GetSpan(1)[0] = i;
            writer.Advance(1);
        }

        Assert.Equal(1000, writer.WrittenCount);
        Assert.Equal(Enumerable.Range(0, 1000), writer.WrittenSpan.ToArray());
        Assert.Equal(1, pool.Outstanding);
        Assert.Throws<InvalidOperationException>(() => writer.Advance(1_000_000));

        var detached = writer.DetachBuffer();
        Assert.Equal(1000, detached.Length);
        Assert.Equal(999, detached.Span[999]);
        Assert.Equal(0, writer.WrittenCount);
        Assert.Equal(1, pool.Outstanding);
        detached.Dispose();
        Assert.Equal(0, pool.Outstanding);

        writer.GetSpan(5);
        writer.Advance(5);
        writer.Dispose();
        writer.Dispose();
        Assert.Equal(0, pool.Outstanding);
        Assert.Throws<ObjectDisposedException>(() => writer.GetSpan());
    }

    [Theory]
    [InlineData(AudioEncodingFormat.WavPcm16)]
    [InlineData(AudioEncodingFormat.WavPcm24)]
    [InlineData(AudioEncodingFormat.WavFloat32)]
    public void The_wav_encoder_returns_its_results_to_the_registered_pool(AudioEncodingFormat format)
    {
        var pool = new CountingBufferPool();
        using var services = new ServiceCollection().AddSingleton<BufferPool>(pool).AddWavAudioCodecs().BuildServiceProvider();
        var encoder = services.GetRequiredService<IAudioFileEncoder>();
        var audio = new AudioBuffer(new[] { 0.25f, -0.5f, 0.75f }, 8000, 1);
        using var stream = new MemoryStream();
        WavFile.Write(stream, audio, format);

        using (var encoded = encoder.Encode(audio, new AudioEncodeOptions { Format = format }))
        {
            Assert.Equal(stream.ToArray(), encoded.ToArray());
            Assert.Equal(1, pool.Outstanding);
        }

        Assert.Equal(0, pool.Outstanding);
        using var writer = new PooledBufferWriter<byte>(pool);
        encoder.Encode(audio, writer, new AudioEncodeOptions { Format = format });
        Assert.Equal(stream.ToArray(), writer.WrittenSpan.ToArray());
        Assert.Throws<NotSupportedException>(() => encoder.Encode(audio, writer, new AudioEncodeOptions { Format = AudioEncodingFormat.OggOpus }));
    }

    /// <summary>
    /// Allocation check of the hottest path of this template area (#1505): a spoken answer encoded to WAV for the HTTP response. One second of
    /// 24 kHz mono is a 48 KB file; in steady state the pooled encode allocates only the owner object, where the array result allocated the
    /// file (plus, before #1505, a growing MemoryStream and a copy of the sample data). Each call is measured on its own and the median is checked
    /// (#1573, as #1551 did for the vision preprocessing check): the pool is <see cref="System.Buffers.ArrayPool{T}.Shared"/>, which drops its
    /// cached arrays on a gen-2 GC under memory pressure (a loaded machine running the full suite), so one call in a run may legitimately
    /// reallocate — averaged over 20 calls that read as a few hundred bytes per call.
    /// </summary>
    [Fact]
    public void Pooled_wav_encoding_allocates_only_the_owner()
    {
        var encoder = new WavAudioFileEncoder();
        var audio = new AudioBuffer(new float[24000], 24000, 1);
        for (int i = 0; i < 3; i++)
        {
            encoder.Encode(audio).Dispose();
        }

        const int Runs = 21;
        var pooled = new long[Runs];
        var copied = new long[Runs];
        for (int i = 0; i < Runs; i++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            encoder.Encode(audio).Dispose();
            pooled[i] = GC.GetAllocatedBytesForCurrentThread() - before;
        }

        for (int i = 0; i < Runs; i++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            using (var encoded = encoder.Encode(audio))
            {
                _ = encoded.ToArray();
            }

            copied[i] = GC.GetAllocatedBytesForCurrentThread() - before;
        }

        Array.Sort(pooled);
        Array.Sort(copied);
        long pooledMedian = pooled[Runs / 2];
        long copiedMedian = copied[Runs / 2];
        TestContext.Current.SendDiagnosticMessage(
            $"WAV encode of 1 s at 24 kHz: pooled median {pooledMedian} B / call (min {pooled[0]}, max {pooled[^1]}), array result {copiedMedian} B / call");
        Assert.True(pooledMedian < 256, $"pooled encode allocated {pooledMedian} B per call (median of {Runs}; per call: {string.Join(", ", pooled)})");
        Assert.True(copiedMedian >= 48_000, $"array result allocated {copiedMedian} B per call");
    }
}
