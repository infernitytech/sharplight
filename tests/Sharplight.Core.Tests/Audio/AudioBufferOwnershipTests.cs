using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Core.Tests.Audio;

/// <summary>
/// Ownership of audio results (#1513, docs/api/buffers.md): <see cref="AudioBuffer"/>, <see cref="CodecCodes"/> and <see cref="AudioEmbeddingResult"/>
/// own pooled memory when built over a <see cref="PooledBuffer{T}"/> and nothing when built over caller memory; conversions always return a new object.
/// </summary>
public sealed class AudioBufferOwnershipTests
{
    [Fact]
    public void Pooled_audio_goes_back_to_its_pool_once_and_caller_audio_stays_valid()
    {
        var pool = new CountingBufferPool();
        var audio = AudioBuffer.CopyOf([0.1f, 0.2f, 0.3f, 0.4f], 8000, 2, pool);
        Assert.True(audio.IsPooled);
        Assert.Equal(1, pool.Outstanding);
        Assert.Equal([0.1f, 0.2f, 0.3f, 0.4f], audio.Samples.ToArray());
        using (var result = new SpeechSynthesisResult(audio, null))
        {
            Assert.Equal(2, result.Audio.FrameCount);
        }

        Assert.Equal(0, pool.Outstanding);
        audio.Dispose();
        Assert.Equal(1, pool.Returned);
        Assert.Throws<ObjectDisposedException>(() => audio.Samples);
        Assert.Equal(2, audio.FrameCount);

        float[] samples = [0.5f, 0.25f];
        var caller = new AudioBuffer(samples, 8000);
        Assert.False(caller.IsPooled);
        caller.Dispose();
        Assert.Equal(samples, caller.Samples.ToArray());
    }

    [Fact]
    public void Conversions_rent_from_the_given_pool_and_unchanged_ones_are_views_that_own_nothing()
    {
        var pool = new CountingBufferPool();
        using var stereo = AudioBuffer.CopyOf([0.2f, 0.4f, 0.2f, 0.4f, 0.2f, 0.4f, 0.2f, 0.4f], 8000, 2, pool);
        using (var mono = stereo.ToMono(pool))
        {
            Assert.True(mono.IsPooled);
            Assert.Equal(2, pool.Outstanding);
            using var view = mono.ConvertTo(8000, 1, pool);
            Assert.NotSame(mono, view);
            Assert.False(view.IsPooled);
            Assert.Equal(2, pool.Outstanding);
        }

        using (var input = stereo.ConvertTo(16000, 1, pool))
        {
            // The averaged intermediate went back already; only the result is out.
            Assert.Equal((1, 16000, 8), (input.Channels, input.SampleRate, input.FrameCount));
            Assert.Equal(2, pool.Outstanding);
        }

        using (var surround = stereo.ConvertTo(16000, 3, pool))
        {
            Assert.Equal(3, surround.Channels);
            Assert.Equal(2, pool.Outstanding);
        }

        Assert.Equal(1, pool.Outstanding);
        Assert.Equal(pool.Rented - 1, pool.Returned);
    }

    [Fact]
    public void Codes_and_embeddings_return_their_buffers_and_keep_borrowed_views_until_then()
    {
        var pool = new CountingBufferPool();
        var values = pool.RentCopy<int>([1, 2, 3, 4, 5, 6]);
        var scales = pool.RentCopy<float>([0.5f]);
        var codes = new CodecCodes(2, 3, values, scales);
        Assert.Equal([4, 5, 6], codes.Codebook(1).ToArray());
        Assert.Equal(0.5f, codes.Scales.Span[0]);
        Assert.Equal(2, pool.Outstanding);
        codes.Dispose();
        codes.Dispose();
        Assert.Equal(0, pool.Outstanding);
        Assert.Throws<ObjectDisposedException>(() => codes.Values);
        Assert.Throws<ObjectDisposedException>(() => codes.Scales);

        var embedding = new AudioEmbeddingResult(pool.RentCopy<float>([0.6f, 0.8f]));
        Assert.Equal(0.8f, embedding.Embedding.Span[1]);
        embedding.Dispose();
        Assert.Equal(0, pool.Outstanding);
        Assert.Throws<ObjectDisposedException>(() => embedding.Embedding);

        using var callerCodes = new CodecCodes(1, 2, new[] { 7, 8 });
        callerCodes.Dispose();
        Assert.Equal([7, 8], callerCodes.Values.ToArray());
    }

    /// <summary>
    /// Allocation check of the front of every speech / audio request (#1513): converting a 1 s, 48 kHz stereo recording to the 16 kHz mono a
    /// recognizer consumes. Pooled, a call allocates only the result objects and owners (192 B on fedora-ws); the array results allocated the 192 KB mono
    /// intermediate and the 64 KB result.
    /// </summary>
    [Fact]
    public void Pooled_conversion_to_model_input_allocates_only_the_owners()
    {
        var recording = new AudioBuffer(new float[48000 * 2], 48000, 2);
        for (int i = 0; i < 3; i++)
        {
            recording.ConvertTo(16000, 1).Dispose();
        }

        const int Runs = 10;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Runs; i++)
        {
            using var input = recording.ConvertTo(16000, 1);
        }

        long pooled = (GC.GetAllocatedBytesForCurrentThread() - before) / Runs;
        before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Runs; i++)
        {
            using var mono = recording.ToMono();
            using var input = mono.Resample(16000);
            _ = mono.Samples.ToArray();
            _ = input.Samples.ToArray();
        }

        long copied = (GC.GetAllocatedBytesForCurrentThread() - before) / Runs;
        TestContext.Current.SendDiagnosticMessage($"48 kHz stereo -> 16 kHz mono, 1 s: pooled {pooled} B / call, with array copies {copied} B / call");
        // 192 B in isolation (two AudioBuffer objects and a PooledBuffer); the margin covers tiering / pool bookkeeping in a parallel suite run,
        // far below one sample array (64 KB).
        Assert.True(pooled < 4096, $"pooled conversion allocated {pooled} B per call");
        Assert.True(copied >= 256_000, $"array copies allocated {copied} B per call");
    }
}
