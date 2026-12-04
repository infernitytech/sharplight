using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Tests;

namespace Sharplight.Native.Tests;

/// <summary>
/// Buffer ownership of the C API (#1518, docs/c-api.md "Output buffers"): large result arrays in the host's allocator, no managed intermediate
/// copies on the speech path, per-call recording copies returned to the pool.
/// </summary>
public sealed unsafe class NativeBufferTests
{
    private const int Rate = 24_000;

    /// <summary>A stale model handle: the exports read their arguments, then fail on the handle.</summary>
    private const nint StaleModel = 0x7fff_0001;

    [Fact]
    public void Speech_samples_go_into_the_host_allocator()
    {
        var (pieces, whole) = Speech(seconds: 3);
        using var arena = new TestArena(1 << 22);
        var allocator = arena.Allocator();
        var result = NativeTaskResults.Speech(pieces, Rate, 1, "fake", TimeSpan.Zero, NativeOutput.Read(&allocator, "output"));
        try
        {
            Assert.Equal(1, arena.Calls);
            Assert.Equal((nuint)whole.FrameCount, result->Frames);
            Assert.True(arena.Contains(result->Samples, whole.Samples.Length * sizeof(float)));
            Assert.True(new ReadOnlySpan<float>(result->Samples, whole.Samples.Length).SequenceEqual(whole.Samples.Span));
            Assert.Equal("fake", Marshal.PtrToStringUTF8((nint)result->Voice));
        }
        finally
        {
            NativeMemory.Free(result);
        }
    }

    [Fact]
    public void A_refusing_allocator_is_out_of_memory_and_a_bad_one_an_invalid_argument()
    {
        var (pieces, _) = Speech(seconds: 1);
        using var arena = new TestArena(1 << 20);
        arena.Refuse = true;
        var allocator = arena.Allocator();
        var output = NativeOutput.Read(&allocator, "output");
        var refused = Assert.Throws<NativeApiException>(() => NativeTaskResults.Speech(pieces, Rate, 1, null, TimeSpan.Zero, output));
        Assert.Equal(NativeStatus.OutOfMemory, refused.Status);

        Assert.Equal(NativeStatus.InvalidArgument, ReadFailure(allocator with { Allocate = null }));
        Assert.Equal(NativeStatus.InvalidArgument, ReadFailure(allocator with { Reserved = 1 }));
        Assert.Equal(NativeStatus.InvalidArgument, ReadFailure(allocator with { StructSize = 4 }));
        Assert.False(NativeOutput.Read(null, "output").IsSet);
    }

    [Fact]
    public void Images_and_embeddings_go_into_the_host_allocator()
    {
        using var arena = new TestArena(1 << 20);
        var allocator = arena.Allocator();
        var output = NativeOutput.Read(&allocator, "output");
        var rgb = new byte[16 * 8 * 3];
        Random.Shared.NextBytes(rgb);
        var upscaled = NativeVisionResults.Upscale(new Vision.RgbImage(16, 8, rgb), 2, TimeSpan.Zero, output);
        var rows = new ReadOnlyMemory<float>[] { new float[] { 1, 2, 3 }, new float[] { 4, 5, 6 } };
        var embedded = NativeVisionResults.Embeddings(rows, TimeSpan.Zero, output);
        try
        {
            Assert.Equal(2, arena.Calls);
            Assert.True(arena.Contains(upscaled->Image.Pixels, rgb.Length));
            Assert.True(new ReadOnlySpan<byte>(upscaled->Image.Pixels, rgb.Length).SequenceEqual(rgb));
            Assert.True(arena.Contains(embedded->Embeddings, 6 * sizeof(float)));
            Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, new ReadOnlySpan<float>(embedded->Embeddings, 6).ToArray());
            Assert.False(arena.Contains(embedded->TokenCounts, sizeof(int))); // small arrays stay in the result
        }
        finally
        {
            NativeMemory.Free(upscaled);
            NativeMemory.Free(embedded);
        }
    }

    [Fact]
    public void Streamed_speech_is_written_piece_by_piece_without_a_managed_copy()
    {
        var (pieces, whole) = Speech(seconds: 10);
        var synthesizer = new FakeSpeechSynthesizer(pieces, whole);
        long streamed = 0;
        Run(synthesizer, &streamed, NativeOutput.None, check: whole);
        Assert.Equal(whole.FrameCount, streamed);

        // Warm, then measure: the 10 s answer (960 KB of samples) must not pass through a managed array (main concatenated it into one).
        for (int i = 0; i < 3; i++)
        {
            Run(synthesizer, &streamed, NativeOutput.None, check: null);
        }

        const int Runs = 10;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Runs; i++)
        {
            Run(synthesizer, &streamed, NativeOutput.None, check: null);
        }

        long streamedBytes = (GC.GetAllocatedBytesForCurrentThread() - before) / Runs;
        before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Runs; i++)
        {
            Run(synthesizer, null, NativeOutput.None, check: null);
        }

        long wholeBytes = (GC.GetAllocatedBytesForCurrentThread() - before) / Runs;
        using var arena = new TestArena(1 << 23);
        var allocator = arena.Allocator();
        Run(synthesizer, null, NativeOutput.Read(&allocator, "output"), check: whole, arena);
        TestContext.Current.SendDiagnosticMessage(
            $"sharplight_model_synthesize_speech writer, 10 s at 24 kHz ({whole.Samples.Length * sizeof(float)} B of samples): streamed {streamedBytes} B / call, whole {wholeBytes} B / call managed");
        Assert.True(streamedBytes < 64 * 1024, $"streamed speech allocated {streamedBytes} B per call");
        Assert.True(wholeBytes < 8 * 1024, $"whole speech allocated {wholeBytes} B per call");
    }

    [Fact]
    public void Recording_copies_of_the_exports_go_back_to_the_pool()
    {
        var pool = new CountingBufferPool();
        var previous = NativeBuffers.Pool;
        NativeBuffers.Pool = pool;
        try
        {
            var samples = new float[Rate];
            byte* error = null;
            nint result = 0;
            byte* label = (byte*)Marshal.StringToCoTaskMemUTF8("speech");
            try
            {
                fixed (float* recording = samples)
                {
                    delegate* unmanaged[Cdecl]<nint, float*, nuint, uint, uint, void*, nint*, byte**, int> detect = &Exports.ModelDetectVoice;
                    delegate* unmanaged[Cdecl]<nint, float*, nuint, uint, uint, void*, nint*, byte**, int> embed = &Exports.ModelEmbedAudio;
                    delegate* unmanaged[Cdecl]<nint, float*, nuint, uint, uint, byte**, nuint, void*, nint*, byte**, int> classify = &Exports.ModelClassifyAudio;
                    delegate* unmanaged[Cdecl]<nint, float*, nuint, uint, uint, void*, nint*, byte**, int> separate = &Exports.ModelSeparateAudio;
                    delegate* unmanaged[Cdecl]<nint, float*, nuint, uint, uint, void*, nint*, byte**, int> encode = &Exports.ModelEncodeAudio;
                    delegate* unmanaged[Cdecl]<nint, float*, nuint, uint, uint, void*, nint*, byte**, int> transcribe = &Exports.ModelTranscribe;
                    var statuses = new[]
                    {
                        detect(StaleModel, recording, Rate, Rate, 1, null, &result, null),
                        embed(StaleModel, recording, Rate, Rate, 1, null, &result, null),
                        classify(StaleModel, recording, Rate, Rate, 1, &label, 1, null, &result, null),
                        separate(StaleModel, recording, Rate, Rate, 1, null, &result, null),
                        encode(StaleModel, recording, Rate, Rate, 1, null, &result, &error),
                        transcribe(StaleModel, recording, Rate, Rate, 1, null, &result, null),
                    };
                    Assert.All(statuses, status => Assert.Equal((int)NativeStatus.InvalidArgument, status));
                    Assert.Equal(0, result);
                }
            }
            finally
            {
                NativeMemory.Free(error);
                Marshal.FreeCoTaskMem((nint)label);
            }

            Assert.Equal(6, pool.Rented);
            Assert.Equal(0, pool.Outstanding);
        }
        finally
        {
            NativeBuffers.Pool = previous;
        }
    }

    /// <summary>The status <see cref="NativeOutput.Read"/> fails with for <paramref name="allocator"/>.</summary>
    private static NativeStatus ReadFailure(NativeOutputAllocator allocator)
    {
        try
        {
            NativeOutput.Read(&allocator, "output");
        }
        catch (NativeApiException error)
        {
            return error.Status;
        }

        return NativeStatus.Ok;
    }

    /// <summary><paramref name="seconds"/> pieces of 1 s, and the same audio as one buffer.</summary>
    private static (AudioBuffer[] Pieces, AudioBuffer Whole) Speech(int seconds)
    {
        var all = new float[seconds * Rate];
        for (int i = 0; i < all.Length; i++)
        {
            all[i] = MathF.Sin(i * 0.01f) * 0.5f;
        }

        var pieces = Enumerable.Range(0, seconds).Select(s => new AudioBuffer(all.AsMemory(s * Rate, Rate), Rate)).ToArray();
        return (pieces, new AudioBuffer(all, Rate));
    }

    /// <summary>Runs the export's synthesis (streamed when <paramref name="streamed"/> is given) and frees the result.</summary>
    private static void Run(FakeSpeechSynthesizer synthesizer, long* streamed, NativeOutput output, AudioBuffer? check, TestArena? arena = null)
    {
        var result = NativeSpeechSynthesis.Run(synthesizer, "text", new Speech.SpeechSynthesisOptions(),
            streamed == null ? null : &OnAudio, streamed, 0, output, TestContext.Current.CancellationToken);
        try
        {
            if (check is not null)
            {
                Assert.Equal((nuint)check.FrameCount, result->Frames);
                Assert.True(new ReadOnlySpan<float>(result->Samples, check.Samples.Length).SequenceEqual(check.Samples.Span));
            }

            if (arena is not null)
            {
                Assert.True(arena.Contains(result->Samples, check!.Samples.Length * sizeof(float)));
            }
        }
        finally
        {
            NativeMemory.Free(result);
        }
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void OnAudio(void* userData, NativeAudioChunk* chunk) => *(long*)userData += (long)chunk->Frames;
}
