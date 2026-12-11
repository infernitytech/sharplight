using System.Runtime.InteropServices;
using Sharplight.Audio;

namespace Sharplight.Native.Tests;

/// <summary>
/// The streaming voice activity functions (#2873) through the exports: audio pushed in uneven pieces gives the probabilities of the whole-buffer
/// <c>sharplight_model_detect_voice</c>. Needs the Silero GGUF (the op15 export, written by tools/audio-reference/silero_vad_gguf.py; the native library
/// reads GGUF and .slm only) and jfk.wav; skipped without them.
/// </summary>
public sealed unsafe class NativeVadStreamTests : IDisposable
{
    private static readonly string Model = Path.Combine(Home(), "models/audio-models/silero-vad/silero-vad-v6.3.gguf");
    private static readonly string Wav = Path.Combine(Home(), "models/audio/jfk.wav");

    private readonly string _storage = Path.Combine(Path.GetTempPath(), "sharplight-vad-stream-" + Guid.NewGuid().ToString("N"));
    private nint _engine;
    private nint _model;

    public void Dispose()
    {
        if (_model != 0)
        {
            ((delegate* unmanaged[Cdecl]<nint, byte**, int>)&Exports.ModelDestroy)(_model, null);
        }

        if (_engine != 0)
        {
            ((delegate* unmanaged[Cdecl]<nint, byte**, int>)&Exports.EngineDestroy)(_engine, null);
        }

        if (Directory.Exists(_storage))
        {
            Directory.Delete(_storage, recursive: true);
        }
    }

    [Fact]
    public void Pieces_of_any_size_give_the_whole_recording_probabilities()
    {
        RequireAssets();

        Open();
        var audio = WavFile.Read(Wav);
        Assert.Equal(1, audio.Channels);
        var samples = audio.Samples.ToArray();
        var expected = DetectProbabilities(samples, (uint)audio.SampleRate);
        Assert.True(expected.Length > 100);

        var stream = Create(0);
        var info = new NativeVadStreamInfo { StructSize = (uint)sizeof(NativeVadStreamInfo) };
        Check(((delegate* unmanaged[Cdecl]<nint, void*, byte**, int>)&Exports.VadStreamGetInfo)(stream, &info, null));
        Assert.Equal((uint)audio.SampleRate, info.SampleRate);
        Assert.Equal(info.SampleRate, info.DetectorSampleRate);
        Assert.True(info.FrameSamples > 0);
        Assert.Equal(info.FrameSamples * 1000.0 / info.DetectorSampleRate, info.FrameMs, 6);

        var actual = new List<float>();
        int[] pieces = [1, 300, 777, 4096];
        int position = 0;
        for (int i = 0; position < samples.Length; i++)
        {
            int count = i < pieces.Length ? pieces[i] : samples.Length - position;
            count = Math.Min(count, samples.Length - position);
            actual.AddRange(Push(stream, samples.AsSpan(position, count)));
            position += count;
        }

        actual.AddRange(Flush(stream));
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-6f, $"probability {i}: {actual[i]} instead of {expected[i]}");
        }

        // Flush started the stream over: the same audio again gives the same probabilities.
        var again = new List<float>(Push(stream, samples));
        again.AddRange(Flush(stream));
        Assert.Equal(expected.Length, again.Count);
        Assert.True(Math.Abs(expected[^1] - again[^1]) < 1e-6f);

        Check(((delegate* unmanaged[Cdecl]<nint, byte**, int>)&Exports.VadStreamDestroy)(stream, null));
    }

    [Fact]
    public void A_buffer_smaller_than_the_frame_count_is_refused_and_a_stream_resamples()
    {
        RequireAssets();

        Open();
        var stream = Create(8000);
        var info = new NativeVadStreamInfo { StructSize = (uint)sizeof(NativeVadStreamInfo) };
        Check(((delegate* unmanaged[Cdecl]<nint, void*, byte**, int>)&Exports.VadStreamGetInfo)(stream, &info, null));
        Assert.Equal(8000u, info.SampleRate);

        var samples = new float[8000 * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = MathF.Sin(i * 0.05f) * 0.3f;
        }

        nuint needed = 0;
        Check(((delegate* unmanaged[Cdecl]<nint, nuint, nuint*, byte**, int>)&Exports.VadStreamFrameCount)(stream, (nuint)samples.Length, &needed, null));
        Assert.True(needed > 0);

        byte* error = null;
        nuint written = 99;
        float small = 0;
        fixed (float* input = samples)
        {
            int status = ((delegate* unmanaged[Cdecl]<nint, float*, nuint, float*, nuint, nuint*, byte**, int>)&Exports.VadStreamPush)(
                stream, input, (nuint)samples.Length, &small, needed - 1, &written, &error);
            Assert.Equal((int)NativeStatus.InvalidArgument, status);
            Assert.Equal((nuint)0, written);
            Marshal.FreeCoTaskMem((nint)error);
        }

        var probabilities = Push(stream, samples);
        Assert.Equal((int)needed, probabilities.Length);
        Assert.All(probabilities, p => Assert.InRange(p, 0f, 1f));
        Assert.True(Flush(stream).Length <= 2);

        // An unloaded model invalidates its streams; destroying them still works.
        Check(((delegate* unmanaged[Cdecl]<nint, uint, byte**, int>)&Exports.ModelUnload)(_model, 0, null));
        int after = ((delegate* unmanaged[Cdecl]<nint, byte**, int>)&Exports.VadStreamReset)(stream, null);
        Assert.Equal((int)NativeStatus.InvalidState, after);
        Check(((delegate* unmanaged[Cdecl]<nint, byte**, int>)&Exports.VadStreamDestroy)(stream, null));
    }

    private static void RequireAssets() => Assert.SkipUnless(File.Exists(Model) && File.Exists(Wav), $"{Model} or {Wav} not present");

    private static string Home() => Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    private static void Check(int status) => Assert.Equal((int)NativeStatus.Ok, status);

    private void Open()
    {
        byte* cpu = (byte*)Marshal.StringToCoTaskMemUTF8("cpu");
        byte* root = (byte*)Marshal.StringToCoTaskMemUTF8(_storage);
        byte* path = (byte*)Marshal.StringToCoTaskMemUTF8(Model);
        byte* task = (byte*)Marshal.StringToCoTaskMemUTF8("voice-activity");
        try
        {
            var engineOptions = new NativeEngineOptions
            {
                StructSize = (uint)sizeof(NativeEngineOptions),
                AbiVersion = NativeVersion.Abi,
                StorageRoot = root,
                Providers = &cpu,
                ProviderCount = 1,
                LogLevel = 5,
            };
            nint engine = 0;
            byte* error = null;
            int status = ((delegate* unmanaged[Cdecl]<void*, nint*, byte**, int>)&Exports.EngineCreate)(&engineOptions, &engine, &error);
            Assert.True(status == 0, Marshal.PtrToStringUTF8((nint)error));
            _engine = engine;
            var modelOptions = new NativeModelOptions { StructSize = (uint)sizeof(NativeModelOptions), Path = path, Task = task };
            nint model = 0;
            Check(((delegate* unmanaged[Cdecl]<nint, void*, nint*, byte**, int>)&Exports.ModelCreate)(_engine, &modelOptions, &model, null));
            _model = model;
            Check(((delegate* unmanaged[Cdecl]<nint, void*, byte**, int>)&Exports.ModelLoad)(_model, null, null));
        }
        finally
        {
            Marshal.FreeCoTaskMem((nint)cpu);
            Marshal.FreeCoTaskMem((nint)root);
            Marshal.FreeCoTaskMem((nint)path);
            Marshal.FreeCoTaskMem((nint)task);
        }
    }

    private nint Create(uint sampleRate)
    {
        nint stream = 0;
        Check(((delegate* unmanaged[Cdecl]<nint, uint, nint*, byte**, int>)&Exports.VadStreamCreate)(_model, sampleRate, &stream, null));
        Assert.NotEqual((nint)0, stream);
        return stream;
    }

    private float[] DetectProbabilities(float[] samples, uint sampleRate)
    {
        nint result = 0;
        fixed (float* input = samples)
        {
            Check(((delegate* unmanaged[Cdecl]<nint, float*, nuint, uint, uint, void*, nint*, byte**, int>)&Exports.ModelDetectVoice)(
                _model, input, (nuint)samples.Length, sampleRate, 1, null, &result, null));
        }

        try
        {
            var vad = (NativeVadResult*)result;
            return new ReadOnlySpan<float>(vad->Probabilities, (int)vad->ProbabilityCount).ToArray();
        }
        finally
        {
            NativeMemory.Free((void*)result);
        }
    }

    private static float[] Push(nint stream, ReadOnlySpan<float> samples)
    {
        nuint needed = 0;
        Check(((delegate* unmanaged[Cdecl]<nint, nuint, nuint*, byte**, int>)&Exports.VadStreamFrameCount)(stream, (nuint)samples.Length, &needed, null));
        var probabilities = new float[(int)needed];
        nuint written = 0;
        fixed (float* input = samples)
        fixed (float* output = probabilities)
        {
            Check(((delegate* unmanaged[Cdecl]<nint, float*, nuint, float*, nuint, nuint*, byte**, int>)&Exports.VadStreamPush)(
                stream, input, (nuint)samples.Length, output, needed, &written, null));
        }

        Assert.Equal(needed, written);
        return probabilities;
    }

    private static float[] Flush(nint stream)
    {
        var probabilities = new float[2];
        nuint written = 99;
        fixed (float* output = probabilities)
        {
            Check(((delegate* unmanaged[Cdecl]<nint, float*, nuint, nuint*, byte**, int>)&Exports.VadStreamFlush)(stream, output, 2, &written, null));
        }

        return probabilities.AsSpan(0, (int)written).ToArray();
    }
}
