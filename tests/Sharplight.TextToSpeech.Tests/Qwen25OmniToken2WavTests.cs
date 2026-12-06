using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Qwen2.5-Omni's token2wav (#870: the DiT flow-matching mel generator and BigVGAN of a release folder, opened through its <c>spk_dict.pt</c>) against
/// transformers' <c>Qwen2_5OmniToken2WavModel</c> (CPU, float32; <c>tools/make_qwen25_omni_token2wav_reference.py ref</c>: random codes in Chelsie's voice):
/// the ECAPA-TDNN conditions, the DiT's first guided evaluation, the RK4 flow's mel for the reference noise and BigVGAN's waveform of the reference mel.
/// Models: a tiny random checkpoint (<c>make-tiny</c>, <c>~/models/hf/tiny-random-qwen2_5-omni-speech</c>) and Qwen2.5-Omni-3B (<c>SHARPLIGHT_QWEN25_OMNI_DIR</c>
/// or <c>~/models/hf/Qwen2.5-Omni-3B</c>), each with its references in <c>token2wav-reference/</c>.
/// </summary>
public class Qwen25OmniToken2WavTests
{
    private static readonly string s_hf = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf");

    public static TheoryData<string> Models => ["tiny", "3b"];

    public static TheoryData<string, bool> ModelsAndProviders => new() { { "tiny", false }, { "3b", false }, { "tiny", true }, { "3b", true } };

    private static string Folder(string model) => model == "tiny" ? Path.Combine(s_hf, "tiny-random-qwen2_5-omni-speech")
        : Environment.GetEnvironmentVariable("SHARPLIGHT_QWEN25_OMNI_DIR") is { Length: > 0 } dir ? dir : Path.Combine(s_hf, "Qwen2.5-Omni-3B");

    private static string Speakers(string model) => Path.Combine(Folder(model), "spk_dict.pt");

    private static string Reference(string model) => Path.Combine(Folder(model), "token2wav-reference");

    private static void Require(string model) => TtsModels.Require(Speakers(model), Path.Combine(Reference(model), "audio.f32"));

    private static float[] Floats(string model, string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference(model), name))).ToArray();

    private static int[] Ints(string model, string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference(model), name))).ToArray();

    private static JsonElement Meta(string model) => JsonDocument.Parse(File.ReadAllText(Path.Combine(Reference(model), "meta.json"))).RootElement.Clone();

    private static Qwen25OmniToken2Wav Codec(TaskModel model)
        => Assert.IsType<Qwen25OmniToken2Wav>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model));

    [Theory]
    [MemberData(nameof(Models))]
    public void Importer_opens_the_token2wav_with_the_release_voices(string model)
    {
        Require(model);
        using var loaded = TtsModels.Load(TtsModels.Open(false), Speakers(model));
        using var codec = Codec(loaded);
        Assert.Equal(Qwen25OmniToken2WavAdapter.Architecture, loaded.Definition.Architecture);
        Assert.Equal(ModelKinds.AudioCodec, loaded.Definition.Description!.Kind);
        Assert.Equal(24000, codec.SampleRate);
        Assert.Equal(480, codec.SamplesPerFrame);
        Assert.Equal(50, codec.FrameRate);
        Assert.Equal(10, codec.FlowSteps);
        Assert.Equal(["Chelsie", "Ethan"], codec.Voices);
    }

    /// <summary>The flow's time points and the anti-aliasing filter are transformers' (float32).</summary>
    [Fact]
    public void Time_points_and_filter_match_the_reference()
    {
        Require("tiny");
        var meta = Meta("tiny");
        var times = Qwen25OmniToken2Wav.TimePoints(10, -1f);
        var expected = meta.GetProperty("times").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < times.Length; i++)
        {
            Assert.True(MathF.Abs(times[i] - expected[i]) <= 1e-7f, $"time point {i}: {times[i]} vs {expected[i]}");
        }

        var taps = Qwen25OmniToken2WavGraphs.KaiserSinc(0.25, 0.3, 12);
        var expectedTaps = meta.GetProperty("kaiser12").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        for (int i = 0; i < taps.Length; i++)
        {
            Assert.True(MathF.Abs(taps[i] - expectedTaps[i]) <= 1e-7f, $"tap {i}: {taps[i]} vs {expectedTaps[i]}");
        }
    }

    [Theory]
    [MemberData(nameof(ModelsAndProviders))]
    public void Speaker_conditions_match_the_reference(string model, bool gpu)
    {
        Require(model);
        using var loaded = TtsModels.Load(TtsModels.Open(gpu), Speakers(model));
        using var codec = Codec(loaded);
        var conditions = codec.Conditions("Chelsie", TestContext.Current.CancellationToken);
        var reference = Floats(model, "speaker.f32");
        int embedding = reference.Length / 2;
        int width = conditions.Length / 2;
        var actual = conditions.AsSpan(0, embedding).ToArray().Concat(conditions.AsSpan(width, embedding).ToArray()).ToArray();
        double error = RelativeError(reference, actual);
        ParityReport.Write($"Qwen2.5-Omni token2wav {model} {Provider(gpu)}: ECAPA-TDNN conditions relative RMS error {error:E2}");
        Assert.True(error < 1e-4, $"speaker condition relative RMS error {error:E2}");
        Assert.All(conditions.AsSpan(width + embedding).ToArray(), v => Assert.Equal(0f, v));
    }

    [Theory]
    [MemberData(nameof(ModelsAndProviders))]
    public void First_dit_evaluation_matches_the_reference(string model, bool gpu)
    {
        Require(model);
        using var loaded = TtsModels.Load(TtsModels.Open(gpu), Speakers(model));
        using var codec = Codec(loaded);
        var codes = Ints(model, "codes.i32");
        var (conditional, unconditional) = codec.Velocity(Floats(model, "noise.f32"), codes, codec.Conditions("Chelsie", cancellationToken: TestContext.Current.CancellationToken), 0f, TestContext.Current.CancellationToken);
        var reference = Floats(model, "velocity0.f32");
        int half = reference.Length / 2;
        double error = RelativeError(reference[..half], conditional);
        double uncondError = RelativeError(reference[half..], unconditional);
        ParityReport.Write($"Qwen2.5-Omni token2wav {model} {Provider(gpu)}: DiT velocity at t = 0 relative RMS error {error:E2} (unconditional {uncondError:E2})");
        double bound = Bound(gpu, 1e-4, 5e-3);
        Assert.True(error < bound, $"conditional velocity relative RMS error {error:E2}");
        Assert.True(uncondError < bound, $"unconditional velocity relative RMS error {uncondError:E2}");
    }

    [Theory]
    [MemberData(nameof(ModelsAndProviders))]
    public void Flow_mel_matches_the_reference(string model, bool gpu)
    {
        Require(model);
        using var loaded = TtsModels.Load(TtsModels.Open(gpu), Speakers(model));
        using var codec = Codec(loaded);
        var mel = codec.Mel(Ints(model, "codes.i32"), "Chelsie", Floats(model, "noise.f32"), TestContext.Current.CancellationToken);
        double error = RelativeError(Floats(model, "mel.f32"), mel);
        ParityReport.Write($"Qwen2.5-Omni token2wav {model} {Provider(gpu)}: flow mel relative RMS error {error:E2}");
        Assert.True(error < Bound(gpu, 1e-4, 1e-2), $"mel relative RMS error {error:E2}");
    }

    [Theory]
    [MemberData(nameof(ModelsAndProviders))]
    public void Vocoder_matches_the_reference(string model, bool gpu)
    {
        Require(model);
        using var loaded = TtsModels.Load(TtsModels.Open(gpu), Speakers(model));
        using var codec = Codec(loaded);
        var audio = codec.Vocode(Floats(model, "mel.f32"), TestContext.Current.CancellationToken);
        var reference = Floats(model, "audio.f32");
        Assert.Equal(reference.Length, audio.Length);
        double error = RelativeError(reference, audio);
        ParityReport.Write($"Qwen2.5-Omni token2wav {model} {Provider(gpu)}: BigVGAN waveform relative RMS error {error:E2}");
        Assert.True(error < Bound(gpu, 5e-4, 1e-2), $"waveform relative RMS error {error:E2}");
    }

    /// <summary>Overlapping BigVGAN windows give the single pass's waveform (the tiny model's receptive field is far below the window context).</summary>
    [Fact]
    public void Windowed_vocoder_matches_the_single_pass()
    {
        Require("tiny");
        using var loaded = TtsModels.Load(TtsModels.Open(false), Speakers("tiny"));
        using var codec = Codec(loaded);
        var noise = Floats("tiny", "noise.f32");
        int frames = Qwen25OmniToken2WavAdapter.MaxVocoderFrames + 500;
        var mel = new float[frames * 80];
        for (int i = 0; i < mel.Length; i++)
        {
            mel[i] = noise[i % noise.Length] - 5f;
        }

        var whole = codec.Vocode(mel[..(1000 * 80)], TestContext.Current.CancellationToken);
        var windowed = codec.Vocode(mel, TestContext.Current.CancellationToken);
        Assert.Equal(frames * 240, windowed.Length);
        double error = RelativeError(whole[..(900 * 240)], windowed[..(900 * 240)]);
        Assert.True(error < 1e-5, $"windowed waveform relative RMS error {error:E2}");
    }

    /// <summary>The whole decode through the task client: 0.02 s of audio per code, not silent; reports the cold (first) and warm (second) decode time per provider.</summary>
    [Theory]
    [MemberData(nameof(ModelsAndProviders))]
    public async Task Decodes_codes_end_to_end(string model, bool gpu)
    {
        Require(model);
        var codes = Ints(model, "codes.i32");
        using var loaded = TtsModels.Load(TtsModels.Open(gpu), Speakers(model));
        using var codec = TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(loaded);
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        var audio = await codec.DecodeAsync(new CodecCodes(1, codes.Length, codes), TestContext.Current.CancellationToken);
        double cold = stopwatch.Elapsed.TotalSeconds;
        stopwatch.Restart();
        var again = await codec.DecodeAsync(new CodecCodes(1, codes.Length, codes), TestContext.Current.CancellationToken);
        double warm = stopwatch.Elapsed.TotalSeconds;
        ParityReport.Write($"Qwen2.5-Omni token2wav {model} {Provider(gpu)}: {audio.Samples.Length / 24000.0:F2} s of audio in {cold:F2} s cold, {warm:F2} s warm");
        Assert.Equal(codes.Length * 480, audio.Samples.Length);
        Assert.Equal(audio.Samples.Length, again.Samples.Length);
        Assert.Contains(audio.Samples.ToArray(), v => MathF.Abs(v) > 1e-3f);
    }

    /// <summary>The tiny model converted to a <c>.slm</c> package and loaded again gives the same mel and audio.</summary>
    [Fact]
    public void Package_round_trip_gives_the_same_audio()
    {
        Require("tiny");
        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"qwen25-omni-t2w-{Guid.NewGuid():N}.slm");
        try
        {
            TtsModels.Services.GetRequiredService<PackageTools>().Convert(Speakers("tiny"), path, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(ModelKinds.AudioCodec, ModelPackage.Inspect(path).Definition.Description.Kind);
            var codes = Ints("tiny", "codes.i32");
            var noise = Floats("tiny", "noise.f32");
            using var original = TtsModels.Load(TtsModels.Open(false), Speakers("tiny"));
            using var packaged = TtsModels.Load(TtsModels.Open(false), path);
            using var a = Codec(original);
            using var b = Codec(packaged);
            Assert.Equal(a.Voices, b.Voices);
            var expected = a.Mel(codes, "Ethan", noise, TestContext.Current.CancellationToken);
            var actual = b.Mel(codes, "Ethan", noise, TestContext.Current.CancellationToken);
            Assert.Equal(expected, actual);
            Assert.Equal(a.Vocode(expected, TestContext.Current.CancellationToken), b.Vocode(actual, TestContext.Current.CancellationToken));
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static string Provider(bool gpu) => gpu ? TestGpu.ProviderName : "cpu";

    /// <summary>
    /// CUDA and Metal run these graphs in float32 like the CPU (#1030 on the RTX 5090, #1867 on the M6: every error within 2x the CPU's, waveform 9.6e-5 / 3.2e-5),
    /// so they get the CPU bound; Vulkan keeps #870's looser bounds until it is measured (#1868).
    /// </summary>
    private static double Bound(bool gpu, double cpu, double otherGpu) => gpu && TestGpu.ProviderName is not ("cuda" or "metal") ? otherGpu : cpu;

    private static double RelativeError(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double error = 0;
        double energy = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double d = actual[i] - reference[i];
            error += d * d;
            energy += (double)reference[i] * reference[i];
        }

        return Math.Sqrt(error / energy);
    }
}
