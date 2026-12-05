using System.Diagnostics;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// The graph log-mel front end (<see cref="GraphLogMelSpectrogram"/>, #752) against the host extractor (<see cref="LogMelSpectrogram"/>)
/// with the configurations of Whisper, NeMo (Parakeet / Canary) and GigaAM, on synthetic recordings, on the CPU and on the GPU under test.
/// The real-checkpoint checks against transformers are the <c>GraphFeatures…</c> theories of the parity classes.
/// </summary>
public sealed class GraphLogMelSpectrogramTests
{
    /// <summary>Front ends and devices.</summary>
    public static TheoryData<string, string> Cases()
    {
        var cases = new TheoryData<string, string>();
        foreach (string frontEnd in new[] { "whisper-80", "whisper-128", "nemo", "gigaam" })
        {
            cases.Add(frontEnd, "cpu");
            cases.Add(frontEnd, "vulkan");
        }

        return cases;
    }

    /// <summary>
    /// The graph's features equal the host's within the bounds of the real-checkpoint parity tests (Whisper 2e-5 of the largest value,
    /// NeMo 1e-3, GigaAM 5e-3 absolute), on recordings shorter than one pass, spanning several passes, and silent at the start.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void GraphMatchesHost(string frontEnd, string device)
    {
        var target = SpeechEnvironment.Device(device);
        if (target is null)
        {
            Assert.Skip($"The {device} device is missing.");
        }

        var host = Create(frontEnd);
        using var graph = new GraphLogMelSpectrogram(g => Compile(g, target), host);
        foreach (int seconds in new[] { 3, 47 })
        {
            float[] samples = Recording(seconds * host.SampleRate, seed: seconds);
            var expected = host.Extract(samples);
            var actual = graph.Extract(samples);
            Assert.Equal(expected.Frames, actual.Frames);
            Assert.Equal(expected.Channels, actual.Channels);
            double error = 0;
            double scale = 0;
            for (int i = 0; i < expected.Values.Length; i++)
            {
                error = Math.Max(error, Math.Abs(expected.Values[i] - actual.Values[i]));
                scale = Math.Max(scale, Math.Abs(expected.Values[i]));
            }

            double bound = frontEnd.StartsWith("whisper", StringComparison.Ordinal) ? 2e-5 * Math.Max(1, scale) : frontEnd == "nemo" ? 1e-3 : 5e-3;
            TestContext.Current.TestOutputHelper?.WriteLine($"{frontEnd} {device} {seconds} s ({expected.Frames} frames): max abs error {error:G3} (max abs {scale:G3}, bound {bound:G3})");
            Assert.True(error < bound, $"{frontEnd} {device} {seconds} s: max abs error {error:G3} (bound {bound:G3})");
        }
    }

    /// <summary>
    /// A pass's input written straight from the samples (#1651) equals the whole padded signal cast to f32, value for value: centered
    /// reflect and constant padding, edge padding, trailing padding, pre-emphasis with and without the reflect edge, recordings shorter
    /// than the padding, and windows reaching past both ends.
    /// </summary>
    [Theory]
    [InlineData(true, "reflect", 0, 0, 0.0, "none")]
    [InlineData(true, "reflect", 0, 4000, 0.0, "none")]
    [InlineData(true, "constant", 0, 0, 0.97, "none")]
    [InlineData(true, "reflect", 0, 0, 0.97, "reflect")]
    [InlineData(false, "constant", 0, 0, 0.0, "none")]
    [InlineData(false, "reflect", 96, 300, 0.97, "reflect")]
    [InlineData(false, "constant", 96, 0, 0.97, "none")]
    public void PassInputEqualsTheWholeSignal(bool center, string padMode, int edgePadding, int trailingPadding, double preemphasis, string edge)
    {
        (string, object)[] config =
        [
            ("type", "log-mel"), ("sampleRate", 16000), ("fftSize", 512), ("hopLength", 160), ("melBins", 8), ("center", center),
            ("padMode", padMode), ("edgePadding", edgePadding), ("trailingPadding", trailingPadding), ("preemphasis", preemphasis),
            ("preemphasisEdge", edge),
        ];
        var filters = SlaneyMelFilterBank.Create(8, 512, 16000, 0, 8000);
        var component = new ModelComponent { Role = ModelComponentRoles.FeatureExtractor, Config = ComponentConfig.Of(config) };
        var bytes = new byte[filters.Length * sizeof(float)];
        Buffer.BlockCopy(filters, 0, bytes, 0, bytes.Length);
        var host = new LogMelSpectrogram(component, bytes);
        var random = new Random(7);
        foreach (int count in new[] { 0, 1, 2, 3, 100, 257, 5000 })
        {
            var samples = new float[count];
            for (int i = 0; i < count; i++)
            {
                samples[i] = (float)((random.NextDouble() * 2) - 1);
            }

            int length = host.PaddedLength(count);
            var whole = new double[length];
            host.PadSignal(samples, whole);
            foreach (long start in new long[] { -300, 0, 1, 255, 256, 1000, length - 50 })
            {
                foreach (int size in new[] { 1, 37, 640, 3 * length + 100 })
                {
                    var pass = new float[size];
                    Array.Fill(pass, float.NaN);
                    host.PadSignal(samples, start, pass);
                    for (int j = 0; j < size; j++)
                    {
                        long p = start + j;
                        float expected = p >= 0 && p < length ? (float)whole[p] : 0f;
                        Assert.True(expected.Equals(pass[j]), $"{count} samples, start {start}, size {size}: [{j}] {pass[j]} vs {expected}");
                    }
                }
            }
        }
    }

    /// <summary>
    /// The default <see cref="AudioFeatureExtraction.Auto"/> takes the graph when the first device is a CUDA (#817) or Metal (#1170) GPU or
    /// a discrete Vulkan GPU (#1546) and the host otherwise (the CPU, integrated and software Vulkan GPUs).
    /// </summary>
    [Theory]
    [InlineData("cpu")]
    [InlineData("vulkan")]
    public void AutoTakesTheGraphOnGpus(string device)
    {
        var target = SpeechEnvironment.Device(device);
        if (target is null)
        {
            Assert.Skip($"The {device} device is missing.");
        }

        if (FeatureToggles.Read("SHARPLIGHT_AUDIO_FEATURES") is not null)
        {
            Assert.Skip("SHARPLIGHT_AUDIO_FEATURES overrides the default.");
        }

        var options = new TaskLoadOptions { Devices = [new DeviceSlot { Device = target }] };
        Assert.Equal(AudioFeatureExtraction.Auto, options.AudioFeatureExtraction);
        var expected = target.Info.Provider is "cuda" or "metal" || (target.Info.Provider == "vulkan" && target.Info.Kind == DeviceKind.DiscreteGpu)
            ? AudioFeatureExtraction.Graph
            : AudioFeatureExtraction.Host;
        Assert.Equal(expected, options.EffectiveAudioFeatureExtraction());
        options.AudioFeatureExtraction = AudioFeatureExtraction.Host;
        Assert.Equal(AudioFeatureExtraction.Host, options.EffectiveAudioFeatureExtraction());
    }

    /// <summary>
    /// <see cref="AudioFeatureExtraction.Auto"/>'s rule per provider and device kind (#1546): Vulkan takes the graph only on discrete GPUs.
    /// </summary>
    [Theory]
    [InlineData("cuda", DeviceKind.DiscreteGpu, true)]
    [InlineData("metal", DeviceKind.IntegratedGpu, true)]
    [InlineData("vulkan", DeviceKind.DiscreteGpu, true)]
    [InlineData("vulkan", DeviceKind.IntegratedGpu, false)]
    [InlineData("vulkan", DeviceKind.VirtualGpu, false)]
    [InlineData("vulkan", DeviceKind.Cpu, false)]
    [InlineData("cpu", DeviceKind.Cpu, false)]
    public void AutoRulePerDeviceKind(string provider, DeviceKind kind, bool graph)
        => Assert.Equal(graph, TaskLoadOptions.TakesGraphByDefault(new DeviceInfo { Provider = provider, Index = 0, Name = "test", Kind = kind }));

    /// <summary>
    /// Host against graph feature time for a 30 s and a 10 min recording (docs/benchmarks.md, #752); best of 5 after a warm-up run.
    /// Run with <c>-method "*FeatureTime" -explicit only -showLiveOutput</c>.
    /// </summary>
    /// <remarks>
    /// On NVIDIA Vulkan only the first GPU case of a process is measured at P0: the device's creation and compiles raise the clocks, and
    /// during the host timing (~1 s) the GPU drops to P5 (810 MHz, PCIe Gen 2), where the short, transfer-bound passes never raise it again.
    /// A later case then takes 3-4x as long (#1694, docs/benchmarks/1694.md: NeMo 10 min 12 ms first, 35-42 ms second). CUDA holds P2 /
    /// Gen 4 while its context lives. Compare front ends one per process, or watch <c>nvidia-smi --query-gpu=pstate,pcie.link.gen.current</c>.
    /// The features are disposed, so the pool hands the same buffer back instead of a fresh one each call that page-faults on first write.
    /// </remarks>
    [Theory(Explicit = true)]
    [InlineData("whisper-80", "cpu")]
    [InlineData("whisper-80", "vulkan")]
    [InlineData("nemo", "cpu")]
    [InlineData("nemo", "vulkan")]
    public void FeatureTime(string frontEnd, string device)
    {
        var target = SpeechEnvironment.Device(device);
        if (target is null)
        {
            Assert.Skip($"The {device} device is missing.");
        }

        var host = Create(frontEnd);
        using var graph = new GraphLogMelSpectrogram(g => Compile(g, target), host);
        foreach (int seconds in new[] { 30, 600 })
        {
            float[] samples = Recording(seconds * host.SampleRate, seed: 1);
            double hostMs = Best(() => host.Extract(samples).Dispose());
            double graphMs = Best(() => graph.Extract(samples).Dispose());
            TestContext.Current.TestOutputHelper?.WriteLine(
                $"{frontEnd} {target.Info.Name} {seconds} s: host {hostMs:F1} ms, graph {graphMs:F1} ms ({hostMs / graphMs:F2}x)");
        }
    }

    private static double Best(Action action)
    {
        action();
        double best = double.MaxValue;
        for (int i = 0; i < 5; i++)
        {
            var watch = Stopwatch.StartNew();
            action();
            best = Math.Min(best, watch.Elapsed.TotalMilliseconds);
        }

        return best;
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device)
        => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Fallback = device == SpeechEnvironment.Device("cpu") ? null : new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! },
            Compile = new CompileOptions { MaxTokens = 1, ContextLength = 1 },
        });

    // The front ends as the importers configure them (SpeechRecognitionDescription.FeatureExtractor with the mappings' keys).
    private static LogMelSpectrogram Create(string frontEnd)
    {
        (string, object)[] config;
        float[] filters;
        switch (frontEnd)
        {
            case "whisper-80" or "whisper-128":
                int mels = frontEnd == "whisper-80" ? 80 : 128;
                config =
                [
                    ("type", "log-mel"), ("sampleRate", 16000), ("fftSize", 400), ("hopLength", 160), ("melBins", mels), ("trailingPadding", 480000),
                    ("dropLastFrame", true), ("logBase", "10"), ("logFloor", 1e-10), ("dynamicRange", 8.0), ("logOffset", 4.0), ("logScale", 0.25),
                ];
                filters = SlaneyMelFilterBank.Create(mels, 400, 16000, 0, 8000);
                break;
            case "nemo":
                config =
                [
                    ("type", "log-mel"), ("sampleRate", 16000), ("fftSize", 512), ("windowSize", 400), ("periodicWindow", false), ("hopLength", 160),
                    ("melBins", 128), ("preemphasis", 0.97), ("padMode", "constant"), ("dropLastFrame", true), ("logBase", "e"),
                    ("logGuard", Math.Pow(2, -24)), ("dynamicRange", 0.0), ("logOffset", 0.0), ("logScale", 1.0), ("normalize", "per-channel"),
                ];
                filters = SlaneyMelFilterBank.Create(128, 512, 16000, 0, 8000);
                break;
            case "gigaam":
                config =
                [
                    ("type", "log-mel"), ("sampleRate", 16000), ("fftSize", 400), ("windowSize", 400), ("hopLength", 160), ("melBins", 64),
                    ("center", false), ("padMode", "constant"), ("dropLastFrame", false), ("logBase", "e"), ("logFloor", 1e-9),
                    ("dynamicRange", 0.0), ("logOffset", 0.0), ("logScale", 1.0),
                ];
                filters = HtkMelFilterBank.Create(64, 400, 16000);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(frontEnd), frontEnd, null);
        }

        var component = new ModelComponent { Role = ModelComponentRoles.FeatureExtractor, Config = ComponentConfig.Of(config) };
        var bytes = new byte[filters.Length * sizeof(float)];
        Buffer.BlockCopy(filters, 0, bytes, 0, bytes.Length);
        return new LogMelSpectrogram(component, bytes);
    }

    // Speech-like test signal: a gliding harmonic tone with an amplitude envelope, noise, and a silent first quarter second.
    private static float[] Recording(int length, int seed)
    {
        var random = new Random(seed);
        var samples = new float[length];
        double phase = 0;
        for (int i = 4000; i < length; i++)
        {
            double t = i / 16000.0;
            double pitch = 140 + (60 * Math.Sin(2 * Math.PI * 0.7 * t));
            phase += 2 * Math.PI * pitch / 16000;
            double envelope = 0.5 * (1 + Math.Sin(2 * Math.PI * 3.1 * t));
            double voice = (Math.Sin(phase) + (0.5 * Math.Sin(2 * phase)) + (0.25 * Math.Sin(3 * phase))) * envelope;
            samples[i] = (float)((0.3 * voice) + (0.01 * ((random.NextDouble() * 2) - 1)));
        }

        return samples;
    }
}
