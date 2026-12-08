using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// MiniMax H3's audio VAE as the <c>audio-vae</c> companion of a transformer file: the tiny random VAE of tools/make-tiny-minimax-h3-audio-vae.py
/// (ComfyUI's folded form and diffusers' weight_g / weight_v form) against diffusers' AutoencoderKLMiniMaxH3Audio, decode and encode of both stereo
/// channels on the CPU and one GPU provider; and, when it is there, the released minimax_h3_audio_vae_fp32.safetensors against its diffusers
/// references (encode → decode of a 2 s clip, decode of random latents).
/// </summary>
public sealed class TinyMiniMaxH3AudioVaeTests
{
    private const int Channels = 2;

    // The released file and its references (tools/make-tiny-minimax-h3-audio-vae.py --real).
    private static readonly string Released = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/video/minimax-h3");

    private static string Transformer => Path.Combine(Env.TinyMiniMaxH3, "single", "minimax_h3_fl2va.safetensors");

    private static string TinyFolder => Path.Combine(Env.TinyMiniMaxH3, "audio-vae");

    private static string RealFile => Path.Combine(Released, "minimax_h3_audio_vae_fp32.safetensors");

    private static string RealReference => Path.Combine(Released, "audio-vae-reference");

    private static bool TinyPresent => File.Exists(Transformer) && File.Exists(Path.Combine(TinyFolder, "reference", "index.json"));

    private static bool RealPresent => File.Exists(Transformer) && File.Exists(RealFile) && File.Exists(Path.Combine(RealReference, "index.json"));

    private static TaskModel Load(string vae, DeviceSlot slot)
        => Env.Load(Transformer, slot, new Dictionary<string, string> { [AuxiliaryRoles.AudioVae] = vae });

    private static (float[] Values, int[] Shape) Tensor(string folder, string name)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "index.json")));
        int[] shape = [.. document.RootElement.GetProperty("tensors").GetProperty(name).EnumerateArray().Select(e => e.GetInt32())];
        return (Env.ReadFloats(Path.Combine(folder, name + ".f32")), shape);
    }

    public static TheoryData<string, string> TinyCases() => new()
    {
        { "minimax_h3_audio_vae.safetensors", "cpu" },
        { "minimax_h3_audio_vae_weight_norm.safetensors", "cpu" },
        { "minimax_h3_audio_vae.safetensors", "vulkan" },
    };

    [Theory]
    [MemberData(nameof(TinyCases))]
    public void DecodeMatchesDiffusers(string file, string device)
    {
        Assert.SkipUnless(TinyPresent, "tiny-random-minimax-h3 (transformer and audio-vae) missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"{device} unavailable");
        using var model = Load(Path.Combine(TinyFolder, file), slot!);
        string reference = Path.Combine(TinyFolder, "reference");
        CompareDecode(model, reference, "decode_latent", "decode_audio", 1e-4);
    }

    [Theory]
    [MemberData(nameof(TinyCases))]
    public void EncodeMatchesDiffusers(string file, string device)
    {
        Assert.SkipUnless(TinyPresent, "tiny-random-minimax-h3 (transformer and audio-vae) missing");
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"{device} unavailable");
        using var model = Load(Path.Combine(TinyFolder, file), slot!);
        CompareEncode(model, Path.Combine(TinyFolder, "reference"), 1e-4);
    }

    [Fact]
    public void TheAudioVaeIsAComponentOfTheModel()
    {
        Assert.SkipUnless(TinyPresent, "tiny-random-minimax-h3 (transformer and audio-vae) missing");
        using var model = Load(Path.Combine(TinyFolder, "minimax_h3_audio_vae.safetensors"), Env.Cpu());
        Assert.True(model.Description.TryGetComponent(ModelComponentRoles.AudioVae, out var vae));
        Assert.Equal([MiniMaxH3AudioVaeGraphBuilder.DecodeGraph, MiniMaxH3AudioVaeGraphBuilder.EncodeGraph], vae.Graphs);
        Assert.Equal(1600, vae.Config[AudioGenerationGraphs.SampleRateKey].GetInt32());
        Assert.Equal(2, vae.Config[AudioGenerationGraphs.ChannelsKey].GetInt32());
        Assert.Equal(40, vae.Config[AudioGenerationGraphs.SamplesPerFrameKey].GetInt32());
        Assert.Equal(4, vae.Config[DiffusionConfigKeys.LatentChannels].GetInt32());
        Assert.Equal("5,2,2,2", vae.Config[MiniMaxH3Adapter.AudioVaeRatesKey].GetString());
        Assert.True(model.Description.TryGetComponent(ModelComponentRoles.Transformer, out _));

        // Without the companion the model has no audio VAE.
        using var bare = Env.Load(Transformer, Env.Cpu());
        Assert.False(bare.Description.TryGetComponent(ModelComponentRoles.AudioVae, out _));
    }

    [Fact]
    public void ReleasedFileMatchesDiffusers()
    {
        Assert.SkipUnless(RealPresent, "minimax_h3_audio_vae_fp32.safetensors or its references (tools/make-tiny-minimax-h3-audio-vae.py --real) missing");
        using var model = Load(RealFile, Env.Cpu());
        CompareEncode(model, RealReference, 1e-4);
        CompareDecode(model, RealReference, "encode_latent", "roundtrip_audio", 1e-4);
        CompareDecode(model, RealReference, "decode_latent", "decode_audio", 1e-3);
    }

    // Decodes the normalized latents [2, N, C] channel by channel and compares the waveforms [2, N · hop].
    private static void CompareDecode(TaskModel model, string folder, string latentName, string audioName, double tolerance)
    {
        var (latents, shape) = Tensor(folder, latentName);
        var (expected, _) = Tensor(folder, audioName);
        int frames = shape[1];
        int width = shape[2];
        int samples = expected.Length / Channels;
        Assert.True(model.Description.TryGetComponent(ModelComponentRoles.AudioVae, out var component));
        int[] rates = [.. component.ConfigValue(MiniMaxH3Adapter.AudioVaeRatesKey, "").Split(',').Select(r => int.Parse(r, System.Globalization.CultureInfo.InvariantCulture))];
        using var decoder = model.CompileComponent(ModelComponentRoles.AudioVae, MiniMaxH3AudioVaeGraphBuilder.DecodeGraph,
            new Dictionary<string, long> { [WellKnown.TokenSymbol] = frames }, cancellationToken: TestContext.Current.CancellationToken);
        var actual = new float[expected.Length];
        for (int c = 0; c < Channels; c++)
        {
            decoder.SetInput<float>(Input(decoder, MiniMaxH3AudioVaeGraphBuilder.LatentInput), latents.AsSpan(c * frames * width, frames * width).ToArray());
            decoder.SetInput<int>(Input(decoder, MiniMaxH3AudioVaeGraphBuilder.EdgesInput), BigVganBlocks.Edges(frames, rates));
            var run = new RunParameters();
            run.Symbols[WellKnown.TokenSymbol] = frames;
            decoder.Run(run);
            decoder.GetOutput<float>(MiniMaxH3AudioVaeGraphBuilder.AudioOutput, actual.AsSpan(c * samples, samples));
        }

        var (max, rms) = Env.Compare(actual, expected);
        Assert.True(rms < tolerance, $"{audioName}: max {max}, relative RMS {rms}");
    }

    // Encodes the waveform [2, S] channel by channel and compares the normalized latents [2, S / hop, C].
    private static void CompareEncode(TaskModel model, string folder, double tolerance)
    {
        var (audio, shape) = Tensor(folder, "encode_audio");
        var (expected, latentShape) = Tensor(folder, "encode_latent");
        int samples = shape[1];
        int frames = latentShape[1];
        int rows = frames * latentShape[2];
        using var encoder = model.CompileComponent(ModelComponentRoles.AudioVae, MiniMaxH3AudioVaeGraphBuilder.EncodeGraph,
            new Dictionary<string, long> { [WellKnown.TokenSymbol] = frames }, cancellationToken: TestContext.Current.CancellationToken);
        var actual = new float[expected.Length];
        for (int c = 0; c < Channels; c++)
        {
            encoder.SetInput<float>(Input(encoder, MiniMaxH3AudioVaeGraphBuilder.AudioInput), audio.AsSpan(c * samples, samples).ToArray());
            encoder.SetInput<int>(Input(encoder, MiniMaxH3AudioVaeGraphBuilder.SpansInput), MiniMaxH3AudioVaeGraphBuilder.Spans(frames));
            var run = new RunParameters();
            run.Symbols[WellKnown.TokenSymbol] = frames;
            encoder.Run(run);
            encoder.GetOutput<float>(MiniMaxH3AudioVaeGraphBuilder.LatentInput, actual.AsSpan(c * rows, rows));
        }

        var (max, rms) = Env.Compare(actual, expected);
        Assert.True(rms < tolerance, $"encode: max {max}, relative RMS {rms}");
    }

    private static Graph.Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.Single(i => i.Name == name);
}
