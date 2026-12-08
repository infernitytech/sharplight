using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Models;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// The tiny random MiniMax H3 video VAE (tools/make-tiny-minimax-h3-vae.py) as the companion of the tiny transformer, from the original
/// single file and from a diffusers folder: decoding (chunk cross-fades, spatial tiles) and encoding (one frame, clips with the padded
/// last clip and the dropped tail, spatial tiles) against diffusers' AutoencoderKLMiniMaxH3, the pipeline's conditioning latents, and
/// the tile / chunk geometry.
/// </summary>
public sealed class TinyMiniMaxH3VaeTests
{
    private static string Root => Path.Combine(Env.TinyMiniMaxH3, "video_vae");

    private static string Reference => Path.Combine(Root, "reference");

    private static string Transformer => Path.Combine(Env.TinyMiniMaxH3, "single", "minimax_h3_fl2va.safetensors");

    private static bool Present => File.Exists(Path.Combine(Reference, "index.json")) && File.Exists(Transformer);

    /// <summary>The released VAE: Comfy-Org's f16 file beside the references of the diffusers f32 folder (tools/make-tiny-minimax-h3-vae.py --real).</summary>
    private static string RealRoot => Path.Combine(Env.VideoRoot, "minimax-h3-vae");

    private static string RealFile => Path.Combine(RealRoot, "minimax_h3_video_vae_fp16.safetensors");

    private static float[] Tensor(string name) => Tensor(Reference, name);

    private static float[] Tensor(string reference, string name) => Env.ReadFloats(Path.Combine(reference, name + ".f32"));

    private static JsonElement Case(string reference, string name)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(reference, "index.json")));
        return document.RootElement.GetProperty("cases").GetProperty(name).Clone();
    }

    private static string VaePath(string form) => form == "single" ? Path.Combine(Root, "minimax_h3_video_vae.safetensors") : Path.Combine(Root, "diffusers");

    public static TheoryData<string, string, string> DecodeCases() => Cases(["decode", "decode_tiled"]);

    public static TheoryData<string, string, string> EncodeCases()
        => Cases(["encode_image", "encode_image_tiled", "encode_video", "encode_video_tiled"]);

    private static TheoryData<string, string, string> Cases(string[] names)
    {
        var data = new TheoryData<string, string, string>();
        foreach (string name in names)
        {
            data.Add("cpu", "single", name);
            data.Add("cpu", "diffusers", name);
        }

        data.Add("cuda", "single", names[^1]);
        return data;
    }

    /// <summary>The tiny transformer with a video VAE companion (the transformer only carries the VAE here: it is not run).</summary>
    private static TaskModel Load(string device, string vae)
    {
        var slot = Env.Device(device);
        Assert.SkipWhen(slot is null, $"no {device} device");
        return Env.Load(Transformer, slot!, new Dictionary<string, string> { [AuxiliaryRoles.Vae] = vae });
    }

    /// <summary>The model's VAE hyper-parameters with the case's tiling (tile 0: untiled, one tile over the frame).</summary>
    private static MiniMaxH3VideoVaeHyperParameters Parameters(TaskModel model, JsonElement request)
    {
        var hp = MiniMaxH3VideoVaeHyperParameters.Read(model.Definition);
        int tile = request.GetProperty("tile").GetInt32();
        return tile == 0 ? hp : hp with { TileSize = tile, TileOverlap = request.GetProperty("overlap").GetInt32() };
    }

    /// <summary>The graph dimensions of one tile.</summary>
    private static Dictionary<string, long> Dimensions(MiniMaxH3VideoVaeHyperParameters hp, JsonElement request) => new()
    {
        [VideoDiffusionGraphs.Height] = MiniMaxH3VideoVae.TileLength(hp, request.GetProperty("height").GetInt32()),
        [VideoDiffusionGraphs.Width] = MiniMaxH3VideoVae.TileLength(hp, request.GetProperty("width").GetInt32()),
    };

    private static float[] Run(CompiledModel compiled, string input, float[] data, string output)
    {
        compiled.SetInput<float>(compiled.Graph.Inputs.Single(i => i.Name == input), data);
        var parameters = new RunParameters();
        compiled.Run(parameters);
        var shape = compiled.OutputShape(output, parameters);
        var result = new float[shape.Aggregate(1L, (a, b) => a * b)];
        compiled.GetOutput<float>(output, result);
        return result;
    }

    /// <summary>Decodes a reference case: the frames and the reference's.</summary>
    private static (float[] Actual, float[] Expected) Decode(TaskModel model, string reference, string name)
    {
        var request = Case(reference, name);
        var hp = Parameters(model, request);
        using var compiled = model.CompileComponent(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeClip, null, Dimensions(hp, request),
            TestContext.Current.CancellationToken);
        int s = hp.SpatialDownscale;
        int height = request.GetProperty("height").GetInt32();
        int width = request.GetProperty("width").GetInt32();
        var frames = MiniMaxH3VideoVae.Decode(hp, Tensor(reference, name + "_latent"), request.GetProperty("frames").GetInt32(), height / s, width / s,
            (latent, _, _, _) => Run(compiled, VideoDiffusionGraphs.Latent, latent, VideoDiffusionGraphs.Frames));
        Assert.Equal(request.GetProperty("pixel_frames").GetInt32() * 3 * height * width, frames.Length);
        return (frames, Tensor(reference, name + "_frames"));
    }

    /// <summary>Encodes a reference case: the moments and the conditioning latents, with the reference's.</summary>
    private static (float[] Moments, float[] ExpectedMoments, float[] Condition, float[] ExpectedCondition) Encode(TaskModel model, string reference, string name)
    {
        var request = Case(reference, name);
        var hp = Parameters(model, request);
        int frames = request.GetProperty("frames").GetInt32();
        using var compiled = model.CompileComponent(ModelComponentRoles.Vae, frames == 1 ? VideoDiffusionGraphs.VaeEncodeFrame : VideoDiffusionGraphs.VaeEncodeClip, null,
            Dimensions(hp, request), TestContext.Current.CancellationToken);
        var moments = MiniMaxH3VideoVae.Encode(hp, Tensor(reference, name + "_pixels"), frames, request.GetProperty("height").GetInt32(), request.GetProperty("width").GetInt32(),
            (pixels, count, _, _) => Run(compiled, count == 1 ? VideoDiffusionGraphs.Image : VideoDiffusionGraphs.Frames, pixels, VideoDiffusionGraphs.Moments));
        var expected = Tensor(reference, name + "_moments");
        Assert.Equal(expected.Length, moments.Length);

        // The pipeline's conditioning latents: the posterior sampled with the reference's noise, rounded to f16, normalized.
        var condition = MiniMaxH3VideoVae.Condition(hp, moments, Tensor(reference, name + "_noise"));
        return (moments, expected, condition, Tensor(reference, name + "_condition"));
    }

    [Theory]
    [MemberData(nameof(DecodeCases))]
    public void DecodeMatchesDiffusers(string device, string form, string name)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 video_vae missing");
        using var model = Load(device, VaePath(form));
        var (frames, expected) = Decode(model, Reference, name);
        var (maxAbs, rms) = Env.Compare(frames, expected);
        Assert.True(rms < (device == "cpu" ? 1e-4 : 2e-3), $"{name} ({form}, {device}): max {maxAbs}, relative RMS {rms}");
    }

    [Theory]
    [MemberData(nameof(EncodeCases))]
    public void EncodeMatchesDiffusers(string device, string form, string name)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 video_vae missing");
        using var model = Load(device, VaePath(form));
        var (moments, expected, condition, expectedCondition) = Encode(model, Reference, name);
        var (maxAbs, rms) = Env.Compare(moments, expected);
        double tolerance = device == "cpu" ? 1e-4 : 2e-3;
        Assert.True(rms < tolerance, $"{name} moments ({form}, {device}): max {maxAbs}, relative RMS {rms}");
        var (conditionMax, conditionRms) = Env.Compare(condition, expectedCondition);
        Assert.True(conditionRms < tolerance + 1e-3, $"{name} condition ({form}, {device}): max {conditionMax}, relative RMS {conditionRms}");
    }

    /// <summary>
    /// The released VAE (Comfy-Org's f16 file, 5.2 GB) against diffusers' f32 model with the released tiling: a 2 × 2-tile decode of 7 latent
    /// frames, an untiled 22-frame encode and a 2 × 2-tile frame encode (CPU, a few minutes; skipped without the files).
    /// </summary>
    [Theory]
    [InlineData("decode")]
    [InlineData("encode_video")]
    [InlineData("encode_image")]
    public void ReleasedVaeMatchesDiffusers(string name)
    {
        string reference = Path.Combine(RealRoot, "reference");
        Assert.SkipUnless(File.Exists(RealFile) && File.Exists(Path.Combine(reference, "index.json")) && File.Exists(Transformer),
            "minimax-h3-vae (Comfy-Org's minimax_h3_video_vae_fp16.safetensors and its references) or tiny-random-minimax-h3 missing");
        using var model = Load("cpu", RealFile);
        if (name == "decode")
        {
            var (frames, expected) = Decode(model, reference, name);
            var (maxAbs, rms) = Env.Compare(frames, expected);
            TestContext.Current.TestOutputHelper?.WriteLine($"{name}: max {maxAbs}, relative RMS {rms}");
            Assert.True(rms < 2e-3, $"{name}: max {maxAbs}, relative RMS {rms}");
            return;
        }

        var (moments, expectedMoments, condition, expectedCondition) = Encode(model, reference, name);
        var (momentsMax, momentsRms) = Env.Compare(moments, expectedMoments);
        Assert.True(momentsRms < 1e-4, $"{name} moments: max {momentsMax}, relative RMS {momentsRms}");
        var (conditionMax, conditionRms) = Env.Compare(condition, expectedCondition);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name}: moments max {momentsMax}, relative RMS {momentsRms}; condition max {conditionMax}, relative RMS {conditionRms}");
        Assert.True(conditionRms < 1e-3, $"{name} condition: max {conditionMax}, relative RMS {conditionRms}");
    }

    [Fact]
    public void ConditionMatchesThePipelineOnTheReferenceMoments()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 video_vae missing");
        using var model = Load("cpu", VaePath("single"));
        var hp = MiniMaxH3VideoVaeHyperParameters.Read(model.Definition);
        foreach (string name in new[] { "encode_image", "encode_video_tiled" })
        {
            var condition = MiniMaxH3VideoVae.Condition(hp, Tensor(name + "_moments"), Tensor(name + "_noise"));
            Assert.Equal(Tensor(name + "_condition"), condition);
        }
    }

    [Fact]
    public void TheVaeIsAComponentOfTheModel()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 video_vae missing");
        using var model = Load("cpu", VaePath("single"));
        Assert.True(model.Description.TryGetComponent(ModelComponentRoles.Vae, out var vae));
        Assert.Equal([VideoDiffusionGraphs.VaeEncodeFrame, VideoDiffusionGraphs.VaeEncodeClip, VideoDiffusionGraphs.VaeDecodeClip], vae.Graphs);
        Assert.Equal(4, vae.Config[DiffusionConfigKeys.LatentChannels].GetInt32());
        Assert.Equal(16, vae.Config[DiffusionConfigKeys.Downscale].GetInt32());
        Assert.Equal(4, vae.Config[VideoConfigKeys.TemporalDownscale].GetInt32());

        // Both forms read to the same hyper-parameters.
        using var diffusers = Load("cpu", VaePath("diffusers"));
        var a = MiniMaxH3VideoVaeHyperParameters.Read(model.Definition);
        var b = MiniMaxH3VideoVaeHyperParameters.Read(diffusers.Definition);
        Assert.Equal(a.BlockChannels, b.BlockChannels);
        Assert.Equal(a.LatentsStd, b.LatentsStd);
        Assert.Equal((a.DecoderHeads, a.DecoderHeadDim, a.DecoderFfnDim, a.RopeFrequencies, a.RegisterTokens, a.DecoderLayers, a.Groups),
            (b.DecoderHeads, b.DecoderHeadDim, b.DecoderFfnDim, b.RopeFrequencies, b.RegisterTokens, b.DecoderLayers, b.Groups));
        Assert.Equal((2, 24, 96, 3, 4, 2, 32), (a.DecoderHeads, a.DecoderHeadDim, a.DecoderFfnDim, a.RopeFrequencies, a.RegisterTokens, a.DecoderLayers, a.Groups));
    }

    [Theory]
    [InlineData(96, 64, 16, new[] { 0, 32 }, new[] { 32 })]
    [InlineData(64, 256, 64, new[] { 0 }, new int[0])]
    [InlineData(768, 256, 64, new[] { 0, 160, 336, 512 }, new[] { 96, 80, 80 })]
    [InlineData(1376, 256, 64, new[] { 0, 176, 352, 544, 736, 928, 1120 }, new[] { 80, 80, 64, 64, 64, 64 })]
    public void TilesCoverTheFrameLikeDiffusers(int length, int tile, int overlap, int[] starts, int[] overlaps)
    {
        var (actualStarts, size, actualOverlaps) = MiniMaxH3VideoVae.SplitTiles(length, tile, overlap, 16);
        Assert.Equal(starts, actualStarts);
        Assert.Equal(Math.Min(tile, length), size);
        Assert.Equal(overlaps, actualOverlaps);
        Assert.Equal(length, actualStarts[^1] + size);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(17, 5)]
    [InlineData(5, 2)]
    public void EncodedFramesFollowTheStrides(int frames, int latentFrames)
    {
        var hp = new MiniMaxH3VideoVaeHyperParameters
        {
            LatentChannels = 24, BlockChannels = [128, 256, 256, 512, 512, 1024], LayersPerBlock = 2, SpatialFactors = [2, 2, 2, 2, 1, 1],
            TemporalFactors = [1, 2, 2, 1, 1, 1], Groups = 32, NormEps = 1e-6f, DecoderLayers = 36, DecoderHeads = 32, DecoderHeadDim = 64,
            RegisterTokens = 4, DecoderFfnDim = 8192, RopeTheta = 100f, RopeFrequencies = 8, DecoderNormEps = 1e-5f, ClipLength = 17, TokenDrop = 3,
            LatentsMean = new float[24], LatentsStd = new float[24], TileSize = 256, TileOverlap = 64,
        };
        Assert.Equal(latentFrames, MiniMaxH3VideoVae.EncodedFrames(hp, frames));
        Assert.Equal(7, MiniMaxH3VideoVae.DecodeLatentFrames(hp));
    }

    [Fact]
    public void ConditionRowsArePatchesInFrameRowColumnOrder()
    {
        // [C = 2, T = 1, h = 2, w = 4] with patch 2: two rows of features (channel, row in patch, column in patch).
        float[] latent = [.. Enumerable.Range(0, 16).Select(i => (float)i)];
        var rows = MiniMaxH3VideoVae.ConditionRows(latent, 2, 1, 2, 4, 2);
        Assert.Equal([0f, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15], rows);
    }
}
