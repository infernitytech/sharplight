using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// The tiny random MiniMax H3 transformers (tools/make-tiny-minimax-h3.py): the packed layout, the sigma schedules and the denoiser of
/// both checkpoint forms (time embedder; pruned with the time-embedding curve table, as safetensors and as a GGUF typed like the
/// released files) against diffusers, for a text-only request, a first / last frame request and a reference request.
/// </summary>
public sealed class TinyMiniMaxH3Tests
{
    private const int Downscale = 16;

    private static string Reference => Path.Combine(Env.TinyMiniMaxH3, "reference");

    private static bool Present => File.Exists(Path.Combine(Reference, "index.json"));

    private static float[] Tensor(string name) => Env.ReadFloats(Path.Combine(Reference, name + ".f32"));

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference, "index.json")));
        return document.RootElement.Clone();
    }

    private static int[] Ints(JsonElement array) => [.. array.EnumerateArray().Select(value => value.GetInt32())];

    public static TheoryData<string> Cases() => ["t2va", "fl2va", "ref2va"];

    public static TheoryData<string, string, string, double> DenoiserCases()
    {
        var data = new TheoryData<string, string, string, double>();
        foreach (string name in Cases())
        {
            data.Add("minimax_h3_fl2va.safetensors", "dense", name, 1e-4);
            data.Add("minimax_h3_ref2va_pruned.safetensors", "pruned", name, 1e-4);
            // Matrices and AdaLN projections at f16, norms and the text projection at bf16.
            data.Add("minimax_h3_ref2va_pruned-F16.gguf", "pruned", name, 2e-2);
        }

        return data;
    }

    /// <summary>The request of a reference case in the engine's terms.</summary>
    private static (MiniMaxH3Sequence Sequence, float[] Positions, int[] TextOrder) Layout(JsonElement request)
    {
        var anchors = request.GetProperty("anchors").EnumerateArray().Select(anchor => anchor.GetString()).ToArray();
        var references = request.GetProperty("references").EnumerateArray().Select(reference => new MiniMaxH3Reference(
            reference.GetProperty("kind").GetString() switch
            {
                "image" => MiniMaxH3ReferenceKind.Image,
                "video" => MiniMaxH3ReferenceKind.Video,
                _ => MiniMaxH3ReferenceKind.Audio,
            },
            reference.GetProperty("frames").GetInt32(), reference.GetProperty("height").GetInt32(), reference.GetProperty("width").GetInt32(),
            reference.GetProperty("audio").GetInt32())).ToArray();
        return MiniMaxH3Layout.Build(Ints(request.GetProperty("text_tags")), request.GetProperty("frames").GetInt32(), request.GetProperty("height").GetInt32(),
            request.GetProperty("width").GetInt32(), request.GetProperty("audio").GetInt32(), anchors.Contains("first"), anchors.Contains("last"), references);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void LayoutMatchesDiffusers(string name)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 missing");
        var request = Index().GetProperty("cases").GetProperty(name);
        var (sequence, positions, textOrder) = Layout(request);

        // diffusers' rows in the graph's order: text (rows tagged as text, then vision rows), generated video, conditioning video,
        // generated audio, conditioning audio.
        int[] text = Ints(request.GetProperty("text_indices"));
        int[] video = Ints(request.GetProperty("video_indices"));
        int[] audio = Ints(request.GetProperty("audio_indices"));
        int conditionVideo = request.GetProperty("condition_video_rows").GetInt32();
        int conditionAudio = request.GetProperty("condition_audio_rows").GetInt32();
        int[] order = [.. textOrder.Select(row => text[row]), .. video[conditionVideo..], .. video[..conditionVideo], .. audio[conditionAudio..], .. audio[..conditionAudio]];

        Assert.Equal(text.Length, sequence.TextRows);
        Assert.Equal(Ints(request.GetProperty("text_tags")).Count(tag => tag == 0), sequence.VisionRows);
        Assert.Equal(video.Length - conditionVideo, sequence.VideoRows);
        Assert.Equal(conditionVideo, sequence.ConditionRows);
        Assert.Equal(audio.Length - conditionAudio, sequence.AudioRows);
        Assert.Equal(conditionAudio, sequence.AudioConditionRows);
        Assert.Equal(order.Length, sequence.Rows);

        float[] expected = Tensor($"{name}_positions");
        for (int row = 0; row < order.Length; row++)
        {
            for (int axis = 0; axis < 3; axis++)
            {
                float reference = expected[order[row] * 3 + axis];
                Assert.True(Math.Abs(positions[row * 3 + axis] - reference) <= 1e-5f * Math.Max(1f, Math.Abs(reference)),
                    $"{name}: row {row} (diffusers row {order[row]}) axis {axis}: {positions[row * 3 + axis]} vs {reference}");
            }
        }
    }

    [Fact]
    public void SchedulesMatchDiffusers()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 missing");
        foreach (var schedule in Index().GetProperty("schedules").EnumerateObject())
        {
            string[] parts = schedule.Name.Split('@');
            float[] expected = [.. schedule.Value.EnumerateArray().Select(value => value.GetSingle())];
            float[] actual = MiniMaxH3Schedule.Sigmas(int.Parse(parts[0], System.Globalization.CultureInfo.InvariantCulture),
                float.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture));
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-6f, $"{schedule.Name}[{i}]: {actual[i]} vs {expected[i]}");
            }
        }

        var timestep = Index().GetProperty("timestep").EnumerateArray().Select(value => value.GetSingle()).ToArray();
        Assert.Equal(timestep, MiniMaxH3Schedule.Timesteps(timestep[0] / 1000f, timestep[1] / 1000f), (a, b) => Math.Abs(a - b) <= 1e-3f);
    }

    [Theory]
    [InlineData(1, 5, 2, 8)]
    [InlineData(5, 5, 2, 8)]
    [InlineData(6, 22, 7, 37)]
    [InlineData(56, 56, 17, 93)]
    [InlineData(120, 124, 37, 207)]
    [InlineData(360, 362, 107, 603)]
    public void FrameCountsFollowTheVideoVae(int requested, int frames, int latentFrames, int audioFrames)
    {
        Assert.Equal(frames, MiniMaxH3Layout.AlignFrames(requested));
        Assert.Equal(latentFrames, MiniMaxH3Layout.LatentFrames(frames));
        Assert.Equal(frames, MiniMaxH3Layout.PixelFrames(latentFrames));
        Assert.Equal(audioFrames, MiniMaxH3Layout.AudioFrames(frames));
    }

    [Theory]
    [MemberData(nameof(DenoiserCases))]
    public void DenoiserMatchesDiffusers(string file, string form, string name, double tolerance)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 missing");
        var index = Index();
        var request = index.GetProperty("cases").GetProperty(name);
        var (sequence, positions, textOrder) = Layout(request);
        using var model = Env.Load(Path.Combine(Env.TinyMiniMaxH3, "single", file), Env.Cpu());
        var dims = new Dictionary<string, long>
        {
            [VideoDiffusionGraphs.FramesDimension] = sequence.Frames,
            [VideoDiffusionGraphs.Height] = sequence.LatentHeight * Downscale,
            [VideoDiffusionGraphs.Width] = sequence.LatentWidth * Downscale,
            [VideoDiffusionGraphs.ContextLengthDimension] = sequence.TextRows,
            [VideoDiffusionGraphs.VisionRowsDimension] = sequence.VisionRows,
            [VideoDiffusionGraphs.ConditionRowsDimension] = sequence.ConditionRows,
            [VideoDiffusionGraphs.AudioRowsDimension] = sequence.AudioRows,
            [VideoDiffusionGraphs.AudioConditionRowsDimension] = sequence.AudioConditionRows,
        };

        // The text encoder's rows in the graph's order.
        float[] context = Tensor($"{name}_context");
        int width = context.Length / sequence.TextRows;
        var ordered = new float[context.Length];
        for (int row = 0; row < textOrder.Length; row++)
        {
            context.AsSpan(textOrder[row] * width, width).CopyTo(ordered.AsSpan(row * width));
        }

        var inputs = new List<(string, Array)>
        {
            (VideoDiffusionGraphs.Latent, Tensor($"{name}_latent")),
            (VideoDiffusionGraphs.AudioLatent, Tensor($"{name}_audio_latent")),
            (VideoDiffusionGraphs.Context, ordered),
            (VideoDiffusionGraphs.Timestep, index.GetProperty("timestep").EnumerateArray().Select(value => value.GetSingle()).ToArray()),
            (VideoDiffusionGraphs.Positions, positions),
        };
        if (sequence.ConditionRows > 0)
        {
            inputs.Add((VideoDiffusionGraphs.ConditionRows, Tensor($"{name}_condition_rows")));
        }

        if (sequence.AudioConditionRows > 0)
        {
            inputs.Add((VideoDiffusionGraphs.AudioConditionRows, Tensor($"{name}_audio_condition_rows")));
        }

        var video = GraphRunner.Run(model, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, VideoDiffusionGraphs.Prediction, 0, dims, [.. inputs]);
        var (videoMax, videoRms) = Env.Compare(video, Tensor($"{name}_{form}_prediction"));
        Assert.True(videoRms < tolerance, $"video: max {videoMax}, relative RMS {videoRms}");

        var audio = GraphRunner.Run(model, ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, VideoDiffusionGraphs.AudioPrediction, 0, dims, [.. inputs]);
        var (audioMax, audioRms) = Env.Compare(audio, Tensor($"{name}_{form}_audio_prediction"));
        Assert.True(audioRms < tolerance, $"audio: max {audioMax}, relative RMS {audioRms}");
    }

    [Theory]
    [InlineData("minimax_h3_fl2va.safetensors", "fl2va", true)]
    [InlineData("minimax_h3_ref2va_pruned.safetensors", "ref2va", false)]
    [InlineData("minimax_h3_ref2va_pruned-F16.gguf", "ref2va", false)]
    public void TheFileNameTellsTheVariant(string file, string variant, bool keyframes)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3 missing");
        using var model = Env.Load(Path.Combine(Env.TinyMiniMaxH3, "single", file), Env.Cpu());
        Assert.Equal(ModelKinds.VideoGeneration, model.Description.Kind);
        Assert.Equal(MiniMaxH3Adapter.Architecture, model.Definition.Architecture);
        Assert.Equal(variant, model.Description.Config[MiniMaxH3Adapter.VariantKey].GetString());
        Assert.Equal(keyframes, model.Description.Config[VideoConfigKeys.FirstFrameConditioning].GetBoolean());
        Assert.Equal(keyframes, model.Description.Config[VideoConfigKeys.LastFrameConditioning].GetBoolean());
        Assert.True(model.Description.TryGetComponent(ModelComponentRoles.Scheduler, out var scheduler));
        Assert.Equal(12.0, scheduler.Config[DiffusionConfigKeys.Shift].GetDouble());
        Assert.Equal(3.0, scheduler.Config[MiniMaxH3Adapter.AudioShiftKey].GetDouble());
        // The VAEs and the text encoder are not built yet: nothing generates video from the denoiser alone.
        Assert.False(Env.Clients.CanCreate<IVideoGenerator>(model));
    }
}
