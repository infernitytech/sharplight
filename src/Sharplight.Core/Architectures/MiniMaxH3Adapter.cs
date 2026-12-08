using Sharplight.Audio;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds MiniMax H3 (architecture <c>minimax_h3</c>), a joint video and stereo audio generator, as a
/// <see cref="ModelKinds.VideoGeneration"/> model. So far it builds the denoiser of both released checkpoints — the first / last frame
/// one (<c>fl2va</c>: text and zero, one or two keyframes) and the reference one (<c>ref2va</c>: text and reference pictures, videos
/// and audio), which differ only in their weights — as <see cref="VideoDiffusionGraphs.Denoise"/>
/// (<see cref="MiniMaxH3TransformerGraphBuilder"/>), and with the audio VAE file as a companion (<see cref="MiniMaxH3CompanionAdapter"/>) its
/// <see cref="ModelComponentRoles.AudioVae"/> component (<see cref="MiniMaxH3AudioVaeGraphBuilder"/>). No video generator serves the model yet.
/// </summary>
/// <remarks>
/// Canonical vocabulary: the transformer as documented on <see cref="MiniMaxH3TransformerGraphBuilder"/>. Metadata:
/// <c>minimax_h3.transformer.*</c> (<see cref="MiniMaxH3HyperParameters"/>), <c>minimax_h3.variant</c> (<c>fl2va</c> or <c>ref2va</c>),
/// <c>minimax_h3.scheduler.shift</c> and <c>audio_shift</c>, <c>minimax_h3.vae.spatial_downscale</c>, and the defaults
/// <c>minimax_h3.default_width</c>, <c>default_height</c>, <c>default_frames</c>, <c>default_steps</c>. The denoiser is rebuilt per
/// row layout with the dimensions <see cref="VideoDiffusionGraphs.FramesDimension"/>, <see cref="VideoDiffusionGraphs.Height"/>,
/// <see cref="VideoDiffusionGraphs.Width"/>, <see cref="VideoDiffusionGraphs.ContextLengthDimension"/>,
/// <see cref="VideoDiffusionGraphs.VisionRowsDimension"/>, <see cref="VideoDiffusionGraphs.ConditionRowsDimension"/>,
/// <see cref="VideoDiffusionGraphs.AudioRowsDimension"/> and <see cref="VideoDiffusionGraphs.AudioConditionRowsDimension"/>
/// (<see cref="MiniMaxH3Layout"/> computes them and the positions for a request).
/// </remarks>
internal sealed class MiniMaxH3Adapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "minimax_h3";

    /// <summary>The variant of the first / last frame checkpoint.</summary>
    public const string FirstLastFrameVariant = "fl2va";

    /// <summary>The variant of the reference checkpoint.</summary>
    public const string ReferenceVariant = "ref2va";

    /// <summary>Model config key: the checkpoint's variant (<see cref="FirstLastFrameVariant"/> or <see cref="ReferenceVariant"/>).</summary>
    public const string VariantKey = "variant";

    /// <summary>Scheduler config key: the shift of the audio stream's sigma schedule.</summary>
    public const string AudioShiftKey = "audioShift";

    /// <summary>
    /// Audio VAE config key: the decoder's upsampling rates, comma-separated (the decode graph's edge indices are <see cref="BigVganBlocks.Edges"/> of them).
    /// </summary>
    public const string AudioVaeRatesKey = "rates";

    private const string Prefix = Architecture + ".";
    private const string TransformerPrefix = "transformer.";
    private const int DefaultContextLength = 128;
    private const string AudioVaePrefix = Prefix + "audio_vae.";

    // Stereo: the mono audio VAE codes each channel on its own.
    private const int AudioChannels = 2;

    /// <inheritdoc/>
    public string Name => "MiniMax H3 (packed audio-video DiT)";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures { get; } = [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        ArgumentNullException.ThrowIfNull(sources);
        ArgumentNullException.ThrowIfNull(options);
        var src = sources.Primary;
        var transformer = MiniMaxH3HyperParameters.Read(src, Prefix);
        int downscale = src.Get(Prefix + "vae.spatial_downscale", 16);
        int multiple = downscale * transformer.PatchSize;
        var dims = options.Dimensions;
        long height = dims.GetValueOrDefault(VideoDiffusionGraphs.Height, src.Get(Prefix + "default_height", 768));
        long width = dims.GetValueOrDefault(VideoDiffusionGraphs.Width, src.Get(Prefix + "default_width", 1376));
        int defaultFrames = MiniMaxH3Layout.AlignFrames(src.Get(Prefix + "default_frames", 124));
        long latentFrames = dims.GetValueOrDefault(VideoDiffusionGraphs.FramesDimension, MiniMaxH3Layout.LatentFrames(defaultFrames));
        if (height <= 0 || width <= 0 || height % multiple != 0 || width % multiple != 0 || latentFrames <= 0)
        {
            throw new ArgumentException($"Video size {width}x{height} must be a positive multiple of {multiple} pixels for {src.Get(CanonicalKeys.Name, src.Architecture)}.");
        }

        long audioRows = dims.TryGetValue(VideoDiffusionGraphs.AudioRowsDimension, out long rows)
            ? rows
            : 2L * MiniMaxH3Layout.AudioFrames(MiniMaxH3Layout.PixelFrames((int)latentFrames));
        var sequence = new MiniMaxH3Sequence
        {
            TextRows = (int)dims.GetValueOrDefault(VideoDiffusionGraphs.ContextLengthDimension, DefaultContextLength),
            VisionRows = (int)dims.GetValueOrDefault(VideoDiffusionGraphs.VisionRowsDimension, 0),
            Frames = (int)latentFrames,
            LatentHeight = (int)(height / downscale),
            LatentWidth = (int)(width / downscale),
            ConditionRows = (int)dims.GetValueOrDefault(VideoDiffusionGraphs.ConditionRowsDimension, 0),
            AudioRows = (int)audioRows,
            AudioConditionRows = (int)dims.GetValueOrDefault(VideoDiffusionGraphs.AudioConditionRowsDimension, 0),
        };
        var graphs = new Dictionary<string, Graph.ComputeGraph>
        {
            [VideoDiffusionGraphs.Denoise] = MiniMaxH3TransformerGraphBuilder.Build(src.Weight, transformer, sequence),
        };
        var audioVae = HasAudioVae(src) ? MiniMaxH3AudioVaeParameters.Read(src, AudioVaePrefix) : null;
        if (audioVae is not null)
        {
            graphs[MiniMaxH3AudioVaeGraphBuilder.DecodeGraph] = MiniMaxH3AudioVaeGraphBuilder.BuildDecoder(src.Weight, audioVae);
            graphs[MiniMaxH3AudioVaeGraphBuilder.EncodeGraph] = MiniMaxH3AudioVaeGraphBuilder.BuildEncoder(src.Weight, audioVae);
        }

        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = Describe(src, transformer, multiple, defaultFrames, audioVae),
        };
    }

    // The audio VAE (a companion file, MiniMaxH3CompanionAdapter) is there.
    private static bool HasAudioVae(ModelSource src) => src.Weights.ContainsKey(MiniMaxH3AudioVaeGraphBuilder.WeightPrefix + "dec_in_proj.weight");

    private static ModelDescription Describe(ModelSource src, MiniMaxH3HyperParameters transformer, int multiple, int defaultFrames, MiniMaxH3AudioVaeParameters? audioVae)
    {
        string variant = src.Get(Prefix + "variant", FirstLastFrameVariant);
        var scheduler = new ComponentConfigBuilder()
            .Add(DiffusionConfigKeys.TrainSteps, 1000)
            .Add(DiffusionConfigKeys.PredictionType, "flow")
            .Add(DiffusionConfigKeys.Shift, src.Get(Prefix + "scheduler.shift", 12.0))
            .Add(AudioShiftKey, src.Get(Prefix + "scheduler.audio_shift", 3.0))
            .Add(DiffusionConfigKeys.Sampler, Samplers.Euler);
        var model = new ComponentConfigBuilder()
            .Add(VariantKey, variant)
            .Add(DiffusionConfigKeys.Width, src.Get(Prefix + "default_width", 1376))
            .Add(DiffusionConfigKeys.Height, src.Get(Prefix + "default_height", 768))
            .Add(VideoConfigKeys.Frames, defaultFrames)
            .Add(VideoConfigKeys.FramesPerSecond, (double)MiniMaxH3Layout.FramesPerSecond)
            .Add(DiffusionConfigKeys.Steps, src.Get(Prefix + "default_steps", 8))
            // Both checkpoints are guidance-distilled: one evaluation per step, no negative prompt.
            .Add(DiffusionConfigKeys.GuidanceScale, 1.0)
            .Add(VideoConfigKeys.FirstFrameConditioning, variant == FirstLastFrameVariant)
            .Add(VideoConfigKeys.LastFrameConditioning, variant == FirstLastFrameVariant);
        List<ModelComponent> components = [];
        if (audioVae is not null)
        {
            components.Add(new ModelComponent
            {
                Role = ModelComponentRoles.AudioVae,
                Graphs = [MiniMaxH3AudioVaeGraphBuilder.DecodeGraph, MiniMaxH3AudioVaeGraphBuilder.EncodeGraph],
                WeightPrefixes = [MiniMaxH3AudioVaeGraphBuilder.WeightPrefix],
                Config = ComponentConfig.Of((AudioGenerationGraphs.SampleRateKey, audioVae.SampleRate), (AudioGenerationGraphs.ChannelsKey, AudioChannels),
                    (AudioGenerationGraphs.SamplesPerFrameKey, audioVae.Hop), (DiffusionConfigKeys.LatentChannels, audioVae.LatentChannels),
                    (AudioVaeRatesKey, string.Join(',', audioVae.DecoderRates))),
            });
        }

        return new ModelDescription
        {
            Kind = ModelKinds.VideoGeneration,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.Transformer,
                    Graphs = [VideoDiffusionGraphs.Denoise],
                    WeightPrefixes = [TransformerPrefix],
                    Config = new ComponentConfigBuilder()
                        .Add(DiffusionConfigKeys.LatentChannels, transformer.LatentChannels)
                        .Add(DiffusionConfigKeys.PatchSize, transformer.PatchSize)
                        .Add(DiffusionConfigKeys.Downscale, multiple / transformer.PatchSize)
                        .Build(),
                },
                new ModelComponent { Role = ModelComponentRoles.Scheduler, Config = scheduler.Build() },
                .. components,
            ],
            Config = model.Build(),
        };
    }
}
