using System.Text;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds CogVideoX generators (architecture <c>cogvideox</c>: CogVideoX 2B / 5B / 1.5 text-to-video, CogVideoX-5b-I2V and 1.5 I2V) as a <see cref="ModelKinds.VideoGeneration"/>
/// model: the T5 text encoder (unmasked, 226 tokens, as the CogVideoX pipeline runs it), the expert-AdaLN transformer over the joint text and
/// video sequence (<see cref="CogVideoXTransformerGraphBuilder"/>) and the causal 3-D VAE decoder streamed over chunks of two latent frames
/// (<see cref="CogVideoXVaeGraphBuilder"/>), as the graphs of <see cref="VideoDiffusionGraphs"/>, plus the tokenizer and the scheduler
/// component (v-prediction with CogVideoX's SNR shift and zero terminal SNR; <see cref="Samplers.CogVideoXDdim"/> /
/// <see cref="Samplers.CogVideoXDpm"/>). Image-to-video transformers (twice the latent channels in) also get the VAE encoder of the start
/// image (<see cref="VideoDiffusionGraphs.VaeEncode"/>, <see cref="VideoConfigKeys.ImageLatentConcat"/>); CogVideoX 1.5's denoiser runs on the
/// latent frames rounded up to whole temporal patches (<see cref="VideoConfigKeys.TemporalPatchSize"/>). The built-in video diffusion pipeline runs it.
/// </summary>
/// <remarks>
/// Metadata: <c>cogvideox.transformer.*</c> (<see cref="CogVideoXHyperParameters"/>), <c>cogvideox.vae.*</c> (<c>latent_channels</c>,
/// <c>scaling_factor</c>, <c>groups</c>, <c>temporal_compression</c>, <c>spatial_compression</c>, <c>invert_scale_latents</c>), <c>cogvideox.text_encoder.*</c> (the
/// encoder-decoder keys of the T5 encoder plus <c>prompt_length</c>), the tokenizer under the canonical <c>tokenizer.*</c> keys,
/// <c>cogvideox.scheduler.*</c> and the defaults <c>cogvideox.default_width</c>, <c>default_height</c>, <c>default_frames</c>,
/// <c>default_steps</c>, <c>default_guidance</c>, <c>frames_per_second</c>.
/// </remarks>
internal sealed class CogVideoXAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "cogvideox";

    private const string Prefix = Architecture + ".";
    private const string TextEncoderPrefix = "text_encoder.";
    private const string SchedulerAttachment = "scheduler/source-config.json";

    /// <summary>
    /// The decoder's activation bytes per output pixel and latent frame of a chunk: the first 720×480 chunk of 3 latent frames held
    /// 26 GB (#19, CUDA); with less memory left the pipeline decodes in spatial tiles.
    /// </summary>
    private const double DecodeBytesPerPixel = 26e9 / (720 * 480 * 3);

    /// <inheritdoc/>
    public string Name => "CogVideoX (expert-AdaLN video DiT + causal 3-D VAE + T5)";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures { get; } = [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        ArgumentNullException.ThrowIfNull(sources);
        ArgumentNullException.ThrowIfNull(options);
        var src = sources.Primary;
        RequireComponents(src);
        var transformer = CogVideoXHyperParameters.Read(src, Prefix);
        var t5 = T5TextHyperParameters.Read(src, Prefix, "text_encoder");
        int latentChannels = src.Get(Prefix + "vae.latent_channels", 16);
        int spatial = src.Get(Prefix + "vae.spatial_compression", 8);
        int temporal = src.Get(Prefix + "vae.temporal_compression", 4);
        int groups = src.Get(Prefix + "vae.groups", 32);
        float scaling = src.Get(Prefix + "vae.scaling_factor", 1.15258426f);
        // A spatial decode tile (VideoDiffusionGraphs.DecodeTileDimension) is any multiple of the VAE's downscale; the denoiser keeps the
        // default size then.
        bool decodeTile = options.Dimensions.GetValueOrDefault(VideoDiffusionGraphs.DecodeTileDimension, 0) != 0;
        int multiple = decodeTile ? spatial : spatial * transformer.PatchSize;
        long defaultHeight = src.Get(Prefix + "default_height", 480);
        long defaultWidth = src.Get(Prefix + "default_width", 720);
        long height = options.Dimensions.GetValueOrDefault(VideoDiffusionGraphs.Height, defaultHeight);
        long width = options.Dimensions.GetValueOrDefault(VideoDiffusionGraphs.Width, defaultWidth);
        int defaultFrames = src.Get(Prefix + "default_frames", 49);
        long latentFrames = options.Dimensions.GetValueOrDefault(VideoDiffusionGraphs.FramesDimension, (defaultFrames - 1) / temporal + 1);
        if (height <= 0 || width <= 0 || height % multiple != 0 || width % multiple != 0 || latentFrames <= 0)
        {
            throw new ArgumentException($"Video size {width}x{height} must be a positive multiple of {multiple} pixels for {src.Get(CanonicalKeys.Name, src.Architecture)}.");
        }

        long latentHeight = height / spatial;
        long latentWidth = width / spatial;
        bool imageToVideo = transformer.LatentChannels == 2 * transformer.OutChannels;
        var graphs = new Dictionary<string, Graph.ComputeGraph>
        {
            [VideoDiffusionGraphs.TextEncode] = T5TextGraphBuilder.Build(src.Weight, t5, TextEncoderPrefix, VideoDiffusionGraphs.TextEncode),
            [VideoDiffusionGraphs.Denoise] = decodeTile
                ? CogVideoXTransformerGraphBuilder.Build(src.Weight, transformer, transformer.DenoiseFrames(latentFrames), defaultHeight / spatial,
                    defaultWidth / spatial, t5.ContextLength)
                : CogVideoXTransformerGraphBuilder.Build(src.Weight, transformer, transformer.DenoiseFrames(latentFrames), latentHeight, latentWidth,
                    t5.ContextLength),
            [VideoDiffusionGraphs.VaeDecodeFirst] = CogVideoXVaeGraphBuilder.BuildDecoder(src.Weight, latentChannels, scaling, groups, temporal,
                CogVideoXVaeGraphBuilder.FirstChunkFrames(latentFrames), latentHeight, latentWidth, first: true, clamp: !decodeTile),
        };
        if (latentFrames > CogVideoXVaeGraphBuilder.ChunkFrames)
        {
            graphs[VideoDiffusionGraphs.VaeDecodeNext] = CogVideoXVaeGraphBuilder.BuildDecoder(src.Weight, latentChannels, scaling, groups, temporal,
                CogVideoXVaeGraphBuilder.ChunkFrames, latentHeight, latentWidth, first: false, clamp: !decodeTile);
        }

        if (imageToVideo)
        {
            graphs[VideoDiffusionGraphs.VaeEncode] = CogVideoXVaeGraphBuilder.BuildEncoder(src.Weight, latentChannels, scaling,
                src.Get(Prefix + "vae.invert_scale_latents", false), groups, decodeTile ? defaultHeight : height, decodeTile ? defaultWidth : width);
        }

        var attachments = new Dictionary<string, IWeightSource>(StringComparer.Ordinal);
        if (src.Get<string?>(Prefix + "scheduler.source_config", null) is { } schedulerJson)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(schedulerJson);
            attachments[SchedulerAttachment] = WeightInfo.Derived(SchedulerAttachment, DataType.U8, new Shape(bytes.Length), () => bytes).Source;
        }

        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Attachments = attachments,
            Description = Describe(src, transformer, t5, latentChannels, spatial, temporal, attachments.Count > 0, latentFrames > CogVideoXVaeGraphBuilder.ChunkFrames),
        };
    }

    /// <summary>Fails with the list of missing parts when the source comes without its text encoder or VAE.</summary>
    private static void RequireComponents(ModelSource src)
    {
        var missing = new List<string>();
        if (!src.Has(Prefix + "text_encoder.hidden_size") || !src.Has("tokenizer.model"))
        {
            missing.Add("text-encoder (the T5-XXL encoder and tokenizer of a CogVideoX diffusers folder)");
        }

        if (!src.Weights.ContainsKey("vae.decoder.conv_in.conv.weight"))
        {
            missing.Add("vae (the VAE of a CogVideoX diffusers folder)");
        }
        else if (src.Get(Prefix + "transformer.latent_channels", 16) == 2 * src.Get(Prefix + "transformer.out_channels", 16)
            && !src.Weights.ContainsKey("vae.encoder.conv_in.conv.weight"))
        {
            missing.Add("vae encoder (image-to-video encodes the start image)");
        }

        if (missing.Count > 0)
        {
            throw new NotSupportedException($"'{src.Path}' holds only part of a CogVideoX model; it needs: " + string.Join(", ", missing) + ".");
        }
    }

    private static ModelDescription Describe(ModelSource src, CogVideoXHyperParameters transformer, T5TextHyperParameters t5, int latentChannels, int spatial,
        int temporal, bool hasSchedulerAttachment, bool hasNextDecoder)
    {
        string s = Prefix + "scheduler.";
        var scheduler = new ComponentConfigBuilder()
            .Add(DiffusionConfigKeys.TrainSteps, src.Get(s + "train_steps", 1000))
            .Add(DiffusionConfigKeys.BetaStart, src.Get(s + "beta_start", 0.00085f))
            .Add(DiffusionConfigKeys.BetaEnd, src.Get(s + "beta_end", 0.012f))
            .Add(DiffusionConfigKeys.BetaSchedule, src.Get(s + "beta_schedule", "scaled_linear"))
            .Add(DiffusionConfigKeys.PredictionType, src.Get(s + "prediction_type", "v_prediction"))
            .Add(DiffusionConfigKeys.TimestepSpacing, src.Get(s + "timestep_spacing", "trailing"))
            .Add(DiffusionConfigKeys.ZeroTerminalSnr, src.Get(s + "zero_terminal_snr", true))
            .Add(DiffusionConfigKeys.SetAlphaToOne, src.Get(s + "set_alpha_to_one", true))
            .Add(DiffusionConfigKeys.SnrShiftScale, src.Get(s + "snr_shift_scale", 3.0))
            .Add(DiffusionConfigKeys.Sampler, src.Get(s + "sampler", Samplers.CogVideoXDdim));
        // diffusers' tiles: half the VAE's sample size, 30 × 45 latent pixels for CogVideoX's 480 × 720, 1/6 / 1/5 overlap.
        int tileHeight = src.Get(Prefix + "vae.tile_sample_height", 240) / spatial;
        int tileWidth = src.Get(Prefix + "vae.tile_sample_width", 360) / spatial;
        var vaeConfig = new ComponentConfigBuilder()
            .Add(DiffusionConfigKeys.LatentChannels, latentChannels)
            .Add(DiffusionConfigKeys.Downscale, spatial)
            .Add(VideoConfigKeys.TemporalDownscale, temporal)
            .Add(VideoConfigKeys.DecodeChunkFrames, CogVideoXVaeGraphBuilder.ChunkFrames)
            .Add(VideoConfigKeys.DecodeSpatialTile, tileHeight)
            .Add(VideoConfigKeys.DecodeSpatialTileStride, (int)(tileHeight * (1 - 1.0 / 6)))
            .Add(VideoConfigKeys.DecodeSpatialTileWidth, tileWidth)
            .Add(VideoConfigKeys.DecodeSpatialTileStrideWidth, (int)(tileWidth * (1 - 1.0 / 5)))
            .Add(VideoConfigKeys.DecodeBytesPerPixel, DecodeBytesPerPixel);
        if (src.Get<float[]?>(Prefix + "vae.latent_rgb_factors", null) is { Length: > 0 } factors)
        {
            vaeConfig.Add(DiffusionConfigKeys.LatentRgbFactors, factors);
        }

        bool imageToVideo = transformer.LatentChannels == 2 * transformer.OutChannels;
        var vaeGraphs = new List<string> { VideoDiffusionGraphs.VaeDecodeFirst };
        if (hasNextDecoder)
        {
            vaeGraphs.Add(VideoDiffusionGraphs.VaeDecodeNext);
        }

        if (imageToVideo)
        {
            vaeGraphs.Add(VideoDiffusionGraphs.VaeEncode);
        }

        return new ModelDescription
        {
            Kind = ModelKinds.VideoGeneration,
            Components =
            [
                new ModelComponent
                {
                    Role = ModelComponentRoles.TextEncoder,
                    Graphs = [VideoDiffusionGraphs.TextEncode],
                    WeightPrefixes = [TextEncoderPrefix],
                    Config = new ComponentConfigBuilder().Add(DiffusionConfigKeys.ContextLength, t5.ContextLength).Build(),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Tokenizer,
                    Config = new ComponentConfigBuilder().Add(DiffusionConfigKeys.ContextLength, t5.ContextLength).Build(),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Transformer,
                    Graphs = [VideoDiffusionGraphs.Denoise],
                    WeightPrefixes = ["transformer."],
                    Config = new ComponentConfigBuilder()
                        .Add(DiffusionConfigKeys.LatentChannels, transformer.LatentChannels)
                        .Add(DiffusionConfigKeys.PatchSize, transformer.PatchSize)
                        .Add(VideoConfigKeys.TemporalPatchSize, transformer.TemporalPatchSize)
                        .Build(),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Vae,
                    Graphs = vaeGraphs,
                    WeightPrefixes = ["vae."],
                    Config = vaeConfig.Build(),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Scheduler,
                    Config = scheduler.Build(),
                    Attachments = hasSchedulerAttachment
                        ? new Dictionary<string, string> { ["source-config"] = SchedulerAttachment }
                        : new Dictionary<string, string>(),
                },
            ],
            Config = new ComponentConfigBuilder()
                .Add(DiffusionConfigKeys.Width, src.Get(Prefix + "default_width", 720))
                .Add(DiffusionConfigKeys.Height, src.Get(Prefix + "default_height", 480))
                .Add(VideoConfigKeys.Frames, src.Get(Prefix + "default_frames", 49))
                .Add(VideoConfigKeys.FramesPerSecond, src.Get(Prefix + "frames_per_second", 8.0))
                .Add(DiffusionConfigKeys.Steps, src.Get(Prefix + "default_steps", 50))
                .Add(DiffusionConfigKeys.GuidanceScale, src.Get(Prefix + "default_guidance", 6.0))
                .Add(VideoConfigKeys.DynamicGuidance, src.Get(Prefix + "default_dynamic_guidance", false))
                .Add(VideoConfigKeys.ImageLatentConcat, imageToVideo)
                .Build(),
        };
    }
}
