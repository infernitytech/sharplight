using System.Text;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds Mochi 1 generators (architecture <c>mochi</c>: genmo's Mochi 1 preview text-to-video) as a <see cref="ModelKinds.VideoGeneration"/>
/// model: the T5 text encoder with a key mask (256 tokens, as the Mochi pipeline runs it), the asymmetric joint-attention transformer
/// (<see cref="MochiTransformerGraphBuilder"/>; the padded text keys masked through <see cref="VideoDiffusionGraphs.ContextMask"/>) and the
/// causal VAE decoder streamed latent frame by latent frame (<see cref="MochiVaeGraphBuilder"/>), as the graphs of
/// <see cref="VideoDiffusionGraphs"/>, plus the tokenizer and a flow-matching scheduler component (Euler on Mochi's linear-quadratic noise
/// levels, <see cref="FlowMatchEulerSampler.LinearQuadraticSpacing"/>). The built-in video diffusion pipeline runs it.
/// </summary>
/// <remarks>
/// Metadata: <c>mochi.transformer.*</c> (<see cref="MochiHyperParameters"/>), <c>mochi.vae.*</c> (<c>latent_channels</c>, <c>latents_mean</c>,
/// <c>latents_std</c>, <c>scaling_factor</c>, <c>temporal_expansions</c>, <c>spatial_expansions</c>), <c>mochi.text_encoder.*</c> (the
/// encoder-decoder keys of the T5 encoder plus <c>prompt_length</c>), the tokenizer under the canonical <c>tokenizer.*</c> keys,
/// <c>mochi.scheduler.*</c> and the defaults <c>mochi.default_width</c>, <c>default_height</c>, <c>default_frames</c>, <c>default_steps</c>,
/// <c>default_guidance</c>, <c>frames_per_second</c>.
/// </remarks>
internal sealed class MochiAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "mochi";

    private const string Prefix = Architecture + ".";
    private const string TextEncoderPrefix = "text_encoder.";
    private const string SchedulerAttachment = "scheduler/source-config.json";

    /// <inheritdoc/>
    public string Name => "Mochi 1 (asymmetric video DiT + causal VAE + T5)";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures { get; } = [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        ArgumentNullException.ThrowIfNull(sources);
        ArgumentNullException.ThrowIfNull(options);
        var src = sources.Primary;
        RequireComponents(src);
        var transformer = MochiHyperParameters.Read(src, Prefix);
        var t5 = T5TextHyperParameters.Read(src, Prefix, "text_encoder");
        int[] temporalExpansions = src.Get(Prefix + "vae.temporal_expansions", new[] { 1, 2, 3 });
        int[] spatialExpansions = src.Get(Prefix + "vae.spatial_expansions", new[] { 2, 2, 2 });
        int temporal = temporalExpansions.Aggregate(1, (a, b) => a * b);
        int spatial = spatialExpansions.Aggregate(1, (a, b) => a * b);
        float[] mean = src.Get<float[]>(Prefix + "vae.latents_mean");
        float[] std = src.Get<float[]>(Prefix + "vae.latents_std");
        float scaling = src.Get(Prefix + "vae.scaling_factor", 1f);
        int multiple = spatial * transformer.PatchSize;
        long height = options.Dimensions.GetValueOrDefault(VideoDiffusionGraphs.Height, src.Get(Prefix + "default_height", 480));
        long width = options.Dimensions.GetValueOrDefault(VideoDiffusionGraphs.Width, src.Get(Prefix + "default_width", 848));
        int defaultFrames = src.Get(Prefix + "default_frames", 19);
        long latentFrames = options.Dimensions.GetValueOrDefault(VideoDiffusionGraphs.FramesDimension, (defaultFrames - 1) / temporal + 1);
        if (height <= 0 || width <= 0 || height % multiple != 0 || width % multiple != 0 || latentFrames <= 0)
        {
            throw new ArgumentException($"Video size {width}x{height} must be a positive multiple of {multiple} pixels for {src.Get(CanonicalKeys.Name, src.Architecture)}.");
        }

        long latentHeight = height / spatial;
        long latentWidth = width / spatial;
        var graphs = new Dictionary<string, Graph.ComputeGraph>
        {
            [VideoDiffusionGraphs.TextEncode] = T5TextGraphBuilder.Build(src.Weight, t5, TextEncoderPrefix, VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.TokenMask),
            [VideoDiffusionGraphs.Denoise] = MochiTransformerGraphBuilder.Build(src.Weight, transformer, latentFrames, latentHeight, latentWidth, t5.ContextLength),
            [VideoDiffusionGraphs.VaeDecodeFirst] = MochiVaeGraphBuilder.BuildDecoder(src.Weight, mean, std, scaling, temporalExpansions, spatialExpansions,
                MochiVaeGraphBuilder.ChunkFrames, latentHeight, latentWidth, first: true),
        };
        if (latentFrames > MochiVaeGraphBuilder.ChunkFrames)
        {
            graphs[VideoDiffusionGraphs.VaeDecodeNext] = MochiVaeGraphBuilder.BuildDecoder(src.Weight, mean, std, scaling, temporalExpansions, spatialExpansions,
                MochiVaeGraphBuilder.ChunkFrames, latentHeight, latentWidth, first: false);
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
            Description = Describe(src, transformer, t5, mean.Length, spatial, temporal, attachments.Count > 0, latentFrames > MochiVaeGraphBuilder.ChunkFrames),
        };
    }

    /// <summary>Fails with the list of missing parts when the source comes without its text encoder or VAE.</summary>
    private static void RequireComponents(ModelSource src)
    {
        var missing = new List<string>();
        if (!src.Has(Prefix + "text_encoder.hidden_size") || !src.Has("tokenizer.model"))
        {
            missing.Add("text-encoder (the T5-XXL encoder and tokenizer of a Mochi diffusers folder)");
        }

        if (!src.Weights.ContainsKey("vae.decoder.conv_in.weight") || !src.Has(Prefix + "vae.latents_mean"))
        {
            missing.Add("vae (the VAE of a Mochi diffusers folder)");
        }

        if (missing.Count > 0)
        {
            throw new NotSupportedException($"'{src.Path}' holds only part of a Mochi model; it needs: " + string.Join(", ", missing) + ".");
        }
    }

    private static ModelDescription Describe(ModelSource src, MochiHyperParameters transformer, T5TextHyperParameters t5, int latentChannels, int spatial,
        int temporal, bool hasSchedulerAttachment, bool hasNextDecoder)
    {
        string s = Prefix + "scheduler.";
        var scheduler = new ComponentConfigBuilder()
            .Add(DiffusionConfigKeys.TrainSteps, src.Get(s + "train_steps", 1000))
            .Add(DiffusionConfigKeys.PredictionType, "flow")
            .Add(DiffusionConfigKeys.Shift, src.Get(s + "shift", 1.0))
            .Add(DiffusionConfigKeys.TimestepSpacing, FlowMatchEulerSampler.LinearQuadraticSpacing)
            .Add(DiffusionConfigKeys.Sampler, src.Get(s + "sampler", Samplers.Euler));
        string[] vaeGraphs = hasNextDecoder ? [VideoDiffusionGraphs.VaeDecodeFirst, VideoDiffusionGraphs.VaeDecodeNext] : [VideoDiffusionGraphs.VaeDecodeFirst];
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
                        .Build(),
                },
                new ModelComponent
                {
                    Role = ModelComponentRoles.Vae,
                    Graphs = vaeGraphs,
                    WeightPrefixes = ["vae."],
                    Config = VideoLatentRgbFactors.AddTo(
                        new ComponentConfigBuilder()
                            .Add(DiffusionConfigKeys.LatentChannels, latentChannels)
                            .Add(DiffusionConfigKeys.Downscale, spatial)
                            .Add(VideoConfigKeys.TemporalDownscale, temporal)
                            .Add(VideoConfigKeys.DecodeChunkFrames, MochiVaeGraphBuilder.ChunkFrames),
                        src, Prefix + "vae.", VideoLatentRgbFactors.Mochi, latentChannels).Build(),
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
                .Add(DiffusionConfigKeys.Width, src.Get(Prefix + "default_width", 848))
                .Add(DiffusionConfigKeys.Height, src.Get(Prefix + "default_height", 480))
                .Add(VideoConfigKeys.Frames, src.Get(Prefix + "default_frames", 19))
                .Add(VideoConfigKeys.FramesPerSecond, src.Get(Prefix + "frames_per_second", 30.0))
                .Add(DiffusionConfigKeys.Steps, src.Get(Prefix + "default_steps", 64))
                .Add(DiffusionConfigKeys.GuidanceScale, src.Get(Prefix + "default_guidance", 4.5))
                .Build(),
        };
    }
}
