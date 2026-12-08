using Sharplight.Audio;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Builds MiniMax H3 (architecture <c>minimax_h3</c>), a joint video and stereo audio generator, as a
/// <see cref="ModelKinds.VideoGeneration"/> model. So far it builds the denoiser of both released checkpoints — the first / last frame
/// one (<c>fl2va</c>: text and zero, one or two keyframes) and the reference one (<c>ref2va</c>: text and reference pictures, videos
/// and audio), which differ only in their weights — as <see cref="VideoDiffusionGraphs.Denoise"/>
/// (<see cref="MiniMaxH3TransformerGraphBuilder"/>); with its text encoder (Qwen3-VL-32B's language model, a companion file,
/// <see cref="MiniMaxH3CompanionAdapter"/>) the <see cref="VideoDiffusionGraphs.TextEncode"/> graph (the hidden state after layer 50,
/// <c>context</c> of the denoiser), with image rows and the Qwen3-VL vision tower (<see cref="WellKnown.VisionEncodeGraph"/>) for keyframes
/// and reference pictures (<see cref="MiniMaxH3Presentation"/>) when the encoder file has one; and with the video VAE companion (weights <c>vae.*</c>, metadata <c>minimax_h3.vae.*</c>,
/// <see cref="MiniMaxH3VideoVaeHyperParameters"/>) its per-tile encoder and decoder graphs <see cref="VideoDiffusionGraphs.VaeEncodeFrame"/>,
/// <see cref="VideoDiffusionGraphs.VaeEncodeClip"/> and <see cref="VideoDiffusionGraphs.VaeDecodeClip"/> (<see cref="MiniMaxH3VideoVaeGraphBuilder"/>;
/// the host side is <see cref="MiniMaxH3VideoVae"/>). With the audio VAE companion its
/// <see cref="ModelComponentRoles.AudioVae"/> component (<see cref="MiniMaxH3AudioVaeGraphBuilder"/>). With all of them the model generates
/// (<see cref="MiniMaxH3VideoGenerator"/>).
/// </summary>
/// <remarks>
/// Canonical vocabulary: the transformer as documented on <see cref="MiniMaxH3TransformerGraphBuilder"/>. Metadata:
/// <c>minimax_h3.transformer.*</c> (<see cref="MiniMaxH3HyperParameters"/>), <c>minimax_h3.text_encoder_source.*</c> (the text encoder's own
/// canonical metadata, weights under <c>text_encoder.</c>) and <c>minimax_h3.text_encoder.layer</c>, <c>minimax_h3.variant</c> (<c>fl2va</c> or <c>ref2va</c>),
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

    /// <summary>The canonical weight prefix of the text encoder (a decoder language model).</summary>
    public const string TextEncoderPrefix = "text_encoder.";

    /// <summary>The metadata prefix of the text encoder's own canonical metadata.</summary>
    public const string TextEncoderSourcePrefix = Prefix + "text_encoder_source.";

    /// <summary>The decoder layer whose output conditions the transformer (diffusers' <c>text_encoder_layer</c>: Qwen3-VL-32B's <c>hidden_states[50]</c>).</summary>
    public const int DefaultTextEncoderLayer = 50;

    private const string Prefix = Architecture + ".";
    private const string TransformerPrefix = "transformer.";
    private const string VaePrefix = "vae.";
    /// <summary>
    /// The text rows the definition is built for without a <see cref="VideoDiffusionGraphs.ContextLengthDimension"/> (requests rebuild the text
    /// encoder and the denoiser for their prompt's rows).
    /// </summary>
    internal const int DefaultContextLength = 128;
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

        var vae = MiniMaxH3VideoVaeHyperParameters.Present(src, Prefix) ? MiniMaxH3VideoVaeHyperParameters.Read(src, Prefix) : null;
        if (vae is not null)
        {
            // One spatial tile per graph: the frame up to the tile size (the host tiles larger frames, MiniMaxH3VideoVae).
            int tileHeight = MiniMaxH3VideoVae.TileLength(vae, (int)height);
            int tileWidth = MiniMaxH3VideoVae.TileLength(vae, (int)width);
            graphs[VideoDiffusionGraphs.VaeEncodeFrame] = MiniMaxH3VideoVaeGraphBuilder.BuildEncoder(src.Weight, vae, 1, tileHeight, tileWidth);
            graphs[VideoDiffusionGraphs.VaeEncodeClip] = MiniMaxH3VideoVaeGraphBuilder.BuildEncoder(src.Weight, vae, vae.ClipLength, tileHeight, tileWidth);
            graphs[VideoDiffusionGraphs.VaeDecodeClip] = MiniMaxH3VideoVaeGraphBuilder.BuildDecoder(src.Weight, vae, MiniMaxH3VideoVae.DecodeLatentFrames(vae),
                tileHeight / vae.SpatialDownscale, tileWidth / vae.SpatialDownscale);
        }

        bool hasTextEncoder = src.Has(TextEncoderSourcePrefix + "architecture");
        var properties = new Dictionary<string, object>(StringComparer.Ordinal);
        bool hasVision = hasTextEncoder && AddTextEncoder(src, transformer, sequence.TextRows, graphs, properties);

        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Properties = properties,
            Description = Describe(src, transformer, vae, multiple, defaultFrames, hasTextEncoder, hasVision, audioVae),
        };
    }

    /// <summary>
    /// The text-encoder graph over one presentation of <paramref name="rows"/> rows (the prompt verbatim, no template, no padding, after
    /// the labelled pictures, <see cref="MiniMaxH3Presentation"/>): the residual stream after decoder layer
    /// <c>minimax_h3.text_encoder.layer</c> (default <see cref="DefaultTextEncoderLayer"/>), before any final norm. A stack cut for its
    /// hidden states (no <c>output_norm.weight</c>: the released text-encoder files hold Qwen3-VL-32B's first 50 layers) gives the output
    /// of its last layer. With the encoder's vision tower (Qwen3-VL's, in the same files) the graph takes image rows — inputs
    /// <c>positions</c> (M-RoPE), <c>embeddings</c> (the tower's rows with their DeepStack blocks) and <c>embedding_mask</c> — and the
    /// tower is <see cref="WellKnown.VisionEncodeGraph"/>, described by the <c>vision.*</c> properties; returns whether it has one.
    /// </summary>
    private static bool AddTextEncoder(ModelSource src, MiniMaxH3HyperParameters transformer, int rows, Dictionary<string, Graph.ComputeGraph> graphs,
        Dictionary<string, object> properties)
    {
        var textSource = DecoderTextEncoder.Source(src, TextEncoderSourcePrefix, TextEncoderPrefix);
        var decoder = DecoderHyperParameters.Read(textSource);
        if (decoder.NEmbd != transformer.TextDim)
        {
            throw new InvalidDataException($"The MiniMax H3 transformer takes text states of width {transformer.TextDim}; the text encoder's are {decoder.NEmbd} wide "
                + "(it needs Qwen3-VL-32B's language model).");
        }

        int layer = src.Get(Prefix + "text_encoder.layer", DefaultTextEncoderLayer);
        if (decoder.LogicalLayers < layer)
        {
            layer = textSource.Weights.ContainsKey("output_norm.weight")
                ? throw new InvalidDataException($"MiniMax H3 conditions on the hidden state after text-encoder layer {layer}; the text encoder has {decoder.LogicalLayers} layers.")
                : decoder.LogicalLayers;
        }

        var vision = VisionParameters.FromMetadata(textSource.Metadata, textSource.Architecture + ".vision.");
        graphs[VideoDiffusionGraphs.TextEncode] = new DecoderGraphBuilder(textSource, new AdapterOptions { IncludeAuxiliaryGraphs = false }, decoder)
            .BuildLayerHiddenStates(VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.Tokens, VideoDiffusionGraphs.Hidden, rows, [layer],
                imageRows: vision is not null, deepstackLayers: vision?.DeepstackLayers.Length ?? 0);
        if (vision is null)
        {
            return false;
        }

        graphs[WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(vision, textSource.Weight);
        vision.WriteProperties(properties);
        properties[WellKnown.PositionAxes] = decoder.PositionAxes;
        return true;
    }

    // The audio VAE (a companion file, MiniMaxH3CompanionAdapter) is there.
    private static bool HasAudioVae(ModelSource src) => src.Weights.ContainsKey(MiniMaxH3AudioVaeGraphBuilder.WeightPrefix + "dec_in_proj.weight");

    private static ModelDescription Describe(ModelSource src, MiniMaxH3HyperParameters transformer, MiniMaxH3VideoVaeHyperParameters? vae, int multiple, int defaultFrames,
        bool hasTextEncoder, bool hasVision, MiniMaxH3AudioVaeParameters? audioVae)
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
        var components = new List<ModelComponent>();
        if (hasTextEncoder)
        {
            // The prompt goes in verbatim at its own length (no template, no special tokens, no padding): the graph is rebuilt per
            // length (dimension VideoDiffusionGraphs.ContextLengthDimension), as the denoiser.
            components.Add(new ModelComponent
            {
                Role = ModelComponentRoles.TextEncoder,
                Graphs = hasVision ? [VideoDiffusionGraphs.TextEncode, WellKnown.VisionEncodeGraph] : [VideoDiffusionGraphs.TextEncode],
                WeightPrefixes = [TextEncoderPrefix],
            });
            components.Add(new ModelComponent { Role = ModelComponentRoles.Tokenizer });
        }

        List<ModelComponent> audioComponents = [];
        if (audioVae is not null)
        {
            audioComponents.Add(new ModelComponent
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
                .. components,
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
                .. (vae is not null
                    ?
                    [
                        new ModelComponent
                        {
                            Role = ModelComponentRoles.Vae,
                            Graphs = [VideoDiffusionGraphs.VaeEncodeFrame, VideoDiffusionGraphs.VaeEncodeClip, VideoDiffusionGraphs.VaeDecodeClip],
                            WeightPrefixes = [VaePrefix],
                            Config = new ComponentConfigBuilder()
                                .Add(DiffusionConfigKeys.LatentChannels, vae.LatentChannels)
                                .Add(DiffusionConfigKeys.Downscale, vae.SpatialDownscale)
                                .Add(VideoConfigKeys.TemporalDownscale, vae.TemporalDownscale)
                                .Build(),
                        },
                    ]
                    : Array.Empty<ModelComponent>()),
                new ModelComponent { Role = ModelComponentRoles.Scheduler, Config = scheduler.Build() },
                .. audioComponents,
            ],
            Config = model.Build(),
        };
    }
}
