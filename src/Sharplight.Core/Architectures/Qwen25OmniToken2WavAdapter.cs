using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni's token2wav (canonical architecture <c>qwen25_omni_token2wav</c>, imported from a release folder's <c>spk_dict.pt</c> by
/// <c>Qwen25OmniToken2WavImporter</c>; #870): the talker's codec codes (50 per second, one codebook of 8192) → DiT flow-matching mel (100 frames per second,
/// 80 bins) → BigVGAN → 24 kHz audio, in a voice of <c>spk_dict.pt</c> (x-vector and reference mel). Graphs: <see cref="EcapaTdnnGraph"/> (the reference mel's
/// speaker condition), <see cref="Qwen25OmniToken2WavGraphs.DitGraph"/> and <see cref="Qwen25OmniToken2WavGraphs.VocoderGraph"/>.
/// <see cref="Qwen25OmniToken2Wav"/> runs them as a decode-only <see cref="IAudioCodec"/>.
/// </summary>
internal sealed class Qwen25OmniToken2WavAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "qwen25_omni_token2wav";

    /// <summary>The role of the speaker encoder component.</summary>
    public const string SpeakerRole = "speaker-encoder";

    /// <summary>The role of the DiT component (also holds the voices' attachments).</summary>
    public const string FlowRole = "flow";

    /// <summary>The role of the vocoder component.</summary>
    public const string VocoderRole = "vocoder";

    /// <summary>The prefix of the voice attachments.</summary>
    public const string VoicePrefix = "voices/";

    /// <summary>The voice parts: the x-vector (f32 [192]).</summary>
    public const string ConditionPart = "condition.f32";

    /// <summary>The voice parts: the reference mel (f32 [frames, 80]).</summary>
    public const string ReferenceMelPart = "reference_mel.f32";

    /// <summary>The most mel frames the DiT generates in one flow (60 s).</summary>
    public const int MaxFrames = 6000;

    /// <summary>The most mel frames BigVGAN converts in one pass (longer mels go in overlapping windows).</summary>
    public const int MaxVocoderFrames = 3000;

    /// <summary>The most frames of a voice's reference mel.</summary>
    public const int MaxReferenceFrames = 4000;

    private const string SpeakerPrefix = "dit.input_embed.spk_encoder.";

    /// <inheritdoc/>
    public string Name => "Qwen2.5-Omni token2wav";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var p = Qwen25OmniToken2WavParameters.From(src);
        var weights = src.Weights;
        WeightInfo? Lookup(string name) => weights.GetValueOrDefault(name);
        var graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal)
        {
            [EcapaTdnnGraph.GraphName] = EcapaTdnnGraph.Build(p.Speaker, Lookup, SpeakerPrefix),
            [Qwen25OmniToken2WavGraphs.DitGraph] = Qwen25OmniToken2WavGraphs.BuildDit(p, Lookup),
            [Qwen25OmniToken2WavGraphs.VocoderGraph] = Qwen25OmniToken2WavGraphs.BuildVocoder(p, Lookup),
        };
        int samplesPerFrame = Qwen25OmniToken2WavGraphs.SamplesPerFrame(p);
        var variants = string.Join(';', Enumerable.Range(0, p.Layers).Select(i => Qwen25OmniToken2WavGraphs.Variant(p, i)).Distinct().Select(v => $"{v.Back},{v.Ahead}"));
        var voices = src.Attachments.Keys.Where(k => k.StartsWith(VoicePrefix, StringComparison.Ordinal)).ToDictionary(k => k, k => k, StringComparer.Ordinal);
        int frames = Math.Min(MaxFrames, p.MaxFrames);
        var description = new ModelDescription
        {
            Kind = ModelKinds.AudioCodec,
            Components =
            [
                new ModelComponent
                {
                    Role = SpeakerRole,
                    Graphs = [EcapaTdnnGraph.GraphName],
                    WeightPrefixes = [SpeakerPrefix],
                    Config = ComponentConfig.Of(("embedding", p.SpeakerEmbedding)),
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = MaxReferenceFrames },
                },
                new ModelComponent
                {
                    Role = FlowRole,
                    Graphs = [Qwen25OmniToken2WavGraphs.DitGraph],
                    WeightPrefixes = ["dit.time_embed.", "dit.text_embed.", "dit.input_embed.proj.", "dit.transformer_blocks.", "dit.norm_out.", "dit.proj_out."],
                    Config = ComponentConfig.Of(("melBins", p.MelBins), ("repeats", p.Repeats), ("blockSize", p.BlockSize), ("variants", variants), ("steps", p.Steps),
                        ("guidance", p.Guidance), ("sway", p.Sway), ("conditionWidth", p.ConditionWidth), ("speakerEmbedding", p.SpeakerEmbedding), ("maxFrames", frames)),
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = 2L * frames },
                    Attachments = voices,
                },
                new ModelComponent
                {
                    Role = VocoderRole,
                    Graphs = [Qwen25OmniToken2WavGraphs.VocoderGraph],
                    WeightPrefixes = ["bigvgan."],
                    Config = ComponentConfig.Of(("samplesPerFrame", samplesPerFrame), ("rates", string.Join(',', p.UpsampleRates))),
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = MaxVocoderFrames },
                },
            ],
            Config = ComponentConfig.Of((AudioCodecGraphs.SampleRateKey, src.Get(Architecture + ".sample_rate", 24000)), (AudioCodecGraphs.SamplesPerFrameKey, p.Repeats * samplesPerFrame),
                (AudioCodecGraphs.CodebooksKey, 1), (AudioCodecGraphs.CodebookSizeKey, (int)weights["dit.text_embed.codec_embed.weight"].Shape[0].Fixed - 1)),
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = src.Get("general.name", Name),
            Weights = weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            Description = description,
            Attachments = src.Attachments,
            OwnedResources = src.OwnedResources,
        };
    }
}
