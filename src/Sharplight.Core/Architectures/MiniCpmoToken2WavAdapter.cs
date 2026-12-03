using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 4.5's token2wav (canonical architecture <c>minicpmo_token2wav</c>; Step-Audio2's flow and CosyVoice 2's HiFT, as openbmb ships them in
/// <c>openbmb/MiniCPM-o-4_5-gguf</c>'s <c>token2wav-gguf/</c>): S3 speech tokens (25 Hz, 6561 codes) → mel (50 Hz, 80 bins) → 24 kHz audio. The voices
/// are prompt caches (<c>voices/{name}/*</c> attachments, the built-in one <c>default</c> from <c>prompt_cache.gguf</c>). Graphs:
/// <see cref="MiniCpmoToken2WavGraphs"/> (encoder, estimator), <see cref="ChatterboxVocoderGraph"/> with the <c>hift.</c> prefix and host harmonics
/// (generator, F0). <see cref="MiniCpmoToken2Wav"/> runs them as a decode-only <see cref="IAudioCodec"/>.
/// </summary>
internal sealed class MiniCpmoToken2WavAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "minicpmo_token2wav";

    /// <summary>The role of the flow encoder component.</summary>
    public const string EncoderRole = "flow-encoder";

    /// <summary>The role of the flow-matching estimator component.</summary>
    public const string EstimatorRole = "flow-estimator";

    /// <summary>The role of the vocoder component (generator and F0 graphs, the voices' attachments).</summary>
    public const string VocoderRole = "vocoder";

    /// <summary>The vocoder's generator graph.</summary>
    public const string VocoderGraph = "t2w_hift";

    /// <summary>The vocoder's F0 graph.</summary>
    public const string F0Graph = "t2w_hift_f0";

    /// <summary>The prefix of the voice attachments.</summary>
    public const string VoicePrefix = "voices/";

    /// <summary>The voice parts: the x-vector (f32 [192]).</summary>
    public const string SpeakerPart = "speaker.f32";

    /// <summary>The voice parts: the encoder's cached convolution rows (f32 [6, 512]: two pre-lookahead rows, four upsampled rows).</summary>
    public const string ConformerConvPart = "conformer_cnn.f32";

    /// <summary>The voice parts: the encoder's cached keys | values (f32 [layers, heads, 2 · prompt tokens, 128]; token-rate layers hold their rows twice).</summary>
    public const string ConformerKvPart = "conformer_kv.f32";

    /// <summary>The voice parts: the estimator's cached convolution rows (f32 [2 (cond, uncond), steps · blocks, 2, 1024]).</summary>
    public const string EstimatorConvPart = "estimator_cnn.f32";

    /// <summary>The voice parts: the estimator's cached keys | values (f32 [2 (cond, uncond), steps · blocks · heads, prompt frames, 128]).</summary>
    public const string EstimatorKvPart = "estimator_kv.f32";

    /// <summary>The most speech tokens decoded at once (60 s).</summary>
    public const int MaxTokens = 1500;

    /// <summary>The most prompt tokens of a voice.</summary>
    public const int MaxPromptTokens = 1000;

    /// <inheritdoc/>
    public string Name => "MiniCPM-o token2wav";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        string a = Architecture + ".";
        var weights = src.Weights;
        WeightInfo? Lookup(string name) => weights.GetValueOrDefault(name);
        int layers = CountLayers(src, "flow.encoder.encoders.");
        int upLayers = CountLayers(src, "flow.encoder.up_encoders.");
        int blocks = CountLayers(src, "flow.decoder.estimator.blocks.");
        long[] rates = [8, 5, 3];
        long[] kernels = [16, 11, 7];
        const int nFft = 16;
        const int hop = 4;
        const int harmonics = 9;
        int lookahead = src.Get(a + "pre_lookahead", 3);
        var graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal)
        {
            [MiniCpmoToken2WavGraphs.EncodeGraph] = MiniCpmoToken2WavGraphs.BuildEncoder(Lookup, layers, upLayers, lookahead),
            [MiniCpmoToken2WavGraphs.EstimateGraph] = MiniCpmoToken2WavGraphs.BuildEstimator(Lookup, blocks),
            [VocoderGraph] = ChatterboxVocoderGraph.Build(Lookup, rates, kernels, nFft, hop, harmonics, "hift.", hostSines: true, graphName: VocoderGraph, sourceCache: true),
            [F0Graph] = ChatterboxVocoderGraph.BuildF0(Lookup, "hift.", F0Graph),
        };
        long samplesPerFrame = ChatterboxVocoderGraph.SamplesPerFrame(rates, hop);
        var voices = src.Attachments.Keys.Where(k => k.StartsWith(VoicePrefix, StringComparison.Ordinal)).ToDictionary(k => k, k => k, StringComparer.Ordinal);
        var description = new ModelDescription
        {
            Kind = ModelKinds.AudioCodec,
            Components =
            [
                new ModelComponent
                {
                    Role = EncoderRole,
                    Graphs = [MiniCpmoToken2WavGraphs.EncodeGraph],
                    WeightPrefixes = ["flow.input_embedding.", "flow.encoder.", "flow.encoder_proj.", "flow.spk_embed_affine_layer."],
                    Config = ComponentConfig.Of(("layers", layers), ("upLayers", upLayers), ("lookahead", lookahead)),
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = MaxTokens, [MiniCpmoToken2WavGraphs.PromptSymbol] = MaxPromptTokens },
                },
                new ModelComponent
                {
                    Role = EstimatorRole,
                    Graphs = [MiniCpmoToken2WavGraphs.EstimateGraph],
                    WeightPrefixes = ["flow.decoder."],
                    Config = ComponentConfig.Of(("blocks", blocks), ("steps", src.Get(a + "flow_steps", 5)), ("guidance", src.Get(a + "guidance", 0.7))),
                    SymbolBounds = new Dictionary<string, long>
                    {
                        [MiniCpmoToken2WavGraphs.FrameSymbol] = 2L * MaxTokens,
                        [MiniCpmoToken2WavGraphs.CacheSymbol] = 2L * MaxPromptTokens,
                    },
                },
                new ModelComponent
                {
                    Role = VocoderRole,
                    Graphs = [VocoderGraph, F0Graph],
                    WeightPrefixes = ["hift."],
                    Config = ComponentConfig.Of(("samplesPerFrame", samplesPerFrame), ("fftSize", nFft), ("hop", hop), ("harmonics", harmonics)),
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = 2L * MaxTokens },
                    Attachments = voices,
                },
            ],
            Config = ComponentConfig.Of((AudioCodecGraphs.SampleRateKey, 24000), (AudioCodecGraphs.SamplesPerFrameKey, 2 * samplesPerFrame),
                (AudioCodecGraphs.CodebooksKey, 1), (AudioCodecGraphs.CodebookSizeKey, (int)weights["flow.input_embedding.weight"].Shape[0].Fixed)),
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

    private static int CountLayers(ModelSource src, string prefix)
    {
        int count = 0;
        while (src.Weights.Keys.Any(k => k.StartsWith($"{prefix}{count}.", StringComparison.Ordinal)))
        {
            count++;
        }

        return count;
    }
}
