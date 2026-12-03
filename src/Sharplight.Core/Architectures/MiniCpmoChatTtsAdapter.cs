using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 2.6's speech output (canonical architecture <see cref="Architecture"/>, #995): <c>ConditionalChatTTS</c> of the release's remote code, a ChatTTS
/// decoder, with its Vocos vocoder. A Llama (20 layers of 768) reads the condition (the ChatTTS-tokenized text and one speaker row: the LLM's final hidden
/// state at <c>&lt;|spk|&gt;</c> through the projector, L2-normalized) and generates four codebooks of 626 codes per step (the summed code embeddings feed
/// the next step) under the streaming text mask; the DVAE turns the codes (grouped residual FSQ, two mel frames per step) into a 100-bin mel spectrogram,
/// and Vocos into 24 kHz audio. <see cref="MiniCpmoChatTts"/> runs it. Weights and hyper-parameters as the Hugging Face importer's
/// <c>MiniCpmoChatTtsImporter</c> writes them (<c>chattts.*</c>, <c>vocoder.*</c>, <c>vocos.*</c>).
/// </summary>
internal sealed class MiniCpmoChatTtsAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "minicpmo_chattts";

    /// <summary>The role of the code generator (the Llama step).</summary>
    public const string TextModelRole = "text-model";

    /// <summary>The role of the DVAE decoder.</summary>
    public const string DvaeRole = "dvae";

    /// <summary>The role of Vocos.</summary>
    public const string VocoderRole = "vocoder";

    /// <summary>The prefix of the decoder's weights.</summary>
    public const string Prefix = "chattts.";

    /// <summary>The prefix of Vocos' weights.</summary>
    public const string VocoderPrefix = "vocoder.";

    /// <summary>The most mel frames the DVAE and Vocos take in one call.</summary>
    public const int MaxFrames = 8192;

    /// <inheritdoc/>
    public string Name => "MiniCPM-o 2.6 TTS";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        string a = Prefix;
        int layers = src.Get<int>(a + "layers");
        int hidden = src.Get<int>(a + "hidden_size");
        int heads = src.Get<int>(a + "heads");
        int positions = src.Get<int>(a + "max_positions");
        int reserved = src.Get<int>(a + "text_reserved");
        int speakers = src.Get<int>(a + "speaker_embeddings");
        int mels = src.Get<int>(a + "mel_bins");
        int groups = src.Get<int>(a + "dvae_groups");
        var weights = new Dictionary<string, WeightInfo>(src.Weights, StringComparer.Ordinal);
        long groupWidth = weights[$"{a}dvae.vq.0.project_out.weight"].Shape[0].Fixed;
        var states = MiniCpmoChatTtsGraphs.States(layers, heads, hidden / heads, options);
        int nFft = src.Get<int>("vocos.fft_size");
        var graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal)
        {
            [MiniCpmoChatTtsGraphs.StepGraph] = MiniCpmoChatTtsGraphs.Step(weights.GetValueOrDefault, states, layers, hidden, heads, src.Get<float>(a + "eps"), src.Get<float>(a + "rope_base"), positions),
            [MiniCpmoChatTtsGraphs.DvaeGraph] = MiniCpmoChatTtsGraphs.Dvae(weights.GetValueOrDefault, src.Get<int>(a + "dvae_blocks"), (int)groupWidth),
            [VocosGraph.GraphName] = VocosGraph.Build(weights.GetValueOrDefault, VocoderPrefix, mels, src.Get<int>("vocos.layers"), nFft),
        };
        int sampleRate = src.Get<int>("vocos.sample_rate");
        var description = new ModelDescription
        {
            Kind = ModelKinds.SpeechSynthesis,
            Components =
            [
                new ModelComponent
                {
                    Role = TextModelRole,
                    Graphs = [MiniCpmoChatTtsGraphs.StepGraph],
                    WeightPrefixes = [a + "layers.", a + "output_norm.", a + "head."],
                    Config = ComponentConfig.Of(("family", Architecture), ("hidden", hidden), ("llmHidden", src.Get<int>(a + "llm_dim")), ("codebooks", src.Get<int>(a + "num_vq")),
                        ("codes", src.Get<int>(a + "audio_tokens")), ("speakerToken", src.Get<int>(a + "spk_emb_token")), ("speakerEmbeddings", speakers),
                        ("audioBosToken", src.Get<int>(a + "audio_bos_token")), ("textReserved", reserved), ("textChunk", src.Get<int>(a + "text_chunk")),
                        ("audioChunk", src.Get<int>(a + "audio_chunk")), ("maxPositions", positions), ("topP", src.Get<float>(a + "top_p")), ("topK", src.Get<int>(a + "top_k")),
                        ("repetitionPenalty", src.Get<float>(a + "repetition_penalty")), ("dvaeGroups", groups), ("melBins", mels)),
                    SymbolBounds = new Dictionary<string, long>
                    {
                        [WellKnown.TokenSymbol] = 1 + speakers + reserved + 1, [WellKnown.ContextSymbol] = positions
                    },
                },
                new ModelComponent
                {
                    Role = DvaeRole,
                    Graphs = [MiniCpmoChatTtsGraphs.DvaeGraph],
                    WeightPrefixes = [a + "dvae."],
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = MaxFrames },
                },
                new ModelComponent
                {
                    Role = VocoderRole,
                    Graphs = [VocosGraph.GraphName],
                    WeightPrefixes = [VocoderPrefix],
                    Config = ComponentConfig.Of(("fftSize", nFft), ("hop", src.Get<int>("vocos.hop_length"))),
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = MaxFrames },
                },
                new ModelComponent { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
            ],
            Config = ComponentConfig.Of(("sampleRate", sampleRate)),
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = src.Get(CanonicalKeys.Name, Architecture),
            Weights = weights,
            Graphs = graphs,
            States = states,
            SourceMetadata = src.Metadata,
            Description = description,
            Attachments = src.Attachments,
            OwnedResources = src.OwnedResources,
        };
    }
}
