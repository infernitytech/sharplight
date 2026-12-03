using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 4.5's TTS (canonical architecture <see cref="Architecture"/>; <c>MiniCPMTTS</c> of the release's remote code, as openbmb ships it in
/// <c>openbmb/MiniCPM-o-4_5-gguf</c>'s <c>tts/</c>): a Llama decoder (20 layers of 768) fed with embedding rows generates S3 speech tokens (25 Hz, 6561 codes
/// and the end token) for the speech the LLM is saying. The condition (<c>condition_type</c> <c>hidden_text_merge</c>) is one row per spoken LLM token:
/// the token's row of the LLM-vocabulary embedding plus the LLM's final hidden state at that position through the projector (linear, ReLU, linear),
/// L2-normalized; then the rows of the text end and audio start ids. Each generated token's row of the code embedding follows. The decoder graphs come from
/// <see cref="DecoderAdapter"/> (<c>lm_head</c> is the code head); the projector and both embeddings are read on the host. <see cref="MiniCpmoTts"/> runs it;
/// its tokens go to MiniCPM-o's token2wav (<see cref="MiniCpmoToken2Wav"/>) after a few silence tokens.
/// </summary>
/// <remarks>
/// Hyper-parameters: the decoder keys (<c>decoder.*</c>) and <c>minicpmo_tts.{audio_bos,text_eos,end_token,llm_hidden_size,normalize_hidden,min_tokens,max_tokens,
/// silence_token,silence_tokens,sampling.{temperature,top_p,top_k,repetition_penalty,repetition_window}}</c>. Weights: the canonical decoder names
/// (<c>token_embedding.weight</c> the code embedding, <c>lm_head.weight</c> the code head) and <c>minicpmo_tts.{text_embedding.weight,
/// projector.linear{1,2}.{weight,bias}}</c>.
/// </remarks>
internal sealed class MiniCpmoTtsAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "minicpmo_tts";

    /// <summary>The family recorded in the text model's configuration.</summary>
    public const string Family = "minicpmo_tts";

    /// <summary>The role of the token generator component.</summary>
    public const string TextModelRole = "text-model";

    /// <summary>The weight prefix of the host-side parts (text embedding, projector).</summary>
    public const string Prefix = Architecture + ".";

    /// <summary>The LLM-vocabulary embedding (read on the host, row by row).</summary>
    public const string TextEmbeddingWeight = Prefix + "text_embedding.weight";

    /// <summary>The prefix of the projector's weights (<c>linear1</c>, <c>linear2</c>; read on the host).</summary>
    public const string ProjectorPrefix = Prefix + "projector.";

    /// <inheritdoc/>
    public string Name => "MiniCPM-o TTS";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var decoderSource = new ModelSource
        {
            Format = src.Format,
            Architecture = "decoder",
            Metadata = new Dictionary<string, object>(src.Metadata, StringComparer.Ordinal) { ["decoder.embedding_input"] = true },
            Weights = src.Weights,
            Attachments = src.Attachments,
            Path = src.Path,
        };
        var text = new DecoderAdapter().Build(new ModelSourceSet { Primary = decoderSource }, options);
        string a = Prefix;
        var weights = text.Weights;
        var prefixes = weights.Keys.Select(k => k[..(k.IndexOf('.', StringComparison.Ordinal) + 1)]).Where(p => p.Length > 0).Distinct().Order(StringComparer.Ordinal).ToList();
        var description = new ModelDescription
        {
            Kind = ModelKinds.SpeechSynthesis,
            Components =
            [
                new ModelComponent
                {
                    Role = TextModelRole,
                    Graphs = [.. text.Graphs.Keys.Order(StringComparer.Ordinal)],
                    WeightPrefixes = prefixes,
                    Config = ComponentConfig.Of(("family", Family), ("audioBos", src.Get<int>(a + "audio_bos")), ("textEos", src.Get<int>(a + "text_eos")),
                        ("endToken", src.Get<int>(a + "end_token")), ("llmHidden", src.Get<int>(a + "llm_hidden_size")), ("normalizeHidden", src.Get(a + "normalize_hidden", true)),
                        ("minTokens", src.Get(a + "min_tokens", 50)), ("maxTokens", src.Get(a + "max_tokens", 2048)), ("silenceToken", src.Get(a + "silence_token", 4218)),
                        ("silenceTokens", src.Get(a + "silence_tokens", 3)), ("temperature", src.Get(a + "sampling.temperature", 0.8f)), ("topP", src.Get(a + "sampling.top_p", 0.85f)),
                        ("topK", src.Get(a + "sampling.top_k", 25)), ("repetitionPenalty", src.Get(a + "sampling.repetition_penalty", 1.05f)),
                        ("repetitionWindow", src.Get(a + "sampling.repetition_window", 16))),
                },
                new ModelComponent { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
            ],
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = text.Name,
            Weights = weights,
            Graphs = new Dictionary<string, ComputeGraph>(text.Graphs, StringComparer.Ordinal),
            States = text.States,
            Properties = text.Properties,
            SourceMetadata = text.SourceMetadata,
            Description = description,
            Attachments = text.Attachments,
            OwnedResources = src.OwnedResources,
        };
    }
}
