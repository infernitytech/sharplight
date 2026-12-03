using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni's talker (canonical architecture <see cref="Architecture"/>, imported from <c>&lt;release folder&gt;/talker</c> by
/// <c>Qwen25OmniTalkerImporter</c>; #1028): transformers' <c>Qwen2_5OmniTalkerForConditionalGeneration</c>, a Qwen2 decoder with sectioned M-RoPE whose
/// every input row is an embedding row of the thinker's width (<c>embedding_size</c>) through <c>thinker_to_talker_proj</c>: the thinker's hidden state
/// plus its input embedding per prompt token, the speaker's text bos, then one reply row per step plus the previous code's codec embedding. Its codes
/// (one codebook, 50 per second) go to token2wav (<see cref="Qwen25OmniToken2Wav"/>). The decoder graphs come from <see cref="DecoderAdapter"/>
/// (<c>decoder.embedding_input</c>; <c>lm_head</c> is <c>codec_head</c>); the codec embedding, the projection and the text rows are applied on the host
/// by <see cref="Qwen25OmniTalker"/>.
/// </summary>
/// <remarks>
/// Hyper-parameters: the decoder keys (<c>decoder.*</c>) and <c>qwen25_omni_talker.{embedding_size,codec.{pad,bos,eos,mask},text.{eos,pad},text_rows,voices,
/// voice_bos,max_codes,sampling.{temperature,top_k,top_p,repetition_penalty}}</c>. Weights: the canonical decoder names and
/// <c>qwen25_omni_talker.{codec_embedding.weight,projection.{weight,bias},text_rows.weight}</c>.
/// </remarks>
internal sealed class Qwen25OmniTalkerAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "qwen25_omni_talker";

    /// <summary>The family recorded in the text model's configuration.</summary>
    public const string Family = "qwen25_omni_talker";

    /// <summary>The role of the decoder component.</summary>
    public const string TextModelRole = "text-model";

    /// <summary>The weight prefix of the host-side parts.</summary>
    public const string Prefix = Architecture + ".";

    /// <inheritdoc/>
    public string Name => "Qwen2.5-Omni talker";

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
                    Config = ComponentConfig.Of(("family", Family), ("embeddingSize", src.Get<int>(a + "embedding_size")),
                        ("codecPad", src.Get(a + "codec.pad", 8292)), ("codecBos", src.Get(a + "codec.bos", 8293)), ("codecEos", src.Get(a + "codec.eos", 8294)),
                        ("codecMask", src.Get(a + "codec.mask", 8296)), ("textEos", src.Get(a + "text.eos", 151861)), ("textPad", src.Get(a + "text.pad", 151859)),
                        ("textRows", string.Join(',', src.Get<int[]>(a + "text_rows"))), ("voices", string.Join(',', src.Get<string[]>(a + "voices"))),
                        ("voiceBos", string.Join(',', src.Get<int[]>(a + "voice_bos"))), ("maxCodes", src.Get(a + "max_codes", 4096)),
                        ("temperature", src.Get(a + "sampling.temperature", 0.9f)), ("topK", src.Get(a + "sampling.top_k", 40)), ("topP", src.Get(a + "sampling.top_p", 0.8f)),
                        ("repetitionPenalty", src.Get(a + "sampling.repetition_penalty", 1.05f))),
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
