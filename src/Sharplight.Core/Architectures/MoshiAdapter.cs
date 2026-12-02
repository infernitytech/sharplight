using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// Moshi (canonical architecture <see cref="Architecture"/>; Kyutai's full-duplex speech-to-speech model): a 7B temporal transformer that runs once per 80 ms frame over the sum of
/// the embeddings of 17 delayed token streams (Moshi's text, Moshi's 8 Mimi codebooks, the user's 8 Mimi codebooks) and predicts Moshi's next text token, a small depformer that
/// then predicts Moshi's 8 codebooks of the frame one after the other, and the Mimi codec that turns the user's audio into codes and Moshi's codes into 24 kHz audio. The temporal
/// transformer is built by <see cref="DecoderAdapter"/> over embedding rows (composed on the host from <c>moshi.text_embedding.weight</c> and
/// <c>moshi.audio_embedding.{stream}.weight</c>; <c>text_linear</c> is its output head); the depformer is one graph per step (<see cref="MoshiDepformerGraph"/>); the codec has the
/// Mimi encode and decode graphs (<see cref="MimiGraph"/>). <see cref="MoshiConversation"/> runs it. Kyutai's delayed-streams STT models on the same code have no depformer
/// (<c>moshi.depformer.steps</c> 0): their streams are text and the user's 32 Mimi codebooks, the model is a <see cref="ModelKinds.SpeechRecognition"/> model with only the
/// temporal transformer and the Mimi encoder, run by <see cref="MoshiSpeechRecognizer"/>.
/// </summary>
/// <remarks>
/// Hyper-parameters: the temporal transformer's decoder keys (<c>decoder.*</c>), <c>moshi.{text_card,card,audio_streams,delays,text_padding_id,end_of_text_padding_id}</c>,
/// <c>moshi.depformer.{steps,hidden_size,layer_count,head_count,ffn_hidden_size,norm_eps}</c>, the sampling defaults <c>moshi.sampling.{temperature,top_k,text_temperature,text_top_k}</c>
/// and the codec's Mimi keys under <c>moshi.codec.*</c>. Weights: the temporal transformer's canonical decoder names, <c>moshi.text_embedding.weight</c> [text card + 1, width],
/// <c>moshi.audio_embedding.{stream}.weight</c> [card + 1, width]; the depformer's <c>depth.text_embedding.weight</c>, per step <c>depth.{k}.input.weight</c>,
/// <c>depth.{k}.embedding.weight</c> (k ≥ 1), <c>depth.{k}.head.weight</c> and <c>depth.{k}.layers.{i}.{attention.{q,k,v,o},mlp.{gate,up,down}}.weight</c>, shared
/// <c>depth.layers.{i}.{input_norm,post_attention_norm}.weight</c>; <c>codec.</c> plus the Mimi canonical names.
/// </remarks>
internal sealed class MoshiAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "moshi";

    /// <summary>The model family recorded in the temporal transformer's component configuration.</summary>
    public const string Family = "moshi";

    /// <summary>The role of the temporal transformer component.</summary>
    public const string TextModelRole = "text-model";

    /// <summary>The role of the depformer component.</summary>
    public const string DepthRole = "depth-decoder";

    /// <summary>The role of the codec encoder component.</summary>
    public const string CodecEncoderRole = "codec-encoder";

    /// <summary>The role of the codec decoder component.</summary>
    public const string CodecDecoderRole = "codec-decoder";

    /// <summary>The prefix of the codec's weights in the model.</summary>
    public const string CodecPrefix = "codec.";

    /// <summary>The prefix of the depformer's weights and graphs.</summary>
    public const string DepthPrefix = "depth.";

    /// <summary>The text-model configuration key of the STT models' text delay in seconds (<c>stt_config.audio_delay_seconds</c>).</summary>
    public const string SttDelayKey = "stt.audioDelaySeconds";

    /// <summary>The text-model configuration key of the STT models' silence before the audio in seconds (<c>stt_config.audio_silence_prefix_seconds</c>).</summary>
    public const string SttPrefixKey = "stt.silencePrefixSeconds";

    /// <summary>The frames one codec run covers at most (context included).</summary>
    public const int CodecMaxFrames = 250;

    /// <inheritdoc/>
    public string Name => "Moshi";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        string a = Architecture + ".";
        var temporalSource = new ModelSource
        {
            Format = src.Format,
            Architecture = "decoder",
            Metadata = new Dictionary<string, object>(src.Metadata, StringComparer.Ordinal) { ["decoder.embedding_input"] = true },
            Weights = src.Weights,
            Attachments = src.Attachments,
            Path = src.Path,
        };
        var temporal = new DecoderAdapter().Build(new ModelSourceSet { Primary = temporalSource }, options);
        var weights = new Dictionary<string, WeightInfo>(temporal.Weights, StringComparer.Ordinal);
        foreach (var (name, w) in src.Weights)
        {
            weights.TryAdd(name, w);
        }

        int steps = src.Get<int>(a + "depformer.steps");
        var graphs = new Dictionary<string, ComputeGraph>(temporal.Graphs, StringComparer.Ordinal);
        MoshiDepformerParameters? depth = null;
        if (steps > 0)
        {
            depth = new MoshiDepformerParameters(steps, src.Get<int>(a + "depformer.hidden_size"), src.Get<int>(a + "depformer.layer_count"),
                src.Get<int>(a + "depformer.head_count"), src.Get<float>(a + "depformer.norm_eps"), src.Get<int>("decoder.hidden_size"), src.Get<int>(a + "card"));
            for (int k = 0; k < depth.Steps; k++)
            {
                graphs[MoshiDepformerGraph.GraphName(k)] = MoshiDepformerGraph.Build(depth, k, n => weights.GetValueOrDefault(n));
            }
        }

        string codecKeys = a + "codec.";
        var codecSource = new ModelSource
        {
            Format = src.Format,
            Architecture = MimiParameters.Architecture,
            Metadata = src.Metadata.Where(kv => kv.Key.StartsWith(codecKeys, StringComparison.Ordinal))
                .ToDictionary(kv => MimiParameters.Architecture + "." + kv.Key[codecKeys.Length..], kv => kv.Value, StringComparer.Ordinal),
            Weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal),
            Path = src.Path,
        };
        var mimi = MimiParameters.From(codecSource);
        graphs[AudioCodecGraphs.EncodeGraph] = MimiGraph.BuildEncoder(mimi, n => weights.GetValueOrDefault(CodecPrefix + n));
        if (depth is not null)
        {
            graphs[AudioCodecGraphs.DecodeGraph] = MimiGraph.BuildDecoder(mimi, n => weights.GetValueOrDefault(CodecPrefix + n));
        }

        var config = new List<(string, object)>
        {
            ("family", Family), ("modelType", src.Has(a + "model_type") ? src.Get<string>(a + "model_type") : "moshi"), ("textCard", src.Get<int>(a + "text_card")),
            ("card", src.Get<int>(a + "card")), ("audioStreams", src.Get<int>(a + "audio_streams")), ("depthSteps", steps),
            ("delays", string.Join(',', src.Get<int[]>(a + "delays"))), ("textPaddingId", src.Get<int>(a + "text_padding_id")),
            ("endOfTextPaddingId", src.Get<int>(a + "end_of_text_padding_id")),
        };
        foreach (var key in new[] { "temperature", "top_k", "text_temperature", "text_top_k" })
        {
            if (src.Has(a + "sampling." + key))
            {
                config.Add(("sampling." + key, src.Get<float>(a + "sampling." + key)));
            }
        }

        if (src.Has(a + "stt.audio_delay_seconds"))
        {
            config.Add((SttDelayKey, src.Get<float>(a + "stt.audio_delay_seconds")));
            config.Add((SttPrefixKey, src.Get<float>(a + "stt.silence_prefix_seconds")));
        }

        var temporalPrefixes = temporal.Weights.Keys
            .Where(k => !k.StartsWith(DepthPrefix, StringComparison.Ordinal) && !k.StartsWith(CodecPrefix, StringComparison.Ordinal) && !k.StartsWith(a, StringComparison.Ordinal))
            .Select(k => k[..(k.IndexOf('.', StringComparison.Ordinal) + 1)]).Where(p => p.Length > 0).Distinct().Order(StringComparer.Ordinal).ToList();
        var common = new (string, object)[]
        {
            (AudioCodecGraphs.SampleRateKey, mimi.SampleRate), (AudioCodecGraphs.SamplesPerFrameKey, (int)mimi.SamplesPerFrame), (AudioCodecGraphs.CodebooksKey, mimi.Codebooks),
            (AudioCodecGraphs.DefaultCodebooksKey, mimi.DefaultCodebooks), (AudioCodecGraphs.CodebookSizeKey, mimi.CodebookSize),
        };
        var components = new List<ModelComponent>
        {
            new()
            {
                Role = TextModelRole,
                Graphs = [.. temporal.Graphs.Keys.Order(StringComparer.Ordinal)],
                WeightPrefixes = temporalPrefixes,
                Config = ComponentConfig.Of([.. config]),
            },
            new() { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
        };
        if (depth is not null)
        {
            components.Add(new ModelComponent
            {
                Role = DepthRole,
                Graphs = [.. Enumerable.Range(0, depth.Steps).Select(MoshiDepformerGraph.GraphName)],
                WeightPrefixes = [DepthPrefix],
                Config = ComponentConfig.Of(("steps", depth.Steps), ("hidden", depth.Hidden), ("layers", depth.Layers), ("heads", depth.Heads)),
            });
        }

        components.Add(new ModelComponent
        {
            Role = CodecEncoderRole,
            Graphs = [AudioCodecGraphs.EncodeGraph],
            WeightPrefixes = [CodecPrefix + "encoder", CodecPrefix + "downsample.", CodecPrefix + "quantizer."],
            Config = ComponentConfig.Of([.. common, (AudioCodecGraphs.PositionsNumeratorKey, 1), (AudioCodecGraphs.PositionsDenominatorKey, (int)mimi.SamplesPerConvFrame)]),
            SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = CodecMaxFrames * mimi.SamplesPerFrame },
        });
        if (depth is not null)
        {
            components.Add(new ModelComponent
            {
                Role = CodecDecoderRole,
                Graphs = [AudioCodecGraphs.DecodeGraph],
                WeightPrefixes = [CodecPrefix + "decoder", CodecPrefix + "upsample.", CodecPrefix + "quantizer."],
                Config = ComponentConfig.Of([.. common, (AudioCodecGraphs.PositionsNumeratorKey, (int)mimi.LatentStride), (AudioCodecGraphs.PositionsDenominatorKey, 1)]),
                SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = CodecMaxFrames },
            });
        }

        var description = new ModelDescription
        {
            Kind = depth is null ? ModelKinds.SpeechRecognition : ModelKinds.SpeechToSpeech,
            Components = components,
            Config = ComponentConfig.Of(("sampleRate", mimi.SampleRate)),
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = temporal.Name,
            Weights = weights,
            Graphs = graphs,
            States = temporal.States,
            Properties = temporal.Properties,
            SourceMetadata = temporal.SourceMetadata,
            Description = description,
            Attachments = temporal.Attachments,
            OwnedResources = temporal.OwnedResources,
        };
    }
}
