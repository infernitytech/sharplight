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
/// temporal transformer and the Mimi encoder, run by <see cref="MoshiSpeechRecognizer"/>. Kyutai's delayed-streams TTS (<c>moshi.conditions.cross</c>: a voice condition by
/// cross-attention, or none for audio-prefix voices) is a <see cref="ModelKinds.SpeechSynthesis"/> model with its own temporal step (<see cref="MoshiTtsGraph"/>), the depformer
/// and the Mimi decoder (and the Mimi encoder for the audio prefixes of models without a voice condition), run by <see cref="MoshiSpeechSynthesizer"/>.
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

    /// <summary>The text-model configuration key of the TTS models' audio delay behind the text in seconds (<c>tts_config.audio_delay</c>).</summary>
    public const string TtsDelayKey = "tts.audioDelaySeconds";

    /// <summary>The text-model configuration key of how many words ahead the TTS models' second text stream runs (<c>tts_config.second_stream_ahead</c>; 0 for none).</summary>
    public const string TtsSecondStreamKey = "tts.secondStreamAhead";

    /// <summary>
    /// The text-model configuration key of the TTS models' summed look-up-table conditions (comma-separated names; <c>{key}.{name}</c> holds the possible values,
    /// <c>|</c>-separated; the weights are <c>moshi.conditions.{name}.{embed.weight,proj.weight,padding}</c>).
    /// </summary>
    public const string TtsConditionsKey = "tts.conditions";

    /// <summary>The text-model configuration key of the name of the TTS models' cross-attention condition, the voice (weights <c>moshi.conditions.{name}.{proj.weight,padding}</c>).</summary>
    public const string TtsVoiceConditionKey = "tts.voiceCondition";

    /// <summary>The text-model configuration key of the width of the TTS text head (<c>text_card_out</c>; the text vocabulary unless the model only predicts the state machine's tokens).</summary>
    public const string TextCardOutKey = "textCardOut";

    /// <summary>The text-model configuration key of the width of the TTS models' voice embeddings.</summary>
    public const string TtsVoiceWidthKey = "tts.voiceWidth";

    /// <summary>The text-model configuration key of the scale of the sinusoidal positions added to the voice rows (0 for none).</summary>
    public const string TtsVoicePositionScaleKey = "tts.voicePositionScale";

    /// <summary>The prefix of the TTS models' voice attachments (<c>voices/{name}.f32</c>: f32 [width, frames], kyutai/tts-voices' <c>speaker_wavs</c>).</summary>
    public const string VoicePrefix = "voices/";

    /// <summary>The frames one TTS generation holds at most (the temporal transformer's KV cache; about 164 s at 12.5 Hz).</summary>
    public const int TtsMaxFrames = 2048;

    /// <summary>The frames one codec run covers at most (context included).</summary>
    public const int CodecMaxFrames = 250;

    /// <summary>
    /// The codec components' configuration key of the transformer rows the streaming graphs (<see cref="MimiGraph.EncodeStepGraph"/>, <see cref="MimiGraph.DecodeStepGraph"/>)
    /// keep (<see cref="MimiGraph.StreamWindowRows"/>); absent in packages from before them.
    /// </summary>
    public const string StreamWindowKey = "streamWindowRows";

    /// <summary>
    /// The <see cref="AdapterOptions.Dimensions"/> entry of the frames one <see cref="MimiGraph.DecodeStepGraph"/> run decodes (default 1; the built and stored graph). Above 1,
    /// a run may also decode fewer (#1435; <see cref="MimiStream.FrameMaskInput"/>): Kyutai TTS decodes whole <see cref="MoshiSpeechSynthesizer.StreamFrames"/> chunks per run.
    /// </summary>
    public const string MimiStepFramesDimension = "mimiStepFrames";

    /// <inheritdoc/>
    public string Name => "Moshi";

    // The frames of a decode step run (MimiStepFramesDimension).
    private static int DecodeStepFrames(AdapterOptions options) => (int)Math.Clamp(options.Dimensions.GetValueOrDefault(MimiStepFramesDimension, 1), 1, CodecMaxFrames);

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        string a = Architecture + ".";
        if (src.Has(a + "model_type") && src.Get<string>(a + "model_type") == "tts")
        {
            return BuildTts(src, options);
        }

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
            depth = Depth(src);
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
        graphs[MimiGraph.EncodeStepGraph] = MimiGraph.BuildEncoderStep(mimi, n => weights.GetValueOrDefault(CodecPrefix + n), 1, out var encodeStates);
        var states = new List<StateDefinition>(temporal.States);
        states.AddRange(encodeStates);
        if (depth is not null)
        {
            graphs[AudioCodecGraphs.DecodeGraph] = MimiGraph.BuildDecoder(mimi, n => weights.GetValueOrDefault(CodecPrefix + n));
            graphs[MimiGraph.DecodeStepGraph] = MimiGraph.BuildDecoderStep(mimi, n => weights.GetValueOrDefault(CodecPrefix + n), DecodeStepFrames(options), out var decodeStates);
            states.AddRange(decodeStates);
        }

        var config = StreamConfig(src, steps);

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
            Graphs = [AudioCodecGraphs.EncodeGraph, MimiGraph.EncodeStepGraph],
            WeightPrefixes = [CodecPrefix + "encoder", CodecPrefix + "downsample.", CodecPrefix + "quantizer."],
            Config = ComponentConfig.Of([.. common, (AudioCodecGraphs.PositionsNumeratorKey, 1), (AudioCodecGraphs.PositionsDenominatorKey, (int)mimi.SamplesPerConvFrame),
                (StreamWindowKey, MimiGraph.StreamWindowRows(mimi))]),
            SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = CodecMaxFrames * mimi.SamplesPerFrame },
        });
        if (depth is not null)
        {
            components.Add(new ModelComponent
            {
                Role = CodecDecoderRole,
                Graphs = [AudioCodecGraphs.DecodeGraph, MimiGraph.DecodeStepGraph],
                WeightPrefixes = [CodecPrefix + "decoder", CodecPrefix + "upsample.", CodecPrefix + "quantizer."],
                Config = ComponentConfig.Of([.. common, (AudioCodecGraphs.PositionsNumeratorKey, (int)mimi.LatentStride), (AudioCodecGraphs.PositionsDenominatorKey, 1),
                    (StreamWindowKey, MimiGraph.StreamWindowRows(mimi))]),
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
            States = states,
            Properties = temporal.Properties,
            SourceMetadata = temporal.SourceMetadata,
            Description = description,
            Attachments = temporal.Attachments,
            OwnedResources = temporal.OwnedResources,
        };
    }
    // The depformer's hyper-parameters (moshi.depformer.*).
    private static MoshiDepformerParameters Depth(ModelSource src)
    {
        string a = Architecture + ".";
        return new MoshiDepformerParameters(src.Get<int>(a + "depformer.steps"), src.Get<int>(a + "depformer.hidden_size"), src.Get<int>(a + "depformer.layer_count"),
            src.Get<int>(a + "depformer.head_count"), src.Get<float>(a + "depformer.norm_eps"), src.Get<int>("decoder.hidden_size"), src.Get<int>(a + "card"))
        {
            Schedule = src.Has(a + "depformer.schedule") ? src.Get<int[]>(a + "depformer.schedule") : null,
            LowRank = src.Get(a + "depformer.low_rank", 0) > 0,
            TextDemux = src.Get(a + "text_demux", 0) != 0,
        };
    }

    // The text-model component's configuration of the token streams and the sampling defaults.
    private static List<(string, object)> StreamConfig(ModelSource src, int steps)
    {
        string a = Architecture + ".";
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

        return config;
    }

    // Kyutai's delayed-streams TTS: the temporal step with cross-attention to the voice (MoshiTtsGraph), the depformer and the Mimi decoder.
    private static ModelDefinition BuildTts(ModelSource src, AdapterOptions options)
    {
        string a = Architecture + ".";
        string d = "decoder.";
        int hidden = src.Get<int>(d + "hidden_size");
        var p = new MoshiTtsParameters(src.Get<int>(d + "layer_count"), hidden, src.Get<int>(d + "attention.head_count"), src.Get<float>(d + "norm_eps"),
            src.Get<float>(d + "rope.base"), src.Get<int>(d + "attention.sliding_window"), TtsMaxFrames, src.Get(a + "text_demux", 0) != 0, src.Has(a + "conditions.cross"));
        if (src.Get<int>(d + "attention.kv_head_count") != p.Heads || src.Get<int>(d + "attention.head_dim") != p.HeadDim)
        {
            throw new NotSupportedException($"{Architecture}: the TTS temporal transformer needs full multi-head attention.");
        }

        var weights = new Dictionary<string, WeightInfo>(src.Weights, StringComparer.Ordinal);
        var states = MoshiTtsGraph.States(p, options);
        var graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal) { [MoshiTtsGraph.StepGraph] = MoshiTtsGraph.Build(p, weights.GetValueOrDefault, states) };
        var depth = Depth(src);
        for (int k = 0; k < depth.Steps; k++)
        {
            graphs[MoshiDepformerGraph.GraphName(k)] = MoshiDepformerGraph.Build(depth, k, weights.GetValueOrDefault);
        }

        string codecKeys = a + "codec.";
        var mimi = MimiParameters.From(new ModelSource
        {
            Format = src.Format,
            Architecture = MimiParameters.Architecture,
            Metadata = src.Metadata.Where(kv => kv.Key.StartsWith(codecKeys, StringComparison.Ordinal))
                .ToDictionary(kv => MimiParameters.Architecture + "." + kv.Key[codecKeys.Length..], kv => kv.Value, StringComparer.Ordinal),
            Weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal),
            Path = src.Path,
        });
        graphs[AudioCodecGraphs.DecodeGraph] = MimiGraph.BuildDecoder(mimi, n => weights.GetValueOrDefault(CodecPrefix + n));
        graphs[MimiGraph.DecodeStepGraph] = MimiGraph.BuildDecoderStep(mimi, n => weights.GetValueOrDefault(CodecPrefix + n), DecodeStepFrames(options), out var decodeStates);
        var allStates = new List<StateDefinition>(states);
        allStates.AddRange(decodeStates);
        if (!p.CrossAttention)
        {
            graphs[AudioCodecGraphs.EncodeGraph] = MimiGraph.BuildEncoder(mimi, n => weights.GetValueOrDefault(CodecPrefix + n));
        }

        var config = StreamConfig(src, depth.Steps);
        config.AddRange(
        [
            (TtsDelayKey, src.Get<float>(a + "tts.audio_delay_seconds")), (TtsSecondStreamKey, src.Get<int>(a + "tts.second_stream_ahead")),
            (TtsConditionsKey, string.Join(',', src.Get<string[]>(a + "conditions.sum"))), ("textDemux", p.TextDemux), ("context", p.Context),
            ("maxFrames", p.MaxFrames), (TextCardOutKey, src.Get(a + "text_card_out", src.Get<int>(a + "text_card"))),
        ]);
        if (p.CrossAttention)
        {
            config.AddRange(
            [
                (TtsVoiceConditionKey, src.Get<string>(a + "conditions.cross")), (TtsVoiceWidthKey, src.Get<int>(a + "conditions.cross_width")),
                (TtsVoicePositionScaleKey, src.Get<float>(a + "conditions.cross_position_scale")),
            ]);
        }
        foreach (string name in src.Get<string[]>(a + "conditions.sum"))
        {
            config.Add(($"{TtsConditionsKey}.{name}", string.Join('|', src.Get<string[]>($"{a}conditions.{name}.values"))));
        }

        var voices = src.Attachments.Keys.Where(k => k.StartsWith(VoicePrefix, StringComparison.Ordinal)).Order(StringComparer.Ordinal)
            .ToDictionary(k => k, k => k, StringComparer.Ordinal);
        var common = new (string, object)[]
        {
            (AudioCodecGraphs.SampleRateKey, mimi.SampleRate), (AudioCodecGraphs.SamplesPerFrameKey, (int)mimi.SamplesPerFrame), (AudioCodecGraphs.CodebooksKey, mimi.Codebooks),
            (AudioCodecGraphs.DefaultCodebooksKey, mimi.DefaultCodebooks), (AudioCodecGraphs.CodebookSizeKey, mimi.CodebookSize),
        };
        var codecConfig = ComponentConfig.Of((AudioCodecGraphs.SampleRateKey, mimi.SampleRate), (AudioCodecGraphs.SamplesPerFrameKey, (int)mimi.SamplesPerFrame),
            (AudioCodecGraphs.CodebooksKey, mimi.Codebooks), (AudioCodecGraphs.DefaultCodebooksKey, mimi.DefaultCodebooks), (AudioCodecGraphs.CodebookSizeKey, mimi.CodebookSize),
            (AudioCodecGraphs.PositionsNumeratorKey, (int)mimi.LatentStride), (AudioCodecGraphs.PositionsDenominatorKey, 1),
            (StreamWindowKey, MimiGraph.StreamWindowRows(mimi)));
        var description = new ModelDescription
        {
            Kind = ModelKinds.SpeechSynthesis,
            Components =
            [
                new ModelComponent
                {
                    Role = TextModelRole,
                    Graphs = [MoshiTtsGraph.StepGraph],
                    WeightPrefixes = ["layers.", "output_norm.", "lm_head.", a + "text_embedding.out"],
                    Config = ComponentConfig.Of([.. config]),
                    Attachments = voices,
                    SymbolBounds = new Dictionary<string, long>
                    {
                        [WellKnown.TokenSymbol] = 1, [WellKnown.ContextSymbol] = p.MaxFrames, [WellKnown.EncoderSymbol] = MoshiTtsGraph.MaxSourceRows,
                    },
                },
                new ModelComponent { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
                new ModelComponent
                {
                    Role = DepthRole,
                    Graphs = [.. Enumerable.Range(0, depth.Steps).Select(MoshiDepformerGraph.GraphName)],
                    WeightPrefixes = [DepthPrefix],
                    Config = ComponentConfig.Of(("steps", depth.Steps), ("hidden", depth.Hidden), ("layers", depth.Layers), ("heads", depth.Heads)),
                },
                new ModelComponent
                {
                    Role = CodecDecoderRole,
                    Graphs = [AudioCodecGraphs.DecodeGraph, MimiGraph.DecodeStepGraph],
                    WeightPrefixes = [CodecPrefix + "decoder", CodecPrefix + "upsample.", CodecPrefix + "quantizer."],
                    Config = codecConfig,
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = CodecMaxFrames },
                },
            ],
            Config = ComponentConfig.Of(("sampleRate", mimi.SampleRate)),
        };
        if (!p.CrossAttention)
        {
            // The audio-prefix voices' Mimi codes.
            description = new ModelDescription
            {
                Kind = description.Kind,
                Config = description.Config,
                Components =
                [
                    .. description.Components,
                    new ModelComponent
                    {
                        Role = CodecEncoderRole,
                        Graphs = [AudioCodecGraphs.EncodeGraph],
                        WeightPrefixes = [CodecPrefix + "encoder", CodecPrefix + "downsample.", CodecPrefix + "quantizer."],
                        Config = ComponentConfig.Of([.. common, (AudioCodecGraphs.PositionsNumeratorKey, 1), (AudioCodecGraphs.PositionsDenominatorKey, (int)mimi.SamplesPerConvFrame)]),
                        SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = CodecMaxFrames * mimi.SamplesPerFrame },
                    },
                ],
            };
        }

        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = src.Get(CanonicalKeys.Name, Architecture),
            Weights = weights,
            Graphs = graphs,
            States = allStates,
            SourceMetadata = src.Metadata,
            Description = description,
            Attachments = src.Attachments,
            OwnedResources = src.OwnedResources,
        };
    }
}
