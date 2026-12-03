using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Pocket TTS (canonical architecture <see cref="Architecture"/>; Kyutai's continuous audio language model): a causal transformer over the text's embeddings and the previous latent frame
/// predicts each frame's conditioning; a small flow network turns Gaussian noise into the frame's 32-wide latent in one Lagrangian self-distillation step, a linear head says when the
/// speech ends, and the Mimi decoder (<see cref="MimiGraph.BuildLatentDecoder"/>, weights under <c>codec.</c>) turns the latents into 24 kHz audio at 12.5 frames per second. A voice is a
/// key-value cache of the transformer computed from a recording (attachments <see cref="VoicePrefix"/><c>{name}/{layer}.f32</c>), written into the caches before the text,
/// or (llama.cpp's GGUF) the transformer's input rows that give such a cache (<see cref="VoiceFramesPrefix"/><c>{name}.f32</c>), prompted before the text.
/// Checkpoints with the Mimi encoder and the speaker projection (the gated <c>kyutai/pocket-tts</c>) also clone voices from recordings (<see cref="VoiceEncoderRole"/>).
/// <see cref="PocketTtsSynthesizer"/> runs it. llama.cpp's GGUF pair (text model + gen projector) loads as primary + <see cref="AuxiliaryRoles.Mmproj"/> (<see cref="Combine"/>).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>pockettts.*</c>): <c>layer_count</c>, <c>hidden_size</c>, <c>attention.head_count</c>, <c>intermediate_size</c>, <c>rope.base</c>, <c>latent_dim</c>, <c>flow.dim</c>,
/// <c>flow.depth</c>, <c>flow.time_conditions</c>, <c>text_rows</c>, <c>context_length</c>, <c>insert_bos_before_voice</c> (bool), the generation defaults <c>sampling.temperature</c>,
/// <c>eos_threshold</c>, <c>decode_steps</c>, <c>max_chunk_tokens</c>, the text preparation <c>text.{capitalize,terminal_punctuation,remove_semicolons,pad_short}</c> (bool) and
/// <c>text.replace</c> (pairs "from=to" separated by U+001F), and the codec's Mimi keys under <c>pockettts.codec.*</c> (as <c>mimi.*</c> of <see cref="MimiAdapter"/>, plus
/// <c>transformer.rope_style</c>; no quantizer). Weights: the checkpoint's own names under <c>flow_lm.</c> (<c>transformer.layers.{i}.{norm1,norm2}.{weight,bias}</c>,
/// <c>self_attn.in_proj.weight</c> [3 · hidden, hidden] or <c>self_attn.{q,k,v}_proj.weight</c> [hidden, hidden] each, <c>self_attn.out_proj.weight</c>, <c>linear1.weight</c>,
/// <c>linear2.weight</c>; <c>out_norm</c>, <c>out_eos</c>, <c>input_linear.weight</c> [hidden, latent], <c>conditioner.embed.weight</c> [text rows, hidden], <c>bos_emb</c> [latent]
/// or <c>bos_row</c> [hidden] (the start latent already through <c>input_linear</c>, as llama.cpp's GGUF stores it), <c>bos_before_voice</c> [hidden], <c>emb_mean</c> / <c>emb_std</c>
/// [latent], <c>flow_net.*</c>) and the Mimi decoder's canonical names under <c>codec.</c> (plus <c>quantizer.output_proj.weight</c> [hidden, latent, 1]); for voice cloning
/// also the Mimi encoder's (<c>codec.encoder.layers.*</c>, <c>codec.encoder_transformer.layers.*</c>, <c>codec.downsample.weight</c> [encoder width, hidden, 2 · stride]) and
/// <see cref="SpeakerProjection"/>.
/// </remarks>
internal sealed class PocketTtsAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = PocketTtsParameters.Architecture;

    /// <summary>The model family recorded in the language model component's configuration.</summary>
    public const string Family = "pockettts";

    /// <summary>The role of the flow language model component.</summary>
    public const string TextModelRole = "text-model";

    /// <summary>The role of the flow network component.</summary>
    public const string FlowRole = "flow-network";

    /// <summary>The role of the codec decoder component.</summary>
    public const string CodecRole = "codec-decoder";

    /// <summary>
    /// The role of the voice encoder component (models that clone voices): <see cref="AudioCodecGraphs.EncodeGraph"/>, the Mimi encoder up to the continuous latent followed by
    /// <see cref="SpeakerProjection"/> (<see cref="MimiGraph.BuildLatentEncoder"/>): 24 kHz audio to the voice's prompt rows [frames, hidden].
    /// </summary>
    public const string VoiceEncoderRole = "voice-encoder";

    /// <summary>The speaker projection [hidden, latent width] from the Mimi encoder's latent to the transformer's input rows (voice cloning).</summary>
    public const string SpeakerProjection = "flow_lm.speaker_proj_weight";

    /// <summary>The most frames the voice encoder takes in one run (30 s of recording plus the appended pause, the reference's <c>truncate</c> length).</summary>
    public const int MaxCloneFrames = 376;

    /// <summary>The prefix of the codec's weights in the model.</summary>
    public const string CodecPrefix = "codec.";

    /// <summary>The prefix of the voice attachments (<c>voices/{name}/{layer}.f32</c>: f32 [2, 1, rows, heads, head width], keys then values).</summary>
    public const string VoicePrefix = "voices/";

    /// <summary>
    /// The prefix of the voice prompt attachments of llama.cpp's GGUF (<c>voice-frames/{name}.f32</c>: f32 [rows, hidden], the transformer's input rows after the
    /// <c>bos_before_voice</c> row, reconstructed by the converter from the shipped key-value caches); the synthesizer prompts them before the text.
    /// </summary>
    public const string VoiceFramesPrefix = "voice-frames/";

    /// <summary>The most rows one step pass takes (longer text runs in several passes).</summary>
    public const int MaxRows = 256;

    /// <summary>The most voice rows.</summary>
    public const int MaxVoiceRows = 512;

    /// <summary>The most frames one codec decode covers.</summary>
    public const int CodecChunkFrames = 250;

    /// <summary>
    /// The frames before each codec chunk the decoder sees as context (their audio is dropped): an output row of the decoder's two sliding-window transformer layers depends on 2 · 249
    /// earlier rows (32 frames at 16 rows per frame), so 40 frames make a sliced decode equal to a whole one.
    /// </summary>
    public const int CodecContextFrames = 40;

    /// <inheritdoc/>
    public string Name => "Pocket TTS";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = Combine(sources);
        var p = PocketTtsParameters.From(src);
        var mimi = Codec(src);
        string a = Architecture + ".";
        var weights = src.Weights;
        var states = PocketTtsGraph.States(p);
        var graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal)
        {
            [PocketTtsGraph.StepGraph] = PocketTtsGraph.BuildStep(p, weights.GetValueOrDefault, states),
            [PocketTtsGraph.FlowGraph] = PocketTtsGraph.BuildFlow(p, weights.GetValueOrDefault),
            [AudioCodecGraphs.DecodeGraph] = MimiGraph.BuildLatentDecoder(mimi, p.LatentDim, n => weights.GetValueOrDefault(CodecPrefix + n)),
        };
        bool cloning = weights.ContainsKey(SpeakerProjection) && weights.ContainsKey(CodecPrefix + "encoder.layers.0.weight") && weights.ContainsKey(CodecPrefix + "downsample.weight");
        if (cloning)
        {
            graphs[AudioCodecGraphs.EncodeGraph] = MimiGraph.BuildLatentEncoder(mimi, n => weights.GetValueOrDefault(n == SpeakerProjection ? n : CodecPrefix + n), SpeakerProjection);
        }

        var config = new List<(string, object)>
        {
            ("family", Family), ("hidden", p.Hidden), ("layers", p.Layers), ("heads", p.Heads), ("headDim", p.HeadDim), ("latent", p.LatentDim), ("flowWidth", p.FlowDim),
            ("timeConditions", p.TimeConditions), ("textRows", p.TextRows), ("bosBeforeVoice", src.Get(a + "insert_bos_before_voice", false)),
            ("sampling.temperature", (double)src.Get(a + "sampling.temperature", 0.3f)), ("eosThreshold", (double)src.Get(a + "eos_threshold", -4f)),
            ("decodeSteps", src.Get(a + "decode_steps", 1)), ("maxChunkTokens", src.Get(a + "max_chunk_tokens", 50)), ("frameRate", mimi.FrameRate),
            ("text.capitalize", src.Get(a + "text.capitalize", true)), ("text.terminalPunctuation", src.Get(a + "text.terminal_punctuation", true)),
            ("text.removeSemicolons", src.Get(a + "text.remove_semicolons", false)), ("text.padShort", src.Get(a + "text.pad_short", false)),
            ("text.replace", src.Get(a + "text.replace", "")),
        };
        var voices = src.Attachments.Keys.Where(k => k.StartsWith(VoicePrefix, StringComparison.Ordinal) || k.StartsWith(VoiceFramesPrefix, StringComparison.Ordinal))
            .Order(StringComparer.Ordinal).ToDictionary(k => k, k => k, StringComparer.Ordinal);
        var codecConfig = ComponentConfig.Of((AudioCodecGraphs.SampleRateKey, mimi.SampleRate), (AudioCodecGraphs.SamplesPerFrameKey, (int)mimi.SamplesPerFrame),
            (AudioCodecGraphs.PositionsNumeratorKey, (int)mimi.LatentStride), (AudioCodecGraphs.PositionsDenominatorKey, 1));
        List<ModelComponent> voiceEncoder = [];
        if (cloning)
        {
            voiceEncoder.Add(new ModelComponent
            {
                Role = VoiceEncoderRole,
                Graphs = [AudioCodecGraphs.EncodeGraph],
                WeightPrefixes = [CodecPrefix + "encoder", CodecPrefix + "downsample.", SpeakerProjection],
                Config = ComponentConfig.Of((AudioCodecGraphs.SampleRateKey, mimi.SampleRate), (AudioCodecGraphs.SamplesPerFrameKey, (int)mimi.SamplesPerFrame),
                    (AudioCodecGraphs.PositionsNumeratorKey, 1), (AudioCodecGraphs.PositionsDenominatorKey, (int)mimi.SamplesPerConvFrame)),
                SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = MaxCloneFrames * mimi.SamplesPerFrame },
            });
        }

        var description = new ModelDescription
        {
            Kind = ModelKinds.SpeechSynthesis,
            Components =
            [
                new ModelComponent
                {
                    Role = TextModelRole,
                    Graphs = [PocketTtsGraph.StepGraph],
                    WeightPrefixes = [PocketTtsGraph.LayerPrefix, "flow_lm.out_"],
                    Config = ComponentConfig.Of([.. config]),
                    Attachments = voices,
                    SymbolBounds = new Dictionary<string, long>
                    {
                        [WellKnown.TokenSymbol] = MaxRows, [WellKnown.EncoderSymbol] = MaxVoiceRows, [WellKnown.ContextSymbol] = p.ContextLength,
                    },
                },
                new ModelComponent { Role = ModelComponentRoles.Tokenizer, MetadataPrefix = null },
                new ModelComponent
                {
                    Role = FlowRole,
                    Graphs = [PocketTtsGraph.FlowGraph],
                    WeightPrefixes = [PocketTtsGraph.FlowPrefix],
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = 1 },
                },
                new ModelComponent
                {
                    Role = CodecRole,
                    Graphs = [AudioCodecGraphs.DecodeGraph],
                    WeightPrefixes = [CodecPrefix + "decoder", CodecPrefix + "upsample.", CodecPrefix + "quantizer."],
                    Config = codecConfig,
                    SymbolBounds = new Dictionary<string, long> { [WellKnown.TokenSymbol] = CodecChunkFrames + CodecContextFrames },
                },
                .. voiceEncoder,
            ],
            Config = ComponentConfig.Of(("sampleRate", mimi.SampleRate)),
        };
        return new ModelDefinition
        {
            Architecture = Architecture,
            Name = src.Get(CanonicalKeys.Name, Architecture),
            Weights = weights,
            Graphs = graphs,
            States = [.. states],
            SourceMetadata = src.Metadata,
            Description = description,
            Attachments = src.Attachments,
            OwnedResources = src.OwnedResources,
        };
    }

    /// <summary>
    /// The model's source: the primary alone, or llama.cpp's GGUF pair merged into one source: the text model (transformer, text table and the learned rows) as the
    /// primary and its gen projector (flow network, end-of-speech head, latent statistics, Mimi decoder and the voices; canonical <see cref="Architecture"/> too) as
    /// the <see cref="AuxiliaryRoles.Mmproj"/> source. The primary's metadata wins where both have a key.
    /// </summary>
    /// <param name="sources">The opened sources.</param>
    /// <exception cref="NotSupportedException">The flow network is in neither source (a GGUF text model without its projector).</exception>
    internal static ModelSource Combine(ModelSourceSet sources)
    {
        var primary = sources.Primary;
        var src = primary;
        if (sources.Auxiliary.TryGetValue(AuxiliaryRoles.Mmproj, out var projector) && projector.Architecture == Architecture)
        {
            var metadata = new Dictionary<string, object>(projector.Metadata, StringComparer.Ordinal);
            foreach (var (key, value) in primary.Metadata)
            {
                metadata[key] = value;
            }

            var weights = new Dictionary<string, WeightInfo>(primary.Weights, StringComparer.Ordinal);
            foreach (var (name, weight) in projector.Weights)
            {
                weights.TryAdd(name, weight);
            }

            var attachments = new Dictionary<string, IWeightSource>(primary.Attachments, StringComparer.Ordinal);
            foreach (var (name, attachment) in projector.Attachments)
            {
                attachments.TryAdd(name, attachment);
            }

            src = new ModelSource
            {
                Format = primary.Format,
                Architecture = Architecture,
                Metadata = metadata,
                Weights = weights,
                Attachments = attachments,
                OwnedResources = [.. primary.OwnedResources, .. projector.OwnedResources],
                Path = primary.Path,
                FormatData = primary.FormatData,
                Artifacts = primary.Artifacts,
            };
        }

        if (!src.Weights.ContainsKey(PocketTtsGraph.FlowPrefix + "input_proj.weight"))
        {
            throw new NotSupportedException("This Pocket TTS model has no flow network: a llama.cpp GGUF text model (general.architecture pockettts) needs its gen projector "
                + $"(the mmproj GGUF with clip.gen.audio.projector_type pockettts_gen) as auxiliary source '{AuxiliaryRoles.Mmproj}'.");
        }

        return src;
    }

    /// <summary>The Mimi decoder's hyper-parameters (<c>pockettts.codec.*</c>).</summary>
    /// <param name="src">A Pocket TTS source.</param>
    internal static MimiParameters Codec(ModelSource src)
    {
        string c = Architecture + ".codec.";
        return new MimiParameters(src.Get<int>(c + "sample_rate"), src.Get<float>(c + "frame_rate"), src.Get<int>(c + "hidden_size"), src.Get<int>(c + "num_filters"),
            src.Get<int>(c + "kernel_size"), src.Get<int>(c + "last_kernel_size"), src.Get<int>(c + "residual_kernel_size"), src.Get<int>(c + "dilation_growth_rate"),
            src.Get<int>(c + "residual_layers"), src.Get<int>(c + "compress"), src.Get<long[]>(c + "upsampling_ratios"), CodebookSize: 0, CodebookDim: 0,
            SemanticCodebooks: 0, Codebooks: 0, DefaultCodebooks: 0, src.Get<int>(c + "transformer.layers"), src.Get<int>(c + "transformer.heads"),
            src.Get<int>(c + "transformer.head_dim"), src.Get<float>(c + "transformer.norm_eps"), src.Get<int>(c + "transformer.sliding_window"),
            src.Get<string>(c + "transformer.activation"), src.Get<float>(c + "transformer.rope_base"), src.Get(c + "transformer.rope_style", "normal"));
    }
}
