using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Speech recognizers with a FastConformer encoder and an alignment decoder (canonical arch <c>conformer_asr</c>: NVIDIA Parakeet CTC, RNN-T
/// and TDT). Builds <see cref="WellKnown.EncodeGraph"/> over a variable-length window of log-mel features (<see cref="ConformerEncoder"/>)
/// whose output is either the CTC logits [rows, tokens] (<see cref="WellKnown.LogitsOutput"/>) or, for transducers, the encoder rows
/// projected into the joint space [rows, J] (<see cref="WellKnown.EncoderOutput"/>), plus the encoder rows themselves
/// (<see cref="WellKnown.HiddenOutput"/>, skipped unless asked for); transducers also get the
/// <see cref="WellKnown.TransducerPredictGraph"/> (embedding and LSTM layers, the states kept by the host) and the
/// <see cref="WellKnown.TransducerJointGraph"/>. The greedy decoding loops run on the host (the CTC and transducer recognizers of the task
/// layer) and read the decoder component's configuration.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>conformer_asr.</c>): <c>encoder.type</c> ("fastconformer" (default): <see cref="ConformerEncoder"/>; "zapformer": GigaAM's
/// <see cref="ZapformerEncoder"/>), the encoder's and the audio front end's
/// (<see cref="SpeechRecognitionDescription"/>; <c>audio.max_frames</c> bounds a window), <c>decoder.type</c> ("ctc", "rnnt" or "tdt"),
/// <c>decoder.blank_id</c>, transducers: <c>decoder.layer_count</c> (LSTM layers), optional <c>decoder.durations</c> (TDT: the frame advances
/// the joint's duration logits stand for), <c>decoder.max_symbols_per_step</c> (default 10), <c>joint.activation</c> (default "relu").
/// Streaming models (Nemotron ASR streaming, <see cref="ConformerEncoder"/>'s causal keys) also have <c>encoder.attention.left_context</c> and
/// <c>encoder.attention.lookahead</c> (rows; the attention chunks are <c>lookahead + 1</c> rows, each row sees its chunk and the chunks of the left context; optional
/// <c>encoder.attention.lookaheads</c> (long[]): every lookahead the model was trained with — file transcription takes the longest, live transcription the one
/// whose chunk is nearest its update interval (#2252); transducers
/// with such an encoder also get <see cref="WellKnown.EncodeStreamGraph"/>, the cache-aware streaming form of the encoder and its head, see
/// <c>ConformerEncoder.BuildStream</c>). Models trained with limited attention context for buffered streaming (Parakeet Unified, NeMo's
/// <c>chunked_limited_with_rc</c>) have the menus <c>encoder.attention.window.left</c>, <c>.chunk</c> and <c>.right</c> (long[], rows: the left context, chunk and
/// right context sizes they were trained with); their transducers also get <see cref="WellKnown.EncodeWindowGraph"/> (the offline encoder with a
/// <see cref="InputRole.RowSpans"/> input), while the offline <see cref="WellKnown.EncodeGraph"/> keeps full attention. Then
/// an optional language prompt: <c>prompt.count</c> (one-hot size), <c>prompt.default_id</c>, <c>prompt.dictionary</c> ("name=index" pairs separated by commas),
/// <c>prompt.mix</c> (default false; true: a tag such as "ru-en" whose parts are all in the dictionary averages their slots; GigaAM's Zapformer takes the prompt itself) with
/// the weights <c>prompt.linear_1.hidden.weight</c> [P, H] with <c>.bias</c>, <c>prompt.linear_1.prompt.weight</c> [P, count] and <c>prompt.linear_2.weight</c> [H, P] with
/// <c>.bias</c>: the encoder rows pass through <c>linear_2(relu(linear_1([row, one-hot])))</c> before the joint projection.
/// <para>Weights: CTC <c>ctc.weight</c> [tokens, H] and <c>ctc.bias</c>; transducers <c>joint.encoder.weight</c> [J, H] and <c>.bias</c>,
/// <c>decoder.embedding.weight</c> [tokens, J], per LSTM layer <c>decoder.lstm.{l}.input.weight</c> and <c>decoder.lstm.{l}.hidden.weight</c>
/// [4J, J] (gates in the order input, forget, cell, output) with optional <c>.bias</c>, <c>decoder.projection.weight</c> [J, J] with optional
/// <c>.bias</c>, <c>joint.output.weight</c> [tokens + durations, J] and <c>.bias</c>.</para>
/// </remarks>
internal sealed class ConformerAsrAdapter : IModelAdapter
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "conformer_asr";

    /// <inheritdoc/>
    public string Name => "FastConformer speech recognizer";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var extraWeights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        string encoderType = src.Arch("encoder.type", "fastconformer");
        ISpeechEncoderGraph encoder = encoderType switch
        {
            "fastconformer" => new ConformerEncoder(src, extraWeights),
            ZapformerEncoder.Type => new ZapformerEncoder(src, extraWeights),
            var other => throw new NotSupportedException($"{Architecture}: unknown encoder.type '{other}'."),
        };
        WeightInfo? Lookup(string name) => extraWeights.TryGetValue(name, out var w) ? w : src.Weight(name);
        string decoding = src.Arch<string>("decoder.type");
        bool transducer = decoding switch
        {
            "ctc" => false,
            "rnnt" or "tdt" => true,
            var other => throw new NotSupportedException($"{Architecture}: unknown decoder.type '{other}'."),
        };
        bool hasPrompt = src.Weight("prompt.linear_2.weight") is not null;
        long maxFrames = src.Arch<long>("audio.max_frames");
        int lstmLayers = transducer ? src.Arch<int>("decoder.layer_count") : 0;
        int jointSize = transducer ? (int)src.Weight("joint.encoder.weight")!.Shape[0].Fixed : 0;
        var graphs = new Dictionary<string, ComputeGraph> { [WellKnown.EncodeGraph] = BuildEncode() };
        var streaming = transducer && encoder is ConformerEncoder { CanStream: true } conformer ? conformer : null;
        int streamCacheRows = src.Arch("encoder.attention.left_context", 0);
        if (streaming is not null)
        {
            graphs[WellKnown.EncodeStreamGraph] = BuildEncodeStream();
        }

        // Buffered streaming (Parakeet Unified): the offline encoder over a sliding window with the attention limits the model was trained with.
        long[] windowLeft = src.Arch("encoder.attention.window.left", Array.Empty<long>());
        long[] windowChunk = src.Arch("encoder.attention.window.chunk", Array.Empty<long>());
        long[] windowRight = src.Arch("encoder.attention.window.right", Array.Empty<long>());
        var windowed = transducer && streaming is null && windowLeft.Length > 0 && windowChunk.Length > 0 && windowRight.Length > 0
            && encoder is ConformerEncoder windowEncoder ? windowEncoder : null;
        if (windowed is not null)
        {
            graphs[WellKnown.EncodeWindowGraph] = BuildEncodeWindow();
        }

        if (transducer)
        {
            graphs[WellKnown.TransducerPredictGraph] = BuildPredict();
            graphs[WellKnown.TransducerJointGraph] = BuildJoint();
        }

        // Rounded: causal subsampling (Nemotron ASR) gives one row more than frames / factor, and the truncated quotient (7 instead of 8)
        // made the word times run 12 % slow (#941).
        long rowFrames = Math.Max(1, (long)Math.Round((double)maxFrames / encoder.Rows(maxFrames).Fixed));
        var decoderConfig = new Dictionary<string, object>
        {
            ["decoding"] = decoding,
            ["blank"] = src.Arch<int>("decoder.blank_id"),
            ["rowFrames"] = rowFrames,
        };
        if (transducer)
        {
            decoderConfig["durations"] = src.Arch("decoder.durations", Array.Empty<long>());
            decoderConfig["maxSymbolsPerStep"] = src.Arch("decoder.max_symbols_per_step", 10);
            decoderConfig["layers"] = lstmLayers;
        }

        var encoderConfig = new Dictionary<string, object>();
        if (src.Arch("encoder.attention.chunked", false))
        {
            long lookahead = src.Arch("encoder.attention.lookahead", 0);
            encoderConfig["chunkRows"] = lookahead + 1;
            encoderConfig["leftContext"] = src.Arch("encoder.attention.left_context", 0);
            long[] lookaheads = src.Arch("encoder.attention.lookaheads", Array.Empty<long>());
            if (lookaheads.Length > 0)
            {
                encoderConfig["chunkChoices"] = lookaheads.Append(lookahead).Where(l => l >= 0).Distinct().Order().Select(l => l + 1).ToArray();
            }
        }

        if (windowed is not null)
        {
            encoderConfig["windowLeft"] = windowLeft;
            encoderConfig["windowChunk"] = windowChunk;
            encoderConfig["windowRight"] = windowRight;
        }

        if (streaming is not null)
        {
            encoderConfig["streamLayers"] = streaming.LayerCount;
            encoderConfig["streamConvRows"] = streaming.ConvolutionCacheRows;
        }

        if (hasPrompt || src.Arch("prompt.count", 0) > 0)
        {
            encoderConfig["promptMix"] = src.Arch("prompt.mix", false);
            encoderConfig["promptCount"] = src.Arch<int>("prompt.count");
            encoderConfig["promptDefault"] = src.Arch("prompt.default_id", 0);
            encoderConfig["promptDictionary"] = src.Arch("prompt.dictionary", "");
        }

        var encoderComponent = new ModelComponent
        {
            Role = ModelComponentRoles.Encoder,
            Config = SpeechRecognitionDescription.JsonConfig(encoderConfig),
            Graphs = streaming is not null ? [WellKnown.EncodeGraph, WellKnown.EncodeStreamGraph]
                : windowed is not null ? [WellKnown.EncodeGraph, WellKnown.EncodeWindowGraph]
                : [WellKnown.EncodeGraph],
            WeightPrefixes = ["encoder.", "ctc.", "joint.encoder.", "prompt."],
            SymbolBounds = new Dictionary<string, long>(StringComparer.Ordinal) { [WellKnown.AudioFrameSymbol] = maxFrames },
        };
        var decoderComponent = new ModelComponent
        {
            Role = ModelComponentRoles.Decoder,
            Graphs = transducer ? [WellKnown.TransducerPredictGraph, WellKnown.TransducerJointGraph] : [],
            WeightPrefixes = transducer ? ["decoder.", "joint.output."] : [],
            Config = SpeechRecognitionDescription.JsonConfig(decoderConfig),
        };
        var speech = SpeechRecognitionDescription.Build(src, encoderComponent, decoderComponent, maxFrames);
        var weights = new Dictionary<string, WeightInfo>(src.Weights.Concat(extraWeights), StringComparer.Ordinal);
        int vocabulary = (int)(transducer ? src.Weight("decoder.embedding.weight")! : src.Weight("ctc.weight")!).Shape[0].Fixed;
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = weights,
            Graphs = graphs,
            States = [],
            SourceMetadata = speech.Metadata,
            OwnedResources = src.OwnedResources,
            Properties = new Dictionary<string, object>
            {
                [WellKnown.VocabSize] = vocabulary,
                [WellKnown.EmbeddingLength] = encoder.Hidden,
                ["n_layer"] = encoder is ZapformerEncoder zapformer ? zapformer.LayerCount : src.Arch<int>("encoder.layer_count"),
            },
            Description = speech.Description,
            Attachments = speech.Attachments,
        };

        ComputeGraph BuildEncode()
        {
            var b = new GraphBuilder(WellKnown.EncodeGraph, Lookup);
            Head(b, encoder.Build(b));
            return b.Build();
        }

        // The streaming form of the encoder with the same head (Nemotron ASR streaming): the new rows of a chunk from the caches of the earlier ones.
        ComputeGraph BuildEncodeStream()
        {
            var b = new GraphBuilder(WellKnown.EncodeStreamGraph, Lookup);
            Head(b, streaming!.BuildStream(b, streamCacheRows));
            return b.Build();
        }

        // The offline encoder with a row-spans input (Parakeet Unified's buffered streaming), same head.
        ComputeGraph BuildEncodeWindow()
        {
            var b = new GraphBuilder(WellKnown.EncodeWindowGraph, Lookup);
            Head(b, windowed!.Build(b, limited: true));
            return b.Build();
        }

        // The language prompt projector and the output projection (joint space or CTC logits) over the encoder rows.
        void Head(GraphBuilder b, Value x)
        {
            var fused = x;
            if (hasPrompt)
            {
                using var _ = b.Group("prompt");
                var prompt = b.Input("prompt", InputRole.Other, DataType.F32, new Shape(1, src.Arch<int>("prompt.count")));
                var hiddenPart = b.LinearModule(x, "prompt.linear_1.hidden");
                var promptPart = b.Linear(prompt, "prompt.linear_1.prompt.weight", null);
                fused = b.LinearModule(b.Unary("Relu", b.Add(hiddenPart, promptPart)), "prompt.linear_2");
            }

            using (b.Group("output"))
            {
                b.Output(WellKnown.HiddenOutput, x);
                if (transducer)
                {
                    b.Output(WellKnown.EncoderOutput, b.LinearModule(fused, "joint.encoder", "encoder_output"));
                }
                else
                {
                    b.Output(WellKnown.LogitsOutput, b.LinearModule(x, "ctc", "logits"));
                }
            }
        }

        // One prediction step: the token's embedding through the LSTM layers (states in, advanced states out), then the projection.
        ComputeGraph BuildPredict()
        {
            var b = new GraphBuilder(WellKnown.TransducerPredictGraph, Lookup);
            Value x;
            Value hidden;
            Value cell;
            using (b.Group("input"))
            {
                var token = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(1));
                hidden = b.Input(WellKnown.TransducerHiddenState, InputRole.Other, DataType.F32, new Shape(lstmLayers, jointSize));
                cell = b.Input(WellKnown.TransducerCellState, InputRole.Other, DataType.F32, new Shape(lstmLayers, jointSize));
                x = b.Gather(b.Weight("decoder.embedding.weight"), token, "embedding");
            }

            var hiddenOut = new Value[lstmLayers];
            var cellOut = new Value[lstmLayers];
            for (int l = 0; l < lstmLayers; l++)
            {
                using var _ = b.Group($"decoder.lstm.{l}");
                string p = $"decoder.lstm.{l}.";
                var h = b.Slice(hidden, 0, l, 1);
                var c = b.Slice(cell, 0, l, 1);
                var gates = b.Add(b.LinearModule(x, p + "input"), b.LinearModule(h, p + "hidden"));
                var input = b.Unary("Sigmoid", b.Slice(gates, 1, 0, jointSize));
                var forget = b.Unary("Sigmoid", b.Slice(gates, 1, jointSize, jointSize));
                var candidate = b.Unary("Tanh", b.Slice(gates, 1, 2 * jointSize, jointSize));
                var output = b.Unary("Sigmoid", b.Slice(gates, 1, 3 * jointSize, jointSize));
                cellOut[l] = b.Add(b.Mul(forget, c), b.Mul(input, candidate));
                hiddenOut[l] = b.Mul(output, b.Unary("Tanh", cellOut[l]));
                x = hiddenOut[l];
            }

            using (b.Group("output"))
            {
                b.Output(WellKnown.TransducerPrediction, b.LinearModule(x, "decoder.projection", "prediction"));
                b.Output(WellKnown.TransducerHiddenState, lstmLayers == 1 ? hiddenOut[0] : b.Concat(0, hiddenOut));
                b.Output(WellKnown.TransducerCellState, lstmLayers == 1 ? cellOut[0] : b.Concat(0, cellOut));
            }

            return b.Build();
        }

        ComputeGraph BuildJoint()
        {
            var b = new GraphBuilder(WellKnown.TransducerJointGraph, Lookup);
            Value frame;
            Value prediction;
            using (b.Group("input"))
            {
                frame = b.Input(WellKnown.EncoderOutput, InputRole.EncoderOutput, DataType.F32, new Shape(1, jointSize));
                prediction = b.Input(WellKnown.TransducerPrediction, InputRole.HiddenStates, DataType.F32, new Shape(1, jointSize));
            }

            using (b.Group("output"))
            {
                var joint = b.Add(frame, prediction);
                joint = src.Arch("joint.activation", "relu") switch
                {
                    "relu" => b.Unary("Relu", joint),
                    "tanh" => b.Unary("Tanh", joint),
                    var other => throw new NotSupportedException($"{Architecture}: unknown joint.activation '{other}'."),
                };
                b.Output(WellKnown.LogitsOutput, b.LinearModule(joint, "joint.output", "logits"));
            }

            return b.Build();
        }
    }
}
