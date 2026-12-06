using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Bidirectional transformer encoder (canonical arch <c>encoder</c>): BERT and its descendants (MiniLM, bge, e5, gte, ...),
/// RoBERTa / XLM-RoBERTa (bge-m3, bge-reranker, multilingual-e5), nomic-bert (rotary, SwiGLU) and DeBERTa-v2 / v3 (disentangled
/// relative attention, see <see cref="DisentangledPositions"/>). Builds the packed-sequence graphs <see cref="WellKnown.EmbedGraph"/>
/// (pooled sentence embeddings) and, when the model has a classifier head, <see cref="WellKnown.ClassifyGraph"/> (cross-encoder scores,
/// sequence classifiers) or, with a token classifier, <see cref="WellKnown.TokenClassifyGraph"/> (per-token label logits).
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>encoder.*</c>): <c>layer_count</c>, <c>hidden_size</c>, <c>ffn_hidden_size</c>, <c>attention.head_count</c>,
/// <c>norm_eps</c> (LayerNorm epsilon), <c>context_length</c> (longest sequence; for learned positions at most the table size),
/// <c>mlp.activation</c> ("gelu" (erf, default), "gelu_tanh", "relu", "silu"), <c>mlp.gated</c> (default false: act(up); true:
/// up · act(gate), SwiGLU), <c>rope.base</c> / <c>rope.dim</c> / <c>rope.style</c> (rotary positions when there is no position table;
/// "neox" default), <c>attention.alibi_max_bias</c> (ALiBi instead of positions when positive; JinaBERT v2).
/// Embedding behaviour comes from the canonical <see cref="CanonicalKeys.EmbeddingPooling"/> (default "cls") and
/// <see cref="CanonicalKeys.EmbeddingNormalize"/> (default true) keys; <see cref="AdapterOptions.EmbeddingPooling"/> /
/// <see cref="AdapterOptions.EmbeddingNormalize"/> override them.
/// <para>Weights: <c>token_embedding.weight</c> [V, H]; optional <c>position_embedding.weight</c> [P, H] (row p is position p, counted
/// from 0 in every sequence — offsets such as RoBERTa's padding_idx + 1 are removed by the importer); optional
/// <c>token_type_embedding.weight</c> [types, H]; <c>embedding_norm.{weight,bias}</c> (LayerNorm of the summed embeddings);
/// per layer <c>layers.{i}.</c>: <c>attention.{q,k,v,o}.weight</c> (+ optional <c>.bias</c>), optional <c>attention.{q,k}_norm.{weight,bias}</c>
/// (LayerNorm of the whole q / k projection), <c>attention_norm.{weight,bias}</c> (LayerNorm of residual + attention output), optional
/// <c>attention_norm_2.{weight,bias}</c> (LayerNorm of that plus the layer input once more), <c>mlp.up.weight</c>, optional <c>mlp.gate.weight</c> (gated), <c>mlp.down.weight</c>
/// (+ optional biases), or instead a mixture of experts (<c>mlp.router.weight</c>, <c>mlp.experts.*</c>; see <see cref="MoeBlock"/>, routing from the
/// <c>encoder.moe.*</c> keys of <see cref="MoeOptions"/>, the experts use <c>mlp.activation</c>; nomic-embed-text-v2-moe),
/// <c>mlp_norm.{weight,bias}</c> (LayerNorm of residual + MLP output). Optional classifier head on the first
/// row (cls): <c>classifier.pre.{weight,bias}</c> (dense + <see cref="CanonicalKeys.ClassifierHeadActivation"/>, default tanh; BERT pooler /
/// RoBERTa head dense / DeBERTa's ContextPooler with gelu) and <c>classifier.out.{weight,bias}</c> [labels, H]; or a token classifier
/// <c>token_classifier.{weight,bias}</c> [labels, H] on every row. Optional <c>token_embedding_projection.weight</c> [H, E] (+ bias) maps
/// narrower embeddings to the hidden size before <c>embedding_norm</c> (DeBERTa's embed_proj). Without a position table, ALiBi or relative
/// embeddings the layers use rotary positions; <c>relative_embedding.weight</c> selects the disentangled attention
/// (<see cref="DisentangledPositions"/>: keys <c>attention.relative.*</c>, scores scaled by 1 / √(head size · (1 + terms))). Optional
/// <c>conv.weight</c> [H, H·K] (PyTorch's Conv1d weight [H, H, K] flattened), <c>conv.bias</c> and <c>conv_norm.{weight,bias}</c>: DeBERTa-v2
/// xlarge / xxlarge's convolution layer after layer 0, LayerNorm(layer 0 output + act(conv1d of the embeddings within each sequence)), with
/// <c>conv.kernel_size</c> K (odd) and <c>conv.activation</c> (default tanh).</para>
/// <para>GLiNER entity extraction models (<see cref="CanonicalKeys.GlinerSpanMode"/> set, weights below <c>gliner.</c>) also get
/// <see cref="WellKnown.ExtractEntitiesGraph"/> (<see cref="GlinerSpanHead"/> on the final hidden states); bi-encoders also get
/// <see cref="WellKnown.EncodeEntityTypesGraph"/>, their label encoder (<see cref="CanonicalKeys.GlinerLabelsPrefix"/>) built as an encoder of
/// its own.</para>
/// <para>Sparse (SPLADE) models — <see cref="CanonicalKeys.SparseActivation"/> set and a masked-LM head <c>mlm_head.dense.{weight,bias}</c>,
/// <c>mlm_head.norm.{weight,bias}</c>, optional <c>mlm_head.decoder.weight</c> [V, H] (else the tied <c>token_embedding.weight</c>) and
/// <c>mlm_head.decoder.bias</c> — also get <see cref="WellKnown.SparseEmbedGraph"/> (<see cref="SparseHead"/>: dense,
/// <see cref="CanonicalKeys.SparseHeadActivation"/> (default <c>mlp.activation</c>), LayerNorm, the vocabulary projection, max over each
/// sequence's rows, then the activation; relu and log1p are monotonic, so pooling first is exact).</para>
/// <para>DNA language models (<see cref="CanonicalKeys.BioSequenceAlphabet"/> set and a masked-LM head <c>mlm_head.*</c>; DNABERT, DNABERT-2) also get
/// <see cref="WellKnown.PredictMaskedGraph"/> (<see cref="MaskedLmHead"/> on the final hidden rows).</para>
/// </remarks>
internal sealed class EncoderAdapter : IModelAdapter
{
    /// <inheritdoc/>
    public string Name => "Bidirectional transformer encoder";
    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => ["encoder"];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        int nLayer = src.Arch<int>("layer_count");
        int nEmbd = src.Arch<int>("hidden_size");
        int nHead = src.Arch<int>("attention.head_count");
        int headDim = nEmbd / nHead;
        float eps = src.Arch("norm_eps", 1e-12f);
        string act = src.Arch("mlp.activation", "gelu");
        var posTable = src.Weight("position_embedding.weight");
        float[]? alibi = AlibiSlopes.Of(nHead, src.Arch("attention.alibi_max_bias", 0f));
        int ctxDefault = src.Arch("context_length", posTable is null ? 2048 : (int)posTable.Shape[0].Fixed);
        var relative = DisentangledPositions.Read(src, nHead, nEmbd, eps, ctxDefault);
        bool rope = posTable is null && alibi is null && relative is null;
        int ropeDim = src.Arch("rope.dim", headDim);
        float ropeBase = src.Arch("rope.base", 10000f);
        string ropeStyle = src.Arch("rope.style", "neox");
        int ctx = ctxDefault;
        if (posTable is not null)
        {
            ctx = (int)Math.Min(ctx, posTable.Shape[0].Fixed);
        }

        MoeOptions? moe = null;
        string pooling = PackedSequences.NormalizePooling(options.EmbeddingPooling) ?? PackedSequences.NormalizePooling(src.Get<string?>(CanonicalKeys.EmbeddingPooling, null)) ?? "cls";
        bool normalize = options.EmbeddingNormalize ?? src.Get(CanonicalKeys.EmbeddingNormalize, true);
        bool hasTypes = src.Weight("token_type_embedding.weight") is not null;
        bool hasClassifier = src.Weight("classifier.out.weight") is not null;
        bool hasTokenClassifier = src.Weight("token_classifier.weight") is not null;
        float scale = 1f / MathF.Sqrt(headDim * (relative?.ScaleFactor ?? 1));
        var weights = src.Weights;
        if (relative is not null)
        {
            var extended = new Dictionary<string, WeightInfo>(src.Weights, StringComparer.Ordinal);
            relative.AddTables(extended, nLayer);
            weights = extended;
        }
        string? sparse = src.Get<string?>(CanonicalKeys.SparseActivation, null);
        string headActivation = src.Get(CanonicalKeys.ClassifierHeadActivation, "tanh");
        int labels = hasClassifier ? (int)src.Weight("classifier.out.weight")!.Shape[0].Fixed : 0;

        if (GlinerSpanHead.IsLabelEncoderPart(src))
        {
            return new ModelDefinition
            {
                Architecture = src.Architecture,
                Name = src.Get(CanonicalKeys.Name, src.Architecture),
                Weights = weights,
                Graphs = new Dictionary<string, ComputeGraph> { [WellKnown.EncodeEntityTypesGraph] = BuildGraph(WellKnown.EncodeEntityTypesGraph, classify: false) },
                SourceMetadata = src.Metadata,
                Properties = new Dictionary<string, object> { [WellKnown.ContextLength] = ctx },
            };
        }

        var graphs = new Dictionary<string, ComputeGraph> { [WellKnown.EmbedGraph] = BuildGraph(WellKnown.EmbedGraph, classify: false) };
        if (hasClassifier)
        {
            graphs[WellKnown.ClassifyGraph] = BuildGraph(WellKnown.ClassifyGraph, classify: true);
        }

        if (hasTokenClassifier)
        {
            graphs[WellKnown.TokenClassifyGraph] = BuildGraph(WellKnown.TokenClassifyGraph, classify: false);
        }

        if (GlinerSpanHead.IsPresent(src))
        {
            graphs[WellKnown.ExtractEntitiesGraph] = BuildGraph(WellKnown.ExtractEntitiesGraph, classify: false);
            if (GlinerSpanHead.IsBiEncoder(src))
            {
                // The label encoder's weights are the model's own (graphs bind weights by their prefixed WeightInfo names).
                var labelEncoder = Build(new ModelSourceSet { Primary = GlinerSpanHead.LabelEncoderSource(src) }, options);
                graphs[WellKnown.EncodeEntityTypesGraph] = labelEncoder.Graphs[WellKnown.EncodeEntityTypesGraph];
            }
        }

        if (sparse is not null)
        {
            graphs[WellKnown.SparseEmbedGraph] = BuildGraph(WellKnown.SparseEmbedGraph, classify: false);
        }

        if (MaskedLmHead.IsPresent(src))
        {
            graphs[WellKnown.PredictMaskedGraph] = BuildGraph(WellKnown.PredictMaskedGraph, classify: false);
        }

        var props = new Dictionary<string, object>
        {
            [WellKnown.VocabSize] = (int)src.Weight("token_embedding.weight")!.Shape[0].Fixed,
            [WellKnown.ContextLength] = ctx,
            [WellKnown.EmbeddingLength] = nEmbd,
            [WellKnown.PositionAxes] = 1,
            [WellKnown.EmbeddingPooling] = pooling,
            [WellKnown.EmbeddingNormalize] = normalize,
            [WellKnown.CausalAttention] = false,
            ["n_layer"] = nLayer,
        };
        if (hasClassifier || hasTokenClassifier)
        {
            props[WellKnown.ClassifierLabelCount] = hasClassifier ? labels : (int)src.Weight("token_classifier.weight")!.Shape[0].Fixed;
        }

        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = weights,
            Graphs = graphs,
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Properties = props,
        };

        ComputeGraph BuildGraph(string name, bool classify)
        {
            var b = new GraphBuilder(name, n => weights.TryGetValue(n, out var w) ? w : null);
            var inp = PackedSequences.Declare(b, hasTypes);
            Value x;
            using (b.Group("input"))
            {
                x = b.Gather(b.Weight("token_embedding.weight"), inp.Tokens, "inp_embd");
                if (posTable is not null)
                {
                    x = b.Add(x, b.Gather(b.Weight("position_embedding.weight"), b.Reshape(inp.Positions, 0), "pos_embd"));
                }

                if (hasTypes)
                {
                    x = b.Add(x, b.Gather(b.Weight("token_type_embedding.weight"), inp.TokenTypes!, "type_embd"));
                }

                if (b.HasWeight("token_embedding_projection.weight"))
                {
                    x = b.Linear(x, "token_embedding_projection.weight", "token_embedding_projection.bias", "inp_proj");   // DeBERTa's embed_proj
                }

                x = LayerNorm(b, x, "embedding_norm");
            }

            var headIds = relative?.HeadIds(b, x);
            var embeddingOutput = b.HasWeight("conv.weight") ? x : null;
            for (int il = 0; il < nLayer; il++)
            {
                using var _ = b.Group($"layers.{il}");
                string p = $"layers.{il}.";
                var q = b.Reshape(ProjectionNorm(b, b.Linear(x, p + "attention.q.weight", p + "attention.q.bias"), p + "attention.q_norm"), 0, nHead, headDim);
                var k = b.Reshape(ProjectionNorm(b, b.Linear(x, p + "attention.k.weight", p + "attention.k.bias"), p + "attention.k_norm"), 0, nHead, headDim);
                var v = b.Reshape(b.Linear(x, p + "attention.v.weight", p + "attention.v.bias"), 0, nHead, headDim);
                if (rope)
                {
                    var ra = Attributes.From(("dims", ropeDim), ("base", ropeBase), ("style", ropeStyle));
                    q = b.Emit1("Rope", [q, inp.Positions], ra);
                    k = b.Emit1("Rope", [k, inp.Positions], ra);
                }
                (Value, long[])? disentangled = relative is null ? null : (relative.Bias(b, il, q, k, headIds!, scale), relative.Columns);
                var attn = PackedSequences.Attention(b, q, k, v, inp.RowSpans, scale, causal: false, name: $"{p}attn", alibiSlopes: alibi, disentangled: disentangled);
                var o = b.Linear(b.Reshape(attn, 0, nEmbd), p + "attention.o.weight", p + "attention.o.bias", $"{p}attn_out");
                var layerInput = x;
                x = LayerNorm(b, b.Add(x, o), p + "attention_norm");
                if (b.HasWeight(p + "attention_norm_2.weight"))
                {
                    x = LayerNorm(b, b.Add(x, layerInput), p + "attention_norm_2");
                }

                Value h;
                if (MoeBlock.IsPresent(b, p + "mlp."))
                {
                    moe ??= MoeOptions.Read(src);
                    h = MoeBlock.Build(b, x, p, "mlp.", moe, nEmbd, MlpActivations.Create(act));
                }
                else
                {
                    var up = b.Linear(x, p + "mlp.up.weight", p + "mlp.up.bias");
                    h = b.HasWeight(p + "mlp.gate.weight") ? b.Mul(up, Act(b, b.Linear(x, p + "mlp.gate.weight", p + "mlp.gate.bias"))) : Act(b, up);
                    h = b.Linear(h, p + "mlp.down.weight", p + "mlp.down.bias", $"{p}ffn_out");
                }

                x = LayerNorm(b, b.Add(x, h), p + "mlp_norm");
                if (il == 0 && embeddingOutput is not null)
                {
                    x = ConvLayer(b, inp, embeddingOutput, x);
                }
            }
            using (b.Group("output"))
            {
                if (name == WellKnown.PredictMaskedGraph)
                {
                    MaskedLmHead.Output(b, x, (v, n) => LayerNorm(b, v, n));
                }
                else if (name == WellKnown.SparseEmbedGraph)
                {
                    SparseHead.Output(b, src, x, inp.SequenceSpans, act, (v, n) => LayerNorm(b, v, n));
                }
                else if (name == WellKnown.EncodeEntityTypesGraph)
                {
                    GlinerSpanHead.LabelOutput(b, x, inp.SequenceSpans);
                }
                else if (name == WellKnown.ExtractEntitiesGraph)
                {
                    GlinerSpanHead.Output(b, src, x);
                }
                else if (name == WellKnown.TokenClassifyGraph)
                {
                    b.Output(WellKnown.LogitsOutput, b.Linear(x, "token_classifier.weight", "token_classifier.bias", "logits"));
                }
                else if (!classify)
                {
                    PackedSequences.EmbeddingsOutput(b, x, inp.SequenceSpans, pooling, normalize);
                }
                else
                {
                    var cls = PackedSequences.Pool(b, x, inp.SequenceSpans, "cls", "cls_rows");
                    if (b.HasWeight("classifier.pre.weight"))
                    {
                        var pre = b.Linear(cls, "classifier.pre.weight", "classifier.pre.bias");
                        cls = headActivation == "tanh" ? b.Unary("Tanh", pre) : TowerBlocks.Activation(b, pre, headActivation);
                    }

                    b.Output(WellKnown.LogitsOutput, b.Linear(cls, "classifier.out.weight", "classifier.out.bias", "logits"));
                }
            }
            return b.Build();
        }

        // DeBERTa-v2 xlarge / xxlarge's ConvLayer after the first layer: LayerNorm(layer output + act(conv1d(embeddings))), the convolution
        // confined to each packed sequence (zero padding at its ends). Taps are the embedding rows at offsets -pad .. K-1-pad, gathered
        // within the row's sequence (rows outside it zeroed) and laid out [T, H, K] to match conv.weight [O, H·K] (PyTorch's [O, H, K]).
        Value ConvLayer(GraphBuilder b, PackedSequenceInputs inp, Value embeddings, Value layerOutput)
        {
            using var _ = b.Group("conv");
            int kernel = src.Arch<int>("conv.kernel_size");
            int pad = (kernel - 1) / 2;
            var position = b.Emit1("Cast", [inp.Positions], Attributes.From(("type", "f32")));                       // [T, 1]
            var first = b.Emit1("Cast", [b.Slice(inp.RowSpans, 1, 0, 1)], Attributes.From(("type", "f32")));      // [T, 1]
            var count = b.Emit1("Cast", [b.Slice(inp.RowSpans, 1, 1, 1)], Attributes.From(("type", "f32")));      // [T, 1]
            var zero = b.Constant("conv.zero", DataType.F32, new Shape(1), BitConverter.GetBytes(0f));
            var last = b.Scale(count, 1f, -1f);
            var taps = new Value[kernel];
            for (int k = 0; k < kernel; k++)
            {
                var shifted = b.Scale(position, 1f, k - pad);
                if (k == pad)
                {
                    taps[k] = b.Reshape(embeddings, 0, nEmbd, 1);
                    continue;
                }

                var inside = b.Mul(b.Binary("GreaterEqual", shifted, zero), b.Binary("Less", shifted, count));
                var row = b.Emit1("Cast", [b.Add(first, b.Binary("Min", b.Binary("Max", shifted, zero), last))], Attributes.From(("type", "i32")));
                taps[k] = b.Reshape(b.Mul(b.Gather(embeddings, b.Reshape(row, 0)), inside), 0, nEmbd, 1);
            }

            var columns = b.Reshape(b.Concat(2, taps), 0, (long)nEmbd * kernel);
            var conv = b.Linear(columns, "conv.weight", "conv.bias", "conv_out");
            string convAct = src.Arch("conv.activation", "tanh");
            conv = convAct == "tanh" ? b.Unary("Tanh", conv) : TowerBlocks.Activation(b, conv, convAct);
            return LayerNorm(b, b.Add(layerOutput, conv), "conv_norm");
        }

        Value LayerNorm(GraphBuilder b, Value v, string name)
            => b.Emit1("LayerNorm", [v, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", eps)));

        // The optional LayerNorm of a whole q or k projection (before the split into heads).
        Value ProjectionNorm(GraphBuilder b, Value v, string name) => b.HasWeight(name + ".weight") ? LayerNorm(b, v, name) : v;

        Value Act(GraphBuilder b, Value t) => act switch
        {
            "gelu" => b.Unary("Gelu", t),
            "gelu_tanh" => b.Unary("GeluTanh", t),
            "relu" => b.Unary("Relu", t),
            "silu" => b.Silu(t),
            _ => throw new NotSupportedException($"encoder: unknown mlp.activation '{act}'."),
        };
    }
}
