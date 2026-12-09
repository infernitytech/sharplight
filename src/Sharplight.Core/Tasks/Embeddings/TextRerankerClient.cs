using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings;

/// <summary>
/// The built-in <see cref="ITextReranker"/>: cross-encoders read "query, document" as one pair through the model's
/// <see cref="WellKnown.ClassifyGraph"/>; decoder rerankers (causal attention) get a judging prompt and score P(yes) from the last
/// token's "yes" / "no" logits. Documents are batched as packed sequences. A decoder reranker computes the part of the prompt that every
/// candidate shares (judging prompt, instruction and query) once per pass (#2074): its graph takes prefix spans (<see cref="PrefixSpans"/>,
/// <see cref="SharedPrefixSpans"/>) and each candidate's rows continue the shared rows.
/// </summary>
internal sealed class TextRerankerClient : ITextReranker
{
    private const string DefaultInstruction = "Given a web search query, retrieve relevant passages that answer the query";
    private const string YesNoPrefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
    private const string YesNoSuffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly string _activation, _instruction;
    private readonly EncoderInputLayout? _layout;
    private readonly int _yes, _no;
    private readonly int[] _prefixTokens = [];
    private readonly int[] _suffixTokens = [];

    /// <summary>Compiles the classify graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model has no classify graph, or is a decoder whose vocabulary has no "yes" / "no" tokens.</exception>
    public TextRerankerClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.ClassifyGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.ClassifyGraph}' graph (no classifier head) and cannot rerank.");
        }

        _tokenizer = model.CreateTokenizer();
        Kind = def.Property(WellKnown.CausalAttention, false) ? RerankerKind.YesNo : RerankerKind.CrossEncoder;
        var md = def.SourceMetadata;
        _activation = md.TryGetValue(CanonicalKeys.ClassifierActivation, out var a) && a is string s ? s : "sigmoid";
        _instruction = TextEmbedderClient.ParsePrompts(md).TryGetValue("query", out var q) ? q : DefaultInstruction;
        if (Kind == RerankerKind.YesNo)
        {
            _yes = _tokenizer.TokenId("yes") ?? throw new NotSupportedException("The model's vocabulary has no \"yes\" token.");
            _no = _tokenizer.TokenId("no") ?? throw new NotSupportedException("The model's vocabulary has no \"no\" token.");
            _prefixTokens = _tokenizer.Encode(YesNoPrefix, addSpecial: false);
            _suffixTokens = _tokenizer.Encode(YesNoSuffix, addSpecial: false);
        }
        else
        {
            _layout = new EncoderInputLayout(def, _tokenizer);
        }

        // The model's longest input, beyond the batch tokens when longer (#2707): such a pair runs in a pass of its own.
        MaxSequenceLength = EncoderLoadDefaults.ResolveSequenceLength(def, model.Options);
        Metadata = new TaskClientMetadata(ModelKinds.TextReranking, def.Name, def.Architecture);
        bool halfProducts = model.Options.Performance.F16RerankerAttention ?? model.Options.CompileMatrixPrecision() != MatrixPrecision.Full;
        bool sharedPrefix = Kind == RerankerKind.YesNo && Llm.DiagnosticSwitches.RerankerSharedPrefix;
        _runner = TextEmbedderClient.Compile(model, WellKnown.ClassifyGraph, WellKnown.LogitsOutput, longest: MaxSequenceLength,
            prepare: !halfProducts && !sharedPrefix ? null : graph =>
            {
                graph = halfProducts ? HalfAttentionProducts(graph) : graph;
                return sharedPrefix ? SharedPrefixSpans(graph) : graph;
            });
    }

    /// <summary>
    /// The graph with prefix spans [T, 4] (<see cref="PrefixSpans"/>) instead of the [T, 2] row spans, so a pass can lead with the rows every
    /// candidate shares (#2074): when the row spans feed only causal <see cref="StandardOps.Attention"/> nodes that take prefix spans; else the
    /// graph unchanged.
    /// </summary>
    internal static ComputeGraph SharedPrefixSpans(ComputeGraph graph)
    {
        if (graph.TryInput(InputRole.RowSpans) is not { Rank: 2 } spans || spans.Shape[1] != Dim.Of(2))
        {
            return graph;
        }

        var users = graph.Nodes.Where(n => n.Inputs.Contains(spans) || n.Writes.Contains(spans)).ToList();
        if (users.Count == 0 || users.Any(n => n.Op != StandardOps.Attention || n.Inputs.Count(v => v == spans) != 1 || DisentangledAttention.LeadingInputs(n) != 4
                                              || n.Inputs[3] != spans || !n.Attributes.Get("causal", false)))
        {
            return graph;
        }

        var rewriter = new GraphRewriter(graph);
        rewriter.ReplaceInput(spans, new Shape(spans.Shape[0], Dim.Of(PrefixSpans.Columns)));
        var built = rewriter.Build();
        return built.Nodes.Any(n => PrefixSpans.Invalid(n) is not null) ? graph : built;
    }

    /// <summary>
    /// The graph with f16 products in its attention (<see cref="StandardOps.F16ProductsAttribute"/> on every <see cref="StandardOps.Attention"/>
    /// node): tensor-core flash attention with one f16 product per multiply-add instead of the split-f16 products strict precision takes over
    /// f32 queries and keys (#2059; <see cref="PerformanceOptions.F16RerankerAttention"/>). Everything else keeps the load's precision.
    /// </summary>
    internal static ComputeGraph HalfAttentionProducts(ComputeGraph graph)
    {
        var rewriter = new GraphRewriter(graph);
        foreach (var node in graph.Nodes)
        {
            if (node.Op == StandardOps.Attention && !node.Attributes.Get(StandardOps.F16ProductsAttribute, false))
            {
                rewriter.TryRewrite(node, node.Op, node.Attributes.With(StandardOps.F16ProductsAttribute, true), node.Inputs);
            }
        }

        return rewriter.HasChanges ? rewriter.Build() : graph;
    }

    public TaskClientMetadata Metadata { get; }

    /// <summary>How pairs are scored.</summary>
    public RerankerKind Kind { get; }

    public int MaxSequenceLength { get; }

    /// <summary>The compiled packed-sequence graph.</summary>
    internal PackedBatchRunner Runner => _runner;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, _model, _tokenizer);

    /// <inheritdoc/>
    /// <remarks>Scores one short pair (#1468): the first run of the graph happens at load.</remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
        => RerankAsync("warm-up", ["warm-up"], null, cancellationToken);

    /// <summary>
    /// The tokens every pair of a call starts with when the runner shares them (<see cref="PackedBatchRunner.SharesPrefix"/>): the judging prompt,
    /// instruction and query up to "&lt;Document&gt;:", or null (cross-encoders, or a graph without prefix spans).
    /// </summary>
    internal int[]? SharedPrefix(string query, TextRerankingOptions? options = null)
        => Kind == RerankerKind.YesNo && _runner.SharesPrefix
            ? [.. _prefixTokens, .. _tokenizer.Encode(YesNoBody(query, options ?? new TextRerankingOptions(), "")[..^1], addSpecial: false, parseSpecial: false)]
            : null;

    /// <summary>
    /// The pair's input for a call sharing <paramref name="prefix"/> (<see cref="SharedPrefix"/>): the pair's tokens after it, marked
    /// <see cref="PackedSequence.AfterPrefix"/>, when the whole pair's tokens start with it; else the whole pair (a tokenizer that merges across
    /// the boundary). <paramref name="tokens"/>: the whole pair's token count.
    /// </summary>
    internal PackedSequence Encode(string query, string document, TextRerankingOptions? options, int[]? prefix, out int tokens)
    {
        var whole = Encode(query, document, options);
        tokens = whole.Tokens.Length;
        return prefix is not null && whole.Tokens.Length > prefix.Length && whole.Tokens.AsSpan().StartsWith(prefix)
            ? new PackedSequence(whole.Tokens[prefix.Length..], AfterPrefix: true)
            : whole;
    }

    private string YesNoBody(string query, TextRerankingOptions options, string document)
        => $"<Instruct>: {options.Instruction ?? _instruction}\n<Query>: {query}\n<Document>: {document}";

    /// <summary>The model input of one (query, document) pair.</summary>
    internal PackedSequence Encode(string query, string document, TextRerankingOptions? options = null)
    {
        options ??= new TextRerankingOptions();
        if (Kind == RerankerKind.YesNo)
        {
            var body = _tokenizer.Encode(YesNoBody(query, options, document), addSpecial: false, parseSpecial: false);
            if (options.MaxDocumentTokens is int cap && body.Length > cap)
            {
                // The document alone, cut to the cap (#2128). The pre-tokenizer splits at the space after "<Document>:", so encoding the two halves
                // apart gives the same tokens as the whole string, and the cut pair still starts with the shared prefix (SharedPrefix).
                var doc = _tokenizer.Encode($" {document}", addSpecial: false, parseSpecial: false);
                if (doc.Length > cap)
                {
                    body = [.. _tokenizer.Encode(YesNoBody(query, options, "")[..^1], addSpecial: false, parseSpecial: false), .. doc.AsSpan(0, Math.Max(0, cap))];
                }
            }

            int room = MaxSequenceLength - _prefixTokens.Length - _suffixTokens.Length;
            if (body.Length > room)
            {
                if (!options.Truncate)
                {
                    throw new ArgumentException($"The pair has {body.Length + _prefixTokens.Length + _suffixTokens.Length} tokens; the model accepts at most {MaxSequenceLength}.");
                }

                body = body[..Math.Max(0, room)];
            }
            return new PackedSequence([.. _prefixTokens, .. body, .. _suffixTokens]);
        }

        var a = _tokenizer.Encode(query, addSpecial: false);
        var b = _tokenizer.Encode(document, addSpecial: false);
        if (options.MaxDocumentTokens is int limit && b.Length > limit)
        {
            b = b[..Math.Max(0, limit)];
        }

        return _layout!.Pair(a, b, MaxSequenceLength, options.Truncate);
    }

    public Task<TextRerankingResult> RerankAsync(string query, IReadOnlyList<string> documents, TextRerankingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(documents);
        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () => Score(query, documents, options), cancellationToken);
    }

    private TextRerankingResult Score(string query, IReadOnlyList<string> documents, TextRerankingOptions? options)
    {
        var prefix = SharedPrefix(query, options);
        var tokens = new int[documents.Count];
        var seqs = new List<PackedSequence>(documents.Count);
        for (int i = 0; i < documents.Count; i++)
        {
            seqs.Add(Encode(query, documents[i] ?? throw new ArgumentNullException(nameof(documents)), options, prefix, out tokens[i]));
        }

        // One pooled block for every pair's output row (a decoder reranker's row is its vocabulary: 151,669 floats for Qwen3-Reranker), read in place.
        using var block = _runner.Run(seqs, _model.BufferPool, seqs.Any(s => s.AfterPrefix) ? prefix : null);
        int width = _runner.OutputWidth;
        var scores = new float[seqs.Count];
        var logits = new float[seqs.Count];
        for (int i = 0; i < seqs.Count; i++)
        {
            var row = block.Span.Slice(i * width, width);
            if (Kind == RerankerKind.YesNo)
            {
                logits[i] = row[_yes] - row[_no];
                scores[i] = Sigmoid(logits[i]);
            }
            else
            {
                logits[i] = row[0];
                scores[i] = _activation switch
                {
                    "sigmoid" => Sigmoid(row[0]),
                    // Multi-label heads: the last label's probability (binary relevant / not relevant classifiers).
                    "softmax" when row.Length > 1 => LastSoftmax(row),
                    _ => row[0],
                };
            }
        }
        return new TextRerankingResult(scores, logits, tokens);
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    // The probability of the last label.
    private static float LastSoftmax(ReadOnlySpan<float> x)
    {
        float m = float.NegativeInfinity;
        foreach (float v in x)
        {
            m = MathF.Max(m, v);
        }

        float s = 0;
        foreach (float v in x)
        {
            s += MathF.Exp(v - m);
        }

        return MathF.Exp(x[^1] - m) / s;
    }

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
