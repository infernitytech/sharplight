using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Tokenizers;

namespace Sharplight.Vision;

/// <summary>
/// The built-in implementation of <see cref="IImageClassifier"/> and <see cref="IImageEmbedder"/> over the image-encoder contract: a
/// <see cref="ModelComponentRoles.VisionEncoder"/> component whose <see cref="WellKnown.ImageEncodeGraph"/> takes the patchified image and
/// returns the pooled embedding (and class logits), a <see cref="ModelComponentRoles.FeatureExtractor"/> component with the
/// <see cref="ImageProcessorConfig"/>, and model-level <c>labels</c> / <c>scoring</c> configuration. Which model produced the graph is
/// irrelevant here.
/// </summary>
internal sealed class ImageEncoderClient : IImageClassifier, IImageEmbedder
{
    /// <summary>Component configuration key of the patch side the graph expects.</summary>
    public const string PatchSizeKey = "patchSize";

    /// <summary>Model configuration key of the class names (JSON array of strings).</summary>
    public const string LabelsKey = "labels";

    /// <summary>Model configuration key of the class scoring: <c>softmax</c> (default) or <c>sigmoid</c>.</summary>
    public const string ScoringKey = "scoring";

    private readonly TaskModel _model;
    private readonly CompiledModel _compiled;
    private readonly Graph.Value _patches;
    private readonly ImageProcessor _processor;
    private readonly int _patchSize;
    private readonly bool _sigmoid;
    private readonly bool _hasLogits;
    private readonly CompiledModel? _textCompiled;
    private readonly ITokenizer? _tokenizer;
    private readonly Graph.Value? _textTokens;
    private readonly Graph.Value? _poolIndex;
    private readonly int _contextLength;
    private readonly bool _poolEos;
    private readonly int _padId;
    private readonly int _textDimensions;
    private readonly SemaphoreSlim _gate = new(1, 1);

    public ImageEncoderClient(TaskModel model)
    {
        _model = model;
        var encoder = model.Description.Component(ModelComponentRoles.VisionEncoder);
        _patchSize = encoder.Config.TryGetValue(PatchSizeKey, out var patch) ? patch.GetInt32() : throw new InvalidDataException($"The {ModelComponentRoles.VisionEncoder} component has no '{PatchSizeKey}'.");
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _processor = new ImageProcessor(ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey]));
        Labels = model.Description.Config.TryGetValue(LabelsKey, out var labels) ? [.. labels.EnumerateArray().Select(l => l.GetString() ?? "")] : [];
        _sigmoid = model.Description.ConfigValue(ScoringKey, "softmax") == "sigmoid";
        _compiled = model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.ImageEncodeGraph);
        _patches = _compiled.Graph.Inputs.First(v => v.Input!.Name == "patches");
        _hasLogits = _compiled.Graph.Outputs.ContainsKey(WellKnown.LogitsOutput);
        Dimensions = LastDim(WellKnown.PooledOutput);
        Metadata = TaskClientMetadata.For(model.Definition);
        if (model.Description.TryGetComponent(ModelComponentRoles.TextEncoder, out var text) && text.Graphs.Contains(WellKnown.TextEncodeGraph))
        {
            _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
            _textCompiled = model.CompileComponent(ModelComponentRoles.TextEncoder, WellKnown.TextEncodeGraph);
            _textTokens = _textCompiled.Graph.Inputs.First(v => v.Input!.Name == "tokens");
            _poolIndex = _textCompiled.Graph.Inputs.First(v => v.Input!.Name == "pool_index");
            _contextLength = text.Config["contextLength"].GetInt32();
            _poolEos = text.Config["pool"].GetString() == "eos";
            // The tokenizer's own padding token wins over the configuration's (SigLIP 2 pads with <pad> (0), its text configuration only has the default 1).
            _padId = _tokenizer.PadId ?? (text.Config.TryGetValue("padTokenId", out var pad) ? pad.GetInt32() : 0);
            var shape = _textCompiled.Graph.Outputs[WellKnown.PooledOutput].Shape;
            _textDimensions = (int)shape[shape.Rank - 1].Fixed;
        }
    }

    public TaskClientMetadata Metadata { get; }

    public IReadOnlyList<string> Labels { get; }

    public int Dimensions { get; }

    public bool SupportsText => _textCompiled is not null;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<ImageClassificationResult> ClassifyAsync(RgbImage image, ImageClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        if (!_hasLogits)
        {
            throw new NotSupportedException($"{Metadata.ModelName} has no classifier head.");
        }

        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var (_, logits) = Run(image);
            return Rank(logits, Labels, _sigmoid, options?.TopK ?? ImageClassificationOptions.DefaultTopK);
        }, cancellationToken);
    }

    public Task<ImageEmbeddingResult> EmbedImageAsync(RgbImage image, ImageEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var pooled = _model.BufferPool.Rent<float>(Dimensions);
            try
            {
                RunInto(image, pooled.Span, logits: false);
                if (options?.Normalize ?? true)
                {
                    VectorMath.L2Normalize(pooled.Span);
                }

                return new ImageEmbeddingResult(pooled);
            }
            catch
            {
                pooled.Dispose();
                throw;
            }
        }, cancellationToken);
    }

    public Task<ImageEmbeddingResult> EmbedTextAsync(string text, ImageEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var embedding = _model.BufferPool.Rent<float>(_textDimensions);
            try
            {
                RunText(text, embedding.Span);
                if (options?.Normalize ?? true)
                {
                    VectorMath.L2Normalize(embedding.Span);
                }

                return new ImageEmbeddingResult(embedding);
            }
            catch
            {
                embedding.Dispose();
                throw;
            }
        }, cancellationToken);
    }

    public Task<ImageClassificationResult> ClassifyZeroShotAsync(RgbImage image, IReadOnlyList<string> candidates, ImageClassificationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        ArgumentNullException.ThrowIfNull(candidates);
        cancellationToken.ThrowIfCancellationRequested();
        RequireText();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var (pooled, _) = Run(image);
            VectorMath.L2Normalize(pooled);
            var logits = new float[candidates.Count];
            for (int i = 0; i < candidates.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var text = RunText(candidates[i]);
                VectorMath.L2Normalize(text);
                double dot = 0;
                for (int d = 0; d < text.Length; d++)
                {
                    dot += (double)pooled[d] * text[d];
                }

                var (scale, bias) = ZeroShotScale();
                logits[i] = (float)(dot * scale + bias);
            }

            return Rank(logits, candidates, _sigmoid, options?.TopK ?? ImageClassificationOptions.DefaultTopK);
        }, cancellationToken);
    }

    /// <inheritdoc/>
    /// <remarks>Embeds one small grey image and, with a text tower, one short text (#1522): both graphs take fixed input sizes, so their first runs (weight pages, host code paths, GPU pipelines) happen at load.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        using (var image = await EmbedImageAsync(VisionWarmUp.Image(), null, cancellationToken).ConfigureAwait(false))
        {
        }

        if (SupportsText)
        {
            using var text = await EmbedTextAsync("a photo", null, cancellationToken).ConfigureAwait(false);
        }
    }

    public void Dispose()
    {
        _textCompiled?.Dispose();
        _compiled.Dispose();
        _gate.Dispose();
    }

    private void RequireText()
    {
        if (_textCompiled is null)
        {
            throw new NotSupportedException($"{Metadata.ModelName} has no text tower.");
        }
    }

    private (float Scale, float Bias) ZeroShotScale()
    {
        var graph = _textCompiled!.Graph;
        var scale = new float[1] { 1f };
        var bias = new float[1];
        if (graph.Outputs.ContainsKey("logit_scale"))
        {
            _textCompiled.GetOutput<float>("logit_scale", scale);
        }

        if (graph.Outputs.ContainsKey("logit_bias"))
        {
            _textCompiled.GetOutput<float>("logit_bias", bias);
        }

        return (scale[0], bias[0]);
    }

    private float[] RunText(string text)
    {
        var pooled = new float[_textDimensions];
        RunText(text, pooled);
        return pooled;
    }

    private void RunText(string text, Span<float> pooled)
    {
        RequireText();
        var ids = _tokenizer!.Encode(text);
        int eos = _tokenizer.EosId ?? -1;
        if (ids.Length > _contextLength)
        {
            ids = ids[.._contextLength];
            if (eos >= 0 && _tokenizer.AddEos)
            {
                ids[^1] = eos;
            }
        }

        var padded = new int[_contextLength];
        Array.Fill(padded, _padId);
        ids.CopyTo(padded, 0);
        int pool = _contextLength - 1;
        if (_poolEos)
        {
            pool = Array.IndexOf(ids, ids.Max());
        }

        _textCompiled!.SetInput<int>(_textTokens!, padded);
        _textCompiled.SetInput<int>(_poolIndex!, [pool]);
        _textCompiled.Run(new RunParameters());
        _textCompiled.GetOutput<float>(WellKnown.PooledOutput, pooled);
    }

    private int LastDim(string output)
    {
        var shape = _compiled.Graph.Outputs[output].Shape;
        return (int)shape[shape.Rank - 1].Fixed;
    }

    private (float[] Pooled, float[] Logits) Run(RgbImage image)
    {
        var pooled = new float[Dimensions];
        var logits = RunInto(image, pooled, logits: true);
        return (pooled, logits);
    }

    private float[] RunInto(RgbImage image, Span<float> pooled, bool logits)
    {
        using (var processed = _processor.Process(image, _model.BufferPool))
        {
            using var patches = processed.Patchify(_patchSize, _model.BufferPool);
            _compiled.SetInput<float>(_patches, patches.Span);
        }

        _compiled.Run(new RunParameters());
        _compiled.GetOutput<float>(WellKnown.PooledOutput, pooled);
        float[] result = [];
        if (logits && _hasLogits)
        {
            result = new float[LastDim(WellKnown.LogitsOutput)];
            _compiled.GetOutput<float>(WellKnown.LogitsOutput, result);
        }

        return result;
    }

    /// <summary>Scores logits (softmax or sigmoid) and returns the best <paramref name="topK"/> classes.</summary>
    internal static ImageClassificationResult Rank(float[] logits, IReadOnlyList<string> labels, bool sigmoid, int topK)
    {
        var scores = sigmoid ? Array.ConvertAll(logits, l => 1f / (1f + MathF.Exp(-l))) : VectorMath.Softmax(logits);

        int count = topK <= 0 ? logits.Length : Math.Min(topK, logits.Length);
        var best = Enumerable.Range(0, logits.Length).OrderByDescending(i => scores[i]).ThenBy(i => i).Take(count)
            .Select(i => new LabelScore(i, i < labels.Count ? labels[i] : $"class {i}", scores[i], logits[i]))
            .ToArray();
        return new ImageClassificationResult(best);
    }
}
