using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>
/// The built-in <see cref="ISemanticSegmenter"/> over the semantic segmentation contract: a <see cref="ModelComponentRoles.VisionEncoder"/> component whose
/// <see cref="WellKnown.SemanticSegmentGraph"/> takes the normalized image and returns class scores [1, K, h, w], a <see cref="ModelComponentRoles.FeatureExtractor"/>
/// with the <see cref="ImageProcessorConfig"/> and the model-level <c>labels</c>. A single class channel is a matte (sigmoid). Which model produced the graph is irrelevant here.
/// With an <see cref="AspectResize"/> in the encoder's config (#1863) each image runs at its aspect-preserving size on the graph rebuilt for it (the last
/// <see cref="VariantCacheSize"/> sizes kept compiled); the built graph serves images whose size it is.
/// </summary>
internal sealed class SemanticSegmenterClient : ISemanticSegmenter
{
    /// <summary>How many graphs of other input sizes stay compiled besides the built one.</summary>
    internal const int VariantCacheSize = 2;

    private readonly TaskModel _model;
    private readonly Variant _built;
    private readonly ImageProcessorConfig _config;
    private readonly AspectResize? _aspect;
    private readonly LinkedList<Variant> _variants = new();
    private readonly SemaphoreSlim _gate = new(1, 1);

    public SemanticSegmenterClient(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _config = ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey]);
        _aspect = AspectResize.Of(model.Description.Component(ModelComponentRoles.VisionEncoder));
        _built = new Variant(model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SemanticSegmentGraph), new ImageProcessor(_config));
        ClassNames = model.Description.Config.TryGetValue(ImageEncoderClient.LabelsKey, out var labels) ? [.. labels.EnumerateArray().Select(l => l.GetString() ?? "")] : [];
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public IReadOnlyList<string> ClassNames { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<SemanticSegmentationResult> SegmentAsync(RgbImage image, SemanticSegmentationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var variant = VariantFor(image, cancellationToken);
            using (var processed = variant.Processor.Process(image, _model.BufferPool))
            {
                variant.Compiled.SetInput<float>(variant.Pixels, processed.Planes.Span);
            }

            variant.Compiled.Run(new RunParameters());
            return Result(variant, image, options);
        }, cancellationToken);
    }

    /// <inheritdoc/>
    /// <remarks>Runs one small grey image (#1522): the graph takes a fixed input size, so the first run of the request's graph (weight pages, host code paths, GPU pipelines) happens at load.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        using var result = await SegmentAsync(VisionWarmUp.Image(), new SemanticSegmentationOptions { ResizeToInput = false }, cancellationToken).ConfigureAwait(false);
    }

    public void Dispose()
    {
        _built.Compiled.Dispose();
        foreach (var variant in _variants)
        {
            variant.Compiled.Dispose();
        }

        _variants.Clear();
        _gate.Dispose();
    }

    // The graph an image runs on: the built one, or with an aspect-preserving processor the one rebuilt for the image's resized size (most recent first).
    // Called under the gate. Square images (the warm-up's too) resize to the built square.
    private Variant VariantFor(RgbImage image, CancellationToken cancellationToken)
    {
        if (_aspect is null)
        {
            return _built;
        }

        var (height, width) = _aspect.OutputSize(image.Height, image.Width);
        if (_built.InputHeight == height && _built.InputWidth == width)
        {
            return _built;
        }

        for (var node = _variants.First; node is not null; node = node.Next)
        {
            if (node.Value.InputHeight == height && node.Value.InputWidth == width)
            {
                _variants.Remove(node);
                _variants.AddFirst(node);
                return node.Value;
            }
        }

        var compiled = _model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SemanticSegmentGraph, null, AspectResize.Dimensions(height, width), cancellationToken);
        var variant = new Variant(compiled, AspectResize.Processor(_config, height, width));
        _variants.AddFirst(variant);
        if (_variants.Count > VariantCacheSize)
        {
            _variants.Last!.Value.Compiled.Dispose();
            _variants.RemoveLast();
        }

        return variant;
    }

    private SemanticSegmentationResult Result(Variant variant, RgbImage image, SemanticSegmentationOptions? options)
    {
        var compiled = variant.Compiled;
        int classes = variant.Classes;
        int sourceWidth = variant.Width;
        int sourceHeight = variant.Height;
        var pool = _model.BufferPool;
        bool resize = options?.ResizeToInput ?? true;
        bool keepLogits = options?.IncludeLogits == true;
        int width = resize ? image.Width : sourceWidth;
        int height = resize ? image.Height : sourceHeight;
        PooledBuffer<float>? logits = null;
        PooledBuffer<int>? labels = null;
        PooledBuffer<float>? alpha = null;
        try
        {
            logits = pool.Rent<float>(classes * sourceWidth * sourceHeight);
            compiled.GetOutput<float>(WellKnown.SemanticLogitsOutput, logits.Span);
            labels = pool.Rent<int>(width * height);
            var labelSpan = labels.Span;
            if (classes == 1)
            {
                alpha = pool.Rent<float>(width * height);
                var a = alpha.Span;
                if (resize)
                {
                    PlaneResampling.Bilinear(logits.Span, sourceWidth, sourceHeight, width, height, a);
                }
                else
                {
                    logits.Span.CopyTo(a);
                }

                for (int i = 0; i < a.Length; i++)
                {
                    a[i] = 1f / (1f + MathF.Exp(-a[i]));
                    labelSpan[i] = a[i] > 0.5f ? 1 : 0;
                }
            }
            else
            {
                ArgMax(MemoryArrays.Indexable(logits.Memory), classes, sourceWidth, sourceHeight, width, height, MemoryArrays.Indexable(labels.Memory));
            }

            var result = new SemanticSegmentationResult(width, height, labels, ClassNames)
            {
                Logits = keepLogits ? logits.Memory : default,
                LogitsWidth = sourceWidth,
                LogitsHeight = sourceHeight,
                ClassCount = classes,
                Alpha = alpha?.Memory ?? default,
            };
            labels = null;
            if (keepLogits)
            {
                result.Adopt(logits);
                logits = null;
            }

            if (alpha is not null)
            {
                result.Adopt(alpha);
                alpha = null;
            }

            return result;
        }
        finally
        {
            logits?.Dispose();
            labels?.Dispose();
            alpha?.Dispose();
        }
    }

    // Bilinear resampling (half-pixel centers) of every class plane to the target size fused with the arg-max over classes, row-parallel.
    private static void ArgMax(float[] logits, int classes, int sw, int sh, int width, int height, int[] labels)
    {
        int plane = sw * sh;
        var x0 = new int[width];
        var x1 = new int[width];
        var wx = new float[width];
        for (int x = 0; x < width; x++)
        {
            float fx = Math.Max(0, (x + 0.5f) * sw / width - 0.5f);
            x0[x] = Math.Min((int)fx, sw - 1);
            x1[x] = Math.Min(x0[x] + 1, sw - 1);
            wx[x] = fx - x0[x];
        }

        Parallel.For(0, height, y =>
        {
            float fy = Math.Max(0, (y + 0.5f) * sh / height - 0.5f);
            int y0 = Math.Min((int)fy, sh - 1);
            int y1 = Math.Min(y0 + 1, sh - 1);
            float wy = fy - y0;
            for (int x = 0; x < width; x++)
            {
                float best = float.NegativeInfinity;
                int label = 0;
                for (int c = 0; c < classes; c++)
                {
                    int o = c * plane;
                    float top = logits[o + y0 * sw + x0[x]] * (1 - wx[x]) + logits[o + y0 * sw + x1[x]] * wx[x];
                    float bottom = logits[o + y1 * sw + x0[x]] * (1 - wx[x]) + logits[o + y1 * sw + x1[x]] * wx[x];
                    float v = top * (1 - wy) + bottom * wy;
                    if (v > best)
                    {
                        best = v;
                        label = c;
                    }
                }

                labels[y * width + x] = label;
            }
        });
    }

    // A compiled semantic graph with its processor and sizes: input height x width, scores [1, Classes, Height, Width].
    private sealed class Variant
    {
        public Variant(CompiledModel compiled, ImageProcessor processor)
        {
            Compiled = compiled;
            Processor = processor;
            Pixels = compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels");
            InputHeight = (int)Pixels.Shape[2].Fixed;
            InputWidth = (int)Pixels.Shape[3].Fixed;
            var shape = compiled.Graph.Outputs[WellKnown.SemanticLogitsOutput].Shape;
            Classes = (int)shape[1].Fixed;
            Height = (int)shape[2].Fixed;
            Width = (int)shape[3].Fixed;
        }

        public CompiledModel Compiled { get; }

        public ImageProcessor Processor { get; }

        public Graph.Value Pixels { get; }

        public int InputHeight { get; }

        public int InputWidth { get; }

        public int Classes { get; }

        public int Height { get; }

        public int Width { get; }
    }
}
