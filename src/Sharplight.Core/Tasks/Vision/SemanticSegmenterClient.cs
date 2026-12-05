using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>
/// The built-in <see cref="ISemanticSegmenter"/> over the semantic segmentation contract: a <see cref="ModelComponentRoles.VisionEncoder"/> component whose
/// <see cref="WellKnown.SemanticSegmentGraph"/> takes the normalized image and returns class scores [1, K, h, w], a <see cref="ModelComponentRoles.FeatureExtractor"/>
/// with the <see cref="ImageProcessorConfig"/> and the model-level <c>labels</c>. A single class channel is a matte (sigmoid). Which model produced the graph is irrelevant here.
/// </summary>
internal sealed class SemanticSegmenterClient : ISemanticSegmenter
{
    private readonly TaskModel _model;
    private readonly CompiledModel _compiled;
    private readonly Graph.Value _pixels;
    private readonly ImageProcessor _processor;
    private readonly int _classes;
    private readonly int _width;
    private readonly int _height;
    private readonly SemaphoreSlim _gate = new(1, 1);

    public SemanticSegmenterClient(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _processor = new ImageProcessor(ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey]));
        _compiled = model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SemanticSegmentGraph);
        _pixels = _compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels");
        var shape = _compiled.Graph.Outputs[WellKnown.SemanticLogitsOutput].Shape;
        _classes = (int)shape[1].Fixed;
        _height = (int)shape[2].Fixed;
        _width = (int)shape[3].Fixed;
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
            using var processed = _processor.Process(image, _model.BufferPool);
            _compiled.SetInput<float>(_pixels, processed.Planes.Span);
            _compiled.Run(new RunParameters());
            var pool = _model.BufferPool;
            bool resize = options?.ResizeToInput ?? true;
            bool keepLogits = options?.IncludeLogits == true;
            int width = resize ? image.Width : _width;
            int height = resize ? image.Height : _height;
            PooledBuffer<float>? logits = null;
            PooledBuffer<int>? labels = null;
            PooledBuffer<float>? alpha = null;
            try
            {
                logits = pool.Rent<float>(_classes * _width * _height);
                _compiled.GetOutput<float>(WellKnown.SemanticLogitsOutput, logits.Span);
                labels = pool.Rent<int>(width * height);
                var labelSpan = labels.Span;
                if (_classes == 1)
                {
                    alpha = pool.Rent<float>(width * height);
                    var a = alpha.Span;
                    if (resize)
                    {
                        PlaneResampling.Bilinear(logits.Span, _width, _height, width, height, a);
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
                    ArgMax(MemoryArrays.Indexable(logits.Memory), width, height, MemoryArrays.Indexable(labels.Memory));
                }

                var result = new SemanticSegmentationResult(width, height, labels, ClassNames)
                {
                    Logits = keepLogits ? logits.Memory : default,
                    LogitsWidth = _width,
                    LogitsHeight = _height,
                    ClassCount = _classes,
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
        _compiled.Dispose();
        _gate.Dispose();
    }

    // Bilinear resampling (half-pixel centers) of every class plane to the target size fused with the arg-max over classes, row-parallel.
    private void ArgMax(float[] logits, int width, int height, int[] labels)
    {
        int sw = _width;
        int sh = _height;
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
                for (int c = 0; c < _classes; c++)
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
}
