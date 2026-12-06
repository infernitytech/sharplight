using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>
/// The built-in <see cref="IUniversalSegmenter"/>: semantic requests go to a <see cref="SemanticSegmenterClient"/> over <see cref="WellKnown.SemanticSegmentGraph"/>,
/// instance and panoptic requests run <see cref="WellKnown.SegmentQueriesGraph"/> (per-query class logits [Q, K + 1] and mask logits [Q, h, w]) and post-process on
/// the host as transformers' Mask2Former image processor does: the mask logits are resampled to the model input size (bilinear, half-pixel), instance masks then to
/// the image size by nearest neighbour, panoptic probabilities bilinearly. Each graph compiles on its first request. OneFormer (#970): the graph's <c>task</c> input
/// gets the token ids of the request's task (component config <c>taskInputs</c>; the semantic graph has the semantic task built in), and the post-processing
/// follows OneFormer's processor (component config <c>postProcessing</c> <c>oneformer</c>). <see cref="PrepareAsync"/> prepares the semantic graph only.
/// With an <see cref="AspectResize"/> (#1863) both paths run each image at its aspect-preserving size on graphs rebuilt for it (the last few sizes kept compiled).
/// </summary>
internal sealed class UniversalSegmenterClient : IUniversalSegmenter
{
    private readonly TaskModel _model;
    private readonly ImageProcessorConfig _config;
    private readonly AspectResize? _aspect;
    private readonly int _imageSize;
    private readonly LinkedList<((int H, int W) Size, CompiledModel Graph)> _sized = new();
    private readonly Dictionary<string, float[]> _taskInputs = new(StringComparer.Ordinal);
    private readonly bool _oneFormer;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Lock _lock = new();
    private SemanticSegmenterClient? _semantic;
    private CompiledModel? _queries;
    private bool _disposed;

    public UniversalSegmenterClient(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _config = ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey]);
        ClassNames = model.Description.Config.TryGetValue(ImageEncoderClient.LabelsKey, out var labels) ? [.. labels.EnumerateArray().Select(l => l.GetString() ?? "")] : [];
        Metadata = TaskClientMetadata.For(model.Definition);
        var encoder = model.Description.Component(ModelComponentRoles.VisionEncoder);
        _oneFormer = encoder.ConfigValue("postProcessing", "mask2former") == "oneformer";
        _aspect = AspectResize.Of(encoder);
        _imageSize = encoder.ConfigValue("imageSize", 0);
        if (encoder.Config.TryGetValue("taskInputs", out var tasks))
        {
            foreach (var task in tasks.EnumerateObject())
            {
                _taskInputs[task.Name] = [.. task.Value.EnumerateArray().Select(v => (float)v.GetInt32())];
            }
        }
    }

    public TaskClientMetadata Metadata { get; }

    public IReadOnlyList<string> ClassNames { get; }

    public IReadOnlyList<string> Labels => ClassNames;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<SemanticSegmentationResult> SegmentAsync(RgbImage image, SemanticSegmentationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        SemanticSegmenterClient semantic;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            semantic = _semantic ??= new SemanticSegmenterClient(_model);
        }

        return semantic.SegmentAsync(image, options, cancellationToken);
    }

    public Task<ObjectDetectionResult> DetectAsync(RgbImage image, ObjectDetectionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        var settings = options ?? new ObjectDetectionOptions();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var (outputs, _, _) = Run(image, "instance");
            return _oneFormer
                ? Mask2FormerPostProcessing.OneFormerInstances(outputs, image.Width, image.Height, settings, ClassNames, _model.BufferPool)
                : Mask2FormerPostProcessing.Instances(outputs, image.Width, image.Height, settings, ClassNames, _model.BufferPool);
        }, cancellationToken);
    }

    public Task<PanopticSegmentationResult> SegmentPanopticAsync(RgbImage image, PanopticSegmentationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        var settings = options ?? new PanopticSegmentationOptions();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var (outputs, inputHeight, inputWidth) = Run(image, "panoptic");
            int width = settings.ResizeToInput ? image.Width : inputWidth;
            int height = settings.ResizeToInput ? image.Height : inputHeight;
            return Mask2FormerPostProcessing.Panoptic(outputs, width, height, settings, ClassNames, _model.BufferPool);
        }, cancellationToken);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Prepares the semantic path (#1522): creates the <see cref="SemanticSegmenterClient"/> and runs one small grey image through it — hosts create these
    /// models for their kind's interface, <see cref="ISemanticSegmenter"/>. The query graph of instance and panoptic requests still compiles on the first such
    /// request: preparing both would hold the backbone twice for clients that only ever use one.
    /// </remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        using var result = await SegmentAsync(VisionWarmUp.Image(), new SemanticSegmentationOptions { ResizeToInput = false }, cancellationToken).ConfigureAwait(false);
    }

    public void Dispose()
    {
        lock (_lock)
        {
            _disposed = true;
            _semantic?.Dispose();
            _queries?.Dispose();
            foreach (var (_, graph) in _sized)
            {
                graph.Dispose();
            }

            _sized.Clear();
        }

        _gate.Dispose();
    }

    // One run of the query graph (under the gate): the outputs and the model input size.
    private (Mask2FormerPostProcessing.QueryOutputs Outputs, int InputHeight, int InputWidth) Run(RgbImage image, string task)
    {
        CompiledModel compiled;
        var size = _aspect?.OutputSize(image.Height, image.Width);
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            // The built graph is the imageSize square (square images, models without an aspect-preserving processor).
            compiled = size is { } s && (s.Height != _imageSize || s.Width != _imageSize)
                ? Sized(s.Height, s.Width)
                : _queries ??= _model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SegmentQueriesGraph);
        }

        var pixels = compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels");
        var classShape = compiled.Graph.Outputs[WellKnown.LogitsOutput].Shape;
        var maskShape = compiled.Graph.Outputs[WellKnown.MaskLogitsOutput].Shape;
        int queries = (int)classShape[0].Fixed;
        int classes = (int)classShape[1].Fixed;
        int maskHeight = (int)maskShape[1].Fixed;
        int maskWidth = (int)maskShape[2].Fixed;
        int inputHeight = (int)pixels.Shape[2].Fixed;
        int inputWidth = (int)pixels.Shape[3].Fixed;
        using var processed = (size is null ? new ImageProcessor(_config) : AspectResize.Processor(_config, inputHeight, inputWidth)).Process(image, _model.BufferPool);
        compiled.SetInput<float>(pixels, processed.Planes.Span);
        if (compiled.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == "task") is { } taskInput)
        {
            if (!_taskInputs.TryGetValue(task, out var ids))
            {
                throw new InvalidOperationException($"The model has no token ids for the task '{task}'.");
            }

            compiled.SetInput<float>(taskInput, ids);
        }
        compiled.Run(new RunParameters());
        var classLogits = new float[queries * classes];
        var maskLogits = new float[queries * maskHeight * maskWidth];
        compiled.GetOutput<float>(WellKnown.LogitsOutput, classLogits);
        compiled.GetOutput<float>(WellKnown.MaskLogitsOutput, maskLogits);
        // Mask2Former resamples the masks to its square size first (transformers' 384 x 384), whatever the input size.
        int square = _imageSize > 0 ? _imageSize : inputWidth;
        return (new Mask2FormerPostProcessing.QueryOutputs(queries, classes - 1, classLogits, maskLogits, maskWidth, maskHeight, square, _oneFormer), inputHeight, inputWidth);
    }

    // The query graph rebuilt for an input size, most recent first (under the lock; requests run one at a time under the gate).
    private CompiledModel Sized(int height, int width)
    {
        for (var node = _sized.First; node is not null; node = node.Next)
        {
            if (node.Value.Size == (height, width))
            {
                _sized.Remove(node);
                _sized.AddFirst(node);
                return node.Value.Graph;
            }
        }

        var compiled = _model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SegmentQueriesGraph, null, AspectResize.Dimensions(height, width));
        _sized.AddFirst(((height, width), compiled));
        if (_sized.Count > SemanticSegmenterClient.VariantCacheSize)
        {
            _sized.Last!.Value.Graph.Dispose();
            _sized.RemoveLast();
        }

        return compiled;
    }
}
