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
/// follows OneFormer's processor (component config <c>postProcessing</c> <c>oneformer</c>).
/// </summary>
internal sealed class UniversalSegmenterClient : IUniversalSegmenter
{
    private readonly TaskModel _model;
    private readonly ImageProcessor _processor;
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
        _processor = new ImageProcessor(ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey]));
        ClassNames = model.Description.Config.TryGetValue(ImageEncoderClient.LabelsKey, out var labels) ? [.. labels.EnumerateArray().Select(l => l.GetString() ?? "")] : [];
        Metadata = TaskClientMetadata.For(model.Definition);
        var encoder = model.Description.Component(ModelComponentRoles.VisionEncoder);
        _oneFormer = encoder.ConfigValue("postProcessing", "mask2former") == "oneformer";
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

    public Task<SemanticSegmentation> SegmentAsync(ImageInput image, SemanticSegmentationOptions? options = null, CancellationToken cancellationToken = default)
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

    public Task<ObjectDetection> DetectAsync(ImageInput image, ObjectDetectionOptions? options = null, CancellationToken cancellationToken = default)
        => SegmentInstancesAsync(image, options, cancellationToken);

    public Task<ObjectDetection> SegmentInstancesAsync(ImageInput image, ObjectDetectionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        var settings = options ?? new ObjectDetectionOptions();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var outputs = Run(image, "instance");
            return _oneFormer
                ? Mask2FormerPostProcessing.OneFormerInstances(outputs, image.Width, image.Height, settings, ClassNames)
                : Mask2FormerPostProcessing.Instances(outputs, image.Width, image.Height, settings, ClassNames);
        }, cancellationToken);
    }

    public Task<PanopticSegmentation> SegmentPanopticAsync(ImageInput image, PanopticSegmentationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        var settings = options ?? new PanopticSegmentationOptions();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var outputs = Run(image, "panoptic");
            int width = settings.ResizeToInput ? image.Width : outputs.InputSize;
            int height = settings.ResizeToInput ? image.Height : outputs.InputSize;
            return Mask2FormerPostProcessing.Panoptic(outputs, width, height, settings, ClassNames);
        }, cancellationToken);
    }

    public void Dispose()
    {
        lock (_lock)
        {
            _disposed = true;
            _semantic?.Dispose();
            _queries?.Dispose();
        }

        _gate.Dispose();
    }

    private Mask2FormerPostProcessing.QueryOutputs Run(ImageInput image, string task)
    {
        CompiledModel compiled;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            compiled = _queries ??= _model.CompileComponent(ModelComponentRoles.VisionEncoder, WellKnown.SegmentQueriesGraph);
        }

        var pixels = compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels");
        var classShape = compiled.Graph.Outputs[WellKnown.LogitsOutput].Shape;
        var maskShape = compiled.Graph.Outputs[WellKnown.MaskLogitsOutput].Shape;
        int queries = (int)classShape[0].Fixed;
        int classes = (int)classShape[1].Fixed;
        int maskHeight = (int)maskShape[1].Fixed;
        int maskWidth = (int)maskShape[2].Fixed;
        var processed = _processor.Process(image);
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
        return new Mask2FormerPostProcessing.QueryOutputs(queries, classes - 1, classLogits, maskLogits, maskWidth, maskHeight, (int)pixels.Shape[3].Fixed, _oneFormer);
    }
}
