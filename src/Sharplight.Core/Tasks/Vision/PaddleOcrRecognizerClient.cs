using System.Text;
using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision;

/// <summary>
/// PaddleOCR's page OCR (#725) as an <see cref="ITextRecognizer"/>: the DB detector's probability map at the image's size (both sides rounded to multiples of
/// 32 after PaddleOCR's side limits) gives text quads (<see cref="TextDetectionPostProcessing"/>), sorted top to bottom and left to right as PaddleOCR's
/// <c>sorted_boxes</c>; each quad is cropped upright and read by the CTC recognizer, at the recognizer's height and the crop's width (as transformers'
/// processor: at least the configured width, the rest padded). Recognizer graphs are compiled per width bucket (multiples of 160 above the configured 320),
/// detector graphs per input size (the last few kept); both are rebuilds of the model at other adapter dimensions (<see cref="TaskModel.DefinitionFor"/>).
/// Without a detector component the whole image is one line. With a <see cref="PpOcrAdapter.OrientationRole"/> component (#806) every crop is classified first
/// (resized to the classifier's 80 x 160) and turned by 180 degrees when its most likely class is the second (<c>180_degree</c>), as PaddleOCR's
/// <c>use_textline_orientation</c> does.
/// </summary>
internal sealed class PaddleOcrRecognizerClient : ITextRecognizer
{
    private const int WidthStep = 160;
    private const int DetectorCacheSize = 4;

    private readonly TaskModel _model;
    private readonly ImageProcessorConfig? _detectorProcessor;
    private readonly ImageProcessorConfig _recognizerProcessor;
    private readonly int _limitSide;
    private readonly string _limitType = "min";
    private readonly int _maxSide;
    private readonly int _height;
    private readonly int _minWidth;
    private readonly int _maxWidth;
    private readonly string[] _characters;
    private readonly Dictionary<int, CompiledModel> _recognizers = [];
    private readonly LinkedList<((int H, int W) Size, CompiledModel Graph)> _detectors = new();
    private readonly ImageProcessorConfig? _orientationProcessor;
    private CompiledModel? _orientation;
    private readonly object _gate = new();
    private bool _disposed;

    public PaddleOcrRecognizerClient(TaskModel model)
    {
        _model = model;
        var recognizer = model.Description.Component(PpOcrAdapter.RecognizerRole).Config;
        _recognizerProcessor = ImageProcessorConfig.FromJson(recognizer[ImageProcessor.ComponentKey]);
        _height = recognizer["height"].GetInt32();
        _minWidth = recognizer["width"].GetInt32();
        _maxWidth = recognizer["maxWidth"].GetInt32();
        _characters = [.. recognizer["characters"].EnumerateArray().Select(c => c.GetString() ?? "")];
        if (model.Description.TryGetComponent(PpOcrAdapter.DetectorRole, out var detector))
        {
            _detectorProcessor = ImageProcessorConfig.FromJson(detector.Config[ImageProcessor.ComponentKey]);
            _limitSide = detector.Config["limitSideLength"].GetInt32();
            _limitType = detector.Config["limitType"].GetString() ?? "min";
            _maxSide = detector.Config["maxSideLimit"].GetInt32();
        }

        if (model.Description.TryGetComponent(PpOcrAdapter.OrientationRole, out var orientation))
        {
            _orientationProcessor = ImageProcessorConfig.FromJson(orientation.Config[ImageProcessor.ComponentKey]) with
            {
                ResizeMode = ImageResizeMode.Exact,
                Width = orientation.Config["width"].GetInt32(),
                Height = orientation.Config["height"].GetInt32(),
            };
        }

        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<TextRecognitionResult> RecognizeAsync(RgbImage image, TextRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        image.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        return Task.Run(() =>
        {
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                return Recognize(image, cancellationToken);
            }
        }, cancellationToken);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Reads one grey line at the recognizer's configured width (#1522), through the orientation classifier when the model has one: the recognizer graph of
    /// lines up to that width and the classifier are compiled and run at load. The detector compiles per page size (both sides rounded to 32 after the side
    /// limits), and recognizer graphs for wider lines per 160-pixel bucket, so those still compile on the first page or line that needs them.
    /// </remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.Run(() =>
        {
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                var line = VisionWarmUp.Image(_minWidth, _height);
                if (_orientationProcessor is not null)
                {
                    IsUpsideDown(line, cancellationToken);
                }

                ReadLine(line, cancellationToken);
            }
        }, cancellationToken);
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            foreach (var compiled in _recognizers.Values)
            {
                compiled.Dispose();
            }

            foreach (var (_, compiled) in _detectors)
            {
                compiled.Dispose();
            }

            _orientation?.Dispose();
        }
    }

    private TextRecognitionResult Recognize(RgbImage image, CancellationToken cancellationToken)
    {
        if (_detectorProcessor is null)
        {
            var (text, score) = ReadLine(image, cancellationToken);
            return new TextRecognitionResult(text, [new TextRegion(text, null) { Confidence = score }]);
        }

        var quads = Sort(Detect(image, cancellationToken));
        var regions = new List<TextRegion>(quads.Count);
        foreach (var quad in quads)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var (rgb, width, height) = TextDetectionPostProcessing.Crop(image, quad);
            var line = new RgbImage(width, height, rgb);
            if (_orientationProcessor is not null && IsUpsideDown(line, cancellationToken))
            {
                line = new RgbImage(width, height, Turn(rgb));
            }

            var (text, score) = ReadLine(line, cancellationToken);
            if (text.Length == 0)
            {
                continue;
            }

            float x1 = quad.Corners.Min(p => p.X);
            float y1 = quad.Corners.Min(p => p.Y);
            float x2 = quad.Corners.Max(p => p.X);
            float y2 = quad.Corners.Max(p => p.Y);
            regions.Add(new TextRegion(text, new BoundingBox(x1, y1, x2, y2)) { Confidence = score });
        }

        return new TextRecognitionResult(string.Join('\n', regions.Select(r => r.Text)), regions);
    }

    /// <summary>PaddleOCR's detector input size: the shorter side raised to the limit (type <c>min</c>) or the longer one lowered to it (<c>max</c>), the longer
    /// side capped, both rounded to multiples of 32.</summary>
    internal static (int Width, int Height) DetectorSize(int width, int height, int limitSide, string limitType, int maxSide)
    {
        double ratio = limitType switch
        {
            "max" => Math.Max(width, height) > limitSide ? (double)limitSide / Math.Max(width, height) : 1,
            "resize_long" => (double)limitSide / Math.Max(width, height),
            _ => Math.Min(width, height) < limitSide ? (double)limitSide / Math.Min(width, height) : 1,
        };
        int h = (int)(height * ratio);
        int w = (int)(width * ratio);
        if (maxSide > 0 && Math.Max(h, w) > maxSide)
        {
            double cap = (double)maxSide / Math.Max(h, w);
            h = (int)(h * cap);
            w = (int)(w * cap);
        }

        return (Math.Max((int)Math.Round(w / 32.0, MidpointRounding.ToEven) * 32, 32), Math.Max((int)Math.Round(h / 32.0, MidpointRounding.ToEven) * 32, 32));
    }

    private List<TextDetectionPostProcessing.TextQuad> Detect(RgbImage image, CancellationToken cancellationToken)
    {
        var (width, height) = DetectorSize(image.Width, image.Height, _limitSide, _limitType, _maxSide);
        var processed = new ImageProcessor(_detectorProcessor! with { ResizeMode = ImageResizeMode.Exact, Width = width, Height = height }).Process(image);
        var detector = DetectorFor(height, width, cancellationToken);
        detector.SetInput<float>(Pixels(detector), processed.Planes.Span);
        detector.Run(new RunParameters());
        var probabilities = new float[width * height];
        detector.GetOutput<float>(PpOcrAdapter.ProbabilitiesOutput, probabilities);
        return TextDetectionPostProcessing.Boxes(probabilities, width, height, image.Width, image.Height);
    }

    /// <summary>The recognizer's input width for a line of the given size, as transformers' <c>get_target_size</c> for one image.</summary>
    internal static int TargetWidth(int width, int height, int lineHeight, int minWidth, int maxWidth)
    {
        double ratio = (double)width / height;
        double atLeast = Math.Max(ratio, (double)minWidth / lineHeight);
        int target = (int)(lineHeight * atLeast);
        if (target > maxWidth)
        {
            return maxWidth;
        }

        int exact = (int)Math.Ceiling(lineHeight * ratio);
        return target >= exact ? exact : target;
    }

    /// <summary>The compiled width a line of <paramref name="width"/> pixels runs at: the configured width, else the next multiple of 160.</summary>
    internal static int GraphWidth(int width, int minWidth, int maxWidth)
        => width <= minWidth ? minWidth : Math.Min(maxWidth, (width + WidthStep - 1) / WidthStep * WidthStep);

    private (string Text, float Score) ReadLine(RgbImage line, CancellationToken cancellationToken)
    {
        int width = TargetWidth(line.Width, line.Height, _height, _minWidth, _maxWidth);
        int graphWidth = Math.Max(width, GraphWidth(width, _minWidth, _maxWidth));
        var processed = new ImageProcessor(_recognizerProcessor with { ResizeMode = ImageResizeMode.Exact, Width = width, Height = _height }).Process(line);
        var planes = new float[3 * _height * graphWidth];
        var source = processed.Planes.Span;
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < _height; y++)
            {
                source.Slice((c * _height + y) * width, width).CopyTo(planes.AsSpan((c * _height + y) * graphWidth, width));
            }
        }

        var recognizer = RecognizerFor(graphWidth, cancellationToken);
        recognizer.SetInput<float>(Pixels(recognizer), planes);
        recognizer.Run(new RunParameters());
        var shape = recognizer.Graph.Outputs[PpOcrAdapter.LogitsOutput].Shape;
        int steps = (int)shape[0].Fixed;
        int classes = (int)shape[1].Fixed;
        var logits = new float[steps * classes];
        recognizer.GetOutput<float>(PpOcrAdapter.LogitsOutput, logits);
        return CtcDecode(logits, steps, classes, _characters);
    }

    /// <summary>
    /// Greedy CTC decoding as transformers' <c>post_process_text_recognition</c>: the most likely class per step, repeats merged, blanks (class 0) dropped;
    /// the score is the mean softmax probability of the kept steps (0 without any).
    /// </summary>
    internal static (string Text, float Score) CtcDecode(ReadOnlySpan<float> logits, int steps, int classes, IReadOnlyList<string> characters)
    {
        var text = new StringBuilder();
        double sum = 0;
        int kept = 0;
        int previous = -1;
        for (int t = 0; t < steps; t++)
        {
            var row = logits.Slice(t * classes, classes);
            int best = 0;
            for (int i = 1; i < classes; i++)
            {
                best = row[i] > row[best] ? i : best;
            }

            if (best != 0 && best != previous)
            {
                double denominator = 0;
                for (int i = 0; i < classes; i++)
                {
                    denominator += Math.Exp(row[i] - row[best]);
                }

                sum += 1 / denominator;
                kept++;
                text.Append(best < characters.Count ? characters[best] : "");
            }

            previous = best;
        }

        return (text.ToString(), kept == 0 ? 0 : (float)(sum / kept));
    }

    // PaddleOCR's sorted_boxes: by the top-left corner (y, then x), then neighbours whose tops are within 10 pixels in left-to-right order.
    internal static List<TextDetectionPostProcessing.TextQuad> Sort(List<TextDetectionPostProcessing.TextQuad> quads)
    {
        var sorted = quads.OrderBy(q => q.Corners[0].Y).ThenBy(q => q.Corners[0].X).ToList();
        for (int i = 0; i < sorted.Count - 1; i++)
        {
            for (int j = i; j >= 0; j--)
            {
                if (Math.Abs(sorted[j + 1].Corners[0].Y - sorted[j].Corners[0].Y) < 10 && sorted[j + 1].Corners[0].X < sorted[j].Corners[0].X)
                {
                    (sorted[j], sorted[j + 1]) = (sorted[j + 1], sorted[j]);
                }
                else
                {
                    break;
                }
            }
        }

        return sorted;
    }

    /// <summary>Whether the orientation classifier's most likely class for a line is the second (180 degrees).</summary>
    private bool IsUpsideDown(RgbImage line, CancellationToken cancellationToken)
    {
        _orientation ??= _model.CompileComponent(PpOcrAdapter.OrientationRole, PpOcrAdapter.OrientGraph, null, null, cancellationToken);
        _orientation.SetInput<float>(Pixels(_orientation), new ImageProcessor(_orientationProcessor!).Process(line).Planes.Span);
        _orientation.Run(new RunParameters());
        var logits = new float[(int)_orientation.Graph.Outputs[PpOcrAdapter.OrientationLogitsOutput].Shape[1].Fixed];
        _orientation.GetOutput<float>(PpOcrAdapter.OrientationLogitsOutput, logits);
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
        {
            best = logits[i] > logits[best] ? i : best;
        }

        return best == 1;
    }

    /// <summary>RGB pixels turned by 180 degrees (the pixel order reversed).</summary>
    internal static byte[] Turn(ReadOnlySpan<byte> rgb)
    {
        var turned = new byte[rgb.Length];
        int pixels = rgb.Length / 3;
        for (int i = 0; i < pixels; i++)
        {
            rgb.Slice(i * 3, 3).CopyTo(turned.AsSpan((pixels - 1 - i) * 3, 3));
        }

        return turned;
    }

    private static Value Pixels(CompiledModel compiled) => compiled.Graph.Inputs.First(v => v.Input!.Name == "pixels");

    private CompiledModel RecognizerFor(int width, CancellationToken cancellationToken)
    {
        if (!_recognizers.TryGetValue(width, out var compiled))
        {
            var dimensions = new Dictionary<string, long> { [PpOcrAdapter.RecognizeWidthDimension] = width };
            compiled = _model.CompileComponent(PpOcrAdapter.RecognizerRole, PpOcrAdapter.RecognizeGraph, null, dimensions, cancellationToken);
            _recognizers[width] = compiled;
        }

        return compiled;
    }

    private CompiledModel DetectorFor(int height, int width, CancellationToken cancellationToken)
    {
        for (var node = _detectors.First; node is not null; node = node.Next)
        {
            if (node.Value.Size == (height, width))
            {
                _detectors.Remove(node);
                _detectors.AddFirst(node);
                return node.Value.Graph;
            }
        }

        var dimensions = new Dictionary<string, long> { [PpOcrAdapter.DetectHeightDimension] = height, [PpOcrAdapter.DetectWidthDimension] = width };
        var compiled = _model.CompileComponent(PpOcrAdapter.DetectorRole, PpOcrAdapter.DetectGraph, null, dimensions, cancellationToken);
        _detectors.AddFirst(((height, width), compiled));
        if (_detectors.Count > DetectorCacheSize)
        {
            _detectors.Last!.Value.Graph.Dispose();
            _detectors.RemoveLast();
        }

        return compiled;
    }
}
