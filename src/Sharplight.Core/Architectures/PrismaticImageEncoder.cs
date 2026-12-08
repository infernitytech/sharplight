using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The vision side of an OpenVLA-style model (<see cref="OpenVlaAdapter"/>) at run time: each tower's preprocessing (the feature extractor's
/// <see cref="OpenVlaAdapter.ImageProcessorsKey"/>) and <see cref="PrismaticVisionGraph"/>, compiled on first use; one image gives its language-model
/// rows [image rows, hidden].
/// </summary>
internal sealed class PrismaticImageEncoder : IDisposable
{
    private readonly TaskModel _model;
    private readonly ImageProcessor[] _processors;
    private readonly int[] _patchSizes;
    private readonly byte[]? _letterboxFill;
    private CompiledModel? _vision;

    /// <summary>Reads the towers' preprocessing and shapes from the model's description.</summary>
    /// <param name="model">A loaded OpenVLA-style model.</param>
    public PrismaticImageEncoder(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _processors = [.. extractor.Config[OpenVlaAdapter.ImageProcessorsKey].EnumerateArray().Select(p => new ImageProcessor(ImageProcessorConfig.FromJson(p)))];
        var vision = model.Description.Component(ModelComponentRoles.VisionEncoder);
        _patchSizes = [.. vision.Config[OpenVlaAdapter.PatchSizesKey].EnumerateArray().Select(p => p.GetInt32())];
        ImageRows = vision.Config[OpenVlaAdapter.ImageRowsKey].GetInt32();
        Hidden = EmbeddingWidth(model.Definition);
        ImageSize = ImageProcessorConfig.FromJson(extractor.Config[OpenVlaAdapter.ImageProcessorsKey][0]).Width;
        Film = vision.Config.TryGetValue(OpenVlaAdapter.FilmKey, out var film) && film.ValueKind == System.Text.Json.JsonValueKind.True;
        if (extractor.Config.TryGetValue(OpenVlaAdapter.LetterboxFillKey, out var fill) && fill.ValueKind == System.Text.Json.JsonValueKind.Array)
        {
            _letterboxFill = [.. fill.EnumerateArray().Select(v => (byte)v.GetInt32())];
        }
    }

    /// <summary>The language-model rows of one image.</summary>
    public int ImageRows { get; }

    /// <summary>The language model's width.</summary>
    public int Hidden { get; }

    /// <summary>The square side the first tower's preprocessing resizes to.</summary>
    public int ImageSize { get; }

    /// <summary>Whether the towers are FiLM-modulated by the prompt (OpenVLA-OFT, #1912): <see cref="Encode(RgbImage, IReadOnlyList{int}?, CancellationToken)"/> then needs the prompt's tokens.</summary>
    public bool Film { get; }

    /// <summary>Compiles the vision graph.</summary>
    /// <param name="cancellationToken">Cancels the compilation.</param>
    public void Compile(CancellationToken cancellationToken)
        => _vision ??= _model.CompileComponent(ModelComponentRoles.VisionEncoder, PrismaticVisionGraph.GraphName, cancellationToken: cancellationToken);

    /// <summary>The image's language-model rows [image rows, hidden] (compiles the vision graph on first use).</summary>
    /// <param name="image">The camera image.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation.</param>
    public float[] Encode(RgbImage image, CancellationToken cancellationToken = default) => Encode(image, null, cancellationToken);

    /// <summary>The image's language-model rows [image rows, hidden] (compiles the vision graph on first use).</summary>
    /// <param name="image">The camera image.</param>
    /// <param name="filmTokens">FiLM models (<see cref="Film"/>): the tokens whose mean embedding modulates the towers; else ignored.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation.</param>
    public float[] Encode(RgbImage image, IReadOnlyList<int>? filmTokens, CancellationToken cancellationToken = default)
    {
        var processed = new ProcessedImage[_processors.Length];
        var square = Letterbox(image);
        try
        {
            for (int i = 0; i < _processors.Length; i++)
            {
                processed[i] = _processors[i].Process(square, _model.BufferPool);
            }

            return EncodeProcessed(processed, filmTokens, cancellationToken);
        }
        finally
        {
            foreach (var p in processed)
            {
                p?.Dispose();
            }

            if (!ReferenceEquals(square, image))
            {
                square.Dispose();
            }
        }
    }

    /// <summary>
    /// The image padded to a square for letterboxing models (Prismatic's <c>letterbox_pad_transform</c>: <c>int((max − side) / 2)</c> fill pixels on
    /// both sides of the shorter axis), else the image itself.
    /// </summary>
    /// <param name="image">The camera image.</param>
    public RgbImage Letterbox(RgbImage image)
    {
        if (_letterboxFill is not { } fill || image.Width == image.Height)
        {
            return image;
        }

        int side = Math.Max(image.Width, image.Height);
        int padX = (side - image.Width) / 2;
        int padY = (side - image.Height) / 2;
        int w = image.Width + (2 * padX);
        int h = image.Height + (2 * padY);
        var rgb = new byte[w * h * 3];
        for (int i = 0; i < w * h; i++)
        {
            rgb[i * 3] = fill[0];
            rgb[(i * 3) + 1] = fill[1];
            rgb[(i * 3) + 2] = fill[2];
        }

        var source = image.Rgb.Span;
        for (int y = 0; y < image.Height; y++)
        {
            source.Slice(y * image.Width * 3, image.Width * 3).CopyTo(rgb.AsSpan((((y + padY) * w) + padX) * 3));
        }

        return new RgbImage(w, h, rgb);
    }

    /// <summary>The language-model rows of already preprocessed planes, one <see cref="ProcessedImage"/> per tower.</summary>
    /// <param name="processed">The towers' planes.</param>
    /// <param name="filmTokens">FiLM models (<see cref="Film"/>): the tokens whose mean embedding modulates the towers; else ignored.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation.</param>
    public float[] EncodeProcessed(IReadOnlyList<ProcessedImage> processed, IReadOnlyList<int>? filmTokens = null, CancellationToken cancellationToken = default)
    {
        Compile(cancellationToken);
        var vision = _vision!;
        for (int i = 0; i < _processors.Length; i++)
        {
            using var patches = processed[i].Patchify(_patchSizes[i], _model.BufferPool);
            string name = PrismaticVisionGraph.PatchesInput(i);
            vision.SetInput<float>(vision.Graph.Inputs.First(v => v.Input!.Name == name), (ReadOnlySpan<float>)patches.Span);
        }

        var run = new RunParameters();
        if (Film)
        {
            if (filmTokens is not { Count: > 0 })
            {
                throw new ArgumentException("This model's vision towers are FiLM-modulated by the prompt: pass its tokens.", nameof(filmTokens));
            }

            vision.SetInput<int>(vision.Graph.Inputs.First(v => v.Input!.Name == PrismaticVisionGraph.FilmTokensInput), filmTokens.ToArray());
            run.Symbols[PrismaticVisionGraph.FilmTokenSymbol] = filmTokens.Count;
        }

        vision.Run(run);
        var rows = new float[ImageRows * Hidden];
        vision.GetOutput<float>(PrismaticVisionGraph.EmbeddingsOutput, rows);
        return rows;
    }

    /// <summary>The preprocessed planes of tower <paramref name="tower"/> for an image ([3, height, width]).</summary>
    /// <param name="image">The camera image.</param>
    /// <param name="tower">The tower index.</param>
    public float[] Pixels(RgbImage image, int tower)
    {
        var square = Letterbox(image);
        try
        {
            using var processed = _processors[tower].Process(square, _model.BufferPool);
            return processed.Planes.ToArray();
        }
        finally
        {
            if (!ReferenceEquals(square, image))
            {
                square.Dispose();
            }
        }
    }

    /// <inheritdoc/>
    public void Dispose() => _vision?.Dispose();

    // The width of the projector's output (its last layer's rows).
    private static int EmbeddingWidth(ModelDefinition definition)
    {
        foreach (string layer in new[] { "fc3", "fc2" })
        {
            if (definition.Weights.TryGetValue($"{PrismaticVisionGraph.ProjectorPrefix}{layer}.weight", out var weight))
            {
                return (int)weight.Shape[0].Fixed;
            }
        }

        throw new InvalidDataException("openvla: the model has no projector weights.");
    }
}
