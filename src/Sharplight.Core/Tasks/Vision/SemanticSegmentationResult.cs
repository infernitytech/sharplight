namespace Sharplight.Vision;

/// <summary>
/// The result of <see cref="ISemanticSegmenter.SegmentAsync"/>: a class index per pixel, row-major. Results the engine produces own pooled maps
/// (docs/api/buffers.md, #1514): dispose them (<c>using var result = …</c>); <see cref="Labels"/>, <see cref="Logits"/> and <see cref="Alpha"/> are
/// valid until then. A <c>with</c> copy shares the maps (and their owner).
/// </summary>
/// <param name="Width">Width of the label map in pixels.</param>
/// <param name="Height">Height of the label map in pixels.</param>
/// <param name="Labels">The class index of every pixel, <c>Width · Height</c> entries.</param>
/// <param name="ClassNames">The class names by index (may be empty).</param>
public sealed record SemanticSegmentationResult(int Width, int Height, ReadOnlyMemory<int> Labels, IReadOnlyList<string> ClassNames) : IDisposable
{
    private readonly ReadOnlyMemory<int> _labels = Labels;
    private readonly ReadOnlyMemory<float> _logits;
    private readonly ReadOnlyMemory<float> _alpha;
    private ResultBuffers? _buffers;

    /// <summary>Creates a result that owns a pooled label map: <see cref="Dispose"/> returns it.</summary>
    /// <param name="width">Width of the label map in pixels.</param>
    /// <param name="height">Height of the label map in pixels.</param>
    /// <param name="labels">The class index of every pixel; the result takes it over.</param>
    /// <param name="classNames">The class names by index (may be empty).</param>
    public SemanticSegmentationResult(int width, int height, PooledBuffer<int> labels, IReadOnlyList<string> classNames)
        : this(width, height, (labels ?? throw new ArgumentNullException(nameof(labels))).Memory, classNames)
    {
        _buffers = ResultBuffers.Of(labels);
    }

    /// <summary>The class index of every pixel, <c>Width · Height</c> entries (borrowed: valid until the result is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The result owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<int> Labels
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _labels;
        }

        init => _labels = value;
    }

    /// <summary>
    /// The class scores at the model's output resolution, class-major (<c>ClassCount · LogitsHeight · LogitsWidth</c>), when requested; otherwise
    /// empty (borrowed: valid until the result is disposed).
    /// </summary>
    /// <exception cref="ObjectDisposedException">The result owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<float> Logits
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _logits;
        }

        init => _logits = value;
    }

    /// <summary>Width of <see cref="Logits"/>.</summary>
    public int LogitsWidth { get; init; }

    /// <summary>Height of <see cref="Logits"/>.</summary>
    public int LogitsHeight { get; init; }

    /// <summary>The number of classes the model scores.</summary>
    public int ClassCount { get; init; }

    /// <summary>
    /// For matting models (one output channel): the foreground probability per pixel, <c>Width · Height</c> entries; otherwise empty (borrowed: valid
    /// until the result is disposed).
    /// </summary>
    /// <exception cref="ObjectDisposedException">The result owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<float> Alpha
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _alpha;
        }

        init => _alpha = value;
    }

    /// <summary>The name of a class, or <c>class N</c> when the model has no names.</summary>
    /// <param name="classId">The class index.</param>
    public string NameOf(int classId) => classId >= 0 && classId < ClassNames.Count ? ClassNames[classId] : $"class {classId}";

    /// <summary>The classes that occur in the label map with their pixel counts, largest first.</summary>
    public IReadOnlyList<(int ClassId, string Name, int Pixels)> Classes
    {
        get
        {
            var counts = new Dictionary<int, int>();
            foreach (int label in Labels.Span)
            {
                counts[label] = counts.GetValueOrDefault(label) + 1;
            }

            return [.. counts.Select(c => (c.Key, NameOf(c.Key), c.Value)).OrderByDescending(c => c.Item3)];
        }
    }

    /// <summary>The mask of one class: 255 where the pixel has the class, 0 elsewhere (one byte per pixel), in a buffer rented from <paramref name="pool"/>.</summary>
    /// <param name="classId">The class index.</param>
    /// <param name="pool">The pool (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    /// <returns>The <c>Width · Height</c> bytes; dispose them.</returns>
    public PooledBuffer<byte> Mask(int classId, BufferPool? pool = null)
    {
        var mask = (pool ?? BufferPool.Shared).Rent<byte>(Labels.Length);
        Mask(classId, mask.Span);
        return mask;
    }

    /// <summary>Writes the mask of one class: 255 where the pixel has the class, 0 elsewhere (one byte per pixel).</summary>
    /// <param name="classId">The class index.</param>
    /// <param name="destination">Receives the <c>Width · Height</c> bytes (at least that long).</param>
    /// <returns>The number of bytes written.</returns>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is too short.</exception>
    public int Mask(int classId, Span<byte> destination) => SegmentMaps.Mask(Labels.Span, classId, destination);

    /// <summary>
    /// Hands pooled <see cref="Logits"/> / <see cref="Alpha"/> buffers to the result (the producer sets the properties to their memory): disposing
    /// the result returns them.
    /// </summary>
    /// <param name="buffer">The buffer.</param>
    internal SemanticSegmentationResult Adopt(IDisposable buffer)
    {
        _buffers = ResultBuffers.Add(_buffers, buffer);
        return this;
    }

    /// <summary>Returns the pooled maps, if the result owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();
}
