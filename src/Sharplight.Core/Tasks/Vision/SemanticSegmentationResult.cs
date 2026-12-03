namespace Sharplight.Vision;

/// <summary>The result of <see cref="ISemanticSegmenter.SegmentAsync"/>: a class index per pixel, row-major.</summary>
/// <param name="Width">Width of the label map in pixels.</param>
/// <param name="Height">Height of the label map in pixels.</param>
/// <param name="Labels">The class index of every pixel, <c>Width · Height</c> entries.</param>
/// <param name="ClassNames">The class names by index (may be empty).</param>
public sealed record SemanticSegmentationResult(int Width, int Height, ReadOnlyMemory<int> Labels, IReadOnlyList<string> ClassNames)
{
    /// <summary>The class scores at the model's output resolution, class-major (<c>ClassCount · LogitsHeight · LogitsWidth</c>), when requested; otherwise empty.</summary>
    public ReadOnlyMemory<float> Logits { get; init; }

    /// <summary>Width of <see cref="Logits"/>.</summary>
    public int LogitsWidth { get; init; }

    /// <summary>Height of <see cref="Logits"/>.</summary>
    public int LogitsHeight { get; init; }

    /// <summary>The number of classes the model scores.</summary>
    public int ClassCount { get; init; }

    /// <summary>For matting models (one output channel): the foreground probability per pixel, <c>Width · Height</c> entries; otherwise empty.</summary>
    public ReadOnlyMemory<float> Alpha { get; init; }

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

    /// <summary>The mask of one class: 255 where the pixel has the class, 0 elsewhere (one byte per pixel; a new array the caller owns).</summary>
    /// <param name="classId">The class index.</param>
    public byte[] Mask(int classId)
    {
        ReadOnlySpan<int> labels = Labels.Span;
        var mask = new byte[labels.Length];
        for (int i = 0; i < mask.Length; i++)
        {
            mask[i] = labels[i] == classId ? (byte)255 : (byte)0;
        }

        return mask;
    }
}
