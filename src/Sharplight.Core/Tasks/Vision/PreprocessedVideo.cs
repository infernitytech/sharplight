namespace Sharplight.Vision;

/// <summary>
/// A video converted to vision-encoder inputs (<see cref="VisionPreprocessor.ProcessVideo"/>): one slice per <see cref="VisionParameters.TemporalPatchSize"/>
/// frames (the last frame repeated to fill the last slice), each encoded like an image whose patches hold those frames.
/// </summary>
internal sealed class PreprocessedVideo
{
    /// <summary>The slices in time order, all of one grid.</summary>
    public required IReadOnlyList<PreprocessedImage> Slices { get; init; }

    /// <summary>Seconds each slice covers (temporal patch size / frame rate; transformers' <c>second_per_grid</c>), as float32.</summary>
    public required float SecondsPerSlice { get; init; }

    /// <summary>
    /// Embedding rows of the video's audio track that the prompt interleaves with the slices' rows (models that take audio in video), 0 for none.
    /// </summary>
    public int AudioRows { get; init; }

    /// <summary>Embedding rows of the frames (all slices).</summary>
    public int Rows => Slices.Sum(s => s.TokenCount);
}
