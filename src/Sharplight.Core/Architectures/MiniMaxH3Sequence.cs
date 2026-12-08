namespace Sharplight.Architectures;

/// <summary>
/// The rows of one MiniMax H3 denoiser graph, in the graph's order: the text rows (those tagged as video — the vision rows of a presented
/// picture — last), the generated video rows, the conditioning video rows (keyframes, reference pictures and videos), the generated audio
/// rows and the conditioning audio rows. The model attends over all rows without a mask and takes every row's position as an input, so
/// the order is free; this one keeps the rows of each (timestep, modality) pair together.
/// </summary>
internal sealed record MiniMaxH3Sequence
{
    /// <summary>Rows of the text conditioning, the vision rows included.</summary>
    public required int TextRows { get; init; }

    /// <summary>The last text rows that carry the video modality (the vision rows of pictures presented to the text encoder).</summary>
    public int VisionRows { get; init; }

    /// <summary>Latent frames of the generated video.</summary>
    public required int Frames { get; init; }

    /// <summary>Latent height of the generated video.</summary>
    public required int LatentHeight { get; init; }

    /// <summary>Latent width of the generated video.</summary>
    public required int LatentWidth { get; init; }

    /// <summary>Patch rows of the conditioning video latents.</summary>
    public int ConditionRows { get; init; }

    /// <summary>Rows of the generated audio: the audio latents of both stereo channels, channel-major.</summary>
    public required int AudioRows { get; init; }

    /// <summary>Rows of the conditioning audio latents.</summary>
    public int AudioConditionRows { get; init; }

    /// <summary>Patch rows of the generated video (1×2×2 patches).</summary>
    public int VideoRows => Frames * (LatentHeight / 2) * (LatentWidth / 2);

    /// <summary>First generated video row.</summary>
    public int VideoStart => TextRows;

    /// <summary>First conditioning video row.</summary>
    public int ConditionStart => VideoStart + VideoRows;

    /// <summary>First generated audio row.</summary>
    public int AudioStart => ConditionStart + ConditionRows;

    /// <summary>First conditioning audio row.</summary>
    public int AudioConditionStart => AudioStart + AudioRows;

    /// <summary>All rows.</summary>
    public int Rows => AudioConditionStart + AudioConditionRows;
}
