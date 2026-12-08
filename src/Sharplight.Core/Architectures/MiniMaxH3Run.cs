namespace Sharplight.Architectures;

/// <summary>The resolved settings of one <see cref="MiniMaxH3VideoGenerator"/> request.</summary>
internal sealed record MiniMaxH3Run
{
    /// <summary>Output width in pixels.</summary>
    public required int Width { get; init; }

    /// <summary>Output height in pixels.</summary>
    public required int Height { get; init; }

    /// <summary>Output frames (17 · n + 5).</summary>
    public required int Frames { get; init; }

    /// <summary>Playback rate of the result.</summary>
    public required double FramesPerSecond { get; init; }

    /// <summary>Latent frames (5 · n + 2).</summary>
    public required int LatentFrames { get; init; }

    /// <summary>Latent height.</summary>
    public required int LatentHeight { get; init; }

    /// <summary>Latent width.</summary>
    public required int LatentWidth { get; init; }

    /// <summary>Audio latents per stereo channel.</summary>
    public required int AudioFrames { get; init; }

    /// <summary>Points of the sigma grid (one more than the denoiser evaluations).</summary>
    public required int Steps { get; init; }

    /// <summary>Seed of the noise.</summary>
    public required long Seed { get; init; }

    /// <summary>Explicit initial video noise [C, T, h, w], or empty.</summary>
    public required ReadOnlyMemory<float> InitialNoise { get; init; }
}
