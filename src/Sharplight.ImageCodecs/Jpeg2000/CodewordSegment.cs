namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>A terminated codeword segment of a code-block: a run of coding passes decoded with one MQ / raw decoder initialisation.</summary>
/// <param name="maxPasses">The maximum number of passes this segment can hold.</param>
internal sealed class CodewordSegment(int maxPasses)
{
    /// <summary>The maximum number of passes this segment can hold (1, 2, 10 or 109 depending on the code-block style).</summary>
    public int MaxPasses { get; } = maxPasses;

    /// <summary>Number of passes received so far.</summary>
    public int PassCount { get; set; }

    /// <summary>Number of bytes received so far.</summary>
    public int Length { get; set; }
}
